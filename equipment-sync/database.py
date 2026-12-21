"""PostgreSQL adapter for the monitoring catalog. No backend dependency."""

import hashlib
import os
from collections import defaultdict

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

LOCK = int.from_bytes(
    hashlib.sha256(b"monitoring/import").digest()[:8], "big", signed=True
)


def connect():
    return psycopg.connect(
        host=os.environ["POSTGRES_HOST"],
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        sslmode=os.getenv("PGSSLMODE", "prefer"),
        application_name="equipment-sync",
        connect_timeout=10,
        row_factory=dict_row,
    )


def snapshot(db, station, apply):
    schema = os.getenv("POSTGRES_SCHEMA", "digital_toir_predict")
    if not apply:
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
    db.execute(
        sql.SQL("SET LOCAL search_path TO {}, pg_temp").format(sql.Identifier(schema))
    )
    db.execute("SET LOCAL lock_timeout='15s'")
    db.execute("SET LOCAL statement_timeout='120s'")
    if apply:
        db.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK,))
        db.execute(
            "LOCK TABLE stations, boilers, sensors, equipment, sensor_equipment IN SHARE ROW EXCLUSIVE MODE"
        )
    return read_state(db, station)


def read_state(db, station):
    boilers = db.execute(
        """
        SELECT b.id, b.name, b.external_id FROM boilers b
        JOIN stations st ON st.id=b.station_id WHERE st.external_id=%s ORDER BY b.id
    """,
        (station,),
    ).fetchall()
    ids = [b["id"] for b in boilers]
    if not ids:
        raise ValueError("Нет котлов для STATION_ID. Проверьте внешний код станции.")
    sensors = db.execute(
        """
        SELECT id, boiler_id, kod_itemopc, name, source_column
        FROM sensors WHERE boiler_id=ANY(%s) ORDER BY id
    """,
        (ids,),
    ).fetchall()
    if not sensors:
        raise ValueError("В PostgreSQL нет датчиков для выбранной станции")
    equipment = db.execute(
        """
        SELECT id,boiler_id,external_id,name FROM equipment WHERE boiler_id=ANY(%s) ORDER BY id
    """,
        (ids,),
    ).fetchall()
    links = db.execute(
        """
        SELECT se.sensor_id,se.equipment_id FROM sensor_equipment se
        JOIN sensors s ON s.id=se.sensor_id WHERE s.boiler_id=ANY(%s)
        ORDER BY se.sensor_id,se.equipment_id
    """,
        (ids,),
    ).fetchall()
    return {
        "boilers": boilers,
        "sensors": sensors,
        "equipment": equipment,
        "links": links,
    }


def batch(db, statement, rows):
    if rows:
        with db.cursor() as cur:
            cur.executemany(statement, rows)


def execute(db, plan):
    batch(db, "UPDATE equipment SET external_id=%s,name=%s WHERE id=%s", plan["update"])
    batch(
        db,
        "INSERT INTO equipment(boiler_id,external_id,name) VALUES (%s,%s,%s)",
        plan["create"],
    )
    batch(
        db,
        "DELETE FROM sensor_equipment WHERE sensor_id=%s AND equipment_id=%s",
        plan["remove"],
    )
    batch(
        db,
        """INSERT INTO sensor_equipment(sensor_id,equipment_id)
                 SELECT %s,id FROM equipment WHERE boiler_id=%s AND external_id=%s""",
        plan["add"],
    )
    invalidate(db, plan["changed"])


def invalidate(db, changed):
    for boiler in changed:
        revision = db.execute(
            """
            INSERT INTO telemetry_revisions(boiler_id) VALUES (%s)
            ON CONFLICT(boiler_id) DO UPDATE SET revision=telemetry_revisions.revision+1
            RETURNING revision
        """,
            (boiler,),
        ).fetchone()["revision"]
        db.execute(
            """INSERT INTO telemetry_revision_changes(boiler_id,revision,changed_from)
                      VALUES (%s,%s,NULL)""",
            (boiler, revision),
        )
        db.execute("DELETE FROM hourly_backfill WHERE boiler_id=%s", (boiler,))


def verify(db, plan):
    wanted = {int(k): set(v) for k, v in plan["expected"].items()}
    actual = defaultdict(set)
    for row in db.execute(
        """
        SELECT se.sensor_id,e.external_id FROM sensor_equipment se
        JOIN equipment e ON e.id=se.equipment_id
        WHERE se.sensor_id=ANY(%s)
    """,
        (list(wanted),),
    ):
        actual[row["sensor_id"]].add(row["external_id"])
    if any(actual[s] != codes for s, codes in wanted.items()):
        raise ValueError("Результат не совпал с планом, транзакция отменена")


def export_station(db, station):
    return db.execute(
        """
       SELECT st.external_id AS tpp_id,b.external_id AS ka_id,
              s.kod_itemopc,e.external_id AS equipment_id,e.name AS equipment_name
       FROM stations st JOIN boilers b ON b.station_id=st.id
       JOIN sensors s ON s.boiler_id=b.id
       JOIN sensor_equipment se ON se.sensor_id=s.id
       JOIN equipment e ON e.id=se.equipment_id
       WHERE st.external_id=%s AND s.kod_itemopc IS NOT NULL AND s.source_column IS NOT NULL
       ORDER BY b.id,s.id,e.id
    """,
        (station,),
    ).fetchall()


def inventory():
    schema = os.getenv("POSTGRES_SCHEMA", "digital_toir_predict")
    with connect() as db:
        db.execute("SET TRANSACTION READ ONLY")
        db.execute(
            sql.SQL("SET LOCAL search_path TO {}, pg_temp").format(
                sql.Identifier(schema)
            )
        )
        return db.execute("""
            SELECT st.external_id AS station_id, st.name AS station,
                   b.external_id AS ka_id, b.name AS boiler,
                   count(s.id) AS sensors,count(s.kod_itemopc) AS with_opc
            FROM stations st JOIN boilers b ON b.station_id=st.id
            LEFT JOIN sensors s ON s.boiler_id=b.id
            GROUP BY st.id,b.id ORDER BY st.id,b.id
        """).fetchall()
