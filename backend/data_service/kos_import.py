"""Import hourly KА-1 facts. Never carry or silently average duplicate hours."""

import logging
import math
from collections import defaultdict
from datetime import UTC, datetime, timedelta

import pandas as pd
import psycopg
from psycopg import sql
from shared.telemetry.importer import publish_telemetry_revision
from shared.telemetry.kos_source import KosSource, station_id
from shared.telemetry.repair_states import _unit

from data_service.warehouse import column, column_names

log = logging.getLogger("uvicorn.error.kos")


def read_hours(conn, source, timezone, start, end):
    table = sql.Identifier(source.schema, source.table)
    names = column_names(conn, table)
    at, equipment, station, metric, value = [
        column(names, k)
        for k in ("дата", "оборудование", "объектпу", "показатель", "значение")
    ]
    shift = timedelta(hours=source.shift)
    conn.execute("SELECT set_config('TimeZone',%s,false)", (timezone,))
    query = sql.SQL("""SELECT {at},{metric},{value} FROM {table}
       WHERE {at} >= %s AND {at} <= %s AND {equipment}=%s AND {station}=%s
             AND {metric} IN (%s,%s)""").format(
        at=at,
        table=table,
        equipment=equipment,
        station=station,
        metric=metric,
        value=value,
    )
    rows = conn.execute(
        query,
        (
            start - shift,
            end - shift,
            "КА-1",
            source.station,
            source.alpha,
            source.leakage,
        ),
    )
    result = defaultdict(lambda: [None, None])
    conflicts = set()
    for stamp, name, raw in rows:
        hour = pd.Timestamp(stamp)
        if hour.tz is None:
            hour = hour.tz_localize(timezone)
        hour = hour.tz_convert("UTC") + shift
        if hour != hour.floor("h"):
            raise ValueError(
                f"В таблице КОС есть неполный час {stamp}. Проверьте шаг данных."
            )
        i = 0 if name == source.alpha else 1
        key = hour.to_pydatetime()
        pair = result[key]
        if raw is None or not str(raw).strip():
            continue
        x = float(str(raw).replace(",", "."))
        if not math.isfinite(x):
            raise ValueError(f"Некорректное значение КОС за {hour}")
        if pair[i] not in (None, x):
            conflicts.add((key, i))
        pair[i] = x
    for key, i in conflicts:
        result[key][i] = None
    if conflicts:
        log.warning(
            "КОС КА-1: неоднозначных часовых значений %s, исключены", len(conflicts)
        )
    return result


def sync(store, warehouse, source, through, first):
    with store.connection() as db:
        units = db.execute(
            """SELECT b.id,b.name FROM boilers b JOIN stations s ON s.id=b.station_id
                          WHERE s.external_id=%s""",
            (station_id(),),
        ).fetchall()
        matches = [u["id"] for u in units if _unit(u["name"]) == "К-1"]
        if len(matches) != 1:
            raise ValueError("Не найден единственный КА-1 на выбранной станции")
        boiler = matches[0]
        begin = db.execute(
            "SELECT min(timestamp) AS at FROM telemetry_hours WHERE boiler_id=%s",
            (boiler,),
        ).fetchone()["at"]
        if begin is None:
            raise ValueError("Нет часов телеметрии КА-1")
        last = db.execute(
            "SELECT max(at_hour) AS at FROM kos_hourly WHERE boiler_id=%s AND source_key=%s",
            (boiler, source.key),
        ).fetchone()["at"]
    if last and not first:
        begin = max(begin, last - timedelta(hours=warehouse.overlap))
    if begin > through:
        return 0, 0
    with psycopg.connect(**warehouse.connection, autocommit=True) as conn:
        rows = read_hours(conn, source, warehouse.timezone, begin, through)
    if not rows:
        return 0, 0
    with store.connection() as db:
        db.execute(
            "CREATE TEMP TABLE kos_stage (at_hour timestamptz, alpha float8, leakage float8) ON COMMIT DROP"
        )
        with db.cursor().copy("COPY kos_stage FROM STDIN") as copy:
            for at, values in rows.items():
                copy.write_row((at, *values))
        change = db.execute(
            """WITH updates AS (
            INSERT INTO kos_hourly AS h (boiler_id,source_key,at_hour,alpha,leakage)
            SELECT %s,%s,at_hour,alpha,leakage FROM kos_stage
            ON CONFLICT (boiler_id,source_key,at_hour) DO UPDATE SET
                alpha=excluded.alpha,leakage=excluded.leakage
            WHERE (h.alpha,h.leakage) IS DISTINCT FROM (excluded.alpha,excluded.leakage)
            RETURNING at_hour)
            SELECT min(at_hour) AS earliest,count(*) AS n FROM updates""",
            (boiler, source.key),
        ).fetchone()
        if change["earliest"]:
            publish_telemetry_revision(db, boiler, change["earliest"], restored=True)
    return len(rows), change["n"]


def kos_loop(store, warehouse, stop, status):
    previous = None
    while not stop.is_set():
        target = warehouse.through(datetime.now(UTC)).to_pydatetime()
        if target != previous:
            try:
                source = KosSource.from_env()
                if not source:
                    return
                status.update(state="running")
                read, changed = sync(store, warehouse, source, target, previous is None)
                status.update(
                    state="loaded" if read else "empty",
                    target=target.isoformat(),
                    hours=read,
                    changed=changed,
                )
                log.info(
                    "КХД: КОС КА-1 до %s, часов %s, обновлено %s", target, read, changed
                )
                previous = target
            except Exception:
                status.update(state="retrying")
                log.exception("КХД: КОС КА-1, повтор через минуту")
        stop.wait(60)
