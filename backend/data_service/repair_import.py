"""Import daily equipment snapshots independently of the OPC backlog."""

import logging
import os
from datetime import datetime, timedelta

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from shared.storage.keys import lock_number
from shared.telemetry.repair_states import _json, _unit

from data_service.warehouse import column, column_names

logger = logging.getLogger("uvicorn.error.repairs")


def snapshot_query(remote, settings, table, name, last):
    schema = os.getenv("KHD_REPAIRS_SCHEMA", "").strip() or settings.schema
    relation = sql.Identifier(schema, table)
    fields = column_names(remote, relation)
    date = column(fields, "Дата")
    query = sql.SQL("""
        SELECT {}, {} FROM {}
        WHERE {}=%s AND {}=%s AND {} IN (%s,%s)
    """).format(date, column(fields, "Оборудование"), relation,
                column(fields, "ОбъектПУ"), column(fields, "ТипОбъекта"), column(fields, "ТипОборудования"))
    params = [name, "ТЭЦ", "Котлу, корпуса", "Котлы, корпуса"]
    if last:
        query += sql.SQL(" AND {} >= %s").format(date)
        params.append(last - timedelta(days=7))
    return query, params


def sync_repairs(store, settings, table):
    name = os.environ.get("KHD_REPAIRS_STATION", "").strip()
    if not name:
        raise ValueError("Укажите KHD_REPAIRS_STATION из справочника КХД")
    with store.connection() as local:
        if not local.execute("SELECT pg_try_advisory_xact_lock(%s) AS ok",
                             (lock_number("monitoring/repairs"),)).fetchone()["ok"]:
            return None
        last = local.execute("SELECT max(snapshot_at) AS at FROM repair_snapshots WHERE station=%s",
                             (name,)).fetchone()["at"]
        seen = set()
        changed = 0
        with psycopg.connect(**settings.connection) as remote, remote.cursor(name="repair_import") as cursor:
            cursor.execute(*snapshot_query(remote, settings, table, name, last))
            for at, raw in cursor:
                if not isinstance(at, datetime):
                    at = datetime.fromisoformat(str(at))
                if at.tzinfo is not None:
                    raise ValueError("Для заявок укажите дату без зоны в той же шкале, что и время заявок")
                if at in seen:
                    raise ValueError(f"Повторный снимок {name} за {at}")
                seen.add(at)
                items = _json(raw)
                if isinstance(items, dict):
                    items = [items]
                if not isinstance(items, list) or not any(
                    isinstance(i, dict) and _unit(i.get("Оборудование")) and i.get("Состояние")
                    for i in items
                ):
                    raise ValueError(f"Не распознаны состояния котлов за {at}")
                changed += local.execute("""
                    INSERT INTO repair_snapshots(station, snapshot_at, equipment) VALUES (%s,%s,%s)
                    ON CONFLICT (station,snapshot_at) DO UPDATE
                    SET equipment=excluded.equipment,updated_at=clock_timestamp()
                    WHERE repair_snapshots.equipment IS DISTINCT FROM excluded.equipment
                """, (name, at, Jsonb(items))).rowcount
        if not seen:
            raise ValueError(f"В КХД нет снимков для {name}")
        return {"latest": max(seen).isoformat(), "changed": changed}


def repair_loop(store, settings, table, stop, status):
    while not stop.is_set():
        try:
            result = sync_repairs(store, settings, table)
            if result is not None:
                status.pop("error", None)
                status.update(state="loaded", **result)
                logger.info("КХД: заявки, последний снимок %s, обновлено %s", result["latest"], result["changed"])
            else:
                status.update(state="locked")
                logger.info("КХД: заявки загружаются другим процессом")
            stop.wait(3600 if result else 60)
        except Exception as exc:
            status.update(state="retrying", error=type(exc).__name__)
            logger.exception("КХД: ошибка загрузки заявок, повтор через 5 минут")
            stop.wait(300)
