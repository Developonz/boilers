"""Read the OPC crosswalk independently of ML and cache versioned hourly screens."""

import csv
import hashlib
import json
import logging
import os
from collections import defaultdict
from pathlib import Path
from threading import Lock

import pandas as pd
import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from shared.storage.telemetry_versions import unchanged_through
from shared.telemetry.postgres_source import PostgresTelemetry
from shared.telemetry.repair_states import _unit

from data_service.warehouse import column, column_names, source_system_id
from diagnostics.catalog import load_rules
from diagnostics.hourly import WINDOW, Engine, number

ENGINE_VERSION = "hourly-v3"
log = logging.getLogger("uvicorn.error.diagnostics")


def resolve(sensors, rows, unit):
    # A duplicate on either side is never resolved by row order.
    candidates = defaultdict(set)
    reverse = defaultdict(set)
    for code, item, name in rows:
        if code not in sensors or (_unit(name) and _unit(name) != unit):
            continue
        if item and item.strip():
            candidates[item.strip()].add(code)
            reverse[code].add(item.strip())
    return {
        tag: sensors[code]
        for tag, codes in candidates.items()
        if len(codes) == 1
        for code in codes
        if len(reverse[code]) == 1
    }


def remote_rows(conn, settings, units):
    table = sql.Identifier(settings.schema, "item_opc")
    names = column_names(conn, table)
    code = column(names, "kod_itemopc")
    tag = column(names, os.getenv("DIAGNOSTIC_ITEM_COLUMN") or "itemid", "itemidopc")
    scope = column(names, "source_system_id", optional=True)
    name = column(names, "name", "item_name", optional=True) or sql.SQL("NULL")
    groups = defaultdict(list)
    for unit in units:
        groups[source_system_id(unit["num"]) if scope else None].append(unit)
    for source, group in groups.items():
        codes = sorted({k for u in group for k in u["sensors"]})
        clause = sql.SQL(" AND {}=%s").format(scope) if scope else sql.SQL("")
        query = sql.SQL(
            "SELECT {}::text,{}::text,{}::text FROM {} WHERE {}::text=ANY(%s){}"
        ).format(code, tag, name, table, code, clause)
        rows = conn.execute(query, (codes, source) if scope else (codes,)).fetchall()
        for unit in group:
            # Codes shared by both boilers require a matching boiler in the source name.
            valid = [
                r
                for r in rows
                if _unit(r[2]) or sum(r[0] in u["sensors"] for u in group) == 1
            ]
            yield unit, source, valid


class Diagnostics:
    def __init__(self, store, path):
        self.store = store
        self.path = Path(path)
        self.rules = defaultdict(list)
        self.locks = defaultdict(Lock)
        self.station = (
            os.getenv("DIAGNOSTIC_STATION_ID") or os.getenv("KHD_STATION_ID") or "1"
        )
        for rule in load_rules(self.path):
            self.rules[rule["boiler"]].append(rule)
            if rule["reason"].startswith("Ошибка"):
                log.error("%s %s", rule["id"], rule["reason"])
        self.catalogs = {}
        self.history = {}
        for num, rules in self.rules.items():
            encoded = json.dumps(
                rules,
                default=lambda expr: expr.to_dict(),
                ensure_ascii=False,
                sort_keys=True,
            )
            version = hashlib.sha256((ENGINE_VERSION + encoded).encode()).hexdigest()
            self.catalogs[num] = (version, encoded)
            self.history[num] = max(
                (t["condition"].history for r in rules for t in r["tests"]), default=0
            )
        log.info(
            "Диагностика КА: %s правил, %s условий",
            sum(map(len, self.rules.values())),
            sum(len(r["tests"]) for group in self.rules.values() for r in group),
        )

    def units(self):
        with self.store.connection() as db:
            rows = db.execute(
                """SELECT b.id,b.name,b.external_id FROM boilers b JOIN stations st ON b.station_id=st.id
                              WHERE st.external_id=%s ORDER BY b.id""",
                (self.station,),
            ).fetchall()
        for row in rows:
            unit = _unit(row["name"])
            if unit and int(unit[2:]) in self.rules:
                yield dict(row, num=int(unit[2:]), unit=unit)

    def refresh(self, warehouse):
        units = list(self.units())
        if not units:
            raise ValueError(f"Не найдены котлы станции {self.station}")
        with self.store.connection() as db:
            for version, encoded in self.catalogs.values():
                db.execute(
                    """INSERT INTO diagnostic_catalogs(version,engine,rules)
                              VALUES (%s,%s,%s::jsonb) ON CONFLICT(version) DO NOTHING""",
                    (version, ENGINE_VERSION, encoded),
                )
            for u in units:
                sensors = db.execute(
                    """SELECT id,kod_itemopc FROM sensors WHERE boiler_id=%s
                          AND kod_itemopc IS NOT NULL AND source_column IS NOT NULL""",
                    (u["id"],),
                ).fetchall()
                u["sensors"] = {s["kod_itemopc"]: s["id"] for s in sensors}
        if not any(u["sensors"] for u in units):
            raise ValueError("Пока нет кодов OPC в PostgreSQL")
        file = self.path.with_name("mapping.csv")
        if file.exists():
            with file.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            for u in units:
                self.save(
                    u,
                    None,
                    [
                        (r["kod_itemopc"], r["item_id"], None)
                        for r in rows
                        if int(r["boiler"]) == u["num"]
                    ],
                )
        elif warehouse and units:
            with psycopg.connect(**warehouse.connection, autocommit=True) as conn:
                for u, scope, rows in remote_rows(conn, warehouse, units):
                    self.save(u, scope, rows)

    def save(self, u, scope, rows):
        items = {
            tag for r in self.rules[u["num"]] for t in r["tests"] for tag in t["items"]
        }
        resolved = resolve(u["sensors"], rows, u["unit"])
        by_id = {v: k for k, v in u["sensors"].items()}
        mapped = [
            (sensor, item, by_id[sensor], scope)
            for item, sensor in resolved.items()
            if item in items
        ]
        log.info(
            "Диагностика %s: привязано %s/%s, отсутствуют или неоднозначны %s",
            u["unit"],
            len(mapped),
            len(items),
            sorted(items - resolved.keys())[:8],
        )
        with self.store.connection() as db:
            db.execute(
                """DELETE FROM diagnostic_bindings WHERE sensor_id IN
                       (SELECT id FROM sensors WHERE boiler_id=%s)""",
                (u["id"],),
            )
            if mapped:
                db.cursor().executemany(
                    """INSERT INTO diagnostic_bindings(sensor_id,item_id,kod_itemopc,source_system_id)
                                            VALUES (%s,%s,%s,%s)""",
                    mapped,
                )

    def read(self, tpp, ka, at):
        if tpp != self.station:
            return {"rules": [], "notice": "Для станции нет справочника КА"}
        unit = next((u for u in self.units() if u["external_id"] == ka), None)
        if not unit:
            return {"rules": [], "notice": "Нет правил для котла"}
        stamp = self.store.timestamp(at)
        if stamp.minute or stamp.second or stamp.microsecond:
            raise ValueError("Нужен полный час")
        with self.locks[unit["id"]]:
            return self.calculate(unit, stamp)

    def calculate(self, u, stamp):
        boiler = u["id"]
        catalog_version, _ = self.catalogs[u["num"]]
        with self.store.connection() as db:
            rows = db.execute(
                """SELECT d.item_id,s.source_column,s.kod_itemopc FROM diagnostic_bindings d
                    JOIN sensors s ON s.id=d.sensor_id AND s.kod_itemopc=d.kod_itemopc
                    WHERE s.boiler_id=%s AND s.source_column IS NOT NULL ORDER BY d.item_id""",
                (boiler,),
            ).fetchall()
            version = hashlib.sha256(
                (catalog_version + json.dumps(rows, sort_keys=True)).encode()
            ).hexdigest()
            if not db.execute(
                "SELECT 1 FROM telemetry_hours WHERE boiler_id=%s AND timestamp=%s",
                (boiler, stamp),
            ).fetchone():
                return {"rules": [], "notice": "Выбранный час отсутствует в телеметрии"}
            cached = db.execute(
                """SELECT revision,result FROM diagnostic_hours
                            WHERE boiler_id=%s AND at_hour=%s AND version=%s""",
                (boiler, stamp, version),
            ).fetchone()
            if cached and unchanged_through(db, boiler, cached["revision"], stamp):
                return cached["result"]
        end = (
            pd.Timestamp(stamp)
            .tz_convert(self.store.settings.timezone)
            .tz_localize(None)
        )
        index = pd.date_range(
            end=end, periods=self.history[u["num"]] + WINDOW, freq="h"
        )
        columns = {r["source_column"]: r["item_id"] for r in rows}
        if columns:
            source = PostgresTelemetry(self.store, boiler, {})
            revision = source.version()[1]
            raw = source.read_local(["TimeValue", *columns], start=index[0], end=end)
            frame = raw.set_index("TimeValue").rename(columns=columns).reindex(index)
        else:
            frame = pd.DataFrame(index=index)
        engine = Engine(frame)
        result = {
            "at": end.isoformat(),
            "catalogVersion": catalog_version,
            "channels": {
                r["item_id"]: {
                    "column": r["source_column"],
                    "code": r["kod_itemopc"],
                    "value": number(frame[r["item_id"]].iloc[-1]),
                }
                for r in rows
            },
            "rules": [engine.snapshot(r) for r in self.rules[u["num"]]],
        }
        if not columns:
            result["notice"] = (
                "Нет привязок ItemID. Проверьте журнал data-service и справочник item_opc."
            )
            return result
        with self.store.connection() as db:
            if not unchanged_through(db, boiler, revision, stamp, lock=True):
                raise RuntimeError("Обновились показания")
            db.execute(
                """INSERT INTO diagnostic_hours(boiler_id,at_hour,version,revision,result)
                  VALUES (%s,%s,%s,%s,%s) ON CONFLICT(boiler_id,at_hour) DO UPDATE SET
                  version=excluded.version,revision=excluded.revision,result=excluded.result""",
                (boiler, stamp, version, revision, Jsonb(result)),
            )
        return result

    def worker(self, warehouse, stop):
        delay = 0
        while not stop.is_set():
            if delay <= 0:
                try:
                    self.refresh(warehouse)
                    delay = 3600
                except Exception:
                    log.exception(
                        "Диагностика КА: ошибка привязки, повтор через минуту"
                    )
                    delay = 60
            try:
                units = list(self.units())
            except Exception:
                log.exception("Диагностика КА: нет доступа к котлам")
                units = []
            for u in units:
                try:
                    if stop.is_set():
                        return
                    with self.store.connection() as db:
                        at = db.execute(
                            "SELECT max(timestamp) AS at FROM telemetry_hours WHERE boiler_id=%s",
                            (u["id"],),
                        ).fetchone()["at"]
                    if at:
                        with self.locks[u["id"]]:
                            self.calculate(u, at)
                except Exception:
                    log.exception(
                        "Диагностика %s: не удалось обновить последний час", u["unit"]
                    )
            stop.wait(60)
            delay -= 60
