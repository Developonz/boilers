"""Compare the hourly channel projection against a read-only KHD sample."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import groupby
from operator import itemgetter

import numpy as np
import pandas as pd
import psycopg
from shared.storage.database import DatabaseSettings, PostgresStore
from shared.telemetry.repair_states import _unit

from data_service.warehouse import (
    HOUR,
    STATUS_GOOD,
    OpcWarehouse,
    WarehouseSettings,
    local_order,
    match_channels,
    sensor_source,
    source_groups,
    warehouse_sensors,
)


def local_window(store, boiler, at, hours):
    with store.connection() as conn:
        latest = conn.execute(
            "SELECT max(timestamp) AS t FROM telemetry_hours WHERE boiler_id=%s", (boiler,)
        ).fetchone()["t"]
        if not latest and not at:
            raise ValueError("Нет местных часов, укажите --at")
        end = pd.Timestamp(store.timestamp(at) if at else latest)
        if end != end.floor("h"):
            raise ValueError("--at должен указывать на границу часа")
        start = end - hours * HOUR
        rows = conn.execute("""
            SELECT s.id, s.name, s.source_column, s.kod_itemopc, s.signal_type,
                   count(m.sensor_id) AS records, count(h.timestamp) AS linked,
                   count(CASE WHEN s.signal_type='numeric' THEN m.value_numeric::text
                              ELSE m.value_text END) FILTER (WHERE h.timestamp IS NOT NULL) AS visible
            FROM sensors s
            LEFT JOIN sensor_measurements m ON m.sensor_id=s.id AND m.timestamp>%s AND m.timestamp<=%s
            LEFT JOIN telemetry_hours h ON h.boiler_id=s.boiler_id AND h.timestamp=m.timestamp
            WHERE s.boiler_id=%s
            GROUP BY s.id ORDER BY s.id
        """, (start, end, boiler)).fetchall()
    return start, end, rows


def compare(source, settings, sensors, start, end):
    scope = sensor_source(sensors.values()) if source.scoped or source.use_dictionary else None
    labels = source.channel_labels(sensors, scope)
    params = (*source.code_params(list(sensors), scope), (start - settings.carry_hours * HOUR).to_pydatetime(),
              end.to_pydatetime())
    quality = defaultdict(Counter)
    previous = {}
    zone = settings.timezone
    local_start = start.tz_convert(zone).tz_localize(None).to_pydatetime()
    utc_start = start.to_pydatetime()

    def good_samples():
        with source.connection.transaction(), source.connection.cursor(name="channel_audit") as cursor:
            cursor.itersize = 10000
            cursor.execute(source.audit, params)
            for raw_code, at, value, text, status in cursor:
                code = str(raw_code)
                prior = at < (utc_start if at.tzinfo else local_start)
                if not prior:
                    quality[code][str(status)] += 1
                if str(status) != str(STATUS_GOOD):
                    continue
                label = source.decode(labels.get(code), value, text)
                if prior:
                    if code not in previous or at > previous[code][0]:
                        previous[code] = (at, value, label)
                else:
                    yield code, at, value, label

        source.complete_seeds(sensors, scope, start - settings.carry_hours * HOUR, start, previous)

    hours = pd.date_range(start, end, freq="h")[1:]
    edges = np.arange(len(hours) + 1) * 3600
    result = {}

    def evaluate(code, samples):
        if code in previous:
            samples.insert(0, previous[code])
        if not samples:
            return "нет качества 192" if quality[code] else "нет строк в КХД и пригодного переноса"
        try:
            count = sum(1 for _ in source._hourly(code, sensors[code], samples, hours, edges, start, settings))
        except ValueError as exc:
            return str(exc)
        if count > sensors[code]["visible"]:
            return f"КХД даёт {count} ч, в PostgreSQL меньше"
        if not count:
            return "нет пригодного значения с покрытием 30 мин"
        return f"КХД даёт {count} ч"

    for code, group in groupby(local_order(good_samples()), key=itemgetter(0)):
        result[code] = evaluate(code, [r[1:] for r in group])
    for code in sensors.keys() - result.keys():
        result[code] = evaluate(code, [])
    return result, quality


def audit(store, settings, number, at, hours, codes):
    boilers = warehouse_sensors(store, settings.station)
    matches = [b for b, rows in boilers.items() if _unit(rows[0]["boiler_name"]) == f"К-{number}"]
    if len(matches) != 1:
        raise ValueError("Котёл не найден или неоднозначен, проверьте KHD_STATION_ID")
    boiler = matches[0]
    start, end, rows = local_window(store, boiler, at, hours)
    zone = store.settings.timezone
    print(f"КА-{number}, ({start.tz_convert(zone)}, {end.tz_convert(zone)}], часов {hours}", flush=True)
    print(f"Датчиков {len(rows)}, с данными в PostgreSQL {sum(r['visible'] > 0 for r in rows)}", flush=True)
    issues = {}
    selected = [r for r in rows if r["kod_itemopc"] in codes] if codes else [
        r for r in rows if not r["visible"] or not r["source_column"]]
    if not selected:
        print("Указанные OPC не найдены" if codes else "Пустых каналов PostgreSQL в окне нет")
        return
    quality = {}
    with psycopg.connect(**settings.connection, autocommit=True) as db:
        source = OpcWarehouse(db, settings)
        scope, group = next((k, g) for k, g in source_groups(source, boilers).items() if boiler in g)
        assigned = match_channels(source, group, scope).get(boiler, {})
        candidates = {}
        for r in selected:
            code = r["kod_itemopc"]
            if not r["source_column"]:
                issues[r["id"]] = "нет source_column"
            elif not code:
                issues[r["id"]] = "нет OPC-кода"
            elif code not in assigned:
                issues[r["id"]] = "нет сопоставления item_opc с этим котлом"
            elif r["records"] > r["linked"]:
                issues[r["id"]] = "нет отметки telemetry_hours"
            elif r["linked"] > r["visible"]:
                issues[r["id"]] = "значение не соответствует signal_type"
            else:
                candidates[code] = dict(r, boiler_name=boilers[boiler][0]["boiler_name"])
        if candidates:
            print(f"Проверяю в КХД {len(candidates)} каналов одним запросом", flush=True)
            results, quality = compare(source, settings, candidates, start, end)
            for code, reason in results.items():
                issues[candidates[code]["id"]] = reason
    for reason, count in Counter(issues.values()).most_common():
        print(f"{count} — {reason}")
    for row in selected:
        code = row["kod_itemopc"]
        print(f"OPC {code} | {row['name']} | PostgreSQL {row['visible']} ч | "
              f"качество {dict(quality.get(code, {}))} | {issues[row['id']]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boiler", type=int, required=True, choices=range(1, 9))
    parser.add_argument("--at", help="Конец часа по времени дашборда, по умолчанию последний час БД")
    parser.add_argument("--hours", type=int, default=24, choices=range(1, 25))
    parser.add_argument("--code", action="append", default=[], help="OPC-код, можно повторить")
    args = parser.parse_args()
    store = PostgresStore(replace(DatabaseSettings.from_env(), manage_schema=False))
    try:
        settings = WarehouseSettings.from_env(store.settings.timezone)
        audit(store, settings, args.boiler, args.at, args.hours, args.code)
    finally:
        store.close()


if __name__ == "__main__":
    main()
