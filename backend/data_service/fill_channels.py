"""Дозагрузка отдельных пропусков в частично заполненных часах."""
import argparse
from dataclasses import replace

import pandas as pd
import psycopg

from data_service.warehouse import (
    HOUR, OpcWarehouse, WarehouseSettings, insert_missing, match_channels,
    source_groups, warehouse_sensors,
)
from shared.storage.database import DatabaseSettings, PostgresStore
from shared.telemetry.repair_states import _unit


def fill(store, settings, number, at, hours, codes=(), *, apply=False):
    end = pd.Timestamp(store.timestamp(at))
    if not 1 <= hours <= 24 or end != end.floor("h") or end > settings.through(pd.Timestamp.now(tz="UTC")):
        raise ValueError("Укажите завершённый час и длительность от 1 до 24 часов")
    start = end - hours * HOUR
    boilers = warehouse_sensors(store, settings.station)
    ids = [b for b, rows in boilers.items() if _unit(rows[0]["boiler_name"]) == f"К-{number}"]
    if len(ids) != 1:
        raise ValueError("Проверьте KHD_STATION_ID и номер котла")
    boiler = ids[0]
    with psycopg.connect(**settings.connection, autocommit=True) as remote:
        source = OpcWarehouse(remote, settings)
        scope, group = next((k, g) for k, g in source_groups(source, boilers).items() if boiler in g)
        sensors = match_channels(source, group, scope).get(boiler, {})
        if not sensors or set(codes) - sensors.keys():
            raise ValueError("Не найдены сопоставления OPC для указанного котла")
        if codes:
            sensors = {code: sensors[code] for code in set(codes)}
        with store.connection() as conn:
            existing = conn.execute("""
                SELECT m.sensor_id, m.timestamp FROM sensors s
                JOIN sensor_measurements m ON m.sensor_id=s.id
                JOIN telemetry_hours h ON h.boiler_id=s.boiler_id AND h.timestamp=m.timestamp
                WHERE s.boiler_id=%s AND m.timestamp>%s AND m.timestamp<=%s
            """, (boiler, start, end)).fetchall()
        present = {(r["sensor_id"], r["timestamp"]) for r in existing}
        active = {t for _, t in present}
        missing = {k: s for k, s in sensors.items() if any((s["id"], t) not in present for t in active)}
        print(f"КА-{number} | часов с данными {len(active)}/{hours} | каналов с пропусками {len(missing)}")
        if not missing:
            return 0
        rows = [r for r in source.aggregate(missing, start, end, settings)
                if r[1] in active and r[:2] not in present]
    by_id = {s["id"]: k for k, s in missing.items()}
    recovered = sorted({by_id[r[0]] for r in rows})
    print(f"Можно добавить {len(rows)} значений, каналов {len(recovered)}, первые OPC {recovered[:20]}")
    if not apply or not rows:
        return len(rows)
    with store.connection() as conn:
        count = insert_missing(conn, boiler, rows)
    print(f"Добавлено {count} значений")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boiler", type=int, required=True, choices=range(1, 9))
    parser.add_argument("--at", required=True, help="Конец интервала по времени дашборда")
    parser.add_argument("--hours", type=int, default=1)
    parser.add_argument("--code", action="append", default=[])
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    database = PostgresStore(replace(DatabaseSettings.from_env(), manage_schema=False))
    try:
        fill(database, WarehouseSettings.from_env(database.settings.timezone),
             args.boiler, args.at, args.hours, args.code, apply=args.apply)
    finally:
        database.close()
