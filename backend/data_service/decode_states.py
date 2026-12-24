"""Preview or repair numeric discrete states already stored in PostgreSQL."""

import argparse
import logging
import re

import psycopg
from shared.storage.database import PostgresStore
from shared.storage.keys import lock_number
from shared.telemetry.importer import publish_telemetry_revision

from data_service.warehouse import (
    OpcWarehouse,
    WarehouseSettings,
    match_channels,
    sensor_source,
    source_groups,
    state_key,
    warehouse_sensors,
)

NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:[.][0-9]*)?|[.][0-9]+)(?:[Ee][+-]?[0-9]+)?")


def decode_boiler(conn, boiler, channels, labels, *, apply):
    codes = {s["id"]: code for code, s in channels.items() if s["signal_type"] == "categorical"}
    if not codes:
        return 0, 0
    counts = conn.execute("""
        SELECT m.sensor_id,m.value_text,count(*) AS n
        FROM sensor_measurements m JOIN sensors s ON s.id=m.sensor_id
        WHERE s.boiler_id=%s AND s.signal_type='categorical' AND m.sensor_id=ANY(%s)
          AND m.value_text IS NOT NULL
        GROUP BY m.sensor_id,m.value_text
    """, (boiler, list(codes))).fetchall()
    changes = []
    matched = unresolved = 0
    examples = []
    for row in counts:
        old = row["value_text"]
        if not NUMBER.fullmatch(old.strip()):
            continue
        code = codes[row["sensor_id"]]
        label = labels.get(code, {}).get(state_key(old))
        if not label or NUMBER.fullmatch(label.strip()):
            unresolved += row["n"]
            if len(examples) < 5:
                examples.append((code, old))
            continue
        changes.append((row["sensor_id"], old, label))
        matched += row["n"]
    if examples:
        print(f"Котёл {boiler}, без расшифровки (OPC, код): {examples}")
    if not changes or not apply:
        return matched, unresolved
    conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_number("monitoring/import"),))
    conn.execute("""
        CREATE TEMP TABLE state_updates (
            sensor_id bigint, old_value text, label text, PRIMARY KEY(sensor_id, old_value)
        ) ON COMMIT DROP
    """)
    with conn.cursor().copy("COPY state_updates FROM STDIN") as copy:
        for change in changes:
            copy.write_row(change)
    conn.execute("ANALYZE state_updates")
    result = conn.execute("""
        WITH modified AS (
            UPDATE sensor_measurements m SET value_text=u.label
            FROM state_updates u, sensors s
            WHERE m.sensor_id=u.sensor_id AND m.value_text=u.old_value
              AND s.id=m.sensor_id AND s.boiler_id=%s AND s.signal_type='categorical'
            RETURNING m.timestamp
        ) SELECT min(timestamp) AS first_changed,count(*) AS n FROM modified
    """, (boiler,)).fetchone()
    if result["first_changed"] is not None:
        publish_telemetry_revision(conn, boiler, result["first_changed"], restored=True)
    return result["n"], unresolved


def repair(store, settings, *, apply=False):
    if not settings.discrete_table:
        raise ValueError("Укажите KHD_DISCRETE_TABLE=diskret_status в корневом .env")
    boilers = warehouse_sensors(store, settings.station)
    plans = []
    with psycopg.connect(**settings.connection, autocommit=True) as remote:
        source = OpcWarehouse(remote, settings)
        for scope, group in source_groups(source, boilers).items():
            assigned = match_channels(source, group, scope)
            for boiler, sensors in group.items():
                channels = assigned.get(boiler, {})
                labels = source.channel_labels(channels, sensor_source(sensors))
                # Count missing OPC mappings as unresolved too.
                for sensor in sensors:
                    if sensor["kod_itemopc"] not in channels and sensor["signal_type"] == "categorical":
                        channels[sensor["kod_itemopc"]] = sensor
                plans.append((boiler, channels, labels))
    action = "обновлено" if apply else "можно обновить"
    for boiler, channels, labels in plans:
        with store.connection() as conn:
            changed, unknown = decode_boiler(conn, boiler, channels, labels, apply=apply)
        print(f"Котёл {boiler}: {action} {changed}, без подписи {unknown}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Записать изменения. По умолчанию только проверка.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    store = PostgresStore()
    try:
        repair(store, WarehouseSettings.from_env(store.settings.timezone), apply=args.apply)
    finally:
        store.close()


if __name__ == "__main__":
    main()
