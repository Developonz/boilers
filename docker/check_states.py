"""Read-only comparison of state expiry against a longer KHD history."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
import pandas as pd
import psycopg

from data_service.audit_channels import local_window
from data_service.warehouse import (
    HOUR, STATUS_GOOD, OpcWarehouse, WarehouseSettings, match_channels,
    sensor_source, source_groups, warehouse_sensors,
)
from shared.storage.database import DatabaseSettings, PostgresStore
from shared.telemetry.repair_states import _unit


def compare(source, cfg, rows, scope, start, end, limit):
    labels = source.channel_labels(rows, scope)
    args = (*source.code_params(list(rows), scope), (start - limit * HOUR).to_pydatetime(),
            end.to_pydatetime())
    previous, current, statuses = {}, defaultdict(list), defaultdict(Counter)
    with source.connection.transaction(), source.connection.cursor(name="state_history") as cur:
        cur.itersize = 10000
        cur.execute(source.audit, args)
        for code, stamp, value, text, status in cur:
            code = str(code)
            statuses[code][str(status)] += 1
            if str(status) != str(STATUS_GOOD):
                continue
            stamp = pd.Timestamp(stamp)
            if stamp.tz is None:
                stamp = stamp.tz_localize(cfg.timezone)
            stamp = stamp.tz_convert("UTC")
            sample = (stamp, value, source.decode(labels.get(code), value, text))
            if stamp >= start:
                current[code].append(sample)
            elif code not in previous or stamp > previous[code][0][0]:
                previous[code] = [sample]
            elif stamp == previous[code][0][0]:
                previous[code].append(sample)

    for code, row in rows.items():
        samples = previous.get(code, []) + sorted(current[code], key=lambda s: s[0])
        def present(hours):
            data = [s for s in samples if s[0] >= start - hours * HOUR]
            return bool(data) and any(source._hourly(
                code, row, data, [end], np.array([0, 3600]), start, replace(cfg, carry_hours=hours)))

        try:
            if present(cfg.carry_hours):
                reason = "по текущим правилам есть, проверить запись в PostgreSQL"
            elif present(limit):
                reason = "появляется при увеличении срока переноса"
            elif samples:
                reason = "недостаточное покрытие или пустое значение"
            else:
                reason = "нет качества 192" if statuses[code] else "нет строк в КХД"
        except ValueError as exc:
            reason = str(exc)
        age = f"{(end - samples[-1][0]) / HOUR:.1f} ч" if samples else "—"
        yield row, reason, age, dict(statuses[code])


def run(store, args):
    cfg = WarehouseSettings.from_env(store.settings.timezone)
    limit = max(cfg.carry_hours, args.days * 24)
    boilers = warehouse_sensors(store, cfg.station)
    boiler, = [b for b, sensors in boilers.items() if _unit(sensors[0]["boiler_name"]) == f"К-{args.boiler}"]
    start, end, rows = local_window(store, boiler, args.at, 1)
    missing = [r for r in rows if r["signal_type"] == "categorical" and not r["visible"]]
    print(f"КА-{args.boiler} {end.tz_convert(store.settings.timezone)} | пустых состояний {len(missing)} | "
          f"перенос {cfg.carry_hours} ч и {limit} ч", flush=True)
    if not missing:
        return
    counts, examples = Counter(), []
    with psycopg.connect(**cfg.connection, autocommit=True) as db:
        source = OpcWarehouse(db, cfg)
        group_key, group = next((k, g) for k, g in source_groups(source, boilers).items() if boiler in g)
        assigned = match_channels(source, group, group_key).get(boiler, {})
        scope = sensor_source(boilers[boiler]) if source.scoped or source.use_dictionary else None
        selected = {}
        for row in missing:
            code = row["kod_itemopc"]
            if assigned.get(code, {}).get("id") != row["id"]:
                counts["нет привязки OPC к этому датчику"] += 1
            else:
                selected[code] = row
        if selected:
            for row, reason, age, statuses in compare(source, cfg, selected, scope, start, end, limit):
                counts[reason] += 1
                if args.all or counts[reason] <= 2 or "состояние" in row["name"].lower():
                    examples.append(f"{row['kod_itemopc']} {row['name']} | {reason} | возраст 192 {age} | {statuses}")
    for reason, count in counts.most_common():
        print(count, reason)
    for line in examples:
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--boiler", type=int, required=True)
    parser.add_argument("--at")
    parser.add_argument("--days", type=int, choices=range(1, 31), default=7)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    store = PostgresStore(replace(DatabaseSettings.from_env(), manage_schema=False))
    try:
        run(store, args)
    finally:
        store.close()
