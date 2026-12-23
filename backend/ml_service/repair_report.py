"""Сравнить снимки заявок с часами дашборда без записи в базу."""
import argparse
import os
from dataclasses import replace

import pandas as pd

from shared.storage.database import DatabaseSettings, PostgresStore
from shared.telemetry.repair_states import RepairSnapshots


def report(store, at=None):
    table = os.getenv("KHD_REPAIRS_TABLE", "").strip()
    station = os.getenv("KHD_REPAIRS_STATION", "").strip() if table else ""
    if table and not station:
        raise ValueError("Не задан KHD_REPAIRS_STATION")
    path = "" if table else os.getenv("REPAIRS_FILE", "").strip()
    if not table and not path:
        print("Источник заявок отключён")
        return
    with store.connection() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        rows = conn.execute("""
            SELECT st.external_id AS sid, st.name AS station, b.external_id AS uid,
                   b.name AS boiler, r.options,
                   (SELECT max(timestamp) FROM telemetry_hours WHERE boiler_id=b.id) AS latest
            FROM boilers b JOIN stations st ON st.id=b.station_id
            LEFT JOIN boiler_runtime_settings r ON r.boiler_id=b.id ORDER BY st.id,b.id
        """).fetchall()
        if table:
            print(f"КХД {table} → PostgreSQL, {station}")
            raw = conn.execute("SELECT max(snapshot_at) AS last FROM repair_snapshots WHERE station=%s",
                               (station,)).fetchone()["last"]
            print("Последняя дата в локальной базе до сдвига", raw)
        else:
            print("Файл заявок", path)
    zone = store.settings.timezone
    repairs = RepairSnapshots(
        "/app", path, store=store if table else None, station=station, timezone=zone,
        shift_hours=float(os.getenv("REPAIRS_SHIFT_H", "5")),
        max_age_hours=float(os.getenv("REPAIRS_MAX_AGE_HOURS", "24")),
        allow_single_station=not table and len({r["sid"] for r in rows}) == 1,
    )
    print(f"{zone}, сдвиг {repairs.shift_hours:+g} ч, лимит {repairs.max_age_hours:g} ч")
    repairs._reload()
    if repairs._error:
        print(repairs._error)
    for (name, key), (times, _) in sorted(repairs._records.items()):
        print(f"{name} {key} | последний снимок {times[-1]}")
    print("Станция | котёл | последний час телеметрии | проверяемый час | результат")
    for row in rows:
        options = row["options"] or {}
        tpp = dict(id=row["sid"], name=row["station"])
        unit = dict(id=row["uid"], name=row["boiler"], repairUnit=options.get("repair_unit"),
                    repairStation=options.get("repair_station"))
        latest = pd.Timestamp(row["latest"]).tz_convert(zone).tz_localize(None) if row["latest"] else None
        hour = pd.Timestamp(at) if at else latest
        if hour is not None and hour.tzinfo is not None:
            hour = hour.tz_convert(zone).tz_localize(None)
        message = "Нет телеметрии"
        if hour is not None:
            state = repairs._lookup(tpp, unit, hour)
            message = state.get("operatingStateWarning") or state.get("operatingStateAsOf", "—")
        print(f"{row['station']} | {row['boiler']} | {latest} | {hour} | {message}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--at", help="Выбранный час по времени дашборда")
    args = parser.parse_args()
    database = PostgresStore(replace(DatabaseSettings.from_env(), manage_schema=False))
    try:
        report(database, args.at)
    finally:
        database.close()
