"""Read-only comparison of hourly telemetry, queued jobs and saved scores."""

import argparse
import os
from dataclasses import replace

import pandas as pd
from shared.storage.database import DatabaseSettings, PostgresStore
from shared.telemetry.repair_states import _unit


def score_rows(conn, boiler, end, hours):
    return conn.execute("""
        WITH grid AS (
            SELECT generate_series(%(end)s::timestamptz - (%(hours)s-1)*interval '1 hour',
                                   %(end)s::timestamptz, interval '1 hour') AS at
        ), channels AS (
            SELECT id FROM sensors WHERE boiler_id=%(boiler)s AND source_column IS NOT NULL
        ), counts AS (
            SELECT m.timestamp, count(*) AS n FROM channels s JOIN sensor_measurements m ON s.id=m.sensor_id
            WHERE m.timestamp > %(end)s::timestamptz - %(hours)s*interval '1 hour'
              AND m.timestamp <= %(end)s GROUP BY m.timestamp
        )
        SELECT g.at, t.timestamp IS NOT NULL AS loaded, coalesce(n,0) AS present,
               (SELECT count(*) FROM channels) AS total, q.status AS job, q.last_error,
               latest.*, EXISTS (
                   SELECT 1 FROM telemetry_revision_changes v WHERE v.boiler_id=%(boiler)s
                   AND v.revision > latest.rev AND (v.changed_from IS NULL OR v.changed_from <= g.at)
               ) AS stale
        FROM grid g
        LEFT JOIN telemetry_hours t ON t.boiler_id=%(boiler)s AND t.timestamp=g.at
        LEFT JOIN counts ON counts.timestamp=g.at
        LEFT JOIN hourly_backfill q ON q.boiler_id=%(boiler)s AND q.timestamp=g.at
        LEFT JOIN LATERAL (
            SELECT c.status, c.reason, r.health_coefficient AS health,
                   (h.dashboard_source_version->>1)::bigint AS rev,
                   h.dashboard_meta->'state'->>'operatingStateLabel' AS mode,
                   h.dashboard_meta->'risk_status'->>'reason' AS risk_reason
            FROM calculations c JOIN model_versions m ON m.id=c.model_version_id
            LEFT JOIN regressor_results r ON r.calculation_id=c.id
            LEFT JOIN dashboard_hours h ON h.calculation_id=c.id
            WHERE c.boiler_id=%(boiler)s AND c.timestamp=g.at AND m.kind='regressor'
            ORDER BY c.id DESC LIMIT 1
        ) latest ON true ORDER BY g.at
    """, {"end": end, "hours": hours, "boiler": boiler}).fetchall()


def report(store, number, hours, at):
    station = os.getenv("KHD_STATION_ID") or None
    with store.connection() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        boilers = conn.execute("""
            SELECT b.id,b.name FROM boilers b JOIN stations s ON b.station_id=s.id
            WHERE %s::text IS NULL OR s.external_id=%s
        """, (station, station)).fetchall()
        ids = [b["id"] for b in boilers if _unit(b["name"]) == f"К-{number}"]
        if len(ids) != 1:
            raise ValueError("Не удалось выбрать один котёл, проверьте KHD_STATION_ID и номер КА")
        boiler = ids[0]
        end = store.timestamp(at) if at else conn.execute(
            "SELECT max(timestamp) AS at FROM telemetry_hours WHERE boiler_id=%s", (boiler,)
        ).fetchone()["at"]
        if end is None or pd.Timestamp(end) != pd.Timestamp(end).floor("h"):
            raise ValueError("Укажите точный час через --at")
        rows = score_rows(conn, boiler, end, hours)
    print(f"КА-{number} | {store.settings.timezone} | каналы за час | очередь | режим | КТС | причина")
    for row in rows:
        stamp = pd.Timestamp(row["at"]).tz_convert(store.settings.timezone)
        reason = row["reason"] or ("нет сохранённого расчёта" if not row["status"] else "")
        if not row["loaded"]:
            reason = "час отсутствует в telemetry_hours"
        elif row["stale"]:
            reason = "после расчёта изменились данные, требуется пересчёт"
        if row["job"] == "retry":
            reason += " / " + (row["last_error"] or "ожидается повтор")
        if row["risk_reason"]:
            reason += " / риск: " + row["risk_reason"]
        health = row["health"] if row["health"] is not None and not row["stale"] else "—"
        print(f"{stamp:%Y-%m-%d %H:%M} | {row['present']}/{row['total']} | {row['job'] or '—'} | "
              f"{row['mode'] or '—'} | {health} | {reason}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boiler", type=int, required=True, choices=range(1, 9))
    parser.add_argument("--at", help="Последний час по времени дашборда")
    parser.add_argument("--hours", type=int, default=24)
    args = parser.parse_args()
    if not 1 <= args.hours <= 744:
        parser.error("--hours от 1 до 744")
    store = PostgresStore(replace(DatabaseSettings.from_env(), manage_schema=False))
    try:
        report(store, args.boiler, args.hours, args.at)
    finally:
        store.close()


if __name__ == "__main__":
    main()
