"""Persistent hour-level work, independent of the in-memory inference queue."""

import logging
from uuid import uuid4

import pandas as pd

from shared.storage.keys import digest, lock_number

logger = logging.getLogger("uvicorn.error")


class HistoricalHours:
    def __init__(self, store, repairs=None):
        self.store = store
        self.repairs = repairs if getattr(repairs, "store", None) is not None else None
        self.repair_config = digest([repairs.station, repairs.shift_hours, repairs.max_age_hours,
                                     repairs.timezone]) if self.repairs else "disabled"

    def _refresh_repairs(self, conn, boiler_id, seen, start_at):
        """Reopen only hours that could use a changed snapshot, including active leases."""
        changed = conn.execute("""
            SELECT snapshot_at,updated_at FROM repair_snapshots
            WHERE station=%s AND updated_at > COALESCE(%s::timestamptz,'-infinity')
        """, (self.repairs.station, seen)).fetchall()
        if not changed:
            return None
        shift = pd.Timedelta(hours=self.repairs.shift_hours)
        age = pd.Timedelta(hours=self.repairs.max_age_hours)
        starts = [self.store.timestamp(pd.Timestamp(row["snapshot_at"]) + shift) for row in changed]
        # During the first upgrade keep receipts claimed after the snapshot was
        # already visible (10 min lease and up to 30 s of repair cache lifetime).
        reopened = conn.execute("""
            DELETE FROM hourly_backfill q
            USING unnest(%s::timestamptz[], %s::timestamptz[]) AS s(at,updated_at)
            WHERE q.boiler_id=%s AND q.timestamp >= %s
              AND q.timestamp BETWEEN s.at AND s.at + %s::interval
              AND (%s OR q.status <> 'complete' OR q.retry_at - interval '10 minutes 30 seconds' <= s.updated_at)
        """, (starts, [row["updated_at"] for row in changed], boiler_id, start_at, age.to_pytimedelta(), seen is not None))
        conn.execute("UPDATE hourly_backfill_plans SET repairs_seen_at=%s WHERE boiler_id=%s",
                     (max(row["updated_at"] for row in changed), boiler_id))
        return reopened.rowcount

    def due(self, boiler_id, start, end, recipe, limit, *, through=None):
        until = self.store.timestamp(end)
        start_at = self.store.timestamp(start) if start is not None else None
        with self.store.connection() as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                (lock_number(digest(["hourly-backfill-plan", boiler_id])),),
            )
            previous = conn.execute(
                "SELECT recipe,start_at,repairs_seen_at,repairs_config FROM hourly_backfill_plans WHERE boiler_id=%s",
                (boiler_id,),
            ).fetchone()
            latest = conn.execute(
                """SELECT max(timestamp) AS latest FROM telemetry_hours
                   WHERE boiler_id=%s AND timestamp < %s""", (boiler_id, until),
            ).fetchone()["latest"]
            if latest is None:
                return []
            recent = latest - pd.Timedelta(hours=167)
            configured_start = start_at
            if start_at is None:
                start_at = min(previous["start_at"], recent) if previous else recent
            request = conn.execute("""
                DELETE FROM hourly_recalculation_requests WHERE boiler_id=%s RETURNING first_hour
            """, (boiler_id,)).fetchone()
            if request and configured_start is None:
                start_at = min(start_at, request["first_hour"])
            config_changed = previous and previous["repairs_config"] not in (None, self.repair_config)
            if previous and (previous["recipe"] != recipe or config_changed):
                conn.execute("DELETE FROM hourly_backfill WHERE boiler_id=%s", (boiler_id,))
            if not previous or (recipe, start_at) != (previous["recipe"], previous["start_at"]):
                conn.execute(
                    """INSERT INTO hourly_backfill_plans(boiler_id,recipe,start_at) VALUES (%s,%s,%s)
                       ON CONFLICT(boiler_id) DO UPDATE
                       SET recipe=EXCLUDED.recipe,start_at=EXCLUDED.start_at""",
                    (boiler_id, recipe, start_at),
                )
            if not previous or previous["repairs_config"] != self.repair_config:
                conn.execute("""
                    UPDATE hourly_backfill_plans SET repairs_config=%s,repairs_seen_at=NULL
                    WHERE boiler_id=%s
                """, (self.repair_config, boiler_id))
            refresh = None
            if self.repairs is not None:
                seen = previous["repairs_seen_at"] if previous and not config_changed else None
                refresh = self._refresh_repairs(conn, boiler_id, seen, start_at)
            query = """SELECT h.timestamp FROM telemetry_hours h
                       LEFT JOIN hourly_backfill b USING(boiler_id,timestamp)
                       WHERE h.boiler_id=%s AND h.timestamp >= %s AND h.timestamp < %s
                         AND (b.status IS NULL OR (b.status <> 'complete' AND b.retry_at <= now()))"""
            if through is not None:
                anchor = self.store.timestamp(through)
                window_start = anchor - pd.Timedelta(hours=167)
                if configured_start is not None:
                    window_start = max(window_start, configured_start)
                window_end = min(until, anchor + pd.Timedelta(hours=1))
                rows = conn.execute(query + " ORDER BY h.timestamp DESC LIMIT %s",
                                    (boiler_id, window_start, window_end, limit)).fetchall()
            else:
                query += " ORDER BY (b.status IS NOT NULL), h.timestamp LIMIT %s"
                recent_start = max(start_at, recent)
                rows = conn.execute(query, (boiler_id, recent_start, until, limit)).fetchall()
                if start_at < recent_start and len(rows) < limit:
                    rows.extend(conn.execute(query, (boiler_id, start_at, recent_start, limit - len(rows))).fetchall())
        if request:
            logger.info("Котёл %s, восстановлена телеметрия с %s, начало очереди %s",
                        boiler_id, request["first_hour"], start_at)
        if refresh is not None:
            logger.info("Котёл %s, обновлены заявки, часов на пересчёт %s", boiler_id, refresh)
            # Never wait for the in-memory snapshot lock while holding a pool connection.
            self.repairs.invalidate()
        return [pd.Timestamp(row["timestamp"]).tz_convert(self.store.settings.timezone).tz_localize(None)
                for row in rows]

    def claim(self, boiler_id, at):
        token = uuid4()
        with self.store.connection() as conn:
            row = conn.execute(
                """INSERT INTO hourly_backfill(boiler_id,timestamp,status,claim_token,retry_at)
                   VALUES (%s,%s,'running',%s,now()+interval '10 minutes')
                   ON CONFLICT(boiler_id,timestamp) DO UPDATE
                   SET status='running',claim_token=EXCLUDED.claim_token,retry_at=EXCLUDED.retry_at,
                       attempts=hourly_backfill.attempts+1
                   WHERE hourly_backfill.status <> 'complete' AND hourly_backfill.retry_at <= now()
                   RETURNING attempts""",
                (boiler_id, self.store.timestamp(at), token),
            ).fetchone()
        return token if row is not None else None

    def finish(self, boiler_id, at, token, error=None):
        with self.store.connection() as conn:
            conn.execute(
                """UPDATE hourly_backfill
                   SET status=%s, last_error=%s,
                       retry_at=now() + interval '1 second' * LEAST(3600, 60 * (2 ^ LEAST(attempts-1, 6)))
                   WHERE boiler_id=%s AND timestamp=%s AND status='running' AND claim_token=%s""",
                ("complete" if error is None else "retry", str(error)[:600] if error else None,
                 boiler_id, self.store.timestamp(at), token),
            )

    def defer(self, boiler_id, at, token):
        with self.store.connection() as conn:
            conn.execute(
                """UPDATE hourly_backfill SET status='retry', retry_at=now(), attempts=greatest(1,attempts-1)
                   WHERE boiler_id=%s AND timestamp=%s AND status='running' AND claim_token=%s""",
                (boiler_id, self.store.timestamp(at), token),
            )

    def claim_many(self, boiler_id, hours):
        token = uuid4()
        stamps = {self.store.timestamp(at): at for at in hours}
        with self.store.connection() as conn:
            rows = conn.execute(
                """INSERT INTO hourly_backfill(boiler_id,timestamp,status,claim_token,retry_at)
                   SELECT %s,h,'running',%s,now()+interval '10 minutes'
                   FROM unnest(%s::timestamptz[]) AS h ORDER BY h
                   ON CONFLICT(boiler_id,timestamp) DO UPDATE
                   SET status='running',claim_token=EXCLUDED.claim_token,retry_at=EXCLUDED.retry_at,
                       attempts=hourly_backfill.attempts+1
                   WHERE hourly_backfill.status <> 'complete' AND hourly_backfill.retry_at <= now()
                   RETURNING timestamp""", (boiler_id, token, list(stamps)),
            ).fetchall()
        return token, [stamps[row['timestamp']] for row in rows]

    def retry_many(self, boiler_id, token, error=None):
        with self.store.connection() as conn:
            conn.execute(
                """UPDATE hourly_backfill SET status='retry',
                   retry_at=now()+interval '1 second' * CASE WHEN %s THEN 0
                       ELSE LEAST(3600,60*(2^LEAST(attempts-1,6))) END,
                   attempts=CASE WHEN %s THEN greatest(1,attempts-1) ELSE attempts END,
                   last_error=COALESCE(%s,last_error)
                   WHERE boiler_id=%s AND claim_token=%s AND status='running'""",
                (error is None, error is None, str(error)[:600] if error else None, boiler_id, token),
            )
