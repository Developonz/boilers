"""Persistent hour-level work, independent of the in-memory inference queue."""

from uuid import uuid4

import pandas as pd

from shared.storage.keys import digest, lock_number


class HistoricalHours:
    def __init__(self, store):
        self.store = store

    def due(self, boiler_id, start, end, recipe, limit, *, through=None):
        until = self.store.timestamp(end)
        start_at = self.store.timestamp(start) if start is not None else None
        with self.store.connection() as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                (lock_number(digest(["hourly-backfill-plan", boiler_id])),),
            )
            previous = conn.execute(
                "SELECT recipe,start_at FROM hourly_backfill_plans WHERE boiler_id=%s",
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
            if previous and previous["recipe"] != recipe:
                conn.execute("DELETE FROM hourly_backfill WHERE boiler_id=%s", (boiler_id,))
            if not previous or (recipe, start_at) != (previous["recipe"], previous["start_at"]):
                conn.execute(
                    """INSERT INTO hourly_backfill_plans(boiler_id,recipe,start_at) VALUES (%s,%s,%s)
                       ON CONFLICT(boiler_id) DO UPDATE
                       SET recipe=EXCLUDED.recipe,start_at=EXCLUDED.start_at""",
                    (boiler_id, recipe, start_at),
                )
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
                query += " ORDER BY h.timestamp LIMIT %s"
                recent_start = max(start_at, recent)
                rows = conn.execute(query, (boiler_id, recent_start, until, limit)).fetchall()
                if start_at < recent_start and len(rows) < limit:
                    rows.extend(conn.execute(query, (boiler_id, start_at, recent_start, limit - len(rows))).fetchall())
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
