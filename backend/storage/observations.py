"""Legacy observation cursor and monitoring query."""

from __future__ import annotations

import pandas as pd


class ObservationProgress:
    def due_hours(self, scope, hours, limit=24):
        if not len(hours):
            return []
        with self.connection() as conn:
            boiler_id = self._boiler(conn, scope)
            conn.execute(
                """INSERT INTO processing_cursors(boiler_id,worker_name,start_at)
                VALUES (%s,'hourly',%s) ON CONFLICT DO NOTHING""",
                (boiler_id, self.timestamp(hours[-1])),
            )
            row = conn.execute(
                """SELECT start_at,last_processed_at FROM processing_cursors
                WHERE boiler_id=%s AND worker_name='hourly' """,
                (boiler_id,),
            ).fetchone()
        left = pd.Timestamp(row["last_processed_at"] or row["start_at"])
        if hours.tz is None:
            left = left.tz_convert(self.settings.timezone).tz_localize(None)
        selected = hours[hours > left] if row["last_processed_at"] else hours[hours >= left]
        return list(selected[:limit])

    def advance(self, scope, at):
        with self.connection() as conn:
            boiler_id = self._boiler(conn, scope)
            conn.execute(
                """UPDATE processing_cursors SET last_processed_at=%s,updated_at=now()
                WHERE boiler_id=%s AND worker_name='hourly'
                AND (last_processed_at IS NULL OR last_processed_at<=%s)""",
                (self.timestamp(at), boiler_id, self.timestamp(at)),
            )

    def monitoring(self):
        with self.connection() as conn:
            return conn.execute(
                "SELECT * FROM monitoring_current ORDER BY station_name,boiler_name"
            ).fetchall()
