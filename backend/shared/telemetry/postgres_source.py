"""Read the common PostgreSQL telemetry store as the model's wide input."""

import os
from io import BytesIO
from threading import RLock

import httpx

import pandas as pd

from shared.storage.telemetry_versions import unchanged_through


class PostgresTelemetry:
    def __init__(self, store, boiler_id, catalog):
        self.store = store
        self.boiler_id = boiler_id
        self._catalog = catalog
        self._catalog_revision = None
        self._catalog_lock = RLock()
        self.name = f"PostgreSQL: котёл {boiler_id}"

    def __str__(self):
        settings = self.store.settings
        return f"postgresql:{settings.host}:{settings.port}/{settings.dbname}/{settings.schema}/{self.boiler_id}"

    def resolve(self):
        return self

    def exists(self):
        return True

    def version(self):
        with self.store.connection() as conn:
            value = conn.execute(
                "SELECT revision FROM telemetry_revisions WHERE boiler_id=%s", (self.boiler_id,)
            ).fetchone()
        if value is None:
            raise ValueError(f"Нет импортированной телеметрии: {self.name}")
        return str(self), value["revision"], 0, 0

    def matches_window(self, version, end):
        if version[0] != str(self):
            return False
        cutoff = self.store.timestamp(end) if end is not None else None
        with self.store.connection() as conn:
            return unchanged_through(conn, self.boiler_id, version[1], cutoff)

    def columns(self):
        return "TimeValue", *self.catalog

    @property
    def catalog(self):
        with self._catalog_lock:
            revision = self.version()[1]
            if revision != self._catalog_revision:
                self._catalog = self.store.catalog_channels(self.boiler_id)
                self._catalog_revision = revision
            return self._catalog

    def bounds(self):
        with self.store.connection() as conn:
            row = conn.execute(
                """SELECT
                    (SELECT timestamp FROM telemetry_hours WHERE boiler_id=%s
                     ORDER BY timestamp LIMIT 1) AS first_hour,
                    (SELECT timestamp FROM telemetry_hours WHERE boiler_id=%s
                     ORDER BY timestamp DESC LIMIT 1) AS last_hour""",
                (self.boiler_id, self.boiler_id),
            ).fetchone()
        if row["first_hour"] is None:
            raise ValueError(f"Нет часов телеметрии: {self.name}")
        return tuple(self._local_times([row["first_hour"], row["last_hour"]]))

    def _local_times(self, stamps):
        return (pd.to_datetime(stamps, utc=True).tz_convert(self.store.settings.timezone)
                .tz_localize(None).astype("datetime64[ns]"))

    def hours(self, start, end):
        with self.store.connection() as conn:
            rows = conn.execute(
                "SELECT timestamp FROM telemetry_hours WHERE boiler_id=%s AND timestamp BETWEEN %s AND %s",
                (self.boiler_id, self.store.timestamp(start), self.store.timestamp(end)),
            ).fetchall()
        return self._local_times([row["timestamp"] for row in rows])

    def read(self, columns, *, start=None, end=None):
        url = os.getenv("DATA_SERVICE_URL")
        if not url:
            return self.read_local(columns, start=start, end=end)
        try:
            response = httpx.post(
                f"{url.rstrip('/')}/telemetry/{self.boiler_id}",
                json={"columns": None if columns is None else list(columns),
                      "start": None if start is None else str(start),
                      "end": None if end is None else str(end)},
                timeout=httpx.Timeout(float(os.getenv("DATA_REQUEST_TIMEOUT", "300")), connect=5),
                trust_env=False,
            )
            if response.status_code == 422:
                raise ValueError(response.json().get("detail", "Invalid telemetry projection"))
            response.raise_for_status()
        except httpx.HTTPError as error:
            from shared.storage.database import DatabaseUnavailable

            raise DatabaseUnavailable("Telemetry data service is unavailable") from error
        return pd.read_parquet(BytesIO(response.content))

    def read_local(self, columns, *, start=None, end=None):
        catalog = self.catalog
        available = ("TimeValue", *catalog)
        names = list(available if columns is None else columns)
        unknown = set(names) - set(available)
        if unknown:
            raise ValueError(f"Неизвестные столбцы телеметрии: {sorted(unknown)}")
        requested = [name for name in names if name != "TimeValue"]
        bounds, arguments = "", [self.boiler_id]
        for value, comparison in ((start, ">="), (end, "<=")):
            if value is not None:
                bounds += f" AND timestamp {comparison} %s"
                arguments.append(self.store.timestamp(value))
        with self.store.connection() as conn:
            # The time grid and all per-channel arrays must see one committed snapshot.
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            times = conn.execute(
                "SELECT timestamp FROM telemetry_hours WHERE boiler_id=%s" + bounds
                + " ORDER BY timestamp",
                arguments,
            ).fetchall()
            index = self._local_times([row["timestamp"] for row in times])
            frame = {"TimeValue": index}
            if requested and times:
                # Keep only a few decoded sensor arrays at a time. A full history
                # can otherwise retain millions of Python datetime/list objects.
                with conn.cursor(name='telemetry_channels') as cursor:
                    cursor.itersize = 4
                    cursor.execute(
                        """SELECT s.source_column,
                           array_agg(m.timestamp ORDER BY m.timestamp) AS times,
                           array_agg(m.value_numeric ORDER BY m.timestamp) AS nums,
                           array_agg(m.value_text ORDER BY m.timestamp) AS texts
                        FROM sensors s JOIN sensor_measurements m ON m.sensor_id=s.id
                        WHERE s.boiler_id=%s AND s.source_column=ANY(%s)
                          AND m.timestamp BETWEEN %s AND %s
                        GROUP BY s.source_column""",
                        (self.boiler_id, requested, times[0]["timestamp"], times[-1]["timestamp"]),
                    )
                    for row in cursor:
                        name = row["source_column"]
                        numeric = catalog[name]["signal_type"] == "numeric"
                        values = row["nums"] if numeric else row["texts"]
                        frame[name] = pd.Series(values, index=self._local_times(row["times"]),
                                                dtype="float64" if numeric else object).reindex(index).array
        for name in requested:
            if name not in frame:
                numeric = catalog[name]["signal_type"] == "numeric"
                frame[name] = pd.Series(index=index, dtype="float64" if numeric else object).array
        return pd.DataFrame(frame).loc[:, names]
