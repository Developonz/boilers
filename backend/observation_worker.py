"""Process newly available hours; first activation starts at the newest hour."""

import logging
import os
import threading

import pandas as pd
from database import DatabaseUnavailable
from performance import read_telemetry

logger = logging.getLogger(__name__)


class ObservationWorker:
    def __init__(self, store, fleet, calculate):
        self.store, self.fleet, self.calculate = store, fleet, calculate
        self.interval = float(os.getenv("POSTGRES_POLL_SECONDS", "60"))
        self.batch = int(os.getenv("POSTGRES_BATCH_HOURS", "24"))
        if self.interval < 1 or self.batch < 1:
            raise ValueError("POSTGRES_POLL_SECONDS >= 1, POSTGRES_BATCH_HOURS >= 1")
        self.stop_event = threading.Event()
        self.thread = None
        self._seen = {}

    def tick(self):
        for boiler in self.fleet.boilers:
            if self.stop_event.is_set():
                break
            try:
                path = boiler.service.hourly_path
                data = read_telemetry(path, columns=["TimeValue"])
                hours = (
                    pd.DatetimeIndex(pd.to_datetime(data["TimeValue"], errors="raise"))
                    .sort_values()
                    .unique()
                )
                now = pd.Timestamp.now(self.store.settings.timezone).tz_localize(None).floor("h")
                hours = hours[hours < now]
                if not len(hours):
                    continue
                due = self.store.due_hours(boiler.key, hours, self.batch)
                # Also revisit latest when artifacts change; RAM/disk caches avoid native repeats.
                from monitoring import artifact_identity

                try:
                    from k2_model import find_model_dir
                    version = artifact_identity(find_model_dir(boiler.service.model_root))
                except Exception:
                    version = None
                classifier = getattr(boiler, "classifier", None)
                class_versions = []
                for head in getattr(classifier, "heads", []):
                    try:
                        class_versions.extend(artifact_identity(c[1]) for c in head._versions()[0])
                    except Exception:
                        class_versions.append("unavailable")
                stat = path.stat()
                stamp = (stat.st_mtime_ns, stat.st_size, version, tuple(class_versions))
                if not due and self._seen.get(boiler.key) != stamp:
                    due.append(hours[-1])
                complete = True
                for at in due:
                    if self.stop_event.is_set():
                        break
                    try:
                        bundle = self.calculate(at, boiler)
                        if bundle.get("storage", {}).get("status") == "ok":
                            self.store.advance(boiler.key, at)
                        else:
                            complete = False
                    except Exception as exc:
                        complete = False
                        logger.warning(
                            "Hour %s / %s not persisted: %s", boiler.key, at, type(exc).__name__
                        )
                if complete:
                    self._seen[boiler.key] = stamp
            except DatabaseUnavailable:
                return  # Retry on the next tick, not once per sensor/boiler.
            except Exception as exc:
                logger.warning("Automatic observations %s: %s", boiler.key, type(exc).__name__)

    def start(self):
        if not self.store.enabled:
            return

        def run():
            while not self.stop_event.is_set():
                try:
                    self.store.initialize()
                    if os.getenv("POSTGRES_AUTO_HOURS", "true").lower() not in ("false", "0"):
                        self.tick()
                except DatabaseUnavailable:
                    pass
                self.stop_event.wait(self.interval)

        self.thread = threading.Thread(target=run, name="new-hour-observations", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=10)
