"""Persistent, telemetry-aware snapshots. No native model is needed for a cache hit."""

import json
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path

import pandas as pd

from ml_service.regression.kos import VERSION as KOS_VERSION, method
from shared.model_packages.runtime import package_files
from shared.storage.database import DatabaseUnavailable
from shared.storage.keys import digest
from shared.telemetry.access import (
    FileDigests,
    file_version,
    parquet_columns,
    read_json,
    read_telemetry,
    telemetry_moment,
)
from shared.telemetry.fingerprints import FrameFingerprints
from shared.telemetry.postgres_source import PostgresTelemetry

logger = logging.getLogger(__name__)

# Change only when saved results are numerically incompatible or required fields
# cannot be reconstructed. Editing the application or upgrading its environment
# is not a new trained model and must not invalidate persistent predictions.
RESULT_CONTRACT = "dashboard-result-v3-" + KOS_VERSION


class DashboardSnapshotCache:
    def __init__(self, store, presentation_files=(), operating_state=None,
                 operating_revision=None, hourly_renderer=None):
        self.store = store
        self.presentation_files = tuple(Path(p) for p in presentation_files if p)
        self.fingerprints = FrameFingerprints(round_step="1h", time_errors="coerce", max_entries=64)
        self.hashes = FileDigests(2048)
        self.lock = threading.RLock()
        self.operating_state = operating_state
        self.operating_revision = operating_revision
        self.hourly_renderer = hourly_renderer
        self.snapshots = OrderedDict()
        self.snapshot_bytes = 0
        self.snapshot_limit = max(0, int(os.getenv("DASHBOARD_SNAPSHOT_CACHE_MB", "64"))) * 1024**2

    def file_hash(self, path):
        return self.hashes.read(path)

    def package_hash(self, folder):
        if (folder / "runtime_ref.json").exists():
            folder = folder.resolve()
            files = package_files(folder)
            return digest(sorted([
                (str(p.relative_to(folder)) if p.is_relative_to(folder)
                 else "shared_runtime/" + p.parent.name + "/" + p.name, self.file_hash(p))
                for p in files
            ]))
        files = sorted(
            p
            for p in folder.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix in {".json", ".py", ".cbm", ".joblib", ".pkl", ".npz", ".csv"}
        )
        return digest([(str(p.relative_to(folder)), self.file_hash(p)) for p in files])

    def model_identity(self, boiler, at):
        from ml_service.regression.artifacts import find_model_dir
        from ml_service.regression.operating_policy import assessment_paused

        service = boiler.service
        state = self.operating_state(boiler, at) if self.operating_state else {}
        if assessment_paused(state):
            try:
                folder = find_model_dir(service.model_root)
                metadata = [(name, self.file_hash(folder / name))
                            for name in ("config.json", "sensors.csv", "scaler.json")
                            if (folder / name).exists()]
            except (OSError, RuntimeError):
                metadata = []
            return digest([RESULT_CONTRACT, method(service), "paused", metadata, state, boiler.tpp, boiler.unit,
                           service.window_h,
                           [(p.name, self.file_hash(p)) if p.exists() else (p.name, "missing")
                            for p in self.presentation_files]])
        _, selected = self.selected_model(service, at)
        options = {
            name: getattr(service, name)
            for name in (
                "view_name",
                "history_h",
                "window_h",
                "health_good",
                "health_zero",
                "levels",
                "model_unit",
            )
        }
        options["model_unit"] = options["model_unit"] or os.getenv("MODEL_UNIT", "").strip()
        presentation = [
            (p.name, self.file_hash(p)) if p.exists() else (p.name, "missing")
            for p in self.presentation_files
        ]
        return digest(
            [
                RESULT_CONTRACT,
                method(service), "detector",
                self.package_hash(selected),
                options,
                state,
                boiler.tpp,
                boiler.unit,
                presentation,
                os.getenv("MODEL_MASK_SPIKES", "false"),
            ]
        )

    @staticmethod
    def selected_model(service, at):
        from ml_service.regression.artifacts import (
            deployed_regressor, model_available, regressor_candidates, regressor_history_root,
        )
        candidates = regressor_candidates(service.model_root)
        final = candidates[0][1]
        deployed = deployed_regressor(candidates, at)
        if deployed is not None:
            return final, deployed
        root = regressor_history_root(service.model_root, service.months_cfg, service.base_dir)
        selected = root / str(at.to_period("M"))
        if ((selected / "config.json").exists() and (selected / "model.py").exists()
                and model_available(read_json(selected / "config.json"), at)):
            return final, selected
        # Read compatibility for historical folders named with a full date.
        if root.is_dir():
            for folder in sorted(root.iterdir()):
                if (folder / "config.json").exists() and (folder / "model.py").exists():
                    try:
                        if (pd.Period(folder.name, freq="M") == at.to_period("M")
                                and model_available(read_json(folder / "config.json"), at)):
                            return final, folder
                    except ValueError:
                        pass
        raise ValueError("No historical model for requested month")

    def revision(self, at, boiler, *, include_risk=True):
        """Cheap queue freshness token; never loads weights or sensor channels."""
        service = boiler.service
        try:
            from ml_service.regression.operating_policy import assessment_paused
            moment, _ = telemetry_moment(service.hourly_path, at)
            state = self.operating_state(boiler, moment) if self.operating_state else {}
            if assessment_paused(state):
                artifacts = [self.model_identity(boiler, moment)]
            else:
                _, folder = self.selected_model(service, moment)
                files = package_files(folder) if (folder / "runtime_ref.json").exists() else folder.iterdir()
                artifacts = [file_version(p) for p in files
                             if p.is_file() and p.suffix in {".json", ".py", ".zip", ".joblib", ".cbm", ".npz", ".pkl", ".pickle", ".csv"}]
            risk = self.risk_revision(boiler, moment) if include_risk else None
            return digest([file_version(service.hourly_path), sorted(artifacts), risk,
                           boiler.tpp, boiler.unit, service.view_name, service.window_h,
                           service.history_h, service.health_good, service.health_zero, service.levels,
                           service.model_unit, self.store.enabled,
                           [(str(p), file_version(p)) if p.exists() else (str(p), "missing")
                            for p in self.presentation_files],
                           self.operating_revision() if self.operating_revision else None])
        except (OSError, ValueError, RuntimeError, AttributeError):
            return None  # Failed/incomplete packages retain only the normal short retry TTL.

    @staticmethod
    def risk_identity(boiler, *, at=None, base_only=False):
        """Classifier content/configuration identity, independent of deployment paths."""
        from shared.model_packages.identity import artifact_identity
        from shared.model_packages.scheduled import models_root

        classifier = getattr(boiler, "classifier", None)
        heads = getattr(classifier, "heads", [classifier] if classifier else [])
        parts = []
        for head in heads:
            try:
                root = models_root() if base_only else None
                version = ([(str(available), artifact_identity(folder), config)
                            for available, folder, config in head._versions()[0]
                            if (at is None or available <= at)
                            and (root is None or not Path(folder).is_relative_to(root / ".monthly"))]
                           if getattr(head, "enabled", True) else "disabled")
            except (OSError, ValueError, RuntimeError, AttributeError):
                version = "unavailable"
            settings = {k: v for k, v in getattr(head, "settings", {}).items() if k != "model_dir"}
            parts.append((settings, version))
        return digest(parts)

    def risk_revisions(self, boiler, hours):
        """Share identity work only between hours with the same available packages."""
        from bisect import bisect_right

        boundaries = set()
        classifier = getattr(boiler, "classifier", None)
        for head in getattr(classifier, "heads", [classifier] if classifier else []):
            if getattr(head, "enabled", True):
                try:
                    boundaries.update(v[0] for v in head._versions()[0])
                except (OSError, ValueError, RuntimeError, AttributeError):
                    continue
        dates = sorted(boundaries)
        versions, result = {}, {}
        for at in hours:
            index = bisect_right(dates, at)
            if index not in versions:
                versions[index] = self.risk_identity(boiler, at=at)
            result[at] = versions[index]
        return result

    def risk_revision(self, boiler, at):
        """Nonoperating hours must not inspect any classifier packages."""
        from ml_service.regression.operating_policy import assessment_paused

        state = self.operating_state(boiler, at) if self.operating_state else {}
        if assessment_paused(state):
            return digest(['risk-not-applicable', state.get('operatingState')])
        return self.risk_identity(boiler, at=at)

    def _remember(self, key, payload):
        if not payload.get("unit", {}).get("dataAvailable") or not self.snapshot_limit:
            return
        with self.lock:
            if key in self.snapshots and self.snapshots[key][0] is payload:
                self.snapshots.move_to_end(key)
                return
        size = len(json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"))
        if size > self.snapshot_limit:
            return
        with self.lock:
            previous = self.snapshots.pop(key, None)
            if previous:
                self.snapshot_bytes -= previous[1]
            self.snapshots[key] = (payload, size)
            self.snapshot_bytes += size
            while len(self.snapshots) > 32 or self.snapshot_bytes > self.snapshot_limit:
                _, (_, old_size) = self.snapshots.popitem(last=False)
                self.snapshot_bytes -= old_size

    @staticmethod
    def reusable(payload):
        return (
            payload.get("unit", {}).get("dataAvailable") is True
            and payload.get("storage", {}).get("status") == "ok"
        )

    def input_identity(self, path, moment, version):
        with self.lock:
            value = self.fingerprints.cached_identity(moment, version, "TimeValue")
        if value is not None:
            return value
        raw = read_telemetry(path, columns=parquet_columns(path))
        with self.lock:
            return self.fingerprints.identity(raw, moment, version, "TimeValue")

    def get(self, at, boiler, compute, *, only_ready=False):
        database_ready = False
        if self.store.enabled:
            try:
                self.store.initialize()
                database_ready = True
            except DatabaseUnavailable:
                pass
        try:
            path = boiler.service.hourly_path
            revision_key = isinstance(path, PostgresTelemetry) and self.hourly_renderer is not None
            moment, data_range = telemetry_moment(path, at)
            from ml_service.regression.operating_policy import assessment_paused
            state = self.operating_state(boiler, moment) if self.operating_state else {}
            paused = assessment_paused(state)
            model_key = self.model_identity(boiler, moment)
            version = file_version(path)
            prefix = (*boiler.key, str(moment), model_key)
            with self.lock:
                exact = next((entry[0] for key, entry in reversed(self.snapshots.items())
                              if key[:4] == prefix and entry[0].get("_source_version") == list(version)), None)
            if exact is None and database_ready and self.hourly_renderer:
                lookup = {"accept_prior_source": True} if isinstance(path, PostgresTelemetry) else {}
                hour = self.store.dashboard_hour(boiler.key, moment, model_key, source=version, **lookup)
                if hour is not None and file_version(path) == version:
                    return self.hourly_renderer(self.store, boiler, moment, data_range, hour)
            if exact is None and database_ready and hasattr(self.store, "dashboard_snapshot_source"):
                exact = self.store.dashboard_snapshot_source(boiler.key, moment, model_key, version)
                exact_source = "postgresql"
            else:
                exact_source = "memory"
            if (exact is not None and exact.get("_snapshot_input_key")
                    and (not database_ready or exact.get("storage", {}).get("status") == "ok")
                    and file_version(path) == version):
                if exact_source == "postgresql" and self.hourly_renderer:
                    from .health_history import save_hour

                    if save_hour(self.store, exact, model_key, exact["_snapshot_input_key"], version):
                        hour = self.store.dashboard_hour(boiler.key, moment, model_key, source=version)
                        if hour is not None:
                            return self.hourly_renderer(self.store, boiler, moment, data_range, hour)
                self._remember((*prefix, exact["_snapshot_input_key"]), exact)
                return dict(exact, overview={**exact["overview"], "dataRange": data_range},
                            cacheSource=exact_source)
            if only_ready and compute is None:
                return None
            # Raw values are only for display while stopped; do not read/hash
            # the entire sensor history just to decide that models are skipped.
            if revision_key:
                # PostgreSQL already records the source revision and the first
                # affected hour. The durable lookup above checks both.
                input_key = digest(['postgres-input-revision', list(version), moment.isoformat()])
            elif paused:
                input_key = digest(['paused-input', list(version)])
            else:
                input_key = self.input_identity(path, moment, version)
            key = (*boiler.key, str(moment), model_key, input_key)
            with self.lock:
                entry = self.snapshots.get(key)
                if entry:
                    self.snapshots.move_to_end(key)
            cached = entry[0] if entry else None
            source = "memory"
            if cached is not None and database_ready and cached.get("storage", {}).get("status") != "ok":
                cached = None  # Retry persistence once the database recovers.
            if cached is None and database_ready and self.hourly_renderer and not revision_key:
                hour = self.store.dashboard_hour(boiler.key, moment, model_key,
                                                 source=version, input_key=input_key)
                if hour is not None and file_version(path) == version:
                    return self.hourly_renderer(self.store, boiler, moment, data_range, hour)
            if cached is None and database_ready and not revision_key:
                cached = self.store.dashboard_snapshot(boiler.key, moment, model_key, input_key)
                source = "postgresql"
            if cached is not None:
                if database_ready and self.hourly_renderer and source == "postgresql":
                    from .health_history import save_hour

                    if file_version(path) == version and save_hour(
                        self.store, cached, model_key, input_key, version
                    ):
                        hour = self.store.dashboard_hour(boiler.key, moment, model_key, source=version)
                        if hour is not None:
                            return self.hourly_renderer(self.store, boiler, moment, data_range, hour)
                # A future append changes the navigation limits, not an old score.
                if cached.get("_source_version") != list(version):
                    cached = dict(cached, _source_version=list(version), _snapshot_input_key=input_key)
                    if database_ready and hasattr(self.store, "tag_dashboard_source"):
                        self.store.tag_dashboard_source(boiler.key, moment, model_key, input_key, version)
                self._remember(key, cached)
                return dict(cached, overview={**cached["overview"], "dataRange": data_range}, cacheSource=source)
        except DatabaseUnavailable:
            database_ready = False
        except (OSError, ValueError, AttributeError, TypeError, RuntimeError) as exc:
            # Native inference retains the existing explicit model/data error.
            if compute is None:
                return None
            result = compute(at)
            result["cacheSource"] = "uncached"
            result["cacheWarning"] = f"Снимок дашборда не сохранён: {exc}"
            logger.warning("Dashboard snapshot %s is uncached: %s", boiler.key, type(exc).__name__)
            return result
        # Resolve the hour before inference; a future append must not change it.
        if compute is None:
            return None
        result = compute(moment)
        result["cacheSource"] = "computed"
        result.update(_source_version=list(version), _snapshot_input_key=input_key)
        result["_risk_revision"] = (
            self.risk_revision(boiler, moment)
            if (result.get("classifier") or {}).get("status") not in ("error", "unavailable")
            else None
        )
        if database_ready and self.reusable(result):
            try:
                current_version = file_version(path)
                changed_inputs = False
                if current_version != version:
                    if revision_key:
                        changed_inputs = not path.matches_window(version, moment)
                    else:
                        changed_inputs = paused or self.input_identity(path, moment, current_version) != input_key
                if (
                    changed_inputs
                    or self.model_identity(boiler, moment) != model_key
                    or pd.Timestamp(result["overview"].get("asOf", moment)) != moment
                ):
                    result["cacheWarning"] = (
                        "Данные или модель обновились во время расчёта; снимок не сохранён."
                    )
                    if revision_key:
                        result["storage"] = dict(result["storage"], retry=result["cacheWarning"])
                    return result
                result["_source_version"] = list(current_version)
                if self.hourly_renderer:
                    from .health_history import save_hour

                    if save_hour(self.store, result, model_key, input_key, current_version):
                        hour = self.store.dashboard_hour(boiler.key, moment, model_key, source=current_version)
                        if hour is not None:
                            return self.hourly_renderer(self.store, boiler, moment, data_range, hour)
                else:
                    result = self.store.save_dashboard_snapshot(
                        boiler.key, moment, model_key, input_key, result
                    )
            except DatabaseUnavailable as exc:
                result["storage"] = {"status": "unavailable", "reason": str(exc)}
        elif self.store.enabled and not database_ready:
            result["cacheWarning"] = "PostgreSQL недоступен; результат временно сохранён только в памяти сервера."
        self._remember(key, result)
        return result
