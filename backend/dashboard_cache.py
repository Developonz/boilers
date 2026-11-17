"""Persistent, telemetry-aware snapshots. No native model is needed for a cache hit."""

import hashlib
import importlib.metadata
import json
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path

import pandas as pd
from database import DatabaseUnavailable, digest
from monitoring import FrameFingerprints
from performance import file_version, parquet_columns, read_json, read_telemetry, telemetry_moment
from portable_exports import package_files

logger = logging.getLogger(__name__)


class DashboardSnapshotCache:
    def __init__(self, store, source_files=(), presentation_files=(), operating_state=None,
                 operating_revision=None):
        self.store = store
        self.source_files = tuple(Path(p) for p in source_files)
        self.presentation_files = tuple(Path(p) for p in presentation_files if p)
        self.fingerprints = FrameFingerprints(round_step="1h", time_errors="coerce", max_entries=64)
        self.hashes = OrderedDict()
        self.lock = threading.RLock()
        self.libraries = []
        self.operating_state = operating_state
        self.operating_revision = operating_revision
        self.snapshots = OrderedDict()
        self.snapshot_bytes = 0
        self.snapshot_limit = max(0, int(os.getenv("DASHBOARD_SNAPSHOT_CACHE_MB", "64"))) * 1024**2
        for name in ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "joblib"):
            try:
                version = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                version = "missing"
            self.libraries.append((name, version))

    def file_hash(self, path):
        version = file_version(path)
        with self.lock:
            if version not in self.hashes:
                self.hashes[version] = hashlib.sha256(path.read_bytes()).hexdigest()
            self.hashes.move_to_end(version)
            while len(self.hashes) > 2048:
                self.hashes.popitem(last=False)
            return self.hashes[version]

    def package_hash(self, folder):
        if (folder / "runtime_ref.json").exists():
            files = sorted(package_files(folder))
            return digest([
                (str(p.relative_to(folder.resolve())) if p.is_relative_to(folder.resolve())
                 else "shared_runtime/" + p.parent.name + "/" + p.name, self.file_hash(p))
                for p in files
            ])
        files = sorted(
            p
            for p in folder.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix in {".json", ".py", ".cbm", ".joblib", ".pkl", ".npz", ".csv"}
        )
        return digest([(str(p.relative_to(folder)), self.file_hash(p)) for p in files])

    def model_identity(self, boiler, at):
        from k2_model import find_model_dir
        from operating_policy import assessment_paused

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
            return digest(["paused-dashboard-v1", metadata, state, boiler.tpp, boiler.unit,
                           service.window_h,
                           [(str(p), self.file_hash(p)) for p in self.source_files],
                           [(str(p), self.file_hash(p)) if p.exists() else (str(p), "missing")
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
        dependencies = [(p.name, self.file_hash(p)) for p in self.source_files]
        presentation = [
            (p.name, self.file_hash(p)) if p.exists() else (p.name, "missing")
            for p in self.presentation_files
        ]
        return digest(
            [
                "dashboard-json-v1",
                selected.name,
                self.package_hash(selected),
                options,
                state,
                boiler.tpp,
                boiler.unit,
                dependencies,
                presentation,
                self.libraries,
                os.getenv("MODEL_MASK_SPIKES", "false"),
            ]
        )

    @staticmethod
    def selected_model(service, at):
        from k2_model import find_model_dir
        final = find_model_dir(service.model_root)
        until = read_json(final / "config.json").get("trained_until")
        if until and at > pd.Timestamp(until):
            return final, final
        root = (Path(service.months_cfg) if service.months_cfg else final.parent
                if final.name == "final" else final.parent / (final.name + "_history"))
        if not root.is_absolute():
            root = service.base_dir / root
        selected = root / str(at.to_period("M"))
        if (selected / "config.json").exists() and (selected / "model.py").exists():
            return final, selected
        # Read compatibility for historical folders named with a full date.
        if root.is_dir():
            for folder in sorted(root.iterdir()):
                if (folder / "config.json").exists() and (folder / "model.py").exists():
                    try:
                        if pd.Period(folder.name, freq="M") == at.to_period("M"):
                            return final, folder
                    except ValueError:
                        pass
        raise ValueError("No historical model for requested month")

    def revision(self, at, boiler):
        """Cheap queue freshness token; never loads weights or sensor channels."""
        service = boiler.service
        try:
            from operating_policy import assessment_paused
            moment, _ = telemetry_moment(service.hourly_path, at)
            state = self.operating_state(boiler, moment) if self.operating_state else {}
            if assessment_paused(state):
                artifacts = [self.model_identity(boiler, moment)]
            else:
                final, folder = self.selected_model(service, moment)
                files = package_files(folder) if (folder / "runtime_ref.json").exists() else folder.iterdir()
                artifacts = [file_version(p) for p in files
                             if p.is_file() and p.suffix in {".json", ".py", ".zip", ".joblib", ".cbm", ".npz", ".pkl", ".pickle", ".csv"}]
                artifacts.append(file_version(final / "config.json"))
            return digest([file_version(service.hourly_path), sorted(artifacts), self.risk_identity(boiler),
                           boiler.tpp, boiler.unit, service.view_name, service.window_h,
                           service.history_h, service.health_good, service.health_zero, service.levels,
                           service.model_unit, self.store.enabled,
                           [(str(p), file_version(p)) if p.exists() else (str(p), "missing")
                            for p in self.presentation_files],
                           self.operating_revision() if self.operating_revision else None])
        except (OSError, ValueError, RuntimeError, AttributeError):
            return None  # Failed/incomplete packages retain only the normal short retry TTL.

    @staticmethod
    def risk_identity(boiler):
        """Independent classifier metadata version; no native inference or data reads."""
        classifier = getattr(boiler, "classifier", None)
        heads = getattr(classifier, "heads", [classifier] if classifier else [])
        parts = []
        for head in heads:
            try:
                version = head._versions()[1] if getattr(head, "enabled", True) else "disabled"
            except (OSError, ValueError, RuntimeError, AttributeError):
                version = "unavailable"
            parts.append((getattr(head, "settings", {}), version))
        return digest(parts)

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
            if value is None:
                raw = read_telemetry(path, columns=parquet_columns(path))
                value = self.fingerprints.identity(raw, moment, version, "TimeValue")
            return value

    def get(self, at, boiler, compute):
        database_ready = False
        if self.store.enabled:
            try:
                self.store.initialize()
                database_ready = True
            except DatabaseUnavailable:
                pass
        try:
            path = boiler.service.hourly_path
            moment, data_range = telemetry_moment(path, at)
            model_key = self.model_identity(boiler, moment)
            version = file_version(path)
            prefix = (*boiler.key, str(moment), model_key)
            with self.lock:
                exact = next((entry[0] for key, entry in reversed(self.snapshots.items())
                              if key[:4] == prefix and entry[0].get("_source_version") == list(version)), None)
            if exact is None and database_ready and hasattr(self.store, "dashboard_snapshot_source"):
                exact = self.store.dashboard_snapshot_source(boiler.key, moment, model_key, version)
                exact_source = "postgresql"
            else:
                exact_source = "memory"
            if (exact is not None and exact.get("_snapshot_input_key")
                    and (not database_ready or exact.get("storage", {}).get("status") == "ok")
                    and file_version(path) == version):
                self._remember((*prefix, exact["_snapshot_input_key"]), exact)
                return dict(exact, overview={**exact["overview"], "dataRange": data_range},
                            cacheSource=exact_source)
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
            if cached is None and database_ready:
                cached = self.store.dashboard_snapshot(boiler.key, moment, model_key, input_key)
                source = "postgresql"
            if cached is not None:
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
            self.risk_identity(boiler)
            if (result.get("classifier") or {}).get("status") not in ("error", "unavailable")
            else None
        )
        if database_ready and self.reusable(result):
            try:
                current_version = file_version(path)
                changed_inputs = (
                    current_version != version
                    and self.input_identity(path, moment, current_version) != input_key
                )
                if (
                    changed_inputs
                    or self.model_identity(boiler, moment) != model_key
                    or pd.Timestamp(result["overview"].get("asOf", moment)) != moment
                ):
                    result["cacheWarning"] = (
                        "Данные или модель обновились во время расчёта; снимок не сохранён."
                    )
                    return result
                result["_source_version"] = list(current_version)
                result = self.store.save_dashboard_snapshot(
                    boiler.key, moment, model_key, input_key, result
                )
            except DatabaseUnavailable as exc:
                result["storage"] = {"status": "unavailable", "reason": str(exc)}
        elif self.store.enabled and not database_ready:
            result["cacheWarning"] = "PostgreSQL недоступен; результат временно сохранён только в памяти сервера."
        self._remember(key, result)
        return result
