"""Stable calculation identities and the boundary between model output and reviews."""

import hashlib
import math
import threading
from collections import OrderedDict
from pathlib import Path

import pandas as pd
from database import DatabaseUnavailable, digest

_files = OrderedDict()
_file_lock = threading.RLock()


def artifact_identity(folder):
    """Hash changed artifact files only. Runtime bytecode is never a model version."""
    folder = Path(folder)
    manifest = folder / "manifest.json"
    names = (
        [manifest, folder / "config.json"]
        if manifest.exists()
        else [
            p
            for p in folder.iterdir()
            if p.suffix in (".json", ".joblib", ".cbm", ".pkl", ".py", ".npz")
        ]
    )
    result = []
    with _file_lock:
        for path in sorted(names):
            if not path.is_file():
                continue
            stat = path.stat()
            key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
            if key not in _files:
                _files[key] = hashlib.sha256(path.read_bytes()).hexdigest()
            _files.move_to_end(key)
            result.append((path.name, _files[key]))
        while len(_files) > 256:
            _files.popitem(last=False)
    return digest(result)


def frame_identity(frame, at, time_column=None):
    """An append after at is not a change to a historical prediction's inputs."""
    times = pd.to_datetime(frame[time_column], errors="raise") if time_column else frame.index
    part = frame.loc[times <= pd.Timestamp(at)]
    hashed = pd.util.hash_pandas_object(part, index=True).to_numpy().tobytes()
    return hashlib.sha256(
        digest([(str(c), str(t)) for c, t in part.dtypes.items()]).encode() + hashed
    ).hexdigest()


class FrameFingerprints:
    """Reuse row hashes of one immutable telemetry version across requested hours.

    Only timestamps and uint64 hashes are retained, never another sensor frame.
    Preserve the original row order, including an unsorted source or duplicates.
    """

    def __init__(self, round_step=None, time_errors="raise", max_entries=4):
        self.items = OrderedDict()
        self.round_step, self.time_errors = round_step, time_errors
        self.max_entries = max_entries

    def identity(self, frame, at, version, time_column):
        schema = [(str(c), str(t)) for c, t in frame.dtypes.items()]
        key = (version, tuple(schema), time_column)
        if key not in self.items:
            times = pd.DatetimeIndex(pd.to_datetime(frame[time_column], errors=self.time_errors))
            if self.round_step:
                times = times.round(self.round_step)
            rows = pd.util.hash_pandas_object(frame, index=True).to_numpy()
            self.items[key] = (times, rows, digest(schema).encode())
        self.items.move_to_end(key)
        while len(self.items) > self.max_entries:
            self.items.popitem(last=False)
        return self._digest(self.items[key], at)

    def cached_identity(self, at, version, time_column):
        keys = [key for key in self.items if key[0] == version and key[2] == time_column]
        if len(keys) != 1:
            return None
        self.items.move_to_end(keys[0])
        return self._digest(self.items[keys[0]], at)

    @staticmethod
    def _digest(item, at):
        times, rows, schema_hash = item
        cutoff = pd.Timestamp(at)
        if times.is_monotonic_increasing and not times.hasnans:
            rows = rows[: times.searchsorted(cutoff, side="right")]
        else:
            rows = rows[times <= cutoff]
        return hashlib.sha256(schema_hash + rows.tobytes()).hexdigest()


class ClassifierCache:
    def __init__(self, store, scope):
        self.store, self.scope = store, scope
        self._identities = OrderedDict()
        self._row_hashes = FrameFingerprints()

    def evaluate(self, service, at, compute):
        from performance import read_telemetry, file_version

        if not self.store.enabled:
            return compute()
        # Check DB before reading telemetry or doing extra work if it is down.
        self.store.initialize()
        versions, _ = service._versions()
        if at is None:
            times = read_telemetry(service.path, columns=["TimeValue"])["TimeValue"]
            at = pd.to_datetime(times, errors="raise").max()
        at = pd.Timestamp(at).floor("h")
        selected = service._select(versions, at)
        if selected is None:
            return compute()
        config = selected[2]
        step = pd.Timedelta(config["preparation"]["step"])
        persist = float(
            service.settings.get("persist_hours", config["options"].get("alarm_persist_hours", 3))
        )
        points = max(1, math.ceil(pd.Timedelta(hours=persist) / step))
        if persist <= 0 or points > 168:
            return compute()  # The native service returns the explanatory validation error.
        versions_used, inputs, artifacts = [], [], {}
        data_key = file_version(service.path)
        for time in pd.date_range(at - step * (points - 1), at, freq=step):
            choice = service._select(versions, time)
            if choice is None:
                versions_used.append(None)
                continue
            _, folder, local_config, threshold, source = choice
            unit = service.settings.get("unit")
            if not unit and len(local_config["units"]) == 1:
                unit = next(iter(local_config["units"]))
            if unit not in local_config["units"]:
                return compute()
            signature = (artifact_identity(folder), local_config, threshold, source)
            artifacts[str(folder)] = signature[0]
            versions_used.append(signature)
            # One fingerprint per source/model group, through its latest used time.
            if inputs and inputs[-1][0] == str(folder):
                inputs[-1] = (str(folder), local_config, unit, time)
            else:
                inputs.append((str(folder), local_config, unit, time))
        settings = {k: v for k, v in service.settings.items() if k != "model_dir"}
        model_key = digest([versions_used, settings])
        identity_key = (str(at), model_key, *data_key)
        if identity_key not in self._identities:
            self._identities[identity_key] = digest(
                [
                    self._row_hashes.identity(
                        service._raw(c, u, data_key), end, data_key, "TimeValue"
                    )
                    for _, c, u, end in inputs
                ]
            )
        self._identities.move_to_end(identity_key)
        while len(self._identities) > 16:
            self._identities.popitem(last=False)
        input_key = self._identities[identity_key]

        def fresh():
            # File replacements with unchanged config mtime must not hit the old RAM decision.
            service._cache.clear()
            result = service._evaluate(at)
            if file_version(service.path) != data_key:
                raise DatabaseUnavailable(
                    "Телеметрия обновилась во время расчёта; сохранение будет повторено."
                )
            if any(
                artifact_identity(Path(folder)) != version for folder, version in artifacts.items()
            ):
                raise DatabaseUnavailable(
                    "Модель обновилась во время расчёта; сохранение будет повторено."
                )
            return result

        result = self.store.classifier(self.scope, at, model_key, input_key, fresh)
        service.last_performance["persistent_cached"] = result.get("cacheSource") == "postgresql"
        return result


def review_json(row):
    return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}


class DashboardPersistence:
    def __init__(self, store, sensor_catalog=None):
        self.store = store
        self.sensor_catalog = sensor_catalog
        self._known_reviews = OrderedDict()
        self._review_lock = threading.Lock()

    @staticmethod
    def _decorate(parameter, review):
        parameter["expertReview"] = review
        parameter["alarmSuppressed"] = bool(review and review["decision"] == "rejected")
        parameter["rawRiskLevel"] = parameter["riskLevel"]
        if parameter["alarmSuppressed"]:
            parameter["riskLevel"] = "N"

    @staticmethod
    def detector_key(bundle, boiler):
        lm = bundle["ev"].lm
        return digest(
            [
                getattr(lm, "artifact_key", None) or artifact_identity(lm.folder),
                lm.cfg,
                boiler.service.view_name,
            ]
        )

    def annotate(self, bundle, boiler, apply_reviews=True):
        """Copy presentation only. Never mutate cached regression errors, KTS or risk."""
        result = {**bundle, "parameters": {k: dict(p) for k, p in bundle["parameters"].items()}}
        result["storage"] = {"status": "disabled", "reason": "PostgreSQL не настроен"}
        if not self.store.enabled:
            return result
        ev = bundle["ev"]
        model_key = self.detector_key(bundle, boiler)
        try:
            self.store.initialize()
            if not hasattr(ev, "_postgres_input_key"):
                ev._postgres_input_key = frame_identity(ev.hist, ev.at)
            parameters = []
            for p in bundle["parameters"].values():
                sensor_id = (
                    self.sensor_catalog(p["column"], bundle["prefix"])
                    if self.sensor_catalog
                    else None
                )
                evaluation = ev.sensors.get(p["column"])
                value = (
                    evaluation.ratio if evaluation is not None and evaluation.evaluated else None
                )
                parameters.append(
                    dict(
                        column=p["column"],
                        name=p["name"],
                        sensor_id=sensor_id,
                        equipment=p.get("equipment", []),
                        deviation=float(value)
                        if value is not None and math.isfinite(value)
                        else None,
                    )
                )
            risk = bundle.get("classifier") or {}
            value = (
                risk.get("risk")
                if risk.get("status") == "ok" and risk.get("horizonHours") == 168
                else None
            )
            input_key = digest([ev._postgres_input_key, risk.get("_persistentCacheKey"), value])
            result["_observation_parameters"] = parameters
            result["_observation_input_base"] = ev._postgres_input_key
            records = self.store.observations(
                boiler.key,
                (boiler.tpp["name"], boiler.unit["name"]),
                ev.at,
                model_key,
                input_key,
                parameters,
                value,
            )
            reviews = (
                {r["sensor_id"]: review_json(r) for r in self.store.reviews(boiler.key, model_key)}
                if apply_reviews
                else {}
            )
            for p in result["parameters"].values():
                observations = records.get(p["column"], [])
                p["observations"] = observations
                self._decorate(
                    p, reviews.get(observations[0]["sensor_id"]) if observations else None
                )
            with self._review_lock:
                if not apply_reviews:
                    result["storage"] = {"status": "ok", "modelKey": model_key}
                    result["states"] = [
                        result["parameters"].get(p["name"], p) for p in bundle.get("states", [])
                    ]
                    return result
                self._known_reviews[(boiler.key, model_key)] = {
                    p["column"]: p["expertReview"] for p in result["parameters"].values()
                }
                self._known_reviews.move_to_end((boiler.key, model_key))
                while len(self._known_reviews) > 64:
                    self._known_reviews.popitem(last=False)
            result["storage"] = {"status": "ok", "modelKey": model_key}
        except DatabaseUnavailable as exc:
            result["storage"] = {"status": "unavailable", "reason": str(exc)}
            with self._review_lock:
                known = self._known_reviews.get((boiler.key, model_key))
            if known is not None:
                for p in result["parameters"].values():
                    self._decorate(p, known.get(p["column"]))
                result["storage"]["reason"] += (
                    " Использованы последние известные решения экспертов."
                )
                # Do not attach old observation IDs to a different hour: writes stay disabled.
        result["states"] = [
            result["parameters"].get(p["name"], p) for p in bundle.get("states", [])
        ]
        return result


class SensorIds:
    """OPC identifiers are independent of the equipment name lookup."""

    def __init__(self, path):
        self.path, self._stamp, self._ids = Path(path), None, {}

    def __call__(self, column, prefix=""):
        if not self.path.exists():
            return None
        stat = self.path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp != self._stamp:
            for encoding in ("utf-8-sig", "cp1251"):
                try:
                    data = pd.read_csv(self.path, encoding=encoding, dtype=str)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError("Не удалось прочитать файл OPC-сопоставления")
            columns = {str(c).strip().casefold(): c for c in data}
            id_column = next(
                (
                    columns[c]
                    for c in (
                        "itemid opc",
                        "opc itemid",
                        "itemid",
                        "id сенсора",
                        "sensor_id",
                        "opc_id",
                    )
                    if c in columns
                ),
                None,
            )
            self._ids = {}
            if id_column and "Наименование OPC-показателя" in data:
                for _, row in data.iterrows():
                    if pd.notna(row[id_column]) and pd.notna(row["Наименование OPC-показателя"]):
                        self._ids[
                            " ".join(row["Наименование OPC-показателя"].casefold().split())
                        ] = row[id_column].strip()
            self._stamp = stamp
        short = (
            column[len(prefix) :].lstrip(" :._-")
            if prefix and column.startswith(prefix)
            else column
        )
        return next(
            (
                self._ids[k]
                for k in (" ".join(column.casefold().split()), " ".join(short.casefold().split()))
                if k in self._ids
            ),
            None,
        )
