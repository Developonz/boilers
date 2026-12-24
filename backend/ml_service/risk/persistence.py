"""Reuse and persist weekly risk predictions for unchanged models and inputs."""

import math
from collections import OrderedDict
from pathlib import Path

import pandas as pd

from shared.model_packages.identity import artifact_identity
from shared.storage.database import DatabaseUnavailable
from shared.storage.keys import digest
from shared.telemetry.fingerprints import FrameFingerprints
from shared.telemetry.postgres_source import PostgresTelemetry


class ClassifierCache:
    def __init__(self, store, scope):
        self.store, self.scope = store, scope
        self._identities = OrderedDict()
        self._row_hashes = FrameFingerprints()

    def evaluate(self, service, at, compute):
        from shared.telemetry.access import file_version, read_telemetry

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
                        service._raw(c, u, data_key, through=at), end, data_key, "TimeValue"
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
            if isinstance(service.path, PostgresTelemetry):
                changed = not service.path.matches_window(data_key, at)
            else:
                changed = file_version(service.path) != data_key
            if changed:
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

        result = self.store.classifier(self.scope, at, model_key, input_key, fresh, details={
            'artifact_hash': artifact_identity(selected[1]),
            'method': 'CatBoost', 'available_at': config['available_at'],
            'metadata': dict(horizon_hours=config['options']['horizon_hours']),
            'settings': {**settings, 'history_versions': [v[0] if v is not None else None for v in versions_used]},
        })
        service.last_performance["persistent_cached"] = result.get("cacheSource") == "postgresql"
        return result
