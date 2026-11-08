"""Explicit notebook-02 defaults, without changing ordinary pipeline configurations."""

from copy import deepcopy

from ..config import load
from ..events.journal import options

CONTRACT = 1
DEFAULTS = dict(
    enabled=True,
    use_journal=False,
    allow_small_samples=True,
    minimum_history_months=1,
    start=None,
    stop=None,
    anomaly_buffer_hours=5.0,
    drop_empty_initial=True,
    threshold_methods=["global"],
)


def configure(cfg, profile=None):
    profile = deepcopy(profile or {})
    extra = set(profile) - set(DEFAULTS)
    if extra:
        raise ValueError("Unknown PROFILE keys: " + str(sorted(extra)))
    profile = {**deepcopy(DEFAULTS), **profile}
    if not isinstance(profile["enabled"], bool):
        raise ValueError("PROFILE.enabled must be bool")
    if not profile["enabled"]:
        return load(overrides=cfg)
    effective = deepcopy(cfg)
    if "journal_comparison" in effective:
        raise ValueError("02 uses one dataset; remove journal_comparison from SETTINGS")
    effective["detector_policy"] = {
        k: v for k, v in profile.items() if k not in ("enabled", "threshold_methods")
    }
    if profile["allow_small_samples"]:
        effective.update(min_train_rows=1, calibration_rows=1, min_sensor_rows=1, validate_rows=1)
    effective["history_policy"] = {**effective["history_policy"], "bootstrap": False}
    effective["threshold_policy"] = {
        **effective["threshold_policy"],
        "methods": list(profile["threshold_methods"]),
    }
    effective = load(overrides=effective)
    options(effective)
    return effective
