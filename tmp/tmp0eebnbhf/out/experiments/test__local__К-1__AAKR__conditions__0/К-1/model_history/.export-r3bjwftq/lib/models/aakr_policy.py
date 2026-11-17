"""One validated contract for AAKR memory, bandwidth and robust reconstruction."""

from copy import deepcopy
from numbers import Real

import numpy as np

DEFAULTS = dict(
    enabled=True,
    memory_rows=2500,
    bandwidth="auto",
    h=0.7,
    h_grid=[0.4, 0.7, 1.0, 1.5],
    tuning_rows=96,
    min_tuning_rows=24,
    tuning_gap_hours=24,
    load_bins=6,
    recent_fraction=0.2,
    diversity_candidates=512,
    regime_gate=False,
    regime_inputs=[],
    categorical_weight=1.0,
    season_weight=0.1,
    support_quantile=0.99,
    penalty_threshold=3.0,
    penalty_power=4.0,
    max_penalty_fraction=0.2,
    adaptive_neighbors=10,
    adaptive_min=0.5,
    adaptive_max=2.0,
    spread_mode="statistical",
    spread_min_effective=5.0,
    spread_floor_fraction=0.01,
)


def options(overrides=None):
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("aakr_policy must be a dictionary")
    extra = set(overrides or {}) - set(DEFAULTS)
    if extra:
        raise ValueError("Unknown aakr_policy keys: " + str(sorted(extra)))
    o = {**deepcopy(DEFAULTS), **deepcopy(overrides or {})}
    for key in ("enabled", "regime_gate"):
        if not isinstance(o[key], bool):
            raise ValueError("aakr_policy." + key + " must be bool")
    if o["bandwidth"] not in ("fixed", "auto", "adaptive"):
        raise ValueError("aakr_policy.bandwidth: fixed, auto or adaptive")
    if o["spread_mode"] not in ("statistical", "local"):
        raise ValueError("aakr_policy.spread_mode: statistical or local")
    if o["spread_mode"] == "local" and not o["enabled"]:
        raise ValueError("Local AAKR spread requires aakr_policy.enabled=True")
    effective = o["spread_min_effective"]
    if (
        isinstance(effective, bool)
        or not isinstance(effective, Real)
        or not np.isfinite(effective)
        or effective <= 1
    ):
        raise ValueError("aakr_policy.spread_min_effective must be finite and greater than 1")
    for key in (
        "memory_rows",
        "tuning_rows",
        "min_tuning_rows",
        "load_bins",
        "diversity_candidates",
        "adaptive_neighbors",
    ):
        v = o[key]
        if (
            isinstance(v, bool)
            or not isinstance(v, Real)
            or not np.isfinite(v)
            or v < 1
            or int(v) != v
        ):
            raise ValueError("aakr_policy." + key + " must be a positive integer")
        o[key] = int(v)
    for key in ("h", "penalty_threshold", "penalty_power", "adaptive_min", "adaptive_max"):
        v = o[key]
        if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v <= 0:
            raise ValueError("aakr_policy." + key + " must be positive")
    for key in ("tuning_gap_hours", "season_weight", "categorical_weight", "spread_floor_fraction"):
        v = o[key]
        if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v < 0:
            raise ValueError("aakr_policy." + key + " must be nonnegative")
    for key in ("recent_fraction", "support_quantile", "max_penalty_fraction"):
        if isinstance(o[key], bool) or not isinstance(o[key], Real) or not 0 < o[key] < 1:
            raise ValueError("aakr_policy." + key + " must be in (0, 1)")
    if o["adaptive_min"] > 1 or o["adaptive_max"] < 1:
        raise ValueError("Adaptive bandwidth bounds must include 1")
    if o["min_tuning_rows"] > o["tuning_rows"]:
        raise ValueError("min_tuning_rows exceeds tuning_rows")
    if (
        not isinstance(o["h_grid"], (list, tuple))
        or not o["h_grid"]
        or any(
            isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v <= 0
            for v in o["h_grid"]
        )
    ):
        raise ValueError("aakr_policy.h_grid must contain positive finite bandwidths")
    o["h_grid"] = sorted(set(float(v) for v in o["h_grid"]))
    if not isinstance(o["regime_inputs"], list) or any(
        not isinstance(c, str) for c in o["regime_inputs"]
    ):
        raise ValueError("aakr_policy.regime_inputs must be a list of state/condition names")
    return o
