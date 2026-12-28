"""One validated contract for AAKR memory, bandwidth and robust reconstruction."""

from copy import deepcopy
from numbers import Real

import numpy as np

DEFAULTS = dict(
    enabled=True,
    memory_rows=2500,
    memory_selection="diverse",
    memory_block_hours=6.0,
    memory_coverage_fraction=0.2,
    memory_coverage_cap=5,
    memory_seed=42,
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
    operating_counts=False,
    stable_context=False,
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


def options(overrides=None, *, allow_grid=False):
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("aakr_policy must be a dictionary")
    requested = deepcopy(overrides or {})
    if "memory_min_per_regime" in requested:
        previous = requested.pop("memory_min_per_regime")
        if "memory_coverage_cap" in requested and requested["memory_coverage_cap"] != previous:
            raise ValueError("Conflicting AAKR memory coverage limits")
        requested["memory_coverage_cap"] = previous
    # Historical plural keys described the same choice twice. Keep read
    # compatibility, but publish one scalar-or-list field for each selection.
    for old, new, choices in (
        ("spread_modes", "spread_mode", ("statistical", "local")),
        ("memory_selections", "memory_selection", ("diverse", "representative")),
    ):
        if old not in requested:
            continue
        values = requested.pop(old)
        if not isinstance(values, list) or any(
            not isinstance(v, str) or v not in choices for v in values
        ):
            raise ValueError("aakr_policy." + old + ": expected a list from " + str(choices))
        if values:
            if isinstance(requested.get(new), list) and requested[new] != values:
                raise ValueError("Conflicting AAKR selections: " + new)
            requested[new] = values
    extra = set(requested) - set(DEFAULTS)
    if extra:
        raise ValueError("Unknown aakr_policy keys: " + str(sorted(extra)))
    o = {**deepcopy(DEFAULTS), **requested}
    for key, choices in (
        ("spread_mode", ("statistical", "local")),
        ("memory_selection", ("diverse", "representative")),
    ):
        values = o[key]
        if isinstance(values, list):
            if (
                not allow_grid
                or not values
                or any(not isinstance(v, str) or v not in choices for v in values)
            ):
                raise ValueError(
                    "aakr_policy."
                    + key
                    + ": choose a scalar or a nonempty experiment list from "
                    + str(choices)
                )
            o[key] = list(dict.fromkeys(values))
        elif not isinstance(values, str) or values not in choices:
            raise ValueError("aakr_policy." + key + ": choose from " + str(choices))
    for key in ("enabled", "regime_gate", "operating_counts", "stable_context"):
        if not isinstance(o[key], bool):
            raise ValueError("aakr_policy." + key + " must be bool")
    if (
        any(isinstance(o[k], list) for k in ("spread_mode", "memory_selection"))
        and not o["enabled"]
    ):
        raise ValueError("AAKR experiment selections require aakr_policy.enabled=True")
    if o["bandwidth"] not in ("fixed", "auto", "adaptive"):
        raise ValueError("aakr_policy.bandwidth: fixed, auto or adaptive")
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
        "memory_coverage_cap",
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
    seed = o["memory_seed"]
    if (
        isinstance(seed, bool)
        or not isinstance(seed, Real)
        or not np.isfinite(seed)
        or seed < 0
        or int(seed) != seed
    ):
        raise ValueError("aakr_policy.memory_seed must be a nonnegative integer")
    o["memory_seed"] = int(seed)
    for key in (
        "h",
        "penalty_threshold",
        "penalty_power",
        "adaptive_min",
        "adaptive_max",
        "memory_block_hours",
    ):
        v = o[key]
        if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v <= 0:
            raise ValueError("aakr_policy." + key + " must be positive")
    for key in ("tuning_gap_hours", "season_weight", "categorical_weight", "spread_floor_fraction"):
        v = o[key]
        if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v < 0:
            raise ValueError("aakr_policy." + key + " must be nonnegative")
    for key in (
        "recent_fraction",
        "support_quantile",
        "max_penalty_fraction",
        "memory_coverage_fraction",
    ):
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
