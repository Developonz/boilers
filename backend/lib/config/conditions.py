"""Settings for independent checks of operating inputs and mechanism states."""

from copy import deepcopy
from numbers import Real

import numpy as np

DEFAULTS = dict(
    enabled=True,
    inputs="auto",
    state_checks=True,
    state_pairs={},
    state_min_agreement=0.95,
    state_grace_hours=2.0,
    state_persist_hours=3.0,
)


def options(value=None):
    if value is not None and not isinstance(value, dict):
        raise ValueError("condition_monitor must be a dictionary")
    if set(value or {}) - set(DEFAULTS):
        raise ValueError(
            "Unknown condition_monitor keys: " + str(sorted(set(value) - set(DEFAULTS)))
        )
    o = {**deepcopy(DEFAULTS), **deepcopy(value or {})}
    for key in ("enabled", "state_checks"):
        if not isinstance(o[key], bool):
            raise ValueError("condition_monitor." + key + " must be bool")
    if o["inputs"] != "auto" and (
        not isinstance(o["inputs"], list)
        or any(not isinstance(c, str) for c in o["inputs"])
        or len(set(o["inputs"])) != len(o["inputs"])
    ):
        raise ValueError(
            "condition_monitor.inputs: auto or a unique list of canonical condition names"
        )
    if not isinstance(o["state_pairs"], dict):
        raise ValueError("condition_monitor.state_pairs: dictionaries by unit")
    for unit, pairs in o["state_pairs"].items():
        if not isinstance(unit, str) or not isinstance(pairs, list):
            raise ValueError("condition_monitor.state_pairs: unit -> list of {state, current}")
        for pair in pairs:
            if (
                not isinstance(pair, dict)
                or set(pair) != {"state", "current"}
                or not all(isinstance(v, str) for v in pair.values())
            ):
                raise ValueError("state_pairs entries require state and current names")
    for key in ("state_min_agreement", "state_grace_hours", "state_persist_hours"):
        v = o[key]
        if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v < 0:
            raise ValueError("condition_monitor." + key + " must be finite and nonnegative")
    if not 0.5 < o["state_min_agreement"] <= 1 or o["state_persist_hours"] <= 0:
        raise ValueError("State agreement must be in (0.5, 1], persistence must be positive")
    return o
