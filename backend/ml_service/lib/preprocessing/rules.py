"""Validation and loading of per-sensor preparation policies."""

import json
from pathlib import Path

import numpy as np


def read_rules(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Sensor rules not found: {p.resolve()}")
    rules = json.loads(p.read_text(encoding="utf-8"))
    allowed = {
        "kind",
        "mask_frozen",
        "mask_spikes",
        "window_hours",
        "frozen_hours",
        "spike_factor",
        "min",
        "max",
        "group",
        "scale_floor",
        "resolution",
    }
    if (
        not isinstance(rules, dict)
        or not isinstance(rules.get("defaults", {}), dict)
        or (not isinstance(rules.get("sensors", {}), dict))
    ):
        raise ValueError("Sensor rules require defaults/sensors dictionaries")
    for name, rule in [("defaults", rules.get("defaults", {}))] + list(
        rules.get("sensors", {}).items()
    ):
        if not isinstance(rule, dict) or set(rule) - allowed:
            raise ValueError("Unknown/invalid sensor rules for " + str(name))
        if rule.get("kind", "unreviewed") not in ("unreviewed", "continuous", "discrete", "rare"):
            raise ValueError("Invalid sensor kind: " + str(name))
        if "group" in rule and (not isinstance(rule["group"], str)):
            raise ValueError("Sensor group must be a string: " + str(name))
        for key in ("mask_frozen", "mask_spikes"):
            if key in rule and (not isinstance(rule[key], bool)):
                raise ValueError(key + " must be True or False: " + str(name))
        for key in (
            "window_hours",
            "frozen_hours",
            "spike_factor",
            "scale_floor",
            "resolution",
            "min",
            "max",
        ):
            if key not in rule:
                continue
            value = rule[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or (not np.isfinite(value))
            ):
                raise ValueError("Invalid " + key + ": " + str(name))
            if key in ("window_hours", "frozen_hours", "spike_factor") and value <= 0:
                raise ValueError(key + " must be positive: " + str(name))
            if key in ("scale_floor", "resolution") and value < 0:
                raise ValueError(key + " must be nonnegative: " + str(name))
        if "min" in rule and "max" in rule and (rule["min"] > rule["max"]):
            raise ValueError("min exceeds max: " + str(name))
    for name, rule in rules.get("sensors", {}).items():
        effective = {**rules.get("defaults", {}), **rule}
        if "min" in effective and "max" in effective and (effective["min"] > effective["max"]):
            raise ValueError("Effective min exceeds max: " + str(name))
    return rules
