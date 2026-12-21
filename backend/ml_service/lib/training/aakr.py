"""Persistent, independent normal hours for kernel selection, before calibration."""

import numpy as np
import pandas as pd

from ..models.aakr_policy import options


def reserve_tuning(features, train, cfg, previous=None):
    o = options(cfg.get("aakr_policy"))
    reserved = set(previous.get("reserved_kernel", ())) if previous else set()
    tuning = np.zeros(len(features), bool)
    if not o["enabled"] or o["bandwidth"] == "fixed":
        return train, tuning, reserved
    times = pd.DatetimeIndex(features.index.get_level_values("time"))
    ingested = set(previous.get("ingested", ())) if previous else set()
    fresh = train & ~np.array([key in ingested for key in features.index], dtype=bool)
    unique = times[fresh].unique().sort_values()
    if len(unique) < o["min_tuning_rows"]:
        return train, tuning, reserved
    fitting = None
    # Kernel selection must never consume the entire monthly update. Retain at
    # least half of fresh observations after the embargo, or keep the old h.
    for count in range(min(o["tuning_rows"], len(unique) // 2), o["min_tuning_rows"] - 1, -1):
        first = unique[-count]
        candidate = train & (times < first - pd.Timedelta(hours=o["tuning_gap_hours"]))
        if candidate.sum() >= max(cfg["min_train_rows"], cfg["min_sensor_rows"]) and (
            candidate & fresh
        ).sum() >= max(1, int(np.ceil(fresh.sum() / 2))):
            fitting = candidate
            break
    if fitting is None:
        return train, tuning, reserved
    # Every boiler at a time is held out together; never reuse fitted observations.
    if any(key in ingested for key in features.index[train & (times >= first)]):
        return train, tuning, reserved
    tuning = train & (times >= first)
    protected = train & ~fitting
    reserved.update(features.index[protected].tolist())
    return fitting, tuning, reserved
