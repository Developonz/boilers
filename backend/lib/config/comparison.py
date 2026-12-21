"""One chronological lifecycle; legacy fast/refit settings are intentionally absent."""

from copy import deepcopy
from pathlib import Path

import pandas as pd


def comparison_options(overrides=None):
    """Sources and calendar for the optional journal comparison in notebook 02."""
    defaults = dict(
        old_root="opc_wide",
        new_root="opc_wide_new",
        old_paths={},
        new_paths={},
        output="runs/journal_comparison",
        start="2025-07-01",
        first_test="2025-10-01",
        stop=None,
    )
    extra = set(overrides or {}) - set(defaults)
    if extra:
        raise ValueError("Неизвестные параметры COMPARISON: " + str(sorted(extra)))
    result = {**deepcopy(defaults), **deepcopy(overrides or {})}
    for key in ("old_root", "new_root", "output"):
        if not isinstance(result[key], (str, Path)) or not str(result[key]).strip():
            raise ValueError("COMPARISON." + key + ": укажите папку")
        result[key] = str(result[key])
    for key in ("old_paths", "new_paths"):
        if not isinstance(result[key], dict):
            raise ValueError("COMPARISON." + key + ": нужен словарь котёл → файл")
    first = pd.Timestamp(result["first_test"])
    if pd.isna(first) or first.tz is not None or first != first.to_period("M").to_timestamp():
        raise ValueError("COMPARISON.first_test: первое число месяца без часового пояса")
    for key in ("start", "stop"):
        if result[key] is None:
            continue
        stamp = pd.Timestamp(result[key])
        if pd.isna(stamp) or stamp.tz is not None:
            raise ValueError("COMPARISON." + key + ": нужна локальная дата")
        if (key == "start" and stamp >= first) or (key == "stop" and stamp <= first):
            raise ValueError("COMPARISON: start < first_test < stop")
    return result
