"""Display references and preserve the model's separate state/current check."""

from collections import Counter

import pandas as pd

REFERENCE_HOURS = 168


def state_value(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip() or None


def frequent_state(values):
    """Require enough comparable hours and a clearly dominant state."""
    counts = Counter(value for raw in values if (value := state_value(raw)) is not None)
    total = sum(counts.values())
    if total < 12:
        return None
    label, count = counts.most_common(1)[0]
    return label if count / total >= 0.6 else None


def historical_reference(evaluation, column):
    if (
        getattr(getattr(evaluation, "lm", None), "inference_paused", False)
        or not hasattr(evaluation, "hist")
        or column not in evaluation.hist
    ):
        return None
    at = evaluation.at
    start = at - pd.Timedelta(hours=REFERENCE_HOURS)
    values = evaluation.hist[column].loc[start : at - pd.Timedelta(1, unit="ns")]
    modes = evaluation.mode.reindex(values.index)
    return frequent_state(values.loc[modes.eq(evaluation.mode_now)])


def current_state_checks(result, at):
    checks = getattr(result, "state_checks", None)
    if not isinstance(checks, pd.DataFrame) or checks.empty:
        return {}
    if not {"time", "state_sensor", "current_sensor", "status", "alert"}.issubset(checks.columns):
        return {}
    rows = checks.loc[pd.to_datetime(checks["time"]).eq(at)]
    selected = {}
    order = {
        "alert": 5,
        "mismatch": 4,
        "consistent": 3,
        "transition_grace": 2,
        "unknown_state_or_current": 1,
    }
    for row in rows.itertuples(index=False):
        status = "alert" if pd.notna(row.alert) and row.alert else str(row.status)
        previous = selected.get(row.state_sensor)
        if previous is None or order.get(status, 0) > order.get(previous["status"], 0):
            selected[row.state_sensor] = dict(status=status, currentSensor=str(row.current_sensor))
    return selected
