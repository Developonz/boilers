"""Operating-condition features with a causal history."""

import numpy as np
import pandas as pd

from .encoding import categorical_values


class ConditionFeatureBuilder:
    def __init__(self, step="1h"):
        self.step = step

    def transform(self, frame, roles, regime, unit):
        step = self.step
        cols = [c for c, r in roles.items() if r in ("load", "condition", "state")]
        columns = {c: frame[c] for c in cols}
        columns["unit"] = str(unit)
        columns["since_start_hours"] = regime.since_start_hours.clip(upper=720)
        columns["load_missing"] = regime.load_missing.astype(float)
        n = max(1, int(round(pd.Timedelta("1h") / pd.Timedelta(step))))
        for c, role in roles.items():
            if role in ("condition", "load"):
                columns[c + "::delta_1h"] = pd.to_numeric(frame[c], errors="coerce").diff(n)
        columns["month_sin"] = np.sin(2 * np.pi * frame.index.month / 12)
        columns["month_cos"] = np.cos(2 * np.pi * frame.index.month / 12)
        for c in [c for c, r in roles.items() if r == "state"]:
            value = frame[c].astype(object)
            group = value.ne(value.shift()).cumsum()
            columns[c + "::held_hours"] = (
                value.groupby(group).cumcount() * pd.Timedelta(step) / pd.Timedelta("1h")
            )
            columns[c] = categorical_values(value)
        for c in regime:
            if c.startswith("evidence::") or c in (
                "since_stop_hours",
                "evidence_conflict",
                "regime_status",
                "run_age_known",
                "observed_run_hours",
                "recovering_after_unknown",
            ):
                columns["regime::" + c] = regime[c]
        result = pd.DataFrame(columns, index=frame.index)
        result.attrs["load_column"] = next((c for c, r in roles.items() if r == "load"), None)
        result.attrs["condition_columns"] = [c for c, r in roles.items() if r == "condition"]
        return result


def conditions(frame, roles, regime, unit, step="1h"):
    return ConditionFeatureBuilder(step).transform(frame, roles, regime, unit)
