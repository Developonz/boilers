"""Categorical mechanism states checked against independent motor currents."""

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..preprocessing.encoding import categorical_values


def mechanism(name):
    match = re.search(
        r"\b(дв|дс|дрг|вгд|мв|ммт|псу|кор|ос|мф|мн|мо)[\s-]*(?:#|\d+)?\s*([а-яa-z]|\d+)\b",
        name.lower(),
    )
    return tuple(match.groups()) if match else None


def unit_times(index, unit):
    if isinstance(index, pd.MultiIndex):
        return pd.DatetimeIndex(
            index[index.get_level_values("unit") == unit].get_level_values("time")
        )
    return pd.DatetimeIndex(index)


@dataclass
class StateConsistencyMonitor:
    rules: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)
    grace_hours: float = 2.0
    persist_hours: float = 3.0
    step: str = "1h"

    @classmethod
    def fit(cls, contexts, units, train_index, calibration_index, cfg, previous=None):
        o = cfg["condition_monitor"]
        result = cls(
            grace_hours=o["state_grace_hours"],
            persist_hours=o["state_persist_hours"],
            step=cfg["step"],
        )
        old = {
            (r["unit"], r["state"], r["current"]): r for r in (previous.rules if previous else [])
        }
        for unit in units:
            c = contexts[unit]
            pairs = o["state_pairs"].get(unit)
            if pairs is None:
                pairs = []
                for state, role in c["roles"].items():
                    if role != "state":
                        continue
                    key = mechanism(state)
                    candidates = [
                        s
                        for s, r in c["roles"].items()
                        if r == "condition"
                        and re.search(r"\bток\b", s)
                        and "управлен" not in s
                        and key is not None
                        and mechanism(s) == key
                    ]
                    if len(candidates) == 1:
                        pairs.append(dict(state=state, current=candidates[0]))
                    else:
                        result.diagnostics.append(
                            dict(
                                unit=unit,
                                state=state,
                                status="no_unique_current",
                                candidates=candidates,
                            )
                        )
            for pair in pairs:
                state, current = pair["state"], pair["current"]
                if c["roles"].get(state) != "state" or c["roles"].get(current) != "condition":
                    raise ValueError(f"Invalid state/current roles: {unit} {pair}")
                train = c["cleaned"].reindex(unit_times(train_index, unit))
                x = pd.to_numeric(train[current], errors="coerce").replace(
                    [np.inf, -np.inf], np.nan
                )
                positive = x[x > 0]
                prior = old.get((unit, state, current))
                manual = cfg["regime_policy"]["current_thresholds"]
                if any(isinstance(v, dict) for v in manual.values()):
                    manual = manual.get(unit, {})
                threshold = prior["threshold"] if prior else manual.get(current)
                if threshold is None and len(positive) >= cfg["min_sensor_rows"]:
                    threshold = float(
                        positive.quantile(0.75) * cfg["regime_policy"]["current_fraction"]
                    )
                if threshold is None:
                    result.diagnostics.append(
                        dict(
                            unit=unit,
                            state=state,
                            current=current,
                            status="insufficient_current_reference",
                        )
                    )
                    continue
                labels = categorical_values(train[state])
                valid = x.notna() & labels.ne("__MISSING__")
                mapping = {}
                for label in sorted(labels[valid].unique()):
                    values = x[valid & labels.eq(label)]
                    if len(values) < cfg["min_sensor_rows"]:
                        continue
                    rate = float(values.gt(threshold).mean())
                    if rate >= o["state_min_agreement"] or rate <= 1 - o["state_min_agreement"]:
                        mapping[label] = int(rate >= 0.5)
                rule = dict(
                    unit=unit,
                    state=state,
                    current=current,
                    threshold=float(threshold),
                    mapping=mapping,
                    status="insufficient_calibration",
                    training_rows=int(valid.sum()),
                )
                check = result._frame(c, rule)
                cal = check.loc[
                    check.time.isin(unit_times(calibration_index, unit)) & check.comparable
                ]
                rule["calibration_rows"] = len(cal)
                rule["calibration_mismatch_fraction"] = (
                    float(cal.mismatch.mean()) if len(cal) else None
                )
                if len(cal) >= cfg["min_sensor_rows"]:
                    rule["status"] = (
                        "ready"
                        if cal.mismatch.mean() <= 1 - o["state_min_agreement"] + 1e-12
                        else "unreliable_state_current_relation"
                    )
                result.rules.append(rule)
        return result

    def _frame(self, context, rule):
        data = context["cleaned"]
        ix = data.index
        state = categorical_values(data[rule["state"]])
        current = pd.to_numeric(data[rule["current"]], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        expected = state.map(rule["mapping"])
        active = current.gt(rule["threshold"]).astype(float).where(current.notna())
        changed = state.ne(state.shift()) | ix.to_series().diff().ne(pd.Timedelta(self.step))
        last = ix.to_series().where(changed).ffill()
        settled = (ix.to_series() - last).dt.total_seconds().div(3600).ge(self.grace_hours)
        comparable = expected.notna() & active.notna() & settled & context["eligible"]
        mismatch = expected.ne(active) & comparable
        groups = (~mismatch | ix.to_series().diff().ne(pd.Timedelta(self.step))).cumsum()
        duration = (
            mismatch.astype(int).groupby(groups).cumsum()
            * pd.Timedelta(self.step)
            / pd.Timedelta("1h")
        )
        ready = rule.get("status") == "ready"
        status = pd.Series("unknown_state_or_current", index=ix)
        status.loc[~settled] = "transition_grace"
        status.loc[comparable] = "consistent" if ready else rule.get("status", "uncalibrated")
        status.loc[comparable & mismatch & ready] = "mismatch"
        return pd.DataFrame(
            dict(
                time=ix,
                unit=context["unit"],
                state_sensor=rule["state"],
                current_sensor=rule["current"],
                observed_state=state.to_numpy(),
                observed_current=current.to_numpy(),
                expected_active=expected.to_numpy(),
                current_active=active.to_numpy(),
                comparable=comparable.to_numpy(),
                mismatch=mismatch.to_numpy(),
                alert=(mismatch & duration.ge(self.persist_hours) & ready).to_numpy(),
                status=status.to_numpy(),
            )
        )

    def evaluate(self, context):
        frames = [
            self._frame(context, rule) for rule in self.rules if rule["unit"] == context["unit"]
        ]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def description(self):
        return dict(
            rules=self.rules,
            diagnostics=self.diagnostics,
            grace_hours=self.grace_hours,
            persist_hours=self.persist_hours,
            step=self.step,
        )
