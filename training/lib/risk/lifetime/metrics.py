"""Time errors and censoring-aware probability scores on every recipient."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    median_absolute_error,
    roc_auc_score,
)

from .dataset import cohort_weights


class CensorDistribution:
    """Training-only weighted Kaplan–Meier for loss to observation."""

    def __init__(self, meta):
        self.times, self.before, self.after = [], [], []
        w = cohort_weights(meta)
        d = meta.duration_hours.to_numpy(float)
        survival = 1.0
        for t in np.unique(d):
            self.times.append(t)
            self.before.append(survival)
            risk = w[d >= t].sum()
            survival *= 1 - w[(d == t) & meta.outcome.eq(0).to_numpy()].sum() / risk
            self.after.append(max(0.0, survival))

    def probability(self, times, left=False):
        positions = np.searchsorted(self.times, times, side="left" if left else "right") - 1
        return np.r_[1.0, self.after][positions + 1]


def evaluate(predictions, meta, training, horizons, unit="ALL", phase="test", sample="all"):
    p, m = predictions, meta
    if sample == "first_alarm":
        take = m.first_alarm.eq(True)
        p, m = p.loc[take], m.loc[take]
    row = dict(
        unit=unit,
        partition=phase,
        sample=sample,
        rows=len(m),
        cycles=m.cohort.nunique(),
        failure_events=m.loc[m.outcome.eq(1), "event_id"].nunique(),
        competing_stop_events=m.loc[m.outcome.eq(2), "event_id"].nunique(),
        censored_rows=int(m.outcome.eq(0).sum()),
        status="evaluated" if len(m) else "no_landmarks",
    )
    if m.empty:
        return row
    failure = m.outcome.eq(1)
    conditional = failure & p.conditional_hours.notna()
    if conditional.any():
        row["conditional_mae_hours"] = mean_absolute_error(
            m.loc[conditional, "duration_hours"],
            p.loc[conditional, "conditional_hours"],
            sample_weight=cohort_weights(m.loc[conditional]),
        )
    finite = failure & p.predicted_hours.notna()
    row["failure_time_estimate_fraction"] = (
        float(p.loc[failure, "predicted_hours"].notna().mean()) if failure.any() else np.nan
    )
    if finite.any():
        actual, estimate = m.loc[finite, "duration_hours"], p.loc[finite, "predicted_hours"]
        weight = cohort_weights(m.loc[finite])
        error = estimate - actual
        row.update(
            mae_hours=mean_absolute_error(actual, estimate, sample_weight=weight),
            median_absolute_error_hours=median_absolute_error(
                actual, estimate, sample_weight=weight
            ),
            bias_hours=float(np.average(error, weights=weight)),
            overestimate_24h_fraction=float(np.average(error > 24, weights=weight)),
            evaluated_failure_rows=int(finite.sum()),
        )
        for tolerance in (12, 24, 48, 72):
            row[f"within_{tolerance}h"] = float(
                np.average(error.abs() <= tolerance, weights=weight)
            )
        interval = finite & p.lower_hours.notna() & p.upper_hours.notna()
        row["finite_interval_fraction"] = float(interval[finite].mean())
        if interval.any():
            weights = cohort_weights(m.loc[interval])
            hit = m.duration_hours.between(p.lower_hours, p.upper_hours)
            row["interval_80_coverage"] = float(np.average(hit[interval], weights=weights))
            row["interval_width_hours"] = float(
                np.average((p.upper_hours - p.lower_hours)[interval], weights=weights)
            )
    censor = CensorDistribution(training)
    base_weights = cohort_weights(m)
    for h in horizons:
        d = m.duration_hours.to_numpy(float)
        observed = (d <= h) & m.outcome.gt(0).to_numpy()
        survived = d > h
        # At exactly h a censored observation is known to be event-free through h.
        survived |= (d == h) & m.outcome.eq(0).to_numpy()
        eligible = observed | survived
        g_event = censor.probability(d, left=True)
        g_horizon = float(censor.probability(h, left=True))
        g = np.where(observed, g_event, g_horizon)
        eligible &= g >= 0.05
        score = p[f"risk_{h}h"].to_numpy(float)
        eligible &= np.isfinite(score)
        row[f"risk_{h}h_rows"] = int(eligible.sum())
        row[f"risk_{h}h_status"] = (
            "evaluated" if eligible.any() and g_horizon >= 0.05 else "insufficient_followup_support"
        )
        if not eligible.any() or g_horizon < 0.05:
            continue
        y = (observed & m.outcome.eq(1).to_numpy()).astype(int)
        weights = base_weights[eligible] / g[eligible]
        row[f"brier_{h}h"] = float(
            np.sum(weights * (score[eligible] - y[eligible]) ** 2) / base_weights.sum()
        )
        row[f"random_ap_{h}h"] = float(np.average(y[eligible], weights=weights))
        if len(np.unique(y[eligible])) == 2:
            row[f"ap_{h}h"] = average_precision_score(
                y[eligible], score[eligible], sample_weight=weights
            )
            row[f"roc_auc_{h}h"] = roc_auc_score(
                y[eligible], score[eligible], sample_weight=weights
            )
        negative = eligible & (y == 0)
        if negative.any():
            row[f"false_imminent_{h}h"] = float(
                np.average(score[negative] >= 0.5, weights=base_weights[negative])
            )
    # Descriptive cause-specific Harrell C, one first landmark per independent cycle.
    first = m.groupby("cohort", sort=False).head(1).index
    mm, pp = m.loc[first], p.loc[first]
    risk = pp.probability_within_horizon.to_numpy(float)
    d = mm.duration_hours.to_numpy(float)
    numerator, denominator = 0.0, 0
    for i in np.flatnonzero(mm.outcome.eq(1)):
        comparable = d > d[i]
        numerator += np.sum(risk[i] > risk[comparable]) + 0.5 * np.sum(risk[i] == risk[comparable])
        denominator += int(comparable.sum())
    row["cause_specific_cindex"] = numerator / denominator if denominator else np.nan
    return row


def report_metrics(p, meta, training, units, horizons, phase):
    rows = []
    for unit in [*units, "ALL"]:
        take = (
            (meta.index.get_level_values("unit") == unit)
            if unit != "ALL"
            else np.ones(len(meta), dtype=bool)
        )
        for sample in ("all", "first_alarm"):
            rows.append(
                evaluate(p.loc[take], meta.loc[take], training, horizons, unit, phase, sample)
            )
    return pd.DataFrame(rows)
