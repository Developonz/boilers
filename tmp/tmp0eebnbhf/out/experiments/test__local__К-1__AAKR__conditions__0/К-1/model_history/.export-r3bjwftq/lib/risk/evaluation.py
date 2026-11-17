"""Per-unit classifier evaluation, shared by notebooks and experiment execution."""

import hashlib

import numpy as np
import pandas as pd

from .alarms import direct_alarm_evaluate, direct_event_report
from .metrics import direct_metrics
from .thresholds import direct_thresholds


def direct_report_summary(package, contexts, model_name="model"):
    rules, _ = direct_thresholds(package)
    rows = []
    predictions = package["predictions"]
    for unit in predictions.index.get_level_values("unit").unique():
        same = predictions.index.get_level_values("unit") == unit
        part = predictions.loc[same]
        known = part.evaluation_eligible
        test = part.loc[known]
        if test.empty:
            rows.append(dict(model=model_name, unit=unit, decision="no_evaluable_test", rows=0))
            continue
        for key, rule in rules.items():
            if rule.get("available", True) is False:
                rows.append(
                    dict(
                        model=model_name,
                        unit=unit,
                        decision=key,
                        rows=0,
                        threshold_status=rule["status"],
                        excluded_threshold_rows=len(test),
                    )
                )
                continue
            threshold = rule["threshold"]
            decision = None
            if rule.get("category") == "alarm_policy":
                event_metrics, stream, _ = direct_alarm_evaluate(
                    part,
                    {unit: contexts[unit]} if unit in contexts else {},
                    package["options"],
                    threshold,
                    package.get("alarm_step", "1h"),
                    start=package["available_at"],
                    end=package["options"].get("test_end"),
                )
                decision = stream.loc[test.index, "alarm_active"].to_numpy()
            else:
                events = direct_event_report(
                    package, {unit: contexts[unit]} if unit in contexts else {}, threshold
                )
                event_metrics = dict(
                    events=len(events),
                    detected_events=int(events.detected.sum()) if len(events) else 0,
                    event_recall=float(events.detected.mean()) if len(events) else None,
                    unscored_events=int(events.scored_points.eq(0).sum()) if len(events) else 0,
                    median_lead_hours=float(events.lead_hours.median())
                    if len(events) and events.lead_hours.notna().any()
                    else None,
                )
            rows.append(
                dict(
                    model=model_name,
                    unit=unit,
                    decision=key,
                    threshold_status=rule["status"],
                    **direct_metrics(test.label, test.score, threshold, decision),
                    **event_metrics,
                )
            )
        unit_seed = int(hashlib.sha256(str(unit).encode()).hexdigest()[:8], 16)
        for label, values in [
            (
                "random_uniform_guess",
                np.random.default_rng(int(package["options"]["seed"]) + unit_seed).random(
                    len(test)
                ),
            ),
            ("constant_train_prevalence", np.full(len(test), package["train_prevalence"])),
            ("always_alarm", np.ones(len(test))),
        ]:
            rows.append(
                dict(
                    model=model_name,
                    unit=unit,
                    decision=label,
                    **direct_metrics(test.label, values, 0.5),
                )
            )
    return pd.DataFrame(rows)
