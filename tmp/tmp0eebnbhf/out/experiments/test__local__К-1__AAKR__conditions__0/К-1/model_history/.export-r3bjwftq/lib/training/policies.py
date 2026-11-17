"""State reuse and evaluation periods independent of the scheduler."""

import pandas as pd

from ..alarms.scoring import evaluate
from ..alarms.thresholds import signature as threshold_signature


def reuse_global_thresholds(state, cfg):
    """Dropping extra policies does not require fitting an existing global one."""
    if "journal_comparison" not in cfg and "detector_policy" not in cfg:
        return None
    from ..alarms.thresholds import options, split_view

    old_cfg = getattr(state["model"], "cfg", {})
    old, new = (options(old_cfg), options(cfg))
    if new["methods"] != ["global"] or state.get(
        "threshold_policy_signature"
    ) != threshold_signature(old_cfg):
        return None
    if {k: v for k, v in old.items() if k != "methods"} != {
        k: v for k, v in new.items() if k != "methods"
    }:
        return None

    def keep(snapshot):
        return {
            **snapshot,
            "thresholds": {
                unit: {
                    name: value for name, value in views.items() if split_view(name)[0] == "global"
                }
                for unit, views in snapshot["thresholds"].items()
            },
            "adaptive_thresholds": {},
            "threshold_policy_signature": threshold_signature(cfg),
        }

    result = keep(state)
    if state.get("frozen") is not None:
        result["frozen"] = keep(state["frozen"])
    return result


def period_metrics(timeline, events, cfg, first, experiment, unit, view, budget, policy):
    rows = []
    last = timeline.index[-1] + pd.Timedelta(cfg["step"])
    for months in (1, 3, 6, None):
        end = min(last, first + pd.DateOffset(months=months)) if months else last
        if end <= first:
            continue
        summary, _ = evaluate(timeline, events, cfg, start=first, end=end)
        rows.append(
            dict(
                experiment=experiment,
                unit=unit,
                view=view,
                budget=budget,
                policy=policy,
                period_months=months if months else "all",
                period_start=str(first),
                period_end=str(end),
                **summary,
            )
        )
    return rows
