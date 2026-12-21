"""Calibrate global alarms on reserved plant observations, without using test labels."""

import numpy as np
import pandas as pd

from .scoring import _alarm_runs


def green_scale(errors, labels, original, policy):
    """Preserve the original scale where the individual sensor has no green support."""
    green = errors.where(labels.reindex_like(errors).eq(0)).replace(
        [np.inf, -np.inf], np.nan
    )
    counts = green.count()
    q = green.abs().quantile(policy["green_quantile"])
    usable = counts.ge(policy["min_green_rows"]) & q.gt(1e-9)
    scale = original.copy()
    chosen = scale.index.intersection(q.index[usable])
    scale.loc[chosen] = q.loc[chosen]
    diagnostics = [
        {
            "sensor": s,
            "green_rows": int(counts.get(s, 0)),
            "scale_source": "green" if s in chosen else "baseline",
            "scale": float(scale[s]),
        }
        for s in scale.index
    ]
    return scale, diagnostics


def thresholds(score, level, cfg, policy, method):
    """Evaluate persistence and notification merging on the unbroken held-out timeline."""
    values = score.to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(values)
    colors = level.reindex(score.index).fillna(-1).to_numpy()
    green = valid & (colors == 0)
    red = valid & (colors == 2)
    step = pd.Timedelta(cfg["step"])
    hours = float(green.sum() * step / pd.Timedelta("1h"))
    times = score.index.as_unit("ns").asi8
    contiguous = np.r_[False, np.diff(times) == step.value]
    starts = np.flatnonzero(red & (~np.r_[False, red[:-1]] | ~contiguous))
    ends = (
        np.flatnonzero(red & (~np.r_[red[1:], False] | ~np.r_[contiguous[1:], False]))
        + 1
    )
    info = {
        "hours": hours,
        "green_rows": int(green.sum()),
        "yellow_rows": int((valid & (colors == 1)).sum()),
        "red_episodes": len(starts),
        "requested": method,
    }
    if green.sum() < max(policy["min_green_rows"], cfg["calibration_rows"]):
        return None, info
    optimize = method == "zone_optimized" and len(starts) >= policy["min_red_episodes"]
    quantile = np.quantile(values[green], policy["green_quantile"])
    grid = np.quantile(values[green], np.linspace(0, 1, 101))
    if optimize:
        grid = np.r_[grid, np.quantile(values[red], np.linspace(0, 1, 51))]
    else:
        grid = grid[grid >= quantile]
    candidates = np.unique(np.maximum(1e-9, np.r_[grid, quantile]))
    required = max(1, int(np.ceil(pd.Timedelta(hours=cfg["persist_hours"]) / step)))
    merge = pd.Timedelta(hours=cfg["merge_hours"]).value
    best = {}
    for value in candidates:
        _, stop, confirmed, notify = _alarm_runs(
            values / value, times, contiguous, required, step.value, merge
        )
        active = np.zeros(len(score) + 1, dtype=int)
        np.add.at(active, confirmed, 1)
        np.add.at(active, stop, -1)
        active = active.cumsum()[:-1] > 0
        fraction = float(active[green].mean())
        if fraction > min(cfg["max_background_fraction"], policy["max_green_fraction"]):
            continue
        rate = float(green[confirmed[notify]].sum() * 720 / hours)
        # Already active at onset counts as zero delay, just as in the paired report.
        positions = np.r_[np.flatnonzero(active), len(score)]
        first = positions[np.searchsorted(positions, starts)]
        caught = first < ends
        delay = (
            float((first[caught] - starts[caught]).mean() * step / pd.Timedelta("1h"))
            if caught.any()
            else None
        )
        rank = (
            (-int(caught.sum()), delay or 0.0, fraction, rate, value)
            if optimize
            else (value,)
        )
        for budget in cfg["alarm_budgets"]:
            key = str(budget)
            if rate <= budget and (key not in best or rank < best[key][0]):
                best[key] = (
                    rank,
                    {
                        **info,
                        "threshold": float(value),
                        "alarm_fraction": fraction,
                        "alarm_rate": rate,
                        "detected_red": int(caught.sum()),
                        "mean_delay_h": delay,
                        "status": "zone_optimized" if optimize else "green_only",
                        "fallback": "few_red_episodes"
                        if method == "zone_optimized" and not optimize
                        else "",
                    },
                )
        if not optimize and len(best) == len(cfg["alarm_budgets"]):
            break
    return {k: v[1] for k, v in best.items()}, info
