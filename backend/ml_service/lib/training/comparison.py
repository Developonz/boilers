"""Compare identical operating hours and bootstrap independent events/time blocks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..alarms.scoring import evaluate
from ..research.experiments import event_bootstrap


def _weekly_rate_interval(blocks, step_h, seed):
    if len(blocks) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    positions = rng.integers(0, len(blocks), (300, len(blocks)))
    notices = blocks.notification.to_numpy(float)[positions].sum(axis=1)
    hours = blocks.valid.to_numpy(float)[positions].sum(axis=1) * step_h
    rates = notices * 720 / hours
    return (float(np.quantile(rates, 0.025)), float(np.quantile(rates, 0.975)))


def common_comparison(root, contexts, cfg):
    root = Path(root)
    families = {}
    allowed = None
    if (root / "status.csv").exists():
        status = pd.read_csv(root / "status.csv")
        allowed = set(
            zip(
                status.loc[status.status.eq("complete"), "experiment"],
                status.loc[status.status.eq("complete"), "unit"],
            )
        )
    for p in sorted((root / "experiments").glob("*/experiment.json")):
        spec = json.loads(p.read_text(encoding="utf-8"))
        for unit in spec["recipients"]:
            if unit not in contexts or (
                allowed is not None and (p.parent.name, unit) not in allowed
            ):
                continue
            directory = p.parent / unit
            if not directory.exists():
                continue
            for b in cfg["alarm_budgets"]:
                for path in directory.glob("*__" + str(b) + ".parquet"):
                    family = (
                        spec["group"],
                        spec["scenario"],
                        "+".join(spec["sources"]),
                        unit,
                        path.stem.rsplit("__", 1)[0],
                        b,
                    )
                    families.setdefault(family, []).append((p.parent.name, path, b))
    rows = []
    for family, items in families.items():
        frames = {str(p): pd.read_parquet(p) for _, p, _ in items}
        masks = {key: d.score.notna() & np.isfinite(d.ratio) for key, d in frames.items()}
        shared = pd.concat(masks, axis=1).fillna(False).all(axis=1)
        for name, path, b in items:
            d = frames[str(path)].copy()
            d.loc[~shared.reindex(d.index).fillna(False), "score"] = np.nan
            summary, events = evaluate(
                d, contexts[family[3]]["events"], cfg, start=cfg["first_test"]
            )
            ci = event_bootstrap(events)
            valid = (
                d.score.notna()
                & np.isfinite(d.ratio)
                & (d.index >= pd.Timestamp(cfg["first_test"]))
            )
            hourly = pd.DataFrame(
                dict(notification=d.notification.where(valid), valid=valid.astype(int))
            )
            blocks = hourly.resample("7D").agg(dict(notification="sum", valid="sum"))
            blocks = blocks.loc[blocks.valid.gt(0)]
            step_h = float(pd.Timedelta(cfg["step"]) / pd.Timedelta("1h"))
            low, high = _weekly_rate_interval(blocks, step_h, cfg["seed"])
            rows.append(
                dict(
                    group=family[0],
                    scenario=family[1],
                    sources=family[2],
                    unit=family[3],
                    experiment=name,
                    view=path.stem.rsplit("__", 1)[0],
                    budget=b,
                    **summary,
                    **{k: v for k, v in ci.items() if k != "events"},
                    weekly_notification_rate_low=low,
                    weekly_notification_rate_high=high,
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(root / "comparison_common_hours.csv", index=False, encoding="utf-8-sig")
    return result
