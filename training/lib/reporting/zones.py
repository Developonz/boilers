"""Paired evaluation on the same timeline, preserving the original alarm state."""

import numpy as np
import pandas as pd

from ..alarms.scoring import evaluate
from ..config import experiments
from ..training.experiment import experiment_name

COLORS = {-1: "unknown", 0: "green", 1: "yellow", 2: "red"}


def zone_metrics(level, timeline, shared, step):
    """Episodes are defined before intersection. Skip partially observed episodes."""
    active = timeline.active.eq(True)
    for value, zone in COLORS.items():
        in_zone = level.eq(value)
        valid = shared & in_zone
        record = {
            "zone": zone,
            "hours": valid.sum() * step / pd.Timedelta("1h"),
            "active_fraction": active[valid].mean(),
            "notifications": int(timeline.notification[valid].sum()),
        }
        if value in (1, 2):
            starts = in_zone & (
                ~in_zone.shift(fill_value=False)
                | level.index.to_series().diff().ne(step)
            )
            groups = starts.cumsum()[in_zone]
            complete = shared[in_zone].groupby(groups).all()
            onset = level.index.to_series()[starts]
            onset.index = groups[starts[in_zone]]
            first_alarm = (
                level.index.to_series().where(active)[in_zone].groupby(groups).min()
            )
            delays = ((first_alarm - onset) / pd.Timedelta("1h"))[complete]
            record.update(
                episodes=len(complete),
                observed=len(delays),
                detected=int(delays.count()),
                detection_rate=delays.notna().mean(),
                median_delay_h=delays.dropna().median(),
            )
        yield record


def paired_views(frames, context, cfg):
    index = context["frame"].index
    start = pd.Timestamp(cfg["first_test"])
    index = index[index >= start]
    if index.empty:
        raise ValueError("Нет наблюдений в тестовом периоде")
    eligible = context["eligible"].reindex(index)
    data = {b: d.reindex(index) for b, d in frames.items()}
    masks = {
        b: eligible & np.isfinite(d.score) & np.isfinite(d.ratio)
        for b, d in data.items()
    }
    shared = pd.DataFrame(masks).all(axis=1)
    level = context["zones"].max(axis=1).reindex(index).fillna(-1).where(eligible, -1)
    for branch, timeline in data.items():
        timeline["score"] = timeline.score.where(shared)
        for col in ("active", "notification", "load_observed", "background_eligible"):
            if col in timeline:
                timeline[col] = timeline[col].eq(True)
        summary, _ = evaluate(timeline, context["events"], cfg, start=cfg["first_test"])
        summary.update(
            branch=branch,
            available_rows=int(masks[branch].sum()),
            common_rows=int(shared.sum()),
        )
        yield (
            summary,
            list(zone_metrics(level, timeline, shared, pd.Timedelta(cfg["step"]))),
        )


def sensor_metrics(folders, context, cfg):
    predictions = {
        b: pd.read_parquet(folder / "prequential_predictions.parquet")
        for b, folder in folders.items()
    }
    valid = context["eligible"] & (
        context["frame"].index >= pd.Timestamp(cfg["first_test"])
    )
    for sensor in context["zones"]:
        if not all(sensor in p for p in predictions.values()):
            continue
        actual = context["cleaned"][sensor]
        values = pd.DataFrame(
            {b: p[sensor] for b, p in predictions.items()}, index=actual.index
        )
        shared = valid & np.isfinite(actual) & np.isfinite(values).all(axis=1)
        for value, zone in COLORS.items():
            use = shared & context["zones"][sensor].eq(value)
            if use.any():
                errors = values.loc[use].sub(actual[use], axis=0)
                for branch in values:
                    yield {
                        "sensor": sensor,
                        "branch": branch,
                        "zone": zone,
                        "common_rows": int(use.sum()),
                        "mae": errors[branch].abs().mean(),
                        "bias": errors[branch].mean(),
                    }


def compare(root, contexts, cfg, branches, *, report_dir=None):
    completed = {}
    for b in branches:
        status = pd.read_csv(root / b / "status.csv")
        done = status.loc[status.status.eq("complete")]
        completed[b] = set(zip(done.experiment, done.unit))
    rows = {"journal": [], "zones": [], "sensors": [], "skipped": []}
    calibration = []
    for spec in experiments(cfg):
        name = experiment_name(spec)
        for branch in branches:
            if "__" not in branch or not any(
                (name, u) in completed[branch] for u in spec["recipients"]
            ):
                continue
            path = root / branch / "experiments" / name / "calibration_diagnostics.csv"
            if path.is_file() and path.stat().st_size > 5:
                data = pd.read_csv(path)
                if "requested" in data:
                    data = data[data.requested.notna()].copy()
                    data["fallback"] = data.get(
                        "fallback", pd.Series(index=data.index, dtype=str)
                    ).fillna("")
                    data["effective"] = data["status"].where(
                        data.fallback.ne("few_green_rows"), "baseline"
                    )
                    calibration.append(data.assign(branch=branch, experiment=name))
        for unit in spec["recipients"]:
            key = {"experiment": name, "unit": unit}
            missing = [b for b in branches if (name, unit) not in completed[b]]
            if missing:
                rows["skipped"].append(dict(**key, incomplete=",".join(missing)))
                continue
            folders = {b: root / b / "experiments" / name / unit for b in branches}
            context = contexts[unit]
            rows["sensors"].extend(
                {**key, **r} for r in sensor_metrics(folders, context, cfg)
            )
            for budget in cfg["alarm_budgets"]:
                for path in sorted(folders["baseline"].glob(f"*__{budget}.parquet")):
                    frames = {
                        b: pd.read_parquet(folder / path.name)
                        for b, folder in folders.items()
                    }
                    view = dict(**key, view=path.stem.rsplit("__", 1)[0], budget=budget)
                    for summary, metrics in paired_views(frames, context, cfg):
                        rows["journal"].append({**view, **summary})
                        rows["zones"].extend(
                            dict(**view, branch=summary["branch"], **r) for r in metrics
                        )
    tables = {k: pd.DataFrame(v) for k, v in rows.items()}
    tables["calibration"] = (
        pd.concat(calibration, ignore_index=True) if calibration else pd.DataFrame()
    )
    report_dir = root if report_dir is None else report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if "branch" in table:
            table["selection"] = table.branch.str.split("__").str[0]
            table["calibration"] = table.branch.str.partition("__")[2].replace(
                "", "baseline"
            )
        table.to_csv(report_dir / f"comparison_{name}.csv", index=False, encoding="utf-8-sig")
    if tables["journal"].empty or not tables["journal"].common_rows.any():
        raise ValueError(f"Нет общих прогнозов. Проверьте status.csv в ветках {root}")
    return tables


def show_comparison(tables, budget, views):
    from IPython.display import display

    if not tables["skipped"].empty:
        print("Неполные наборы вариантов исключены из сравнения")
        display(tables["skipped"])
    details = tables["calibration"]
    if not details.empty:
        print("Фактический способ калибровки по месячным срезам и видам тревог")
        display(
            details[details.budget.eq(budget)]
            .groupby(["selection", "calibration", "effective", "fallback"])
            .size()
            .rename("число порогов")
            .to_frame()
        )
    selected = [view.replace(":", "_") for view in views]
    for title, name, metrics in (
        (
            "По зонам",
            "zones",
            [
                "hours",
                "active_fraction",
                "observed",
                "detection_rate",
                "median_delay_h",
            ],
        ),
        (
            "По журналу",
            "journal",
            [
                "available_rows",
                "common_rows",
                "recall_observed",
                "alarms_per_720h",
                "lead_hours",
            ],
        ),
    ):
        data = tables[name]
        subset = data[data.budget.eq(budget) & data.view.isin(selected)]
        if subset.empty:
            subset = data
        keys = ["unit", "experiment", "view", "budget"]
        if name == "zones":
            keys.append("zone")
        print(title)
        display(
            subset.set_index(keys + ["selection", "calibration"])[metrics]
            .sort_index()
            .round(3)
        )
    print("Ошибка по датчикам на общих часах в единицах датчика")
    display(tables["sensors"])
