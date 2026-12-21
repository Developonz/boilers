"""Read completed or interrupted detector predictions without training or presentation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .serialization import load_artifact


def saved_experiments(cfg):
    from ..config import experiments

    planned = list(experiments(cfg))
    rows = []
    for meta in sorted((Path(cfg["output"]) / "experiments").glob("*/experiment.json")):
        spec = json.loads(meta.read_text(encoding="utf-8"))
        if not any((spec == s for s in planned)):
            continue
        for unit in spec["recipients"]:
            rows.append(
                dict(
                    experiment=meta.parent.name,
                    unit=unit,
                    method=spec["method"],
                    variant=spec["variant"],
                    scenario=spec["scenario"],
                    directory=meta.parent / unit,
                    spec=spec,
                )
            )
    return rows


def load_timeline(item, view, budget, cfg, context):
    """Read finalized output, or reconstruct an explicitly provisional interrupted run.

    Only cached scores with the current checkpoint/data fingerprint are admitted.
    No fitting or retrospective prediction using the latest model is performed.
    """
    directory = Path(item["directory"])
    unit = item["unit"]
    slug = view.replace(":", "_") + "__" + str(float(budget))
    path = directory / (slug + ".parquet")
    candidates_on_disk = list((directory.parent / "scored").glob("*/" + unit + ".joblib")) + list(
        (directory.parent / "scored").glob("*/" + unit + ".detector.joblib")
    )
    if path.exists() and (
        not any((p.stat().st_mtime_ns > path.stat().st_mtime_ns for p in candidates_on_disk))
    ):
        return (pd.read_parquet(path), False)
    parts = [
        month["views"][view]
        for _, month in scored_months(item, cfg, context)
        if view in month["views"]
    ]
    return timeline_from_months(parts, view, budget, cfg, context), True


def scored_months(item, cfg, context, *, diagnostics=None):
    """Read compatible monthly predictions once, including an interrupted experiment."""
    from ..alarms.prediction import score_fingerprint
    from ..artifacts.checkpoints import semantic_config
    from ..config.detectors import experiment_config

    if item.get("spec", {}).get("aakr_policy"):
        cfg = experiment_config(cfg, item["spec"])

    directory = Path(item["directory"])
    unit = item["unit"]
    for folder in sorted((directory.parent / "scored").glob("*")):
        if not folder.is_dir():
            continue
        try:
            cutoff = pd.Timestamp(folder.name)
        except ValueError:
            continue
        if pd.isna(cutoff) or cutoff != cutoff.to_period("M").start_time:
            continue
        checkpoint = directory.parent / "checkpoints" / (folder.name + ".joblib")
        candidates = [
            p
            for p in (folder / (unit + ".detector.joblib"), folder / (unit + ".joblib"))
            if p.exists()
        ]
        if not candidates:
            continue
        end = cutoff + pd.offsets.MonthBegin(1)
        month = None
        for cached in sorted(candidates, key=lambda p: p.stat().st_mtime_ns, reverse=True):
            value = load_artifact(cached)
            token = value.get("model_token")
            old_cfg = value.get("report_config")
            if token is None or old_cfg is None:
                if not checkpoint.exists():
                    if diagnostics is not None:
                        diagnostics.append(
                            dict(
                                month=str(cutoff),
                                reason="Нет метаданных расчёта и checkpoint",
                                path=str(cached),
                            )
                        )
                    continue
                saved_state = load_artifact(checkpoint)
                token = saved_state.get("compatibility")
                old_cfg = getattr(saved_state["state"]["model"], "cfg", {})
                del saved_state
            if token is None or semantic_config(old_cfg, method=item["method"]) != semantic_config(
                cfg, method=item["method"]
            ):
                if diagnostics is not None:
                    before, after = (
                        semantic_config(old_cfg or {}, method=item["method"]),
                        semantic_config(cfg, method=item["method"]),
                    )
                    changed = sorted(
                        k for k in before.keys() | after.keys() if before.get(k) != after.get(k)
                    )
                    diagnostics.append(
                        dict(
                            month=str(cutoff),
                            reason="Изменились настройки: " + ", ".join(changed),
                            path=str(cached),
                        )
                    )
                continue
            expected = score_fingerprint(context, end, token, value.get("threshold_token"))
            if value.get("fingerprint") == expected:
                month = value
                break
            if diagnostics is not None:
                diagnostics.append(
                    dict(
                        month=str(cutoff),
                        reason="Не совпали данные или схема подготовки",
                        path=str(cached),
                    )
                )
        if month is None:
            continue
        yield cutoff, month["month"]


def timeline_from_months(parts, view, budget, cfg, context):
    """The same causal alarm stream as the final report, without fitting a model."""
    from ..alarms.scoring import alarm_stream, view_policy

    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts).sort_index()
    d = d.loc[~d.index.duplicated(keep="last")]
    first = min(pd.Timestamp(cfg["first_test"]), d.index[0])
    ix = context["frame"].index
    ix = ix[(ix >= first) & (ix <= d.index[-1])]
    d = d.reindex(ix)
    threshold = "threshold_budget_" + str(float(budget))
    if threshold not in d:
        raise ValueError("Нет сохранённого порога " + threshold)
    d["ratio"] = d.smoothed / d[threshold].where(np.isfinite(d[threshold]))
    d["threshold"] = d[threshold]
    if "threshold_status_budget_" + str(float(budget)) in d:
        d["threshold_status"] = d["threshold_status_budget_" + str(float(budget))]
    stream, _ = alarm_stream(d.ratio, view_policy(cfg, view))
    d["active"] = stream.active
    d["notification"] = stream.notification
    d["eligible"] = d.get("eligible", context["eligible"]).reindex(ix).fillna(False)
    from ..events.journal import background_mask

    if "background_eligible" not in d:
        d["background_eligible"] = background_mask(context, cfg).reindex(ix).fillna(False)
    d["load_observed"] = context["cleaned"][context["load"]].reindex(ix).notna()
    return d


def regression_table(directory, context=None, start=None, end=None):
    d = _read_csv(Path(directory) / "prediction_diagnostics.csv")
    if "month" in d:
        when = pd.to_datetime(d.month)
        if start is not None:
            d = d.loc[when.ge(pd.Timestamp(start).to_period("M").to_timestamp())]
        if end is not None:
            d = d.loc[pd.to_datetime(d.month).le(pd.Timestamp(end))]
    predictions = Path(directory) / "prequential_predictions.parquet"
    errors = Path(directory) / "prequential_errors.parquet"
    if context is not None and predictions.exists() and errors.exists():
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        predicted = pd.read_parquet(predictions).loc[start:end]
        valid = pd.read_parquet(errors).reindex(predicted.index).notna()
        rows = []
        for sensor in predicted:
            if sensor not in context["cleaned"]:
                continue
            a = context["cleaned"][sensor].reindex(predicted.index)
            p = predicted[sensor]
            take = valid[sensor] & np.isfinite(a) & np.isfinite(p)
            a, p = (a.loc[take].astype(float), p.loc[take].astype(float))
            if not len(a):
                continue
            rows.append(
                dict(
                    sensor=sensor,
                    rows=len(a),
                    MAE=float(mean_absolute_error(a, p)),
                    RMSE=float(np.sqrt(mean_squared_error(a, p))),
                    R2=float(r2_score(a, p)) if len(a) > 1 and a.nunique() > 1 else np.nan,
                )
            )
        return (pd.DataFrame(rows), d)
    sufficient = [
        "regression_rows",
        "absolute_error_sum",
        "squared_error_sum",
        "target_sum",
        "target_squared_sum",
    ]
    if d.empty or not set(sufficient).issubset(d):
        return (pd.DataFrame(), d)
    d = d.loc[d.regression_rows.gt(0)].copy()
    grouped = d.groupby("sensor")[sufficient].sum()
    n = grouped.regression_rows
    out = pd.DataFrame(
        {
            "sensor": grouped.index,
            "rows": n.to_numpy(),
            "MAE": (grouped.absolute_error_sum / n).to_numpy(),
            "RMSE": np.sqrt(grouped.squared_error_sum / n).to_numpy(),
        }
    )
    total = grouped.target_squared_sum - grouped.target_sum**2 / n
    out["R2"] = (1 - grouped.squared_error_sum / total.where(total.gt(1e-10))).to_numpy()
    return (out, d)


def _read_csv(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
