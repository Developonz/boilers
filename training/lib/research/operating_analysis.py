"""Chronological analyses of rule evidence, model errors and failure risk."""

import numpy as np
import pandas as pd

from ..config import experiments
from ..risk.residual_features import risk_labels
from ..training.experiment import experiment_name


def _save(rows, folder, name):
    data = pd.DataFrame(rows)
    data.to_csv(folder / (name + ".csv"), index=False, encoding="utf-8-sig")
    return data


def model_folder(study, unit, branch):
    spec = next(
        s for s in experiments(study.configs[branch]) if unit in s["recipients"]
    )
    return study.output / branch / "experiments" / experiment_name(spec) / unit


def sensor_errors(study):
    """Use the same finite hours for every model, even outside the zone catalog."""
    rows, examples = [], []
    for unit, c in study.contexts.items():
        branches = [b for b in study.configs if "__" not in b]
        files = {
            b: model_folder(study, unit, b) / "prequential_predictions.parquet"
            for b in branches
        }
        if not all(p.exists() for p in files.values()):
            print(unit, "нет полного набора прогнозов")
            continue
        forecasts = {b: pd.read_parquet(p) for b, p in files.items()}
        eligible = c["eligible"] & c["frame"]["Состояние"].eq("Работа")
        eligible &= eligible.index >= pd.Timestamp(
            study.configs["baseline"]["first_test"]
        )
        load = c["cleaned"][c["load"]]
        for sensor in c["targets"]:
            actual = c["cleaned"][sensor]
            preds = pd.DataFrame(
                {b: t.get(sensor) for b, t in forecasts.items()}, index=load.index
            )
            valid = eligible & np.isfinite(actual)
            shared = valid & np.isfinite(preds).all(axis=1)
            zones = c["zones"].get(sensor, pd.Series(-1, index=load.index))
            for branch in branches:
                error = (preds[branch] - actual).loc[shared]
                green = error.loc[zones.loc[shared].eq(0)]
                rows.append(
                    {
                        "unit": unit,
                        "sensor": sensor,
                        "branch": branch,
                        "observed": int(valid.sum()),
                        "predicted": int((valid & preds[branch].notna()).sum()),
                        "common": len(error),
                        "mae": error.abs().mean(),
                        "bias": error.mean(),
                        "p95": error.abs().quantile(0.95),
                        "green_hours": len(green),
                        "green_mae": green.abs().mean(),
                    }
                )
                for t in error.abs().nlargest(3).index:
                    examples.append(
                        {
                            "unit": unit,
                            "sensor": sensor,
                            "branch": branch,
                            "time": t,
                            "actual": actual.at[t],
                            "expected": preds.at[t, branch],
                            "error": error.at[t],
                            "load": load.at[t],
                            "zone": zones.at[t],
                            "rule_screen": bool(c["rule_rejected"].at[t]),
                        }
                    )
    return _save(rows, study.output, "all_sensor_errors"), _save(
        examples, study.output, "largest_errors"
    )


def features_for(study, unit, branch):
    folder = study.output / "audit" / unit
    admission = pd.read_parquet(folder / "admission.parquet")
    valid = admission.working & admission.load.notna()
    history = (
        pd.read_parquet(folder / "rule_hours.parquet")
        .where(valid, axis=0)
        .astype(float)
    )
    timeline = pd.read_parquet(
        model_folder(study, unit, branch)
        / f"mean__instant__{study.configs[branch]['alarm_budget']}.parquet"
    )
    base = timeline[
        [
            "score",
            "ratio",
            "coverage",
            "aakr_context_distance",
            "aakr_effective_context_analogs",
        ]
    ].reindex(history.index)
    base["load"] = admission.load
    base = base.join(admission.filter(regex="^on_"))
    for window in (24, 72, 168):
        base[f"ratio_avg_{window}"] = base.ratio.rolling(window, min_periods=1).mean()
    extra = admission[["rules_hit", "rules_checked", "yellow", "red", "green"]].astype(
        float
    )
    extra["joint_hour"] = extra.rules_hit.gt(0).astype(float).where(
        base.ratio.notna() & extra.rules_hit.notna()
    ) * base.ratio.gt(1)
    blocks = [extra, history.add_prefix("now_")]
    for hours in (24, 72, 168):
        window = history.rolling(hours, min_periods=1)
        blocks.extend(
            [
                window.mean().add_prefix(f"fraction_{hours}_"),
                window.count().add_prefix(f"checked_{hours}_"),
                extra.rolling(hours, min_periods=1).mean().add_prefix(f"mean_{hours}_"),
            ]
        )
    return base.astype(float), pd.concat(blocks, axis=1), history, valid


def risk_experiment(
    study,
    split,
    horizons=(24, 72, 168),
    branch="rules",
    sample_hours=6,
    minimum_events=3,
):
    """Independent research models only. Freeze training labels before the split."""
    from catboost import CatBoostClassifier
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    split = pd.Timestamp(split)
    cfg = study.configs[branch]
    if split <= pd.Timestamp(cfg["first_test"]) or sample_hours < 1:
        raise ValueError("Проверьте дату разделения и шаг выборки")
    rows, signals = [], []
    for unit, c in study.contexts.items():
        folder = study.output / "audit" / unit
        if (
            not model_folder(study, unit, branch)
            .joinpath(f"mean__instant__{cfg['alarm_budget']}.parquet")
            .exists()
        ):
            rows.append({"unit": unit, "status": "нет прогноза ААКР"})
            continue
        base, extra, history, valid = features_for(study, unit, branch)
        end = base.index.max()
        index = base.index[
            valid & base.ratio.notna() & (base.index >= pd.Timestamp(cfg["first_test"]))
        ]
        index = index[
            index.as_unit("ns").asi8 % pd.Timedelta(hours=sample_hours).value == 0
        ]
        for hours in horizons:
            horizon = pd.Timedelta(hours=hours)
            train = index[index + horizon < split]
            test = index[index >= split]

            def labels(ix, cutoff, c=c, hours=hours, end=end):
                y, g = risk_labels(
                    ix,
                    c["events"],
                    hours,
                    end,
                    cutoff,
                    observed=c["cleaned"][c["load"]].notna(),
                    min_lead_hours=cfg["min_lead_hours"],
                )
                return y.dropna().astype(int), g

            y, g = labels(train, split - pd.Timedelta(seconds=1))
            truth, tg = labels(test, end)
            meta = {
                "unit": unit,
                "hours": hours,
                "train": len(y),
                "test": len(truth),
                "train_events": g.loc[y.index[y.eq(1)]].nunique(),
                "test_events": tg.loc[truth.index[truth.eq(1)]].nunique(),
            }
            # Estimate background frequency under the same distribution of load bands.
            load = base.loc[y.index, "load"]
            bins = (
                pd.qcut(load, 10, duplicates="drop", labels=False)
                if load.nunique() > 1
                else pd.Series(0, index=load.index)
            )
            for rule in history:
                # Only pre-test statistics are used for exploratory rule selection.
                v = history.loc[y.index, rule]
                positive = v[y.eq(1)]
                normal = v[y.eq(0)]
                background = normal.groupby(bins.reindex(normal.index)).mean()
                matched = bins.reindex(positive.dropna().index).map(background)
                groups = g.loc[positive.index]
                seen = positive.groupby(groups).max().dropna()
                lead = (
                    c["events"]
                    .set_index("event_id")
                    .stop.reindex(groups[positive.eq(1)].values)
                    .reset_index(drop=True)
                    - pd.Series(positive.index[positive.eq(1)])
                ).dt.total_seconds() / 3600
                signals.append(
                    dict(
                        **meta,
                        rule=rule,
                        checked_before=int(positive.count()),
                        checked_background=int(normal.count()),
                        positive_rate=positive.mean(),
                        background_rate=normal.mean(),
                        paired_rows=matched.count(),
                        paired_positive=positive.reindex(matched.dropna().index).mean(),
                        paired_background=matched.mean(),
                        observed_events=len(seen),
                        detected_events=int(seen.sum()),
                        median_warning_h=lead.groupby(groups[positive.eq(1)].values)
                        .max()
                        .median()
                        if len(lead)
                        else np.nan,
                    )
                )
            if (
                meta["train_events"] < minimum_events
                or y.nunique() < 2
                or truth.nunique() < 2
            ):
                rows.append(
                    dict(**meta, status="недостаточно событий или нет двух классов")
                )
                continue
            scores = pd.DataFrame({"actual": truth, "group": tg.loc[truth.index]})
            for name, X in (("AAKR", base), ("AAKR_rules_zones", base.join(extra))):
                X = X.replace([np.inf, -np.inf], np.nan)
                X = X.loc[:, X.loc[y.index].nunique() > 1]
                if X.empty:
                    rows.append(
                        dict(**meta, model=name, status="нет изменяющихся признаков")
                    )
                    continue
                model = CatBoostClassifier(
                    iterations=160,
                    depth=5,
                    learning_rate=0.06,
                    random_seed=42,
                    thread_count=4,
                    verbose=False,
                    allow_writing_files=False,
                )
                model.fit(X.loc[y.index], y)
                pred = model.predict_proba(X.loc[truth.index])[:, 1]
                scores[name] = pred
                rows.append(
                    dict(
                        **meta,
                        model=name,
                        status="ok",
                        features=len(X.columns),
                        ap=average_precision_score(truth, pred),
                        roc_auc=roc_auc_score(truth, pred),
                        brier=brier_score_loss(truth, pred),
                        prevalence=truth.mean(),
                    )
                )
                model.save_model(str(folder / f"risk_{hours}_{name}.cbm"))
            scores.to_parquet(folder / f"risk_{hours}_test.parquet")
    summary = _save(rows, study.output, "risk_comparison")
    report = _save(signals, study.output, "rule_warning")
    return summary, report


def mode_review(study, unit, sensor, branch="rules"):
    """Inspect the actual hours behind an anomalous mean error in one mode."""
    context = study.contexts[unit]
    folder = model_folder(study, unit, branch)
    admission = pd.read_parquet(study.output / "audit" / unit / "admission.parquet")
    pred = pd.read_parquet(folder / "prequential_predictions.parquet", columns=[sensor])
    budget = study.configs[branch]["alarm_budget"]
    scores = pd.read_parquet(folder / f"mean__instant__{budget}.parquet")
    annotated = admission.join(
        scores[
            [
                "aakr_supported",
                "aakr_effective_context_analogs",
                "aakr_context_distance",
            ]
        ]
    )
    annotated["fact"] = context["cleaned"][sensor]
    annotated["expected"] = pred[sensor]
    annotated["error"] = annotated.expected - annotated.fact
    annotated["abs_error"] = annotated.error.abs()
    annotated = annotated.loc[
        annotated.working & annotated.error.notna() & annotated.load.notna()
    ].copy()
    annotated["load_band"] = np.floor(annotated.load / 50) * 50
    groups = ["load_band", *annotated.filter(regex="^on_").columns]
    summary = annotated.groupby(groups, dropna=False).agg(
        hours=("error", "size"),
        mae=("abs_error", "mean"),
        bias=("error", "mean"),
        typical_analogs=("aakr_effective_context_analogs", "median"),
        supported=("aakr_supported", "mean"),
    )
    return summary.sort_values("mae", ascending=False), annotated.nlargest(
        20, "abs_error"
    )
