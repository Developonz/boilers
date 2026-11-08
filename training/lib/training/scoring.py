"""Calibration residuals and causal monthly predictions."""

import hashlib
import json

import numpy as np
import pandas as pd

from ..alarms.scoring import score_views
from ..alarms.thresholds import apply_thresholds
from ..events.journal import background_mask
from ..models import RelatedModel, operating_support
from .datasets import dataset


def calibration_errors(model, features, actual, fit_index=None):
    """An out-of-training measured floor complements explicit instrument scales."""
    if not len(features):
        return pd.DataFrame(index=features.index, columns=model.targets, dtype=float)
    if isinstance(model, RelatedModel):
        parts = [
            calibration_errors(m, model._inputs(features, c), actual[[c]], fit_index=fit_index)
            for c, m in model.members.items()
        ]
        result = pd.concat(parts, axis=1)
        result.attrs["calibration_sensor_diagnostics"] = [
            r for p in parts for r in p.attrs.get("calibration_sensor_diagnostics", [])
        ]
        return result
    if hasattr(model, "floor"):
        model.floor = getattr(model, "engineering_floor", model.floor).copy()
    med, spread = model.expected(features, actual)
    med.attrs.pop("aakr_support", None)
    if hasattr(model, "floor"):
        residual = actual.reindex(columns=model.targets).sub(med)
        measured = (
            residual.loc[fit_index].abs().median().to_numpy() / 0.67448975
            if fit_index is not None
            else residual.abs().median().to_numpy() / 0.67448975
        )
        floor = np.maximum(
            getattr(model, "engineering_floor", model.floor), np.nan_to_num(measured, nan=0.0)
        )
        model.floor = floor
        spread = spread.clip(lower=pd.Series(floor, index=model.targets), axis=1)
    actual = actual.reindex(columns=model.targets)
    error = actual.sub(med)
    result = error.div(spread).replace([np.inf, -np.inf], np.nan)
    diagnostics = []
    units = (
        features.index.get_level_values("unit").unique()
        if isinstance(features.index, pd.MultiIndex)
        else [""]
    )
    centers = pd.Series(
        getattr(model, "centers", np.full(len(model.targets), np.nan)), index=model.targets
    )
    for unit in units:
        mask = (
            features.index.get_level_values("unit") == unit
            if isinstance(features.index, pd.MultiIndex)
            else np.ones(len(features), bool)
        )
        for sensor in model.targets:
            absolute = float(error.loc[mask, sensor].abs().median())
            baseline = float(actual.loc[mask, sensor].sub(centers[sensor]).abs().median())
            diagnostics.append(
                dict(
                    unit=unit,
                    sensor=sensor,
                    observed=int(actual.loc[mask, sensor].notna().sum()),
                    median_absolute_error=absolute,
                    median_spread=float(spread.loc[mask, sensor].median()),
                    constant_baseline_error=baseline,
                    skill_vs_constant=1 - absolute / baseline if baseline > 1e-09 else None,
                    status="no_observations"
                    if not actual.loc[mask, sensor].notna().any()
                    else "no_prediction"
                    if not np.isfinite(absolute)
                    else "weak_predictability"
                    if baseline > 1e-09 and absolute >= baseline
                    else "constant_or_predictable",
                )
            )
    result.attrs["calibration_sensor_diagnostics"] = diagnostics
    return result


def score_context(state, context, spec, cfg, return_expected=False, with_features=True):
    f, y = dataset(context, spec["variant"], spec["horizon"], cfg, method=spec["method"])
    options = (
        {"diagnostic_start": context.get("diagnostic_start")}
        if getattr(state["model"], "shared_prediction_inputs", False)
        else {}
    )
    med, spread = state["model"].expected(f, y, **options)
    support_data = med.attrs.pop("aakr_support", None)
    support = pd.DataFrame(support_data, index=med.index) if support_data is not None else None
    inputs = [c for c, r in context["roles"].items() if r in ("load", "condition", "state")]
    input_coverage = (
        context["cleaned"][inputs].notna().mean(axis=1) if inputs else pd.Series(0.0, index=f.index)
    )
    reuse_previous = "journal_comparison" in cfg or "detector_policy" in cfg
    usable = (
        context["eligible"]
        & input_coverage.ge(cfg["minimum_coverage"])
        & (reuse_previous or not state.get("unsafe_normal", False))
    )
    e = y.reindex(columns=state["model"].targets).sub(med).div(spread).where(usable, np.nan)
    re = (
        (
            e
            if state["reference"] is state["model"]
            else state["reference"].errors(f, y).where(usable, np.nan)
        )
        if with_features
        else None
    )
    rare = state.get("event_sensors", [])
    changed = pd.DataFrame({c: context["changes"][c + "::changed"] for c in rare})
    views, matrices = score_views(e, state["scale"], cfg, state["groups"], rare, changed)
    views, matrices = apply_thresholds(views, matrices, state, context, cfg)
    for view, d in views.items():
        if support is not None:
            for column in support:
                d[column] = support[column].reindex(d.index)
        d["eligible"] = context["eligible"]
        d["background_eligible"] = background_mask(context, cfg)
        if reuse_previous:
            d["previous_model_used"] = bool(
                state.get("unsafe_normal", False) or state["audit"].get("accepted") is False
            )
            d["retracted_training_history"] = bool(state.get("unsafe_normal", False))
            d["model_fitted_at"] = state["audit"].get("model_fitted_at", state["cutoff"])
    if not with_features:
        base = (views, matrices, e, None)
        return base + (med, spread) if return_expected else base
    from ..risk.residual_features import episode_features

    interpretation_features = episode_features(
        e.div(state["scale"], axis=1).drop(columns=rare), context, cfg, state["groups"]
    )
    for c in rare:
        interpretation_features["event::" + c + "::changed"] = changed[c]
        interpretation_features["event::" + c + "::value"] = context["cleaned"][c]
    interpretation_features["reference_mean"] = (
        re.div(state["reference_scale"], axis=1).drop(columns=rare).abs().mean(axis=1)
    )
    interpretation_features["adaptive_mean"] = (
        e.div(state["scale"], axis=1).drop(columns=rare).abs().mean(axis=1)
    )
    interpretation_features["reference_gap"] = (
        interpretation_features.reference_mean - interpretation_features.adaptive_mean
    )
    interpretation_features["input_coverage"] = input_coverage
    support = operating_support(state["model"], f)
    interpretation_features = pd.concat([interpretation_features, support], axis=1)
    interpretation_features["model_age_days"] = (
        f.index - pd.Timestamp(state["audit"].get("model_fitted_at", state["cutoff"]))
    ).total_seconds() / 86400
    interpretation_features["calibration_age_days"] = (
        f.index
        - pd.Timestamp(state["audit"].get("calibration_last_time", state["audit"]["mature_end"]))
    ).total_seconds() / 86400
    base = (views, matrices, e, interpretation_features)
    return base + (med, spread) if return_expected else base


def scoring_context(context, spec, cfg, start, end):
    """Keep only a month and the history required by lags and rolling features.

    Conditions, regimes and quality were already prepared on the full source, so
    their ages/categorical histories are retained rather than restarted here.
    """
    hours = max(cfg["slow_hours"] + cfg["smooth_hours"], 48.0, 1.0) + spec["horizon"]
    left = pd.Timestamp(start) - pd.Timedelta(hours=hours) - pd.Timedelta(cfg["step"])
    take = (context["frame"].index >= left) & (context["frame"].index < pd.Timestamp(end))
    return {
        key: value.loc[take]
        if isinstance(value, (pd.DataFrame, pd.Series))
        and value.index.equals(context["frame"].index)
        else value
        for key, value in context.items()
    }


def score_fingerprint(context, end, model_token, threshold_token=None):
    digest = hashlib.sha256(model_token.encode())
    if "comparison_exclusions" in context:
        digest.update(b"journal_previous_scoring_v2")
    if threshold_token is not None:
        digest.update(threshold_token.encode())
    frame = context["frame"].loc[lambda f: f.index < end]
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    for key in ("roles", "aliases", "declared_units"):
        digest.update(json.dumps(context.get(key, {}), sort_keys=True, ensure_ascii=False).encode())
    return digest.hexdigest()


def score_month(state, context, spec, cfg, cutoff, end, with_features=True):
    c = scoring_context(context, spec, cfg, cutoff, end)
    c["diagnostic_start"] = pd.Timestamp(cutoff)
    views, _, errors, features, med, spread = score_context(
        state, c, spec, cfg, return_expected=True, with_features=with_features
    )
    mask = (errors.index >= cutoff) & (errors.index < end)
    diagnostics = []
    if hasattr(state["model"], "interval_diagnostics"):
        diagnostics = [
            dict(month=str(cutoff), model_cutoff=str(state["cutoff"]), **row)
            for row in med.attrs.get("prediction_diagnostics", [])
        ]
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    by_sensor = {row["sensor"]: row for row in diagnostics}
    for sensor in med.columns:
        actual = c["cleaned"][sensor].reindex(med.index).loc[mask]
        predicted = med[sensor].loc[mask]
        valid = errors[sensor].loc[mask].notna() & np.isfinite(actual) & np.isfinite(predicted)
        a, p = (actual.loc[valid].astype(float), predicted.loc[valid].astype(float))
        if not len(a):
            continue
        row = by_sensor.setdefault(
            sensor, dict(month=str(cutoff), model_cutoff=str(state["cutoff"]), sensor=sensor)
        )
        row.update(
            regression_rows=len(a),
            mae=float(mean_absolute_error(a, p)),
            rmse=float(np.sqrt(mean_squared_error(a, p))),
            r2=float(r2_score(a, p)) if len(a) > 1 and a.nunique() > 1 else np.nan,
            absolute_error_sum=float((a - p).abs().sum()),
            squared_error_sum=float(((a - p) ** 2).sum()),
            target_sum=float(a.sum()),
            target_squared_sum=float((a * a).sum()),
        )
    diagnostics = list(by_sensor.values())
    result = {}
    for view, scores in views.items():
        scores = scores.loc[mask].copy()
        scores["model_cutoff"] = state["cutoff"]
        result[view] = scores
    frozen = {}
    if state.get("frozen") is not None:
        baseline = state["frozen"]
        fv, _, _, _ = score_context(baseline, c, spec, cfg, with_features=False)
        for view, frame in fv.items():
            frame = frame.loc[mask].copy()
            frame["model_cutoff"] = baseline["cutoff"]
            frozen[view] = frame
    predictions = med.loc[mask].copy()
    predictions.attrs = {}
    return dict(
        views=result,
        frozen_views=frozen,
        errors=errors.loc[mask],
        predictions=predictions,
        features=features.loc[mask] if features is not None else None,
        diagnostics=diagnostics,
    )
