"""Calibration residuals and causal monthly predictions."""

import hashlib
import json

import numpy as np
import pandas as pd

from ..alarms.scoring import score_views
from ..alarms.thresholds import apply_thresholds
from ..events.journal import background_mask
from ..models import operating_support
from ..preprocessing.datasets import dataset


def score_context(state, context, spec, cfg, return_expected=False, with_features=True, *, return_actual=False):
    if return_actual and not return_expected:
        raise ValueError("return_actual requires return_expected")
    f, y = dataset(context, spec["variant"], spec["horizon"], cfg, method=spec["method"])
    options = (
        {"diagnostic_start": context.get("diagnostic_start")}
        if getattr(state["model"], "shared_prediction_inputs", False)
        else {}
    )
    from ..models.conditions import expected_with_conditions

    med, spread, y = expected_with_conditions(state, context, f, y, **options)
    expected = (med, spread, y) if return_actual else (med, spread)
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
    e = y.reindex(columns=med.columns).sub(med).div(spread).where(usable, np.nan)
    reference_state = dict(
        model=state["reference"], condition_monitor=state.get("reference_condition_monitor")
    )
    reference_med = reference_spread = None
    if with_features and (
        state["reference"] is not state["model"]
        or reference_state["condition_monitor"] is not state.get("condition_monitor")
    ):
        reference_med, reference_spread, _ = expected_with_conditions(
            reference_state, context, f, y
        )
    re = (
        (
            e
            if reference_med is None
            else y.sub(reference_med)
            .div(reference_spread)
            .replace([np.inf, -np.inf], np.nan)
            .where(usable, np.nan)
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
        return base + expected if return_expected else base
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
    return base + expected if return_expected else base


def scoring_context(context, spec, cfg, start, end):
    """Keep only a month and the history required by lags and rolling features.

    Conditions, regimes and quality were already prepared on the full source, so
    their ages/categorical histories are retained rather than restarted here.
    """
    hours = max(cfg["slow_hours"] + cfg["smooth_hours"], 48.0, 1.0) + spec["horizon"]
    condition_options = cfg.get("condition_monitor", {})
    if condition_options.get("enabled", False) and condition_options.get("state_checks", False):
        hours = max(
            hours,
            condition_options["state_grace_hours"] + condition_options["state_persist_hours"] + 1,
        )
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
    monitor = state.get("condition_monitor")
    checks = (
        monitor.states.evaluate(c)
        if monitor is not None and monitor.states is not None
        else pd.DataFrame()
    )
    if not checks.empty:
        checks = checks.loc[checks.time.ge(cutoff) & checks.time.lt(end)]
    return dict(
        views=result,
        frozen_views=frozen,
        errors=errors.loc[mask],
        predictions=predictions,
        features=features.loc[mask] if features is not None else None,
        diagnostics=diagnostics,
        state_checks=checks,
    )
