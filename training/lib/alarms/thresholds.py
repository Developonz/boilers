"""Causal regime/quantile thresholds, calibrated on independent temporal blocks."""

import hashlib
import json
import math

import numpy as np
import pandas as pd

from .scoring import _alarm_runs, calibrate_threshold

CONTRACT = 3
DEFAULTS = dict(
    methods=["global", "regime", "quantile", "conformal"],
    inputs=[],
    include_fuel=True,
    quantile=0.99,
    min_fit_rows=168,
    min_conformal_rows=168,
    min_budget_rows=168,
    min_regime_rows=48,
    load_bins=4,
    iterations=80,
    depth=3,
    learning_rate=0.05,
    min_multiple=0.25,
    max_multiple=3.0,
    workers=2,
)
METHODS = set(DEFAULTS["methods"])
TITLES = dict(
    global_="Единый порог",
    regime="Порог по режимам",
    quantile="Квантильный CatBoost",
    conformal="CatBoost + конформная поправка",
)


def options(cfg):
    return {**DEFAULTS, **cfg.get("threshold_policy", {})}


def signature(cfg):
    return hashlib.sha256(json.dumps([CONTRACT, options(cfg)], sort_keys=True).encode()).hexdigest()


def split_view(view):
    method, sep, base = view.partition("::")
    return (method, base) if sep and method in METHODS - {"global"} else ("global", view)


def view_name(base, method):
    return base if method == "global" else method + "::" + base


def view_title(view):
    method, base = split_view(view)
    return TITLES["global_" if method == "global" else method] + " · " + base


def calibration_parts(index, cfg):
    """One boundary per timestamp, including pooled boilers at the same hour."""
    o = options(cfg)
    times = pd.DatetimeIndex(index.get_level_values(0))
    unique = times.unique().sort_values()
    hold = max(o["min_conformal_rows"], o["min_budget_rows"], int(math.ceil(len(unique) * 0.25)))
    if len(unique) - 2 * hold < o["min_fit_rows"] or o["methods"] == ["global"]:
        return pd.Series("fit", index=index)
    a, b = (unique[-2 * hold], unique[-hold])
    return pd.Series(
        np.where(times < a, "fit", np.where(times < b, "conformal", "budget")), index=index
    )


def context_features(context, cfg):
    o = options(cfg)
    load = context["load"]
    names = list(dict.fromkeys([load] + o["inputs"]))
    columns = {}
    cats = []
    for name in names:
        role = context["roles"].get(name)
        if role not in ("load", "condition", "state"):
            raise ValueError("Порог: вход должен быть условием/состоянием, а не целью: " + name)
        values = context["cleaned"][name]
        if role == "state":
            columns[name] = values.astype("string").fillna("__MISSING__").astype(str)
            cats.append(name)
        else:
            columns[name] = pd.to_numeric(values, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
    fuel = "evidence::fuel_mode"
    if o["include_fuel"] and fuel in context["regime"]:
        columns["fuel_mode"] = (
            context["regime"][fuel].astype("string").fillna("__MISSING__").astype(str)
        )
        cats.append("fuel_mode")
    return (pd.DataFrame(columns, index=context["cleaned"].index), cats)


def _support(x, cats):
    return {
        c: sorted(x[c].unique().tolist()) if c in cats else [float(x[c].min()), float(x[c].max())]
        for c in x
    }


def _known(x, pack):
    known = pd.Series(True, index=x.index)
    for c, values in pack["support"].items():
        if c in pack["categorical"]:
            known &= x[c].isin(values) & x[c].ne("__MISSING__")
        else:
            known &= x[c].notna() & x[c].between(values[0] - 1e-09, values[1] + 1e-09)
    if "supported_regimes" in pack:
        known &= _regime_keys(x, pack).isin(pack["supported_regimes"])
    return known


def _regime_keys(x, pack):
    bins = np.searchsorted(pack["edges"][1:-1], x[pack["load"]].to_numpy(), side="right")
    categories = pack.get("regime_categories", ["fuel_mode"] if "fuel_mode" in x else [])
    if len(categories) > 1:
        fuel = pd.Series(
            [
                json.dumps(row, ensure_ascii=False)
                for row in x[categories].itertuples(index=False, name=None)
            ],
            index=x.index,
            dtype=str,
        )
    elif categories:
        fuel = x[categories[0]].astype(str)
    else:
        fuel = pd.Series("all", index=x.index)
    return fuel + "|" + pd.Series(bins, index=x.index).astype(str)


def _shape(pack, x, cache=None):
    if pack["method"] == "regime":
        q = _regime_keys(x, pack).map(pack["levels"])
    else:
        if "constant" in pack:
            q = pd.Series(pack["constant"], index=x.index)
        else:
            key = ("prediction", id(pack["model"]), id(x))
            q = cache.get(key) if cache is not None else None
            if q is None:
                prediction = (
                    pack["model"].predict(x[pack["columns"]], thread_count=pack["threads"])
                    if len(x)
                    else np.array([])
                )
                q = pd.Series(np.expm1(np.clip(prediction, -30, 30)), index=x.index).clip(
                    lower=1e-09
                )
                if cache is not None:
                    cache[key] = q
        if pack["method"] == "conformal":
            q = q + pack["offset"]
    return q.clip(lower=1e-09)


def _known_query(pack, x, cache):
    key = (
        "known",
        id(x),
        pack.get("load"),
        tuple(((c, tuple(v)) for c, v in pack["support"].items())),
        tuple(pack["categorical"]),
        tuple(pack.get("edges", [])),
        tuple(pack.get("supported_regimes", [])),
        tuple(pack.get("regime_categories", [])),
    )
    if key not in cache:
        known = _known(x, pack)
        cache[key] = (known, x.loc[known])
    return cache[key]


def _candidates(values, minimum=0.0):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    tail = values[values >= np.quantile(values, 0.95)]
    return np.unique(
        np.r_[
            minimum,
            np.maximum(np.quantile(values, np.linspace(0, 1, 101)), 1e-09),
            tail,
            np.nextafter(max(float(values.max()), minimum), np.inf),
        ]
    )


def _variable_calibration(score, shape, known, global_threshold, cfg, budget, o, minimum=0.0):
    valid = score.notna() & np.isfinite(score)
    if valid.sum() < o["min_budget_rows"]:
        return dict(status="fallback_insufficient_budget_rows", threshold=global_threshold)
    fitted = valid & known & shape.notna() & np.isfinite(shape)
    if not fitted.any():
        return dict(status="fallback_unseen_budget_context", threshold=global_threshold)
    ix = score.index
    step = pd.Timedelta(cfg["step"])
    times = ix.as_unit("ns").asi8
    contiguous = np.r_[False, np.diff(times) == step.value]
    required = max(1, int(math.ceil(pd.Timedelta(hours=cfg["persist_hours"]) / step)))
    raw = score.to_numpy(float)
    base = shape.to_numpy(float)
    known = known.to_numpy(bool)
    hours = float(valid.sum() * step / pd.Timedelta("1h"))
    for factor in _candidates((score / shape).loc[fitted], minimum):
        if factor < minimum or factor <= 0:
            continue
        threshold = np.clip(
            base * factor,
            global_threshold * o["min_multiple"],
            global_threshold * o["max_multiple"],
        )
        threshold = np.where(known, threshold, global_threshold)
        ratio = np.divide(
            raw,
            threshold,
            out=np.full(len(raw), np.nan),
            where=np.isfinite(threshold) & (threshold > 0),
        )
        _, ends, confirmed, notices = _alarm_runs(
            ratio,
            times,
            contiguous,
            required,
            step.value,
            pd.Timedelta(hours=cfg["merge_hours"]).value,
        )
        rate = float(np.count_nonzero(notices) * 720 / hours)
        fraction = float(np.sum(ends - confirmed) / valid.sum())
        if rate <= budget and fraction <= cfg["max_background_fraction"]:
            return dict(
                status="calibrated",
                factor=float(factor),
                threshold=float(np.nanmedian(threshold)),
                hours=hours,
                alarm_rate=rate,
                alarm_fraction=fraction,
                rate_resolution=720 / hours,
                evidence="limited" if hours < max(720, 720 / budget) else "multi_month",
            )
    return dict(
        status="fallback_budget_not_met_with_safety_limits", threshold=global_threshold, hours=hours
    )


def _fit_threshold_view(view, data, context, cfg, parts, x, cats):
    o = options(cfg)
    flat = {}
    models = {}
    score = data.smoothed
    labels = parts.reindex(score.index).fillna("fit")
    fit = score.notna() & np.isfinite(score) & labels.eq("fit")
    conf = score.notna() & np.isfinite(score) & labels.eq("conformal")
    budget = labels.eq("budget")
    use_budget = budget & score.notna() & np.isfinite(score)
    baseline = score.where(budget) if use_budget.sum() >= cfg["calibration_rows"] else score
    flat[view] = {
        str(b): dict(
            threshold=0.5,
            status="observed_change",
            hours=float(score.notna().sum() * pd.Timedelta(cfg["step"]) / pd.Timedelta("1h")),
        )
        if view.endswith("::event")
        else calibrate_threshold(baseline, cfg, b)
        for b in cfg["alarm_budgets"]
    }
    if view.endswith("::event"):
        return (flat, models)
    models[view] = {}
    query_all = x.reindex(score.index)
    train = query_all.loc[fit]
    valid_inputs = train[[c for c in train if c not in cats]].notna().all(axis=1)
    train_positions = np.flatnonzero(fit.to_numpy(bool))[valid_inputs.to_numpy(bool)]
    train = query_all.iloc[train_positions]
    target = score.iloc[train_positions]
    if len(train):
        profile_pack = dict(
            load=context["load"],
            regime_categories=cats,
            edges=np.unique(
                train[context["load"]].quantile(np.linspace(0, 1, o["load_bins"] + 1)).to_numpy()
            ).tolist(),
        )
        profiles = []
        for segment, mask in [("fit", fit), ("budget", budget & score.notna())]:
            positions = np.flatnonzero(mask.to_numpy(bool))
            local = query_all.iloc[positions]
            local_score = score.iloc[positions]
            keys = _regime_keys(local, profile_pack)
            for group in keys.unique():
                rows = np.flatnonzero(keys.eq(group).to_numpy(bool))
                values = local_score.iloc[rows].dropna()
                if len(values):
                    profiles.append(
                        dict(
                            partition=segment,
                            regime=group,
                            rows=len(values),
                            score_mean=float(values.mean()),
                            score_median=float(values.median()),
                            score_q95=float(values.quantile(0.95)),
                            score_q99=float(values.quantile(0.99)),
                            load_min=float(local.iloc[rows][context["load"]].min()),
                            load_max=float(local.iloc[rows][context["load"]].max()),
                        )
                    )
        models[view]["_profile"] = profiles
    ready = len(train) >= o["min_fit_rows"] and use_budget.sum() >= o["min_budget_rows"]
    shared = None
    problem = None
    prediction_cache = {}
    budget_x = query_all.loc[budget]
    conformal_x = query_all.loc[conf]
    support = _support(train, cats) if len(train) else {}
    counts = (
        _regime_keys(train, profile_pack).value_counts() if len(train) else pd.Series(dtype=int)
    )
    supported = list(counts.loc[counts.ge(o["min_regime_rows"])].index)
    constant = bool(
        ready and (target.nunique(dropna=False) <= 1 or not train.nunique(dropna=False).gt(1).any())
    )
    if ready and (not constant) and set(o["methods"]) & {"quantile", "conformal"}:
        from catboost import CatBoostRegressor

        shared = CatBoostRegressor(
            loss_function=f"Quantile:alpha={o['quantile']}",
            iterations=o["iterations"],
            depth=o["depth"],
            learning_rate=o["learning_rate"],
            thread_count=cfg["threads"],
            random_seed=cfg["seed"],
            has_time=True,
            verbose=False,
            allow_writing_files=False,
            allow_const_label=True,
            bootstrap_type="No",
        )
        try:
            shared.fit(train, np.log1p(target.clip(lower=0)), cat_features=cats)
        except Exception as exc:
            shared = None
            problem = type(exc).__name__ + ": " + str(exc)
    for method in o["methods"]:
        if method == "global":
            continue
        key = view_name(view, method)
        pack = dict(
            method=method,
            columns=list(x),
            categorical=cats,
            threads=cfg["threads"],
            budgets={},
            support=support,
            regime_categories=cats,
            fit_rows=len(train),
            fit_end=str(train.index.max()) if len(train) else None,
            available=False,
            budget_start=str(score.index[budget].min()) if budget.any() else None,
            min_multiple=o["min_multiple"],
            max_multiple=o["max_multiple"],
        )
        if len(train):
            pack.update(load=context["load"], edges=profile_pack["edges"])
            pack["supported_regimes"] = supported
        failure = "fallback_insufficient_temporal_history"
        if ready:
            pack["available"] = True
            if method == "regime":
                keys = _regime_keys(train, pack)
                groups = target.groupby(keys)
                pack["levels"] = (
                    groups.quantile(o["quantile"])
                    .loc[groups.count().ge(o["min_regime_rows"])]
                    .to_dict()
                )
            elif constant:
                pack["constant"] = float(target.quantile(o["quantile"]))
            elif shared is not None:
                pack["model"] = shared
            else:
                pack["available"] = False
                failure = "fallback_threshold_model_error"
                pack["problem"] = problem
            if method == "conformal":
                pack["offset"] = 0.0
                conf_known, conf_query = _known_query(pack, conformal_x, prediction_cache)
                n = int(conf_known.sum())
                rank = int(math.ceil((n + 1) * o["quantile"]))
                if n < o["min_conformal_rows"] or rank > n:
                    pack["available"] = False
                    failure = "fallback_insufficient_conformal_rows"
                elif pack["available"]:
                    conf_score = score.iloc[np.flatnonzero(conf.to_numpy(bool))]
                    residual = (
                        conf_score.iloc[np.flatnonzero(conf_known.to_numpy(bool))]
                        - _shape(pack, conf_query, prediction_cache)
                    ).sort_values()
                    pack["offset"] = float(residual.iloc[rank - 1])
                    pack["conformal_rows"] = n
                    pack["conformal_end"] = str(conf_query.index.max())
        flat[key] = {}
        shape = None
        known = None
        if pack["available"]:
            known, query = _known_query(pack, budget_x, prediction_cache)
            shape = pd.Series(np.nan, index=budget_x.index)
            shape.loc[known] = _shape(pack, query, prediction_cache)
        for b in cfg["alarm_budgets"]:
            global_t = flat[view][str(b)]["threshold"]
            meta = dict(status=failure, threshold=global_t, method=method, fit_rows=len(train))
            if pack["available"] and np.isfinite(global_t):
                meta = _variable_calibration(
                    score.loc[budget],
                    shape,
                    known,
                    global_t,
                    cfg,
                    b,
                    o,
                    1.0 if method == "conformal" else 0.0,
                )
                meta.update(method=method, fit_rows=len(train))
            pack["budgets"][str(b)] = meta
            flat[key][str(b)] = meta
            meta.update(
                fit_end=pack["fit_end"],
                budget_start=pack["budget_start"],
                conformal_end=pack.get("conformal_end"),
                quantile=o["quantile"],
                conformal_rows=pack.get("conformal_rows", int(conf.sum())),
                budget_rows=int(use_budget.sum()),
                required_fit_rows=o["min_fit_rows"],
                required_conformal_rows=o["min_conformal_rows"],
                required_budget_rows=o["min_budget_rows"],
                problem=pack.get("problem"),
                min_multiple=o["min_multiple"],
                max_multiple=o["max_multiple"],
            )
        models[view][method] = pack
    return (flat, models)


def fit_thresholds(views, context, cfg, parts):
    return AlarmThresholdCalibrator(cfg).fit(views, context, parts)


def threshold_series(state, context, view, budget, cfg, _cache=None):
    cache = {} if _cache is None else _cache
    method, base = split_view(view)
    unit = context["unit"]
    key = str(float(budget))
    donors = state["thresholds"]
    local = donors.get(unit)
    if local is None:
        ix = context["cleaned"].index
        thresholds = []
        statuses = []
        for donor, metadata in donors.items():
            if base not in metadata or not np.isfinite(metadata[base][key]["threshold"]):
                continue
            local_state = {
                **state,
                "thresholds": {unit: metadata},
                "adaptive_thresholds": {unit: state.get("adaptive_thresholds", {}).get(donor, {})},
            }
            value, status = threshold_series(local_state, context, view, budget, cfg, cache)
            thresholds.append(value)
            statuses.append(status)
        if not thresholds:
            return (pd.Series(np.inf, index=ix), pd.Series("fallback_no_donor", index=ix))
        values = pd.concat(thresholds, axis=1)
        value = values.max(axis=1)
        chosen = values.to_numpy().argmax(axis=1)
        labels = np.column_stack([s.to_numpy() for s in statuses])
        status = pd.Series("donor:" + labels[np.arange(len(ix)), chosen], index=ix)
        return (value, status)
    global_t = local[base][key]["threshold"]
    ix = context["cleaned"].index
    threshold = pd.Series(global_t, index=ix)
    status = pd.Series("global", index=ix)
    if method == "global":
        return (threshold, status)
    pack = state.get("adaptive_thresholds", {}).get(unit, {}).get(base, {}).get(method)
    if pack is None:
        return (threshold, pd.Series("fallback_policy_unavailable", index=ix))
    meta = pack["budgets"][key]
    if not pack["available"] or meta["status"] != "calibrated":
        return (threshold, pd.Series(meta["status"], index=ix))
    feature_key = ("features", id(context))
    if feature_key not in cache:
        cache[feature_key] = context_features(context, cfg)[0]
    x = cache[feature_key]
    shape_key = ("shape", id(pack), id(x))
    if shape_key not in cache:
        known, query = _known_query(pack, x, cache)
        shape = pd.Series(np.nan, index=x.index)
        shape.loc[known] = _shape(pack, query, cache)
        cache[shape_key] = (shape, known & shape.notna())
    shape, known = cache[shape_key]
    value = (shape * meta["factor"]).clip(
        lower=global_t * pack["min_multiple"], upper=global_t * pack["max_multiple"]
    )
    threshold.loc[known] = value.loc[known]
    status.loc[:] = "fallback_unseen_or_missing_context"
    status.loc[known] = method
    return (threshold, status)


def apply_thresholds(views, matrices, state, context, cfg):
    result = {}
    expanded = {}
    cache = {}
    names = state["thresholds"].get(context["unit"]) or next(iter(state["thresholds"].values()))
    for name in names:
        method, base = split_view(name)
        if base not in views:
            continue
        data = views[base].copy()
        for b in cfg["alarm_budgets"]:
            threshold, status = threshold_series(state, context, name, b, cfg, cache)
            data["threshold_budget_" + str(b)] = threshold.reindex(data.index)
            data["threshold_status_budget_" + str(b)] = status.reindex(data.index)
            if b == cfg["alarm_budget"]:
                data["threshold_status"] = status.reindex(data.index)
        data["threshold"] = data["threshold_budget_" + str(float(cfg["alarm_budget"]))]
        data["ratio"] = data.smoothed / data.threshold.where(
            np.isfinite(data.threshold) & data.threshold.gt(0)
        )
        data["threshold_method"] = method
        result[name] = data
        expanded[name] = matrices[base]
    return (result, expanded)


def write_tables(state, unit, folder):
    from pathlib import Path

    folder = Path(folder)
    rows = []
    importance = []
    profiles = []
    native = {}
    for view, packages in state.get("adaptive_thresholds", {}).get(unit, {}).items():
        profiles.extend((dict(view=view, **row) for row in packages.get("_profile", [])))
        for method, pack in packages.items():
            if method.startswith("_"):
                continue
            rows.extend(
                (
                    dict(view=view, threshold_method=method, budget=budget, **meta)
                    for budget, meta in pack["budgets"].items()
                )
            )
            model = pack.get("model")
            if model is not None:
                try:
                    if id(model) not in native:
                        native[id(model)] = model.get_feature_importance(
                            type="PredictionValuesChange", thread_count=pack["threads"]
                        )
                    values = native[id(model)]
                    importance.extend(
                        (
                            dict(
                                view=view,
                                threshold_method=method,
                                feature=c,
                                importance=float(v),
                                status="available",
                            )
                            for c, v in zip(pack["columns"], values)
                            if v > 0
                        )
                    )
                except Exception as exc:
                    importance.append(
                        dict(
                            view=view,
                            threshold_method=method,
                            status="unavailable",
                            problem=type(exc).__name__ + ": " + str(exc),
                        )
                    )
    pd.DataFrame(rows).to_csv(folder / "threshold_policies.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        importance,
        columns=["view", "threshold_method", "feature", "importance", "status", "problem"],
    ).to_csv(folder / "threshold_feature_importance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(profiles).to_csv(
        folder / "threshold_regime_diagnostics.csv", index=False, encoding="utf-8-sig"
    )


class AlarmThresholdCalibrator:
    """Fit each alarm view on its reserved past calibration partitions."""

    def __init__(self, config):
        self.config = config

    def fit(self, views, context, parts):
        """Independent views may overlap; budget threads, publish results in input order."""
        cfg = self.config
        from concurrent.futures import ThreadPoolExecutor, as_completed

        from ..reporting.progress import current_progress
        from ..threads import numerical_threads

        o = options(cfg)
        items = list(views.items())
        if o["methods"] == ["global"]:
            flat = {}
            for view, data in items:
                score = data.smoothed
                flat[view] = {
                    str(b): dict(
                        threshold=0.5,
                        status="observed_change",
                        hours=float(
                            score.notna().sum() * pd.Timedelta(cfg["step"]) / pd.Timedelta("1h")
                        ),
                    )
                    if view.endswith("::event")
                    else calibrate_threshold(score, cfg, b)
                    for b in cfg["alarm_budgets"]
                }
            return (flat, {})
        x, cats = context_features(context, cfg)
        workers = min(o["workers"], int(cfg["threads"]), max(1, len(items)))
        worker_cfg = {**cfg, "threads": max(1, int(cfg["threads"]) // workers)}
        progress = current_progress()
        completed = {}

        def notify(view):
            if progress:
                progress.set_detail(
                    f"Пороги: {len(completed)}/{len(items)} схем · {view} · задач {workers}, потоков на задачу {worker_cfg['threads']}"
                )

        with numerical_threads(cfg["threads"]):
            if workers == 1:
                for view, data in items:
                    notify(view)
                    completed[view] = _fit_threshold_view(
                        view, data, context, worker_cfg, parts, x, cats
                    )
            else:
                with ThreadPoolExecutor(
                    max_workers=workers, thread_name_prefix="threshold-fit"
                ) as executor:
                    futures = {
                        executor.submit(
                            _fit_threshold_view, view, data, context, worker_cfg, parts, x, cats
                        ): view
                        for view, data in items
                    }
                    for future in as_completed(futures):
                        view = futures[future]
                        completed[view] = future.result()
                        notify(view)
        flat = {}
        models = {}
        for view, _ in items:
            local, packages = completed[view]
            flat.update(local)
            models.update(packages)
        return (flat, models)
