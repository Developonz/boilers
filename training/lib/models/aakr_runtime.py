"""Frozen context support, seasonal preference and validation-only kernel tuning."""

import numpy as np
import pandas as pd

from ..preprocessing.encoding import categorical_values
from .aakr_memory import operating_counts, regime_columns, select_memory, times


def configure_distance(model):
    """Keep one-hot inputs for the linear baseline, but out of kernel distance."""
    # These clocks grow even in an unchanged physical regime. A clock that was
    # absent/constant at first fit otherwise collapses all weights onto one row
    # after a later stop. Calendar proximity already has its own bounded penalty.
    clocks = {
        "since_start_hours",
        "month_sin",
        "month_cos",
        "regime::observed_run_hours",
        "regime::since_stop_hours",
    }
    excluded = {
        c for c in model.encoder.columns if c in clocks or c.endswith("::held_hours")
    }
    model.aakr_distance_contract = 5
    model.aakr_distance_excluded_columns = sorted(excluded)
    model.aakr_category_columns = list(
        dict.fromkeys(
            [c for c in model.encoder.categories if c != "unit"]
            + [
                c
                for c in model.memory_f.attrs.get("state_columns", [])
                if c in model.encoder.columns
            ]
        )
    )
    numeric_positions = []
    position = 0
    for c in model.encoder.columns:
        if c in model.encoder.categories:
            position += len(model.encoder.categories[c]) + 1
        else:
            if c not in model.aakr_category_columns and c not in excluded:
                numeric_positions.append(position)
            position += 1 if getattr(model, "sensor_input_mode", None) == "all" else 2
    model.kernel.distance_columns = np.asarray(numeric_positions, dtype=int)


def categorical_distance(model, features):
    """Mean mismatch per original category, independent of encoding cardinality."""
    columns = getattr(model, "aakr_category_columns", ())
    distance = np.zeros((len(features), len(model.memory_f)), float)
    if not columns:
        return distance
    for c in columns:
        q = categorical_values(features[c]).to_numpy(str)
        ref = categorical_values(model.memory_f[c]).to_numpy(str)
        equal = (q[:, None] == ref[None]) & (q[:, None] != "__MISSING__")
        distance += ~equal
    if not model.aakr_settings.get("operating_counts"):
        return distance * model.aakr_settings["categorical_weight"] / len(columns)
    distance /= len(columns)
    states = model.memory_f.attrs.get("state_columns", columns)
    query = operating_counts(features, states)
    ref_counts = model.aakr_memory_counts
    mismatch = np.zeros_like(distance)
    known = np.zeros_like(distance)
    for family in ref_counts:
        if family not in query:
            continue
        delta = query[family].to_numpy()[:, None] - ref_counts[family].to_numpy()[None]
        valid = np.isfinite(delta)
        known += valid
        mismatch += valid & (delta != 0)
    distance = np.where(
        known > 0, 0.25 * distance + 0.75 * mismatch / np.maximum(known, 1), distance
    )
    return distance * model.aakr_settings["categorical_weight"]


def fit_context(model):
    f = model.memory_f
    o = model.aakr_settings
    if o.get("operating_counts"):
        model.aakr_memory_counts = operating_counts(
            f, f.attrs.get("state_columns", model.aakr_category_columns)
        )
    cols = regime_columns(f, o)
    absent = set(cols) - set(f)
    if absent:
        raise ValueError("AAKR regime inputs missing: " + str(sorted(absent)))
    model.aakr_regimes = cols
    model.aakr_context_columns = [
        c
        for c in f
        if pd.api.types.is_numeric_dtype(f[c])
        and c not in getattr(model, "aakr_category_columns", ())
        and "::" not in c
        and c not in ("month_sin", "month_cos", "since_start_hours", "load_missing")
    ]
    units = (
        f.index.get_level_values("unit").nunique()
        if isinstance(f.index, pd.MultiIndex) and "unit" in f.index.names
        else 1
    )
    sample = f.iloc[
        select_memory(
            f,
            {
                **o,
                "memory_rows": min(len(f), max(96, units)),
                "diversity_candidates": 128,
            },
        )
    ]
    distance, allowed = context_distance(model, sample)
    # Identical normal conditions are valid neighbors; exclude only the same row.
    # Simultaneous pooled copies are not independent support examples. Otherwise
    # identical donor telemetry can force the support limit to zero and reject
    # every genuinely new hour, despite abundant normal history in each unit.
    same_moment = times(sample).to_numpy()[:, None] == times(f).to_numpy()[None]
    distance[same_moment] = np.inf
    nearest = np.min(np.where(allowed, distance, np.inf), axis=1)
    known = nearest[np.isfinite(nearest)]
    model.aakr_support_limit = (
        max(float(np.quantile(known, o["support_quantile"])), 1e-6)
        if len(known)
        else 1.0
    )
    model.aakr_density_k = min(o["adaptive_neighbors"], max(1, len(f) - 1))
    density = neighborhood_distance(distance, allowed, model.aakr_density_k)
    density = density[np.isfinite(density)]
    model.aakr_density_reference = (
        max(float(np.median(density)), 1e-6) if len(density) else None
    )


def context_distance(model, features, *, include_categories=True):
    m = model.memory_f
    distance = np.zeros((len(features), len(m)), float)
    counts = np.zeros(distance.shape, dtype=int)
    allowed = np.ones(distance.shape, bool)
    for c in model.aakr_context_columns:
        scale = max(model.encoder.scales.get(c, 1), 1e-9)
        q = pd.to_numeric(features[c], errors="coerce").to_numpy(float)
        ref = pd.to_numeric(m[c], errors="coerce").to_numpy(float)
        finite = np.isfinite(q[:, None]) & np.isfinite(ref[None])
        difference = np.subtract(
            q[:, None], ref[None], where=finite, out=np.zeros_like(distance)
        )
        penalty = np.square(difference / scale)
        if model.aakr_settings.get("stable_context"):
            penalty = np.minimum(penalty, 9.0)
            if c == m.attrs.get("load_column"):
                penalty *= 4
        distance += penalty
        counts += finite
    distance /= np.maximum(counts, 1)
    if model.aakr_context_columns:
        allowed &= counts > 0
    if include_categories:
        distance += categorical_distance(model, features)
    if model.aakr_settings["regime_gate"]:
        for c in model.aakr_regimes:
            q = categorical_values(features[c]).to_numpy(str)
            ref = categorical_values(m[c]).to_numpy(str)
            allowed &= (q[:, None] == ref[None]) & (q[:, None] != "__MISSING__")
    return distance, allowed


def neighborhood_distance(distance, allowed, neighbors):
    """Use the available neighbors of each mode, never artificial infinite ones."""
    values = np.where(allowed & np.isfinite(distance), distance, np.inf)
    counts = np.isfinite(values).sum(axis=1)
    k = np.minimum(neighbors, counts)
    ordered = np.partition(values, min(neighbors, values.shape[1]) - 1, axis=1)
    # Smaller ranks are not ordered by partition at the largest rank.
    ordered = np.sort(ordered[:, : min(neighbors, values.shape[1])], axis=1)
    result = ordered[np.arange(len(values)), np.maximum(k - 1, 0)]
    return np.where(counts > 0, result, np.nan)


def query_context(model, features):
    o = model.aakr_settings
    distance, allowed = context_distance(model, features, include_categories=False)
    category_penalty = categorical_distance(model, features)
    distance += category_penalty
    near = np.min(np.where(allowed, distance, np.inf), axis=1)
    h = np.full(len(features), model.kernel.h)
    if o["bandwidth"] == "adaptive" and model.aakr_density_reference is not None:
        k = model.aakr_density_k
        local = neighborhood_distance(distance, allowed, k)
        factor = np.sqrt(np.maximum(local, 1e-12) / model.aakr_density_reference)
        factor = np.where(np.isfinite(factor), factor, 1.0)
        h *= np.clip(factor, o["adaptive_min"], o["adaptive_max"])
    # Calendar proximity is a soft preference, never an exact-month filter.
    angle = (
        2
        * np.pi
        * (
            times(features).dayofyear.to_numpy()[:, None]
            - times(model.memory_f).dayofyear.to_numpy()[None]
        )
        / 365.25
    )
    offset = o["season_weight"] * (1 - np.cos(angle)) + category_penalty
    if getattr(model.kernel, "context_only_distance", False):
        # Use the same metric for kernel and support. Avoid double standardisation
        # of sparse deltas and extrapolation by the linear model.
        offset += distance - category_penalty
        offset = np.where(allowed, offset, np.inf)
        k = min(o["adaptive_neighbors"], offset.shape[1])
        kth = np.partition(offset, k - 1, axis=1)[:, k - 1]
        gap = np.subtract(
            kth, np.min(offset, axis=1), where=np.isfinite(kth), out=np.zeros_like(kth)
        )
        h = np.maximum(h, np.sqrt(np.where(np.isfinite(gap), gap, 0.0) / 2))
    offset = np.where(allowed, offset, np.inf)
    stable = (
        offset
        if getattr(model.kernel, "context_only_distance", False)
        else np.where(allowed, distance, np.inf)
    )
    minimum = stable.min(axis=1, keepdims=True)
    shifted = np.where(
        np.isfinite(minimum),
        stable - np.where(np.isfinite(minimum), minimum, 0),
        np.inf,
    )
    w = np.exp(-shifted / np.square(h[:, None]))
    eff = np.square(w.sum(axis=1)) / np.maximum(np.square(w).sum(axis=1), 1e-30)
    diagnostics = pd.DataFrame(
        {
            "aakr_context_distance": near,
            "aakr_effective_context_analogs": eff,
            "aakr_supported": np.isfinite(near) & (near <= model.aakr_support_limit),
            "aakr_support_limit": model.aakr_support_limit,
            "aakr_bandwidth": h,
        },
        index=features.index,
    )
    return offset, h, diagnostics


def fault_probe(model, features, targets, expected, scale):
    """Bounded screening of jumps, drifts and freezes across several channels."""
    candidates = [
        c
        for c in targets
        if getattr(model, "target_kinds", {}).get(c) not in ("rare", "discrete")
        and targets[c].nunique() > 2
    ]
    if not candidates:
        return None
    columns = [
        candidates[i]
        for i in np.linspace(0, len(candidates) - 1, min(3, len(candidates))).astype(
            int
        )
    ]
    moments = times(features).unique().sort_values()
    chosen = moments[
        np.linspace(0, len(moments) - 1, min(24, len(moments))).astype(int)
    ]
    keep = times(features).isin(chosen)
    f, y = features.loc[keep], targets.loc[keep]
    injected = y.copy()
    affected = pd.DataFrame(False, index=y.index, columns=y.columns)
    ranks = chosen.get_indexer(times(f))
    for j, c in enumerate(columns):
        for kind in range(3):
            selected = (ranks % (3 * len(columns))) == (3 * j + kind)
            rows = np.flatnonzero(selected)
            if not len(rows):
                continue
            if kind == 0:
                injected.loc[selected, c] += 6 * scale[c]
            elif kind == 1:
                # Identical fault magnitude at the same time in every pooled unit.
                growth = 6 * (ranks[selected] + 1) / max(1, len(chosen))
                injected.loc[selected, c] += growth * scale[c]
            else:
                if isinstance(y.index, pd.MultiIndex) and "unit" in y.index.names:
                    frozen = y[c].groupby(level="unit").transform("first")
                    injected.loc[selected, c] = frozen.loc[selected]
                else:
                    injected.loc[selected, c] = y[c].iloc[0]
            affected.loc[selected, c] = True
    damaged, _ = model.expected(f, injected)
    movement = damaged.sub(expected.loc[keep]).abs().div(scale)
    return (
        movement.where(affected).mean(axis=1),
        movement.where(~affected).mean(axis=1).fillna(0),
    )


def tune(model, features, targets):
    o = model.aakr_settings
    if times(features).nunique() < o["min_tuning_rows"]:
        return
    if set(features.index).intersection(model.memory_f.index):
        raise ValueError("AAKR bandwidth selection overlaps fitted memory")
    fitted = model.memory_f
    if len(fitted) and getattr(model, "aakr_fit_end", times(fitted).max()) >= times(
        features
    ).min() - pd.Timedelta(hours=o["tuning_gap_hours"]):
        raise ValueError("AAKR tuning must follow the training history and its embargo")
    unique = times(features).unique().sort_values()
    chosen = unique[
        np.linspace(0, len(unique) - 1, min(len(unique), o["tuning_rows"])).astype(int)
    ]
    keep = times(features).isin(chosen)
    f, y = features.loc[keep], targets.loc[keep]
    original = model.kernel.h
    rows = []
    scale = pd.Series(model.scale, index=model.targets).clip(lower=1e-9)

    def aggregate(series, quantile=None):
        if isinstance(series.index, pd.MultiIndex) and "unit" in series.index.names:
            groups = series.groupby(level="unit")
            per_unit = (
                groups.median() if quantile is None else groups.quantile(quantile)
            )
            return float(per_unit.mean())
        return float(series.median() if quantile is None else series.quantile(quantile))

    try:
        for h in o["h_grid"]:
            model.kernel.h = h
            expected, spread = model.expected(f, y)
            error = y.sub(expected).abs().div(scale)
            valid = np.isfinite(expected.to_numpy()) & y.notna().to_numpy()
            if getattr(model, "uses_local_spread", False):
                valid &= np.isfinite(spread.to_numpy())
                error = error.where(valid)
            coverage_rows = pd.Series(
                valid.sum(axis=1) / np.maximum(y.notna().sum(axis=1).to_numpy(), 1),
                index=f.index,
            )
            # A median hides failures on almost half the hours. Every recipient
            # must have adequate coverage; plentiful units cannot hide a missing one.
            coverage = float(
                coverage_rows.groupby(level="unit").mean().min()
                if isinstance(f.index, pd.MultiIndex) and "unit" in f.index.names
                else coverage_rows.mean()
            )
            normal = aggregate(error.mean(axis=1))
            tail = aggregate(error.mean(axis=1), 0.95)
            probe = fault_probe(model, f, y, expected, scale)
            if probe is None:
                rows.append(
                    dict(
                        h=h,
                        normal_error=normal,
                        tail_error=tail,
                        fault_follow=0.0,
                        spillover=0.0,
                        coverage=coverage,
                        objective=normal + 0.2 * tail + 10 * (1 - coverage),
                        rows=len(f),
                        moments=len(chosen),
                        first=str(times(f).min()),
                        last=str(times(f).max()),
                    )
                )
                continue
            follow, spill = (aggregate(values) for values in probe)
            spill = float(spill) if np.isfinite(spill) else 0.0
            objective = (
                normal + 0.2 * tail + 0.1 * follow + 0.1 * spill + 10 * (1 - coverage)
            )
            rows.append(
                dict(
                    h=h,
                    normal_error=normal,
                    tail_error=tail,
                    fault_follow=follow,
                    spillover=spill,
                    coverage=coverage,
                    objective=objective,
                    rows=len(f),
                    moments=len(chosen),
                    first=str(times(f).min()),
                    last=str(times(f).max()),
                )
            )
        usable = [
            r for r in rows if np.isfinite(r["objective"]) and r["coverage"] >= 0.7
        ]
        model.kernel.h = (
            min(usable, key=lambda r: (r["objective"], r["h"]))["h"]
            if usable
            else original
        )
        model.aakr_tuning = rows
        model.aakr_tuning_status = (
            "selected" if usable else "retained_insufficient_support"
        )
        if usable:
            model.aakr_tuning_indices = set(f.index.tolist())
    except BaseException:
        model.kernel.h = original
        raise
