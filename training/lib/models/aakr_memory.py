"""Bounded normal memory with hierarchical unit/season/regime coverage."""

import numpy as np
import pandas as pd


def times(frame):
    index = frame.index
    return pd.DatetimeIndex(
        index.get_level_values("time") if isinstance(index, pd.MultiIndex) else index
    )


def regime_columns(frame, policy):
    # Explicit categories avoid treating every sensor combination as a new mode.
    automatic = [
        c
        for c in frame
        if c != "unit"
        and (
            c.endswith("fuel_mode")
            or c.endswith("regime_status")
            or (not pd.api.types.is_numeric_dtype(frame[c]) and "::" not in c)
        )
    ]
    return list(
        dict.fromkeys(policy["regime_inputs"] or (frame.attrs.get("state_columns", []) + automatic))
    )


def labels(frame, policy):
    ix = frame.index
    units = (
        ix.get_level_values("unit").astype(str)
        if isinstance(ix, pd.MultiIndex) and "unit" in ix.names
        else frame["unit"].astype(str)
        if "unit" in frame
        else np.repeat("unit", len(frame))
    )
    t = times(frame)
    season = pd.Index((t.month % 12) // 3).map({0: "Зима", 1: "Весна", 2: "Лето", 3: "Осень"})
    out = pd.DataFrame({"unit": np.asarray(units), "season": season}, index=ix)
    cols = [c for c in regime_columns(frame, policy) if c in frame]
    out["regime"] = (
        frame[cols].astype("string").fillna("__MISSING__").agg("|".join, axis=1) if cols else "all"
    )
    load = frame.attrs.get("load_column")
    out["load_bin"] = "all"
    if load in frame:
        x = pd.to_numeric(frame[load], errors="coerce")
        if x.nunique() > 1:
            out["load_bin"] = pd.qcut(
                x, min(policy["load_bins"], x.nunique()), duplicates="drop"
            ).astype(str)
    return out


def _allocate(groups, budget):
    counts = np.array([len(g) for g in groups])
    quotas = np.zeros(len(groups), dtype=int)
    while quotas.sum() < min(budget, counts.sum()):
        active = np.flatnonzero(quotas < counts)
        quotas[active[: budget - int(quotas.sum())]] += 1
    return quotas


def _representatives(frame, positions, count, policy, targets=None):
    if len(positions) <= count:
        return positions
    # Retain recent confirmed norm, plus actual diverse historical observations.
    order = np.argsort(times(frame).asi8[positions], kind="stable")
    positions = positions[order]
    recent_n = min(count, max(1, int(round(count * policy["recent_fraction"]))))
    recent = positions[-recent_n:]
    older = positions[:-recent_n]
    remaining = count - recent_n
    if not remaining:
        return recent
    pool = older[
        np.linspace(
            0, len(older) - 1, min(len(older), max(remaining, policy["diversity_candidates"]))
        ).astype(int)
    ]
    if len(pool) == remaining:
        return np.r_[pool, recent]
    numeric = frame.iloc[pool].select_dtypes(include="number").copy()
    if targets is not None:
        # Arrays avoid column-name collisions between inputs and outputs.
        numeric = pd.DataFrame(
            np.column_stack([numeric.to_numpy(), targets.iloc[pool].to_numpy(float)])
        )
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    if numeric.empty:
        return np.r_[pool[np.linspace(0, len(pool) - 1, remaining).astype(int)], recent]
    med = numeric.median()
    scale = (numeric.quantile(0.75) - numeric.quantile(0.25)).replace(0, 1).fillna(1)
    x = numeric.sub(med).div(scale).fillna(0).clip(-10, 10).to_numpy(float)
    # Every channel contributes, including those beyond the first 32 columns.
    if x.shape[1] > 32:
        projection = np.random.default_rng(42).normal(size=(x.shape[1], 32)) / np.sqrt(32)
        x = x @ projection
    chosen = [0]
    distance = np.square(x - x[0]).mean(axis=1)
    distance[0] = -1
    while len(chosen) < remaining:
        ties = np.flatnonzero(np.isclose(distance, distance.max(), rtol=1e-10, atol=1e-12))
        # Constant conditions need temporal coverage, not an oldest-row prefix.
        temporal = np.abs(pool[ties, None] - pool[np.asarray(chosen)][None, :]).min(axis=1)
        j = int(ties[np.argmax(temporal)])
        chosen.append(j)
        distance = np.minimum(distance, np.square(x - x[j]).mean(axis=1))
        distance[chosen] = -1
    return np.r_[pool[chosen], recent]


def select_memory(frame, policy, targets=None):
    budget = policy["memory_rows"]
    if len(frame) <= budget:
        return np.arange(len(frame))
    strata = labels(frame, policy).reset_index(drop=True)
    units = [np.asarray(ix) for ix in strata.groupby("unit", sort=True).indices.values()]
    if len(units) > budget:
        raise ValueError("AAKR memory cannot represent every selected unit; increase memory_rows")
    selected = []
    for unit_rows, unit_quota in zip(units, _allocate(units, budget)):
        # Seasons are allocated before detailed regimes, protecting rare seasons.
        seasons = [
            np.asarray(ix)
            for ix in strata.loc[unit_rows].groupby("season", sort=True).groups.values()
        ]
        for season_rows, season_quota in zip(seasons, _allocate(seasons, unit_quota)):
            groups = [
                np.asarray(ix)
                for ix in strata.loc[season_rows]
                .groupby(["regime", "load_bin"], sort=True)
                .groups.values()
            ]
            # More regimes than slots: spread slots over the whole set, not its prefix.
            if len(groups) > season_quota:
                groups = (
                    [groups[i] for i in np.linspace(0, len(groups) - 1, season_quota).astype(int)]
                    if season_quota
                    else []
                )
            for rows, quota in zip(groups, _allocate(groups, season_quota)):
                if quota:
                    selected.extend(_representatives(frame, rows, quota, policy, targets))
    return np.sort(np.asarray(selected, dtype=int))


def memory_table(frame, policy):
    result = (
        labels(frame, policy)
        .reset_index(drop=True)
        .groupby(["unit", "season", "regime", "load_bin"], dropna=False)
        .size()
        .reset_index(name="rows")
    )
    return result
