"""Bounded normal memory with hierarchical unit/season/regime coverage."""

import re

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
        dict.fromkeys(
            policy["regime_inputs"]
            or (frame.attrs.get("state_columns", []) + automatic)
        )
    )


def operating_counts(frame, columns):
    """Count confirmed states per mechanism family. Never guess numeric OPC codes."""
    groups = {}
    for col in columns:
        match = re.search(
            r"\b(дв|дс|дрг|вгд|мв|ммт|псу|кор|ос|мф|мн|мо)\b", col.lower()
        )
        if match and col in frame:
            groups.setdefault(match[1], []).append(col)
    result = {}
    for family, names in groups.items():
        states = {}
        for col in names:
            x = (
                frame[col]
                .astype("string")
                .str.strip()
                .str.lower()
                .str.replace("ё", "е")
            )
            on = x.isin(
                [
                    "вкл",
                    "вкл.",
                    "включен",
                    "включена",
                    "включено",
                    "работа",
                    "работает",
                    "в работе",
                    "on",
                    "running",
                ]
            )
            off = x.isin(
                [
                    "откл",
                    "откл.",
                    "отключен",
                    "отключена",
                    "отключено",
                    "выкл",
                    "выкл.",
                    "останов",
                    "остановлен",
                    "стоит",
                    "не работает",
                    "выключен",
                    "off",
                    "stopped",
                ]
            )
            states[col] = on.astype(float).where(on | off)
        result[family] = pd.DataFrame(states).sum(axis=1, min_count=len(names))
    return pd.DataFrame(result, index=frame.index)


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
    season = pd.Index((t.month % 12) // 3).map(
        {0: "Зима", 1: "Весна", 2: "Лето", 3: "Осень"}
    )
    out = pd.DataFrame({"unit": np.asarray(units), "season": season}, index=ix)
    cols = [c for c in regime_columns(frame, policy) if c in frame]
    out["regime"] = (
        [
            "|".join(row)
            for row in frame[cols].astype("string").fillna("__MISSING__").to_numpy()
        ]
        if cols
        else "all"
    )
    if policy.get("operating_counts"):
        counts = operating_counts(frame, cols)
        if not counts.empty:
            # Preserve explicit fuel/operating modes and fall back to raw labels if unrecognised.
            other = [c for c in cols if c not in frame.attrs.get("state_columns", [])]
            grouped = (
                pd.concat([frame[other], counts], axis=1).astype("string").fillna("?")
            )
            known = counts.notna().any(axis=1)
            out.loc[known, "regime"] = [
                "|".join(row) for row in grouped.loc[known].to_numpy()
            ]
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
    return _equal_quotas(np.array([len(g) for g in groups]), budget)


def _equal_quotas(counts, budget):
    quotas = np.zeros(len(counts), dtype=int)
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
            0,
            len(older) - 1,
            min(len(older), max(remaining, policy["diversity_candidates"])),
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
    quantiles = numeric.quantile([0.25, 0.5, 0.75])
    med = quantiles.loc[0.5]
    scale = (quantiles.loc[0.75] - quantiles.loc[0.25]).replace(0, 1).fillna(1)
    x = numeric.sub(med).div(scale).fillna(0).clip(-10, 10).to_numpy(float)
    # Every channel contributes, including those beyond the first 32 columns.
    if x.shape[1] > 32:
        projection = np.random.default_rng(policy.get("memory_seed", 42)).normal(
            size=(x.shape[1], 32)
        ) / np.sqrt(32)
        x = x @ projection
    chosen = [0]
    distance = np.square(x - x[0]).mean(axis=1)
    temporal = np.abs(pool - pool[0])
    distance[0] = -1
    while len(chosen) < remaining:
        ties = np.flatnonzero(
            np.isclose(distance, distance.max(), rtol=1e-10, atol=1e-12)
        )
        # Constant conditions need temporal coverage, not an oldest-row prefix.
        j = int(ties[np.argmax(temporal[ties])])
        chosen.append(j)
        distance = np.minimum(distance, np.square(x - x[j]).mean(axis=1))
        temporal = np.minimum(temporal, np.abs(pool - pool[j]))
        distance[chosen] = -1
    return np.r_[pool[chosen], recent]


def select_memory(frame, policy, targets=None, *, strata=None):
    if policy.get("memory_selection", "diverse") == "representative":
        return _representative_memory(frame, policy, strata=strata)
    budget = policy["memory_rows"]
    if len(frame) <= budget:
        return np.arange(len(frame))
    strata = labels(frame, policy).reset_index(drop=True) if strata is None else strata
    units = [
        np.asarray(ix) for ix in strata.groupby("unit", sort=True).indices.values()
    ]
    if len(units) > budget:
        raise ValueError(
            "AAKR memory cannot represent every selected unit; increase memory_rows"
        )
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
                    [
                        groups[i]
                        for i in np.linspace(0, len(groups) - 1, season_quota).astype(
                            int
                        )
                    ]
                    if season_quota
                    else []
                )
            for rows, quota in zip(groups, _allocate(groups, season_quota)):
                if quota:
                    selected.extend(
                        _representatives(frame, rows, quota, policy, targets)
                    )
    return np.sort(np.asarray(selected, dtype=int))


def _proportional_quotas(capacities, budget, weights=None):
    """Capped largest-remainder allocation; never exceed the available examples."""
    capacities = np.asarray(capacities, dtype=int)
    weights = (
        capacities.astype(float)
        if weights is None
        else np.asarray(weights, dtype=float)
    )
    quotas = np.zeros(len(capacities), dtype=int)
    remaining = min(int(budget), int(capacities.sum()))
    while remaining:
        active = np.flatnonzero(quotas < capacities)
        mass = weights[active]
        ideal = remaining * mass / mass.sum()
        take = np.minimum(
            np.floor(ideal).astype(int), capacities[active] - quotas[active]
        )
        if not take.any():
            order = np.argsort(-ideal, kind="stable")
            take[order[:remaining]] = 1
        quotas[active] += take
        remaining -= int(take.sum())
    return quotas


def _representative_memory(frame, policy, *, strata=None):
    """Sample normal occupancy, reserving a bounded budget for rare physical cells.

    Outputs never enter selection. Within each unit/cell/calendar block retain
    one random real hour, then sample without replacement. This preserves normal
    variability instead of maximizing output extremes. A block limits adjacent
    copies; it does not claim statistical independence of the selected hours.
    """
    if not len(frame):
        return np.empty(0, dtype=int)
    strata = labels(frame, policy).reset_index(drop=True) if strata is None else strata
    units = [
        np.asarray(ix) for ix in strata.groupby("unit", sort=True).indices.values()
    ]
    budget = policy["memory_rows"]
    if len(units) > budget:
        raise ValueError(
            "AAKR memory cannot represent every selected unit; increase memory_rows"
        )
    blocks = (
        times(frame).as_unit("ns").asi8
        // pd.Timedelta(hours=policy["memory_block_hours"]).value
    )
    rng = np.random.default_rng(policy["memory_seed"])
    candidates, occupancy = [], []
    for unit_rows in units:
        groups = strata.loc[unit_rows].groupby(
            ["season", "regime", "load_bin"], sort=True
        )
        cells, counts = [], []
        for positions in groups.groups.values():
            positions = np.asarray(positions, dtype=int)
            # Randomize ties before grouping so selected values are not always
            # the first/last hour (which would bias ramps and switching periods).
            shuffled = rng.permutation(positions)
            _, first = np.unique(blocks[shuffled], return_index=True)
            cells.append(shuffled[first])
            counts.append(len(positions))
        # Equal-frequency cells must not win scarce slots merely because their
        # textual state names or season labels sort before the others.
        order = rng.permutation(len(cells))
        candidates.append([cells[i] for i in order])
        occupancy.append(np.asarray(counts)[order])
    # Thinning stable modes leaves fewer candidates per real hour than rapidly
    # switching rare modes. Do not fill that deficit with rare modes: reduce the
    # effective budget to the largest feasible occupancy-proportional sample.
    unit_capacities = np.array(
        [
            min(
                sum(map(len, cells)),
                max(
                    1,
                    int(
                        np.floor(
                            weights.sum()
                            * np.min(np.array(list(map(len, cells))) / weights)
                            + 1e-9
                        )
                    ),
                ),
            )
            for cells, weights in zip(candidates, occupancy)
        ]
    )
    unit_quotas = _equal_quotas(unit_capacities, budget)
    selected = []
    for cells, weights, quota in zip(candidates, occupancy, unit_quotas):
        capacity = np.array(list(map(len, cells)))
        reserve = min(
            int(quota), int(np.ceil(quota * policy["memory_coverage_fraction"]))
        )
        coverage = _proportional_quotas(
            np.minimum(
                capacity,
                policy.get(
                    "memory_coverage_cap", policy.get("memory_min_per_regime", 5)
                ),
            ),
            reserve,
        )
        proportional = _proportional_quotas(
            capacity - coverage, int(quota - coverage.sum()), weights
        )
        for cell, amount in zip(cells, coverage + proportional):
            selected.extend(rng.choice(cell, size=int(amount), replace=False))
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
