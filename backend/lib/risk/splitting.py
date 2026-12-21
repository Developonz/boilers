"""Splitting for sensor-window risk classification."""

import numpy as np
import pandas as pd

from .options import direct_options


def _direct_masks(meta, train_end, validation_end, options):
    t = pd.DatetimeIndex(meta.index.get_level_values("time"))
    good = meta.eligible & meta.label.notna()
    gap = pd.Timedelta(hours=options["window_hours"])
    known = pd.to_datetime(meta.label_known_at)
    masks = dict(
        train=good & (t < train_end - gap) & known.le(train_end),
        validation=good & (t >= train_end) & (t < validation_end - gap) & known.le(validation_end),
        test=good & (t >= validation_end),
    )
    if options.get("test_end"):
        masks["test"] &= t < pd.Timestamp(options["test_end"])
    later = set(meta.loc[masks["test"], "label_group"])
    masks["validation"] &= ~meta.label_group.isin(later)
    later |= set(meta.loc[masks["validation"], "label_group"])
    masks["train"] &= ~meta.label_group.isin(later)
    return masks


def direct_split(meta, options):
    options = direct_options(options)
    t = pd.DatetimeIndex(meta.index.get_level_values("time"))
    positive = meta.loc[meta.eligible & meta.label.eq(1)]
    starts = (
        pd.Series(positive.index.get_level_values("time"), index=positive.label_group)
        .groupby(level=0)
        .min()
        .sort_values()
    )
    if options["deployment_only"]:
        # No test is claimed: all outcomes must already be known at publication.
        b = (
            pd.Timestamp(options["validation_end"])
            if options["validation_end"]
            else (pd.to_datetime(meta.source_end).max())
        )
        a = b
        known = pd.to_datetime(meta.label_known_at)
        train = meta.eligible & meta.label.notna() & (t < b) & known.le(b)
        empty = pd.Series(False, index=meta.index)
        masks = dict(train=train, validation=empty.copy(), test=empty.copy())
        method = "deployment_all_known_outcomes"
    elif options["train_end"]:
        a, b = (pd.Timestamp(options["train_end"]), pd.Timestamp(options["validation_end"]))
        if a >= b:
            raise ValueError("train_end должен быть раньше validation_end.")
        masks = _direct_masks(meta, a, b, options)
        method = "manual"
    else:
        candidates = pd.DatetimeIndex(sorted(starts.unique()))
        if len(candidates) > 24:
            candidates = candidates[np.unique(np.linspace(0, len(candidates) - 1, 24).astype(int))]
        best = None
        for i, a in enumerate(candidates[1:-1], 1):
            for b in candidates[i + 1 :]:
                masks0 = _direct_masks(meta, a, b, options)
                counts = []
                okay = True
                for name, mask in masks0.items():
                    if meta.loc[mask, "label"].nunique() != 2:
                        okay = False
                        break
                    counts.append(meta.loc[mask & meta.label.eq(1), "label_group"].nunique())
                if not okay:
                    continue
                fractions = np.array(counts) / max(len(starts), 1)
                loss = float(
                    np.square(fractions - [0.6, 0.2, 0.2]).sum() + 0.05 * (1 - fractions.sum())
                )
                if best is None or loss < best[0]:
                    best = (loss, a, b, masks0)
        if best is None:
            raise ValueError(
                f"Нельзя выделить независимые train/validation/test с обоими классами. Доступно независимых аварий: {len(starts)}. Нужны аварии в трёх последовательных периодах с известными к границам исходами. Объедините котлы одной группы или задайте две границы вручную; случайное перемешивание часов не используется."
            )
        _, a, b, masks = best
        method = "chronological_event_counts"
    rows = []
    for name, mask in masks.items():
        subset = meta.loc[mask]
        positive = subset.label.eq(1)
        rows.append(
            dict(
                partition=name,
                rows=len(subset),
                negative=int(subset.label.eq(0).sum()),
                positive=int(positive.sum()),
                positive_events=int(subset.loc[positive, "label_group"].nunique()),
                negative_groups=int(subset.loc[~positive, "label_group"].nunique()),
                first=t[mask].min() if mask.any() else pd.NaT,
                last=t[mask].max() if mask.any() else pd.NaT,
            )
        )
    summary = pd.DataFrame(rows)
    if meta.loc[masks["train"], "label"].nunique() != 2:
        raise ValueError(
            "В обучении отсутствует один из классов:\n" + summary.to_string(index=False)
        )
    if not masks["validation"].any() and not options["deployment_only"]:
        raise ValueError("Нет известных исходов в validation.")
    if (
        not options["deployment_only"]
        and not options["allow_single_class_evaluation"]
        and any((meta.loc[mask, "label"].nunique() != 2 for mask in masks.values()))
    ):
        raise ValueError(
            "В одном из заданных периодов нет обоих классов:\n" + summary.to_string(index=False)
        )
    return (
        masks,
        summary,
        dict(
            train_end=str(a),
            validation_end=str(b),
            method=method,
            window_gap_hours=options["window_hours"],
            unassigned_labelled_rows=int(
                (meta.label.notna() & ~(masks["train"] | masks["validation"] | masks["test"])).sum()
            ),
        ),
    )


def _direct_stratified_positions(positions, groups, amount, rng):
    """Round-robin groups, rather than sampling an entire quiet month."""
    if amount >= len(positions):
        return np.asarray(positions, dtype=int)
    buckets = []
    for _, indices in pd.Series(positions, index=np.asarray(groups)).groupby(level=0, sort=False):
        values = indices.to_numpy().copy()
        rng.shuffle(values)
        buckets.append(list(values))
    rng.shuffle(buckets)
    selected = []
    while len(selected) < amount:
        remaining = []
        for bucket in buckets:
            if bucket:
                selected.append(bucket.pop())
            if bucket:
                remaining.append(bucket)
            if len(selected) == amount:
                break
        buckets = remaining
    return np.sort(selected)


def direct_balance(meta, train_mask, options):
    options = direct_options(options)
    t = pd.DatetimeIndex(meta.index.get_level_values("time"))
    period = pd.Timedelta(hours=options["train_step_hours"]).value
    sample = t.as_unit("ns").asi8 % period == 0
    positions = np.flatnonzero(train_mask.to_numpy() & sample)
    counts = meta.iloc[positions].label.value_counts()
    if set(counts.index) != {0.0, 1.0}:
        raise ValueError("После шага обучения нет обоих классов.")
    selected = positions
    if options["balance_train"]:
        amount = int(counts.min())
        rng = np.random.default_rng(options["seed"])
        selected = []
        for label in (0, 1):
            pos = positions[meta.iloc[positions].label.eq(label).to_numpy()]
            selected.extend(
                _direct_stratified_positions(pos, meta.iloc[pos].label_group, amount, rng)
            )
    selected = np.sort(selected)
    subset = meta.iloc[selected]
    weights = np.ones(len(selected), dtype=float)
    if options["balance_train"] and options["event_weights"]:
        weights = 1 / subset.label_group.map(subset.label_group.value_counts()).to_numpy(float)
        totals = pd.Series(weights, index=subset.index).groupby(subset.label).sum()
        weights = weights / subset.label.map(totals).to_numpy(float) * len(weights) / 2
    report = pd.DataFrame(
        [
            dict(
                label=label,
                rows=int(subset.label.eq(label).sum()),
                independent_groups=int(subset.loc[subset.label.eq(label), "label_group"].nunique()),
                total_weight=float(weights[subset.label.eq(label).to_numpy()].sum()),
            )
            for label in (0, 1)
        ]
    )
    return (selected, weights, report)
