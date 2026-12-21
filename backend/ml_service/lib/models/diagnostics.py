"""Operating-domain coverage of fitted memory."""

import pandas as pd


def operating_support(model, features):
    memory = getattr(model, "memory_f", None)
    if memory is None or not len(memory):
        return pd.DataFrame(dict(regime_seen=False, load_extrapolation=True), index=features.index)
    cats = [c for c in memory if c in features and (not pd.api.types.is_numeric_dtype(memory[c]))]
    if cats:
        known = (
            memory[cats].astype("string").fillna("__MISSING__").astype(str).agg("|".join, axis=1)
        )
        query = (
            features[cats].astype("string").fillna("__MISSING__").astype(str).agg("|".join, axis=1)
        )
        seen = query.isin(set(known))
    else:
        seen = pd.Series(True, index=features.index)
    load = features.attrs.get("load_column")
    outside = pd.Series(False, index=features.index)
    if load in memory:
        x = pd.to_numeric(features[load], errors="coerce")
        past = pd.to_numeric(memory[load], errors="coerce")
        outside = ~x.between(past.min(), past.max())
    conditions = [
        c
        for c in features.attrs.get("condition_columns", [])
        if c in memory and pd.api.types.is_numeric_dtype(memory[c])
    ]
    ranges = {}
    constant = {}
    for c in conditions:
        past = pd.to_numeric(memory[c], errors="coerce").dropna()
        query = pd.to_numeric(features[c], errors="coerce")
        if not len(past):
            continue
        ranges[c] = (~query.between(past.min(), past.max())).where(query.notna()).astype(float)
        if past.nunique() == 1:
            constant[c] = query.sub(past.iloc[0]).abs().gt(1e-09).where(query.notna()).astype(float)
    return pd.DataFrame(
        dict(
            regime_seen=seen,
            load_extrapolation=outside,
            condition_extrapolation_fraction=pd.DataFrame(ranges, index=features.index).mean(
                axis=1
            ),
            constant_condition_changed=pd.DataFrame(constant, index=features.index).max(axis=1),
        ),
        index=features.index,
    )
