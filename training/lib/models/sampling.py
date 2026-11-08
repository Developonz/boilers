"""Representative selection for replay and model memory."""

import numpy as np
import pandas as pd


def balanced_rows(features, limit):
    """Deterministic coverage of load ranges, units and categorical operating states."""
    if len(features) <= limit:
        return np.arange(len(features))
    cats = [c for c in features if not pd.api.types.is_numeric_dtype(features[c])]
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(features[c])]
    load = features.attrs.get("load_column")
    if load in numeric:
        numeric = [load] + [c for c in numeric if c != load]
    strata = (
        features[cats].astype("string").fillna("__MISSING__").astype(str).agg("|".join, axis=1)
        if cats
        else pd.Series("", index=features.index)
    )
    if numeric:
        x = pd.to_numeric(features[numeric[0]], errors="coerce")
        bins = (
            pd.qcut(x, min(10, max(1, x.nunique())), duplicates="drop").astype(str)
            if x.nunique() > 1
            else pd.Series("0", index=x.index)
        )
        strata = strata + "|" + bins
    cells = [np.flatnonzero(strata.to_numpy() == s) for s in sorted(strata.unique())]
    chosen = []
    sequences = [
        cell[np.linspace(0, len(cell) - 1, min(len(cell), limit)).astype(int)] for cell in cells
    ]
    for rank in range(limit):
        for seq in sequences:
            if rank < len(seq):
                chosen.append(seq[rank])
                if len(chosen) == limit:
                    return np.sort(chosen)
    return np.sort(chosen)
