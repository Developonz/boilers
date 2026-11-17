"""Declared boiler load: a physical channel or a complete sum of steam lines."""

import numpy as np
import pandas as pd


def load_from_components(frame, definition):
    """Rebuild a derived load identically in preparation and portable inference.

    Missing/non-finite components mean unknown total, never a partial sum or 0.
    """
    if not definition:
        return frame
    sources = definition["sources"]
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("Load components must be nonempty and unique")
    def numeric(col):
        if pd.api.types.is_numeric_dtype(col):
            return pd.to_numeric(col, errors="coerce")
        return pd.to_numeric(col.astype(str).str.replace("\xa0", "", regex=False)
                             .str.replace(" ", "", regex=False)
                             .str.replace(",", ".", regex=False), errors="coerce")

    values = frame.reindex(columns=sources).apply(numeric)
    total = values.replace([np.inf, -np.inf], np.nan).sum(axis=1, min_count=len(sources))
    return frame.assign(**{definition["column"]: total})
