"""Events Intervals."""

import numpy as np


def label_intervals(values, step):
    """Contiguous labelled spans; missing labels never inherit the last state."""
    if values.empty:
        return []
    text = values.astype("string").fillna("Нет разметки")
    changes = text.ne(text.shift()).fillna(True) | (text.index.to_series().diff() != step)
    groups = np.cumsum(changes.to_numpy(dtype=bool, na_value=True))
    return [
        (part.index[0], part.index[-1] + step, str(part.iloc[0]))
        for _, part in text.groupby(groups)
    ]
