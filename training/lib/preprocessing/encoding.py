"""Frozen categorical and numeric encoding shared by training and inference."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


def categorical_values(values):
    """Numeric state 1 must not turn into a new category '1.0' after a gap."""

    def text(value):
        if pd.isna(value):
            return "__MISSING__"
        if (
            isinstance(value, (float, np.floating))
            and np.isfinite(value)
            and float(value).is_integer()
        ):
            return str(int(value))
        return str(value)

    return values.astype(object).map(text)


@dataclass
class FrozenEncoder:
    """Fixed native categories for CatBoost; fixed one-hot basis for numerical baselines."""

    columns: list
    categories: dict
    medians: dict
    scales: dict

    @classmethod
    def fit(cls, frame):
        cat = {
            c: sorted(frame[c].astype("string").fillna("__MISSING__").astype(str).unique())
            for c in frame
            if not pd.api.types.is_numeric_dtype(frame[c])
        }
        numeric = frame.drop(columns=list(cat)).astype(float)
        q = numeric.quantile([0.25, 0.5, 0.75])
        scales = (
            ((q.loc[0.75] - q.loc[0.25]) / 1.349)
            .replace(0, np.nan)
            .fillna(numeric.std())
            .fillna(1.0)
            .clip(lower=1e-09)
        )
        return cls(list(frame), cat, q.loc[0.5].fillna(0).to_dict(), scales.to_dict())

    def native(self, frame):
        columns = {}
        for c in self.columns:
            values = frame[c] if c in frame else pd.Series(np.nan, index=frame.index)
            columns[c] = (
                values.astype("string").fillna("__MISSING__").astype(str)
                if c in self.categories
                else pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
            )
        return pd.DataFrame(columns, index=frame.index)

    def numeric(self, frame):
        f = self.native(frame)
        parts = []
        for c in self.columns:
            if c in self.categories:
                parts.extend([(f[c] == v).to_numpy(float) for v in self.categories[c]])
                parts.append((~f[c].isin(self.categories[c])).to_numpy(float))
            else:
                parts.extend(
                    [
                        ((f[c] - self.medians[c]) / self.scales[c]).fillna(0).to_numpy(float),
                        f[c].isna().to_numpy(float),
                    ]
                )
        return np.column_stack(parts)
