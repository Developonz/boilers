"""Classical full-vector reconstruction for related AAKR and MSET."""

import numpy as np
import pandas as pd

from .kernel import KernelPredictor


class RelatedKernelModel(KernelPredictor):
    """Classical autoassociative reconstruction with one complete sensor vector."""

    sensor_input_mode = "all"

    def _numeric_features(self, features):
        parts = []
        for c in self.encoder.columns:
            if c in self.encoder.categories:
                values = features[c].astype("string")
                categories = self.encoder.categories[c]
                parts.extend((values.eq(v).to_numpy(float) for v in categories))
                parts.append((~values.isin(categories)).to_numpy(float))
            else:
                parts.append(
                    ((features[c] - self.encoder.medians[c]) / self.encoder.scales[c]).to_numpy(
                        float
                    )
                )
        return np.column_stack(parts) if parts else np.empty((len(features), 0))

    @staticmethod
    def _conditions(features):
        return features.loc[:, [c for c in features if not c.startswith("sensor::")]]

    @classmethod
    def complete_vectors(cls, features, targets):
        f = cls._conditions(features)
        numeric = f.select_dtypes(include="number")
        return (
            f.notna().all(axis=1)
            & np.isfinite(numeric).all(axis=1)
            & np.isfinite(targets).all(axis=1)
        )

    def fit_initial(self, features, targets):
        complete = self.complete_vectors(features, targets)
        if complete.sum() < self.cfg["min_sensor_rows"]:
            raise ValueError(
                f"Classical {self.method}: {int(complete.sum())} complete training vectors; required {self.cfg['min_sensor_rows']}"
            )
        self.vector_diagnostics = dict(
            input_rows=len(targets),
            complete_rows=int(complete.sum()),
            incomplete_rows=int((~complete).sum()),
        )
        super().fit_initial(self._conditions(features.loc[complete]), targets.loc[complete])
        self.related_diagnostics = [
            dict(
                target=c,
                input="все проверяемые датчики, включая сам датчик",
                input_count=len(self.targets),
                includes_self=True,
                source="classical_all",
                estimator="full_memory_MSET" if self.method == "MSET" else "AAKR",
            )
            for c in self.targets
        ]
        return self

    def update(self, features, targets):
        complete = self.complete_vectors(features, targets)
        self.vector_diagnostics = dict(
            input_rows=len(targets),
            complete_rows=int(complete.sum()),
            incomplete_rows=int((~complete).sum()),
        )
        if not complete.any():
            return self
        return super().update(self._conditions(features.loc[complete]), targets.loc[complete])

    def expected(self, features, actual, **kwargs):
        complete = self.complete_vectors(features, actual.reindex(columns=self.targets))
        median = pd.DataFrame(np.nan, index=features.index, columns=self.targets)
        spread = median.copy()
        if complete.any():
            m, s = super().expected(
                self._conditions(features.loc[complete]), actual.loc[complete], **kwargs
            )
            median.loc[complete] = m
            spread.loc[complete] = s
        return (median, spread)
