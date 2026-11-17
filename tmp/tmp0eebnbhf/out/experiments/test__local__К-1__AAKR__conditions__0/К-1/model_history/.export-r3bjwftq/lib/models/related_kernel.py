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
                estimator="full_memory_MSET" if self.method == "MSET" else self.method,
            )
            for c in self.targets
        ]
        return self

    def update(self, features, targets, *, memory_history=None):
        complete = self.complete_vectors(features, targets)
        self.vector_diagnostics = dict(
            input_rows=len(targets),
            complete_rows=int(complete.sum()),
            incomplete_rows=int((~complete).sum()),
        )
        if not complete.any():
            return self
        extra = (
            {"memory_history": (self._conditions(memory_history[0]), memory_history[1])}
            if memory_history is not None
            else {}
        )
        return super().update(
            self._conditions(features.loc[complete]), targets.loc[complete], **extra
        )

    def expected(self, features, actual, **kwargs):
        complete = self.complete_vectors(features, actual.reindex(columns=self.targets))
        median = pd.DataFrame(np.nan, index=features.index, columns=self.targets)
        spread = median.copy()
        if hasattr(self, "aakr_settings"):
            median.attrs["aakr_support"] = pd.DataFrame(
                {
                    "aakr_context_distance": np.nan,
                    "aakr_effective_context_analogs": 0.0,
                    "aakr_supported": False,
                    "aakr_support_limit": self.aakr_support_limit,
                    "aakr_bandwidth": self.kernel.h,
                },
                index=features.index,
            ).to_dict("records")
            if getattr(self, "uses_local_spread", False):
                for row in median.attrs["aakr_support"]:
                    row["aakr_local_scale_coverage"] = 0.0
        if complete.any():
            m, s = super().expected(
                self._conditions(features.loc[complete]), actual.loc[complete], **kwargs
            )
            median.loc[complete] = m
            spread.loc[complete] = s
            if "aakr_support" in m.attrs:
                support = pd.DataFrame(median.attrs["aakr_support"], index=features.index)
                support.loc[complete] = pd.DataFrame(m.attrs["aakr_support"], index=m.index)
                median.attrs["aakr_support"] = support.to_dict("records")
        return (median, spread)


class RobustRelatedKernelModel(RelatedKernelModel):
    """Full-vector AAKR with soft penalties for sparse abnormal input channels."""
