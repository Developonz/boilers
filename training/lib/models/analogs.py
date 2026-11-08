"""Analog detector and incremental linear statistics."""

import numpy as np

from .base import NormalModel
from .statistics import LinearStats


class AnalogsModel(NormalModel):
    """Linear baseline plus nearest normal operating examples."""

    algorithm = "analogs"

    def _fit_backend(self, features, targets):
        c, y = (self._numeric_features(features), targets.to_numpy(float))
        self.stats = LinearStats(c.shape[1] + 1, y.shape[1])
        self.stats.update(np.column_stack([np.ones(len(c)), c]), y)
        self._rebuild_memory()

    def _update_backend(self, features, targets):
        c = self._numeric_features(features)
        f = np.column_stack([np.ones(len(c)), c])
        self.stats.update(f, targets.to_numpy(float))

    def _rebuild_backend(self):
        c = self._numeric_features(self.memory_f)
        y = self.memory_y.to_numpy(float)
        from sklearn.neighbors import NearestNeighbors

        self.memory_c = c
        self.residual_memory = y - np.column_stack([np.ones(len(c)), c]) @ self.stats.beta
        self.nn = NearestNeighbors(n_neighbors=min(self.cfg["neighbors"], len(c))).fit(c)

    def _predict_core(
        self, features, actual, med, spread, prediction_input=None, diagnostic_start=None
    ):
        n = len(features)
        c = self._numeric_features(features)
        for start in range(0, n, 128):
            pos = slice(start, min(n, start + 128))
            _, nb = self.nn.kneighbors(c[pos])
            with np.errstate(all="ignore"):
                q = np.nanquantile(self.residual_memory[nb], [0.25, 0.5, 0.75], axis=1)
            med[pos] = q[1] + np.column_stack([np.ones(len(c[pos])), c[pos]]) @ self.stats.beta
            spread[pos] = np.maximum((q[2] - q[0]) / 1.349, self.floor)
        return (med, spread, [])
