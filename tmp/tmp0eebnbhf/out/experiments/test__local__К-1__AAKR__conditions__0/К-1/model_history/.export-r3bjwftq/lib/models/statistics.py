"""Incremental linear sufficient statistics."""

import numpy as np


class LinearStats:
    """Per-target sufficient statistics with missing targets excluded."""

    def __init__(self, width, targets, ridge=1.0):
        self.xx = np.zeros((targets, width, width))
        self.xy = np.zeros((width, targets))
        self.count = np.zeros(targets, int)
        self.ridge = ridge

    def update(self, features, y):
        for j in range(y.shape[1]):
            good = np.isfinite(y[:, j]) & np.isfinite(features).all(axis=1)
            x = features[good]
            self.xx[j] += x.T @ x
            self.xy[:, j] += x.T @ y[good, j]
            self.count[j] += int(good.sum())
        reg = np.eye(features.shape[1]) * self.ridge
        reg[0, 0] = 1e-09
        self.beta = np.column_stack(
            [np.linalg.solve(self.xx[j] + reg, self.xy[:, j]) for j in range(y.shape[1])]
        )
        return self.beta
