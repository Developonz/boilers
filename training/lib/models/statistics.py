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
        finite = np.isfinite(y) & np.isfinite(features).all(axis=1)[:, None]
        masks, inverse = np.unique(np.packbits(finite.T, axis=1), axis=0, return_inverse=True)
        for group in range(len(masks)):
            cols = np.flatnonzero(inverse == group)
            good = finite[:, cols[0]]
            x = features[good]
            self.xx[cols] += x.T @ x
            self.xy[:, cols] += x.T @ y[np.ix_(good, cols)]
            self.count[cols] += int(good.sum())
        reg = np.eye(features.shape[1]) * self.ridge
        reg[0, 0] = 1e-09
        self.beta = np.empty_like(self.xy)
        # Targets with identical accumulated histories share one factorization.
        groups = {}
        for j, matrix in enumerate(self.xx):
            groups.setdefault(matrix.tobytes(), []).append(j)
        for cols in groups.values():
            self.beta[:, cols] = np.linalg.solve(self.xx[cols[0]] + reg, self.xy[:, cols])
        return self.beta
