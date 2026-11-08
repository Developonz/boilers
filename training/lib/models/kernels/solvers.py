"""Solvers numerical implementation, independent of experiment orchestration."""

import numpy as np


def spd_solve(G, s):
    """Решение G·w = s для пачки малых симметричных положительно определённых матриц (Холецкий, векторно по пачке:
    np.linalg.solve на тысячах матриц 20×20 в десятки раз медленнее)."""
    with np.errstate(all="ignore"):
        return _chol_solve(G, s)


def _chol_solve(G, s):
    b, K, _ = G.shape
    L = np.zeros_like(G)
    for j in range(K):
        d = np.sqrt(np.maximum(G[:, j, j] - (L[:, j, :j] ** 2).sum(1), 1e-10))
        L[:, j, j] = d
        if j + 1 < K:
            L[:, j + 1 :, j] = (
                G[:, j + 1 :, j] - np.einsum("bik,bk->bi", L[:, j + 1 :, :j], L[:, j, :j])
            ) / d[:, None]
    y = np.zeros_like(s)
    for i in range(K):
        y[:, i] = (s[:, i] - (L[:, i, :i] * y[:, :i]).sum(1)) / L[:, i, i]
    w = np.zeros_like(s)
    for i in range(K - 1, -1, -1):
        w[:, i] = (y[:, i] - (L[:, i + 1 :, i] * w[:, i + 1 :]).sum(1)) / L[:, i, i]
    return w
