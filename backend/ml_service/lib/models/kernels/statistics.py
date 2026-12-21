"""Statistics numerical implementation, independent of experiment orchestration."""

import numpy as np


def robust_scale(A):
    """Медиана и разброс (межквартильный размах / 1.349) по столбцам; нулевой разброс -> std, иначе 1."""
    A = np.asarray(A, float)
    if A.ndim == 2 and A.shape[1] == 0:
        return (np.zeros(0), np.ones(0))
    if A.shape[0] == 0:
        return (np.zeros(A.shape[1]), np.ones(A.shape[1]))
    q25, med, q75 = np.nanpercentile(A, [25, 50, 75], axis=0)
    sc = (q75 - q25) / 1.349
    std = np.nanstd(A, axis=0)
    sc = np.where(sc > 1e-09, sc, np.where(std > 1e-09, std, 1.0))
    return (np.nan_to_num(med), np.nan_to_num(sc, nan=1.0))


class Linear:
    """Линейная часть: каждый датчик ≈ гребневая регрессия на условия работы и состояния механизмов. Ядерная модель
    работает с остатком — так она не смещается на краях и в редких сочетаниях режима (сезон × нагрузка)."""

    def __init__(self, lam=1.0):
        self.lam = lam

    def _F(self, C, B):
        Cn = np.nan_to_num((np.asarray(C, float) - self.cm) / self.cs)
        return np.hstack([np.ones((len(Cn), 1)), Cn, np.asarray(B, float)])

    def fit(self, X, C, B):
        X = np.asarray(X, float)
        self.cm, self.cs = robust_scale(C)
        F = self._F(C, B)
        reg = self.lam * np.eye(F.shape[1])
        reg[0, 0] = 0
        self.beta = np.zeros((F.shape[1], X.shape[1]))
        ok = ~np.isnan(X)
        full = ok.all(axis=0)
        if full.any():
            self.beta[:, full] = np.linalg.solve(F.T @ F + reg, F.T @ X[:, full])
        for j in np.flatnonzero(~full):
            m = ok[:, j]
            if m.sum() > 3 * F.shape[1]:
                Fm = F[m]
                self.beta[:, j] = np.linalg.solve(Fm.T @ Fm + reg, Fm.T @ X[m, j])
            elif m.any():
                self.beta[0, j] = np.nanmedian(X[:, j])
        return self

    def predict(self, C, B):
        return self._F(C, B) @ self.beta


def strata(load, B, n_bins=10):
    """Номер «режима» каждой строки: квантиль нагрузки × сочетание состояний механизмов."""
    load = np.asarray(load, float)
    ok = np.isfinite(load)
    edges = (
        np.unique(np.nanpercentile(load[ok], np.linspace(0, 100, n_bins + 1)))
        if ok.any()
        else np.array([0.0])
    )
    lb = np.clip(
        np.searchsorted(edges, np.nan_to_num(load), side="right") - 1, 0, max(len(edges) - 2, 0)
    )
    if B.shape[1]:
        _, pat = np.unique((B > 0.5).astype(np.int8), axis=0, return_inverse=True)
        pat = np.asarray(pat).ravel()
    else:
        pat = np.zeros(len(load), int)
    return lb * 10000 + pat


def stratified_rows(cells, n, rng, min_per_cell=5):
    """n строк так, чтобы каждый режим был представлен (редкие — не меньше min_per_cell), остальное — пропорционально."""
    m = len(cells)
    if m <= n:
        return np.arange(m)
    uniq, inv, cnt = np.unique(cells, return_inverse=True, return_counts=True)
    take = np.minimum(cnt, np.maximum(min_per_cell, np.floor(cnt / m * n).astype(int)))
    while take.sum() > n:
        take[np.argmax(take)] -= 1
    rows = []
    for k in range(len(uniq)):
        idx = np.flatnonzero(inv == k)
        rows.append(np.sort(rng.choice(idx, take[k], replace=False)))
    return np.sort(np.concatenate(rows))


def find_neighbors(Xn, k=10, min_corr=0.3, max_rows=4000, seed=0):
    """Для каждого датчика — до k самых связанных с ним других датчиков (|корреляция| ≥ min_corr) по обучающим данным.
    Возвращает массив p × k (−1 — пусто)."""
    import pandas as pd

    n, p = Xn.shape
    rng = np.random.default_rng(seed)
    rows = np.arange(n) if n <= max_rows else np.sort(rng.choice(n, max_rows, replace=False))
    C = pd.DataFrame(Xn[rows]).corr(min_periods=100).abs().to_numpy(copy=True)
    np.fill_diagonal(C, -1)
    C = np.nan_to_num(C, nan=-1)
    out = np.full((p, k), -1, dtype=np.int32)
    for j in range(p):
        order = np.argsort(-C[j])[:k]
        good = order[C[j, order] >= min_corr]
        out[j, : len(good)] = good
    return out
