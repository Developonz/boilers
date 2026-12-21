"""Aakr numerical implementation, independent of experiment orchestration."""

import numpy as np

from .statistics import Linear, find_neighbors, robust_scale, strata, stratified_rows


class AAKR:
    name = "AAKR"

    def __init__(
        self,
        memory=1500,
        neighbors=10,
        h=0.7,
        h_grid=(0.4, 0.7, 1.0, 1.5),
        cond_weight=1.0,
        state_weight=2.0,
        mode="per_sensor",
        robust=True,
        robust_thr=3.0,
        linear=True,
        seed=0,
    ):
        self.memory, self.k, self.h, self.h_grid = (memory, neighbors, h, tuple(h_grid))
        self.linear = linear
        self.cond_weight, self.state_weight, self.mode = (cond_weight, state_weight, mode)
        self.robust, self.robust_thr, self.seed = (robust, robust_thr, seed)

    def _cond(self, C, B):
        Cn = (np.asarray(C, float) - self.cm) / self.cs * self.cond_weight
        return np.hstack([Cn, np.asarray(B, float) * self.state_weight]) if B.shape[1] else Cn

    def fit(self, X, C, B, nb=None, memory_indices=None):
        X, C, B = (np.asarray(X, float), np.asarray(C, float), np.asarray(B, float))
        self.lin = Linear().fit(X, C, B) if self.linear else None
        if self.lin is not None:
            X = X - self.lin.predict(C, B)
        self.xm, self.xs = robust_scale(X)
        self.cm, self.cs = robust_scale(C)
        Xn = (X - self.xm) / self.xs
        self.nb = (
            nb
            if nb is not None
            else np.empty((X.shape[1], 0), dtype=np.int32)
            if self.mode == "all"
            else find_neighbors(Xn, self.k, seed=self.seed)
        )
        rng = np.random.default_rng(self.seed)
        rows = (
            self._memory_rows(Xn, C, B, rng)
            if memory_indices is None
            else np.asarray(memory_indices, dtype=int)
        )
        self.Mc = self._cond(C[rows], B[rows]).astype(np.float32)
        self.Mx = Xn[rows].astype(np.float32)
        self.p = X.shape[1]
        return self

    def _memory_rows(self, Xn, C, B, rng):
        """Векторы памяти: равномерно по режимам (квантиль нагрузки × сочетание состояний). Нагрузка — первое условие;
        у классического варианта (без отдельных условий) — столбец датчиков strat_col (датчик работы котла)."""
        sc = getattr(self, "strat_col", None)
        load = Xn[:, sc] if sc is not None else C[:, 0] if C.shape[1] else np.zeros(len(Xn))
        return stratified_rows(strata(load, B), self.memory, rng)

    def predict(self, X, C, B, cols=None, h=None, chunk=32, distance_offset=None):
        """Ожидание (исходные единицы) и разброс (масштаб датчика) для строк; cols — только эти датчики."""
        h = self.h if h is None else h
        X, C, B = (np.asarray(X, float), np.asarray(C, float), np.asarray(B, float))
        n, p = X.shape
        cols = np.arange(p) if cols is None else np.asarray(cols)
        E = np.full((n, p), np.nan)
        local_spread = getattr(self, "spread_mode", "statistical") == "local"
        S = np.full((n, p), np.nan) if local_spread else np.broadcast_to(self.xs, E.shape).copy()
        lin = self.lin.predict(C, B) if getattr(self, "lin", None) is not None else 0.0
        Xn = ((X - lin - self.xm) / self.xs).astype(np.float32)
        A = self._cond(C, B).astype(np.float32)
        distance_columns = getattr(self, "distance_columns", None)
        query_coordinates = A if distance_columns is None else A[:, distance_columns]
        memory_coordinates = self.Mc if distance_columns is None else self.Mc[:, distance_columns]
        q = query_coordinates.shape[1]
        for a in range(0, n, chunk):
            sl = slice(a, min(a + chunk, n))
            xq, aq = (Xn[sl], A[sl])
            dc = ((query_coordinates[sl, None, :] - memory_coordinates[None]) ** 2).sum(-1)
            if getattr(self, "full_memory", False):
                dc = ((aq.astype(float)[:, None, :] - self.Mc.astype(float)[None]) ** 2).sum(-1)
            if distance_offset is not None and distance_columns is None:
                # Offset is expressed in mean-square-distance units.
                dc += distance_offset[sl] * max(1, q + self.p)
            if self.mode == "conditions_only":
                T = V = None
            else:
                T = (xq[:, None, :] - self.Mx[None]) ** 2
                V = ~np.isnan(T)
                T = np.nan_to_num(T, copy=False)
            local_h = np.asarray(h)[sl, None] if np.ndim(h) else h
            extra = (
                {"distance_offset": distance_offset[sl]}
                if distance_offset is not None and distance_columns is not None
                else {}
            )
            if local_spread:
                extra["with_scale"] = True
            result = self._estimate(xq, dc, T, V, q, cols, local_h, flagged=None, **extra)
            Eb, Sb = result if local_spread else (result, None)
            if getattr(self, "soft_penalty", False):
                residual = np.abs(xq - Eb)
                ratio = residual / self.penalty_threshold
                penalty = 1 / (1 + np.power(np.maximum(ratio, 0), self.penalty_power))
                penalty = np.where(ratio > 1, penalty, 1.0)
                maximum = max(1, int(np.ceil(self.p * self.max_penalty_fraction)))
                order = np.argsort(-np.nan_to_num(residual, nan=0), axis=1)
                selected = np.zeros_like(penalty, dtype=bool)
                np.put_along_axis(selected, order[:, :maximum], True, axis=1)
                penalty = np.where(selected & np.isfinite(penalty), penalty, 1.0)
                if np.any(penalty < 1):
                    result = self._estimate(
                        xq, dc, T, V, q, cols, local_h, flagged=None, penalties=penalty, **extra
                    )
                    Eb, Sb = result if local_spread else (result, None)
            if self.robust:
                F = np.abs(xq - Eb) > self.robust_thr
                F &= ~np.isnan(xq)
                if F.any():
                    result = self._estimate(xq, dc, T, V, q, cols, local_h, flagged=F, **extra)
                    Eb2, Sb2 = result if local_spread else (result, None)
                    replace = np.isfinite(Eb2)
                    Eb = np.where(replace, Eb2, Eb)
                    if local_spread:
                        Sb = np.where(replace, Sb2, Sb)
            E[sl] = Eb * self.xs + self.xm
            if local_spread:
                S[sl] = Sb * self.xs
        E = E + lin
        return (E, S)

    def _combine(self, d2, Mt0, ok, h, xq, cols, flagged, with_scale=False):
        """Ожидания по расстояниям до памяти (строки × память × датчики): ядерное среднее."""
        minimum = d2.min(axis=1, keepdims=True)
        d2 = d2 - np.where(np.isfinite(minimum), minimum, 0)
        width = h[:, :, None] if np.ndim(h) == 2 else h
        W = np.exp(-d2 / (width * width))
        num = (W * Mt0[None]).sum(1)
        den = (W * ok[None]).sum(1)
        mean = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        if not with_scale:
            return mean
        # Accumulate moments in float64; use the very same final weights as the mean.
        weights = W.astype(float)
        values = Mt0.astype(float)
        mass = (weights * ok[None]).sum(1)
        precise_mean = (weights * values[None]).sum(1) / np.where(mass > 0, mass, 1)
        second = (weights * np.square(values)[None]).sum(1)
        squared_weights = (np.square(weights) * ok[None]).sum(1)
        return mean, self._spread(precise_mean, second, mass, squared_weights)

    def _spread(self, mean, second, den, squared_weights):
        safe = np.where(den > 0, den, 1)
        variance = np.maximum(second / safe - np.square(mean.astype(float)), 0)
        effective = np.square(den.astype(float)) / np.maximum(squared_weights, 1e-300)
        valid = (den > 0) & (effective >= getattr(self, "spread_min_effective", 5.0))
        return np.where(valid, np.sqrt(variance), np.nan)

    def _weights(self, dc, ds, cnt, q, h, distance_offset=None):
        d2 = (dc + ds) / np.maximum(q + cnt, 1)
        if distance_offset is not None:
            d2 = d2 + distance_offset
        minimum = d2.min(axis=1, keepdims=True)
        d2 = d2 - np.where(np.isfinite(minimum), minimum, 0)
        return np.exp(-d2 / (h * h))

    def _wmean(self, w, m):
        ok = ~np.isnan(m)
        sw = w[:, ok].sum(1)
        return np.where(sw > 0, w[:, ok] @ m[ok] / np.where(sw > 0, sw, 1), np.nan)

    def _adj(self):
        """A[n, j] = 1, если датчик n — вход датчика j (матрица входов для расчёта всех датчиков одним умножением)."""
        if getattr(self, "_A", None) is None:
            A = np.zeros((self.p, self.p), np.float32)
            for j in range(self.p):
                idx = self.nb[j][self.nb[j] >= 0]
                A[idx, j] = 1.0
            self._A = A
        return self._A

    def __getstate__(self):
        d = self.__dict__.copy()
        d.pop("_A", None)
        d.pop("_full_factor_cache", None)
        return d

    def _estimate(
        self,
        xq,
        dc,
        T,
        V,
        q,
        cols,
        h,
        flagged,
        penalties=None,
        distance_offset=None,
        with_scale=False,
    ):
        nrow = len(xq)
        M, p = self.Mx.shape
        Eb = np.full((nrow, self.p), np.nan, dtype=np.float32)
        Sb = np.full((nrow, self.p), np.nan) if with_scale else None
        Mt = self.Mx[:, cols]
        ok = ~np.isnan(Mt)
        Mt0 = np.where(ok, Mt, 0.0).astype(np.float32)
        if self.mode in ("all", "conditions_only"):
            if self.mode == "conditions_only":
                w = self._weights(dc, 0, 0, q, h, distance_offset)
            else:
                Vf = V if flagged is None else V & ~flagged[:, None, :]
                if penalties is not None:
                    Vf = Vf * penalties[:, None, :]
                w = self._weights(dc, (T * Vf).sum(-1), Vf.sum(-1), q, h, distance_offset)
            num, den = (w @ Mt0, w @ ok.astype(np.float32))
            Eb[:, cols] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
            if with_scale:
                weights, values = w.astype(float), Mt0.astype(float)
                mass = weights @ ok.astype(float)
                precise_mean = (weights @ values) / np.where(mass > 0, mass, 1)
                Sb[:, cols] = self._spread(
                    precise_mean,
                    weights @ np.square(values),
                    mass,
                    np.square(weights) @ ok.astype(float),
                )
                return Eb, Sb
            return Eb
        if self.mode == "all_other":
            Vf = V if flagged is None else V & ~flagged[:, None, :]
            weighted = T * Vf
            ds = weighted.sum(-1, keepdims=True, dtype=np.float64) - weighted[:, :, cols]
            cnt = Vf.sum(-1, keepdims=True) - Vf[:, :, cols].astype(np.int32)
            d2 = (dc[:, :, None] + ds) / np.maximum(q + cnt, 1)
            if distance_offset is not None:
                d2 += distance_offset[:, :, None]
            result = self._combine(
                d2, Mt0, ok, h, xq, cols, flagged, **({"with_scale": True} if with_scale else {})
            )
            if with_scale:
                Eb[:, cols], Sb[:, cols] = result
                return Eb, Sb
            Eb[:, cols] = result
            return Eb
        A = self._adj()[:, cols]
        if penalties is not None:
            DS = np.empty((nrow, M, len(cols)), np.float32)
            CNT = np.empty_like(DS)
            rows = np.arange(nrow)
            for b in rows:
                Ab = A * penalties[b, :, None]
                DS[b], CNT[b] = T[b] @ Ab, V[b].astype(np.float32) @ Ab
        elif flagged is None:
            DS = (T.reshape(-1, p) @ A).reshape(nrow, M, -1)
            CNT = (V.reshape(-1, p).astype(np.float32) @ A).reshape(nrow, M, -1)
            rows = np.arange(nrow)
        else:
            need = flagged.astype(np.float32) @ A > 0
            rows = np.flatnonzero(need.any(axis=1))
            if not len(rows):
                return (Eb, Sb) if with_scale else Eb
            DS = np.empty((len(rows), M, len(cols)), np.float32)
            CNT = np.empty_like(DS)
            for r_, b in enumerate(rows):
                Ab = A * (~flagged[b])[:, None]
                DS[r_], CNT[r_] = (T[b] @ Ab, V[b].astype(np.float32) @ Ab)
        d2 = (dc[rows][:, :, None] + DS) / np.maximum(q + CNT, 1)
        if distance_offset is not None:
            d2 += distance_offset[rows, :, None]
        result = self._combine(
            d2,
            Mt0,
            ok,
            h[rows] if np.ndim(h) else h,
            xq[rows],
            cols,
            None if flagged is None else flagged[rows],
            **({"with_scale": True} if with_scale else {}),
        )
        if with_scale:
            Eb[np.ix_(rows, cols)], Sb[np.ix_(rows, cols)] = result
        else:
            Eb[np.ix_(rows, cols)] = result
        if flagged is not None:
            keep = np.zeros((nrow, self.p), bool)
            keep[np.ix_(rows, cols)] = need[rows]
            Eb[~keep] = np.nan
            if with_scale:
                Sb[~keep] = np.nan
        return (Eb, Sb) if with_scale else Eb
