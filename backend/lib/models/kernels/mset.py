"""Mset numerical implementation, independent of experiment orchestration."""

import numpy as np

from .aakr import AAKR
from .solvers import spd_solve


class MSET(AAKR):
    name = "MSET"

    def __init__(
        self,
        memory=1500,
        local=20,
        neighbors=10,
        h=0.7,
        h_grid=(0.4, 0.7, 1.0),
        lam=1.0,
        cond_weight=1.0,
        state_weight=2.0,
        mode="per_sensor",
        robust=True,
        robust_thr=3.0,
        linear=True,
        seed=0,
    ):
        super().__init__(
            memory=memory,
            neighbors=neighbors,
            h=h,
            h_grid=h_grid,
            cond_weight=cond_weight,
            state_weight=state_weight,
            mode=mode,
            robust=robust,
            robust_thr=robust_thr,
            linear=linear,
            seed=seed,
        )
        self.local, self.lam = (local, lam)

    def _estimate(self, xq, dc, T, V, q, cols, h, flagged):
        """mode='all' — классический MSET: K ближайших векторов памяти по одному расстоянию по всем датчикам (сам датчик
        тоже входит) и веса с учётом их сходства между собой; иначе — по датчикам (как AAKR, см. _local)."""
        if self.mode != "all":
            return super()._estimate(xq, dc, T, V, q, cols, h, flagged)
        if getattr(self, "full_memory", False):
            return self._full_estimate(xq, dc, T, V, q, cols, h, flagged)
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            nrow, M, p = T.shape
            Vf = V if flagged is None else V & ~flagged[:, None, :]
            d2 = (dc + (T * Vf).sum(-1)) / np.maximum(q + Vf.sum(-1), 1)
            K = min(self.local, M)
            kk = np.argpartition(d2, K - 1, axis=1)[:, :K]
            dk = np.take_along_axis(d2, kk, axis=1)
            s = np.exp(-(dk - dk.min(1, keepdims=True)) / (h * h)).astype(np.float32)
            Ck = self.Mc[kk]
            Xk = self.Mx[kk]
            dist = ((Ck[:, :, None] - Ck[:, None]) ** 2).sum(-1)
            Tk = (Xk[:, :, None] - Xk[:, None]) ** 2
            Vk = ~np.isnan(Tk)
            dist = dist + np.where(Vk, Tk, 0.0).sum(-1)
            G = np.exp(-dist / np.maximum(q + Vk.sum(-1), 1) / (h * h)).astype(np.float32)
            G += self.lam * np.eye(K, dtype=np.float32)
            w = spd_solve(G, s)
            sw = w.sum(-1)
            bad = ~np.isfinite(sw) | (np.abs(sw) < 1e-06)
            w = np.where(bad[:, None], s, w)
            Mt = Xk[:, :, cols]
            ok = ~np.isnan(Mt)
            num = (w[:, :, None] * np.where(ok, Mt, 0.0)).sum(1)
            den = (w[:, :, None] * ok).sum(1)
            Eb = np.full((nrow, self.p), np.nan, dtype=np.float32)
            Eb[:, cols] = np.where(
                np.abs(den) > 1e-12, num / np.where(np.abs(den) > 1e-12, den, 1.0), np.nan
            )
            return Eb

    def _full_estimate(self, xq, dc, T, V, q, cols, h, flagged):
        """Classical MSET: D @ pinv(D.T ⊗ D) @ (D.T ⊗ x), no ridge or imputation."""
        from scipy.linalg import pinvh

        if self.lam != 0 or flagged is not None:
            raise ValueError("Classical MSET requires lam=0 and robust=False")
        if not (
            np.isfinite(self.Mx).all() and np.isfinite(self.Mc).all() and np.isfinite(xq).all()
        ):
            raise ValueError("Classical MSET requires complete dictionary and query vectors")
        token = float(h)
        cache = self.__dict__.get("_full_factor_cache")
        if cache is None or cache[0] != token:
            z = np.hstack([self.Mc, self.Mx]).astype(float)
            squares = (z * z).sum(-1)
            distance = (
                np.maximum(squares[:, None] + squares[None, :] - 2 * (z @ z.T), 0.0) / z.shape[1]
            )
            gram = np.exp(-distance / (h * h))
            inverse, rank = pinvh(gram, rtol=1e-10, return_rank=True, check_finite=True)
            self.dictionary_rank = int(rank)
            self._full_factor_cache = (token, inverse)
        inverse = self._full_factor_cache[1]
        ds = ((xq.astype(float)[:, None, :] - self.Mx.astype(float)[None]) ** 2).sum(-1)
        rhs = np.exp(-(dc + ds) / (q + self.p) / (h * h))
        weights = rhs @ inverse
        if not np.isfinite(weights).all():
            raise ValueError("Nonfinite full-memory MSET weights")
        out = np.full((len(xq), self.p), np.nan, dtype=np.float32)
        out[:, cols] = weights @ self.Mx[:, cols]
        return out

    def _memory_rows(self, Xn, C, B, rng):
        base = super()._memory_rows(Xn, C, B, rng)
        ext = []
        for col in list(Xn.T) + list(self._cond(C, B).T):
            ok = np.flatnonzero(~np.isnan(col))
            if len(ok) < 20:
                continue
            lo, hi = np.percentile(col[ok], [0.5, 99.5])
            ext += [ok[np.argmin(np.abs(col[ok] - lo))], ok[np.argmin(np.abs(col[ok] - hi))]]
        return np.unique(np.r_[base, np.array(ext, int)])

    def _combine(self, d2, Mt0, ok, h, xq, cols, flagged):
        with np.errstate(invalid="ignore", over="ignore"):
            return self._local(d2, Mt0, ok, h, xq, cols, flagged)

    def _local(self, d2, Mt0, ok, h, xq, cols, flagged, block=48):
        nrow, M, nc = d2.shape
        K = min(self.local, M)
        block = min(block, max(1, 2000000 // max(1, nrow * K * K * self.nb.shape[1])))
        cols = np.asarray(cols)
        d2 = np.where(ok.T[None], d2.transpose(0, 2, 1), np.inf)
        kk = np.argpartition(d2, K - 1, axis=2)[:, :, :K]
        dk = np.take_along_axis(d2, kk, axis=2).transpose(0, 2, 1)
        kk = kk.transpose(0, 2, 1)
        fin = np.isfinite(dk)
        s = np.where(
            fin, np.exp(-(dk - np.where(fin, dk, np.inf).min(1, keepdims=True)) / (h * h)), 0.0
        ).astype(np.float32)
        avail = ~np.isnan(xq) if flagged is None else ~np.isnan(xq) & ~flagged
        MxP = np.hstack([self.Mx, np.full((len(self.Mx), 1), np.nan, np.float32)])
        avP = np.hstack([avail, np.zeros((nrow, 1), bool)])
        q = self.Mc.shape[1]
        out = np.full((nrow, nc), np.nan, np.float32)
        for b0 in range(0, nc, block):
            bc = slice(b0, min(b0 + block, nc))
            kb, sb, nb = (kk[:, :, bc], s[:, :, bc], self.nb[cols[bc]])
            Ck = self.Mc[kb]
            dist = ((Ck[:, :, None] - Ck[:, None]) ** 2).sum(-1)
            Xk = MxP[kb[..., None], nb[None, None]]
            T = (Xk[:, :, None] - Xk[:, None]) ** 2
            V = ~np.isnan(T) & avP[:, nb][:, None, None]
            dist += np.where(V, T, 0.0).sum(-1)
            cnt = q + avP[:, nb].sum(-1)[:, None, None, :]
            G = np.exp(-dist / cnt / (h * h)).transpose(0, 3, 1, 2)
            G += self.lam * np.eye(K, dtype=np.float32)
            sv = sb.transpose(0, 2, 1)
            w = spd_solve(G.reshape(-1, K, K), sv.reshape(-1, K)).reshape(sv.shape)
            w = np.where(fin[:, :, bc].transpose(0, 2, 1), w, 0.0)
            sw = w.sum(-1)
            bad = ~np.isfinite(sw) | (np.abs(sw) < 1e-06)
            w = np.where(bad[..., None], sv, w)
            sw = np.where(bad, sv.sum(-1), sw)
            y = Mt0[kb, np.arange(bc.start, bc.stop)[None, None]].transpose(0, 2, 1)
            out[:, bc] = np.where(
                np.abs(sw) > 1e-12, (w * y).sum(-1) / np.where(np.abs(sw) > 1e-12, sw, 1.0), np.nan
            )
        return out
