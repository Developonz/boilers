"""Kernel scaling, fitting and representative memory updates."""

import numpy as np

from .base import NormalModel
from .statistics import LinearStats


class KernelPredictor(NormalModel):
    """Shared numerical adapter; concrete AAKR/MSET select the estimator."""

    kernel_name = None

    def _fit_backend(self, features, targets):
        c, y = (self._numeric_features(features), targets.to_numpy(float))
        from . import kernels as KM

        klass = getattr(KM, self.kernel_name or self.method)
        sensor_mode = getattr(self, "sensor_input_mode", None)
        all_other = sensor_mode == "all_other"
        classic = sensor_mode == "all"
        conditional = sensor_mode == "correction_inputs_only"
        p = y.shape[1]
        nb = (
            np.empty((p, 0), dtype=np.int32)
            if conditional
            else np.array(
                [[i for i in range(p) if i != j] for j in range(p)], dtype=np.int32
            ).reshape(p, max(0, p - 1))
            if all_other
            else None
        )
        self.kernel = klass(
            memory=self.cfg["memory_rows"],
            neighbors=max(0, p - 1) if all_other else min(10, max(0, p - 1)),
            mode=sensor_mode if all_other or classic else "per_sensor",
            robust=not (all_other or classic or conditional),
            linear=not (classic or conditional),
            seed=self.cfg["seed"],
        )
        if classic and self.method == "MSET":
            self.kernel.full_memory = True
            self.kernel.lam = 0.0
        self.kernel.fit(y, c, np.empty((len(c), 0)), nb=nb)
        if self.kernel.lin is not None:
            lin_f = self.kernel.lin._F(c, np.empty((len(c), 0)))
            self.stats = LinearStats(lin_f.shape[1], y.shape[1])
            self.kernel.lin.beta = self.stats.update(lin_f, y)
        else:
            self.stats = None
        self._rebuild_memory()

    def _update_backend(self, features, targets):
        c = self._numeric_features(features)
        if self.kernel.lin is not None:
            f = self.kernel.lin._F(c, np.empty((len(c), 0)))
        if self.stats is not None:
            self.kernel.lin.beta = self.stats.update(f, targets.to_numpy(float))

    def _rebuild_backend(self):
        c = self._numeric_features(self.memory_f)
        y = self.memory_y.to_numpy(float)
        m = self.kernel
        residual = y - (m.lin.predict(c, np.empty((len(c), 0))) if m.lin is not None else 0.0)
        m.Mx = ((residual - m.xm) / m.xs).astype(np.float32)
        m.Mc = m._cond(c, np.empty((len(c), 0))).astype(np.float32)
        m.__dict__.pop("_full_factor_cache", None)

    def _predict_core(
        self, features, actual, med, spread, prediction_input=None, diagnostic_start=None
    ):
        n = len(features)
        c = self._numeric_features(features)
        chunk = (
            max(1, min(32, 2000000 // max(1, len(self.kernel.Mx) * len(self.targets))))
            if getattr(self, "sensor_input_mode", None) in ("all_other", "all")
            else 32
        )
        med, spread = self.kernel.predict(
            actual.reindex(columns=self.targets).to_numpy(float), c, np.empty((n, 0)), chunk=chunk
        )
        spread = np.maximum(spread, self.floor)
        return (med, spread, [])
