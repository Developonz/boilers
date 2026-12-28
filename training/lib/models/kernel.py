"""Kernel scaling, fitting and representative memory updates."""

import numpy as np

from .base import NormalModel
from .registry import ModelFactory
from .statistics import LinearStats


class KernelPredictor(NormalModel):
    """Shared numerical adapter; concrete AAKR/MSET select the estimator."""

    kernel_name = None

    def _memory_limit(self):
        return (
            self.aakr_settings["memory_rows"]
            if hasattr(self, "aakr_settings")
            else super()._memory_limit()
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_aakr_query_support", None)
        return state

    def _modern_aakr(self):
        return (
            ModelFactory.kernel_family(self.method) == "AAKR"
            and self.cfg.get("aakr_policy", {}).get("enabled", False)
            and getattr(self, "sensor_input_mode", None) != "correction_inputs_only"
        )

    def _memory_positions(self, features, targets=None):
        if self._modern_aakr():
            from .aakr_memory import labels, select_memory
            from .aakr_policy import options

            policy = options(self.cfg["aakr_policy"])
            continuous = (
                targets.loc[
                    :,
                    [
                        c
                        for c in targets
                        if self.target_kinds.get(c) not in ("rare", "discrete")
                    ],
                ]
                if targets is not None
                else None
            )
            strata = labels(features, policy).reset_index(drop=True)
            chosen = select_memory(features, policy, continuous, strata=strata)
            strata["rows"] = 0
            strata.loc[chosen, "rows"] = 1
            strata["available_rows"] = 1
            self.aakr_memory_coverage = (
                strata.groupby(["unit", "season", "regime", "load_bin"], dropna=False)[
                    ["available_rows", "rows"]
                ]
                .sum()
                .reset_index()
            )
            coverage = self.aakr_memory_coverage
            coverage["source_fraction"] = coverage.available_rows / coverage.groupby(
                "unit"
            ).available_rows.transform("sum")
            coverage["memory_fraction"] = coverage.rows / coverage.groupby(
                "unit"
            ).rows.transform("sum")
            coverage["selection"] = policy["memory_selection"]
            return chosen
        return super()._memory_positions(features)

    def _fit_backend(self, features, targets):
        c, y = (self._numeric_features(features), targets.to_numpy(float))
        from . import kernels as KM

        klass = getattr(
            KM,
            self.kernel_name or ModelFactory.kernel_family(self.method) or self.method,
        )
        sensor_mode = getattr(self, "sensor_input_mode", None)
        all_other = sensor_mode == "all_other"
        classic = sensor_mode == "all"
        conditional = sensor_mode == "correction_inputs_only"
        conditions_only = sensor_mode == "conditions_only"
        p = y.shape[1]
        nb = (
            np.empty((p, 0), dtype=np.int32)
            if conditional or conditions_only
            else np.array(
                [[i for i in range(p) if i != j] for j in range(p)], dtype=np.int32
            ).reshape(p, max(0, p - 1))
            if all_other
            else None
        )
        from .aakr_policy import options as aakr_options

        policy = aakr_options(self.cfg["aakr_policy"]) if self._modern_aakr() else None
        self.kernel = klass(
            memory=policy["memory_rows"] if policy else self.cfg["memory_rows"],
            neighbors=0
            if conditions_only
            else max(0, p - 1)
            if all_other
            else min(10, max(0, p - 1)),
            mode="conditions_only"
            if conditions_only
            else sensor_mode
            if all_other or classic
            else "per_sensor",
            robust=not (all_other or classic or conditional or conditions_only),
            linear=not (
                classic
                or conditional
                or (conditions_only and policy and policy["stable_context"])
            ),
            seed=self.cfg["seed"],
        )
        if classic and self.method == "MSET":
            self.kernel.full_memory = True
            self.kernel.lam = 0.0
        fit_options = (
            {"memory_indices": features.index.get_indexer(self.memory_f.index)}
            if policy
            else {}
        )
        self.kernel.fit(y, c, np.empty((len(c), 0)), nb=nb, **fit_options)
        if self._modern_aakr():
            from .aakr_policy import options

            self.aakr_settings = options(self.cfg["aakr_policy"])
            self.uses_local_spread = self.aakr_settings["spread_mode"] == "local"
            self.kernel.spread_mode = self.aakr_settings["spread_mode"]
            self.kernel.spread_min_effective = self.aakr_settings[
                "spread_min_effective"
            ]
            if self.uses_local_spread:
                self.floor = np.maximum(
                    self.instrument_floor,
                    self.scale * self.aakr_settings["spread_floor_fraction"],
                )
                self.engineering_floor = self.floor.copy()
            from .aakr_runtime import configure_distance

            configure_distance(self)
            if conditions_only and self.aakr_settings["stable_context"]:
                self.kernel.context_only_distance = True
                self.kernel.distance_columns = np.array([], dtype=int)
            self.kernel.h = self.aakr_settings["h"]
            self.kernel.soft_penalty = (
                self.method == "AAKRRobust" and not conditions_only
            )
            if self.kernel.soft_penalty:
                self.kernel.robust = False
            self.kernel.penalty_threshold = self.aakr_settings["penalty_threshold"]
            self.kernel.penalty_power = self.aakr_settings["penalty_power"]
            self.kernel.max_penalty_fraction = self.aakr_settings[
                "max_penalty_fraction"
            ]
            self.aakr_tuning_status = (
                "fixed"
                if self.aakr_settings["bandwidth"] == "fixed"
                else "retained_insufficient_tuning"
            )
            self.aakr_tuning = []
            from .aakr_memory import times

            self.aakr_fit_end = times(features).max()
        if self.kernel.lin is not None:
            lin_f = self.kernel.lin._F(c, np.empty((len(c), 0)))
            self.stats = LinearStats(lin_f.shape[1], y.shape[1])
            self.kernel.lin.beta = self.stats.update(lin_f, y)
        else:
            self.stats = None
        self._rebuild_memory()

    def _update_backend(self, features, targets):
        if hasattr(self, "aakr_fit_end"):
            from .aakr_memory import times

            self.aakr_fit_end = max(self.aakr_fit_end, times(features).max())
        c = self._numeric_features(features)
        if self.kernel.lin is not None:
            f = self.kernel.lin._F(c, np.empty((len(c), 0)))
        if self.stats is not None:
            self.kernel.lin.beta = self.stats.update(f, targets.to_numpy(float))

    def _rebuild_backend(self):
        c = self._numeric_features(self.memory_f)
        y = self.memory_y.to_numpy(float)
        m = self.kernel
        residual = y - (
            m.lin.predict(c, np.empty((len(c), 0))) if m.lin is not None else 0.0
        )
        m.Mx = ((residual - m.xm) / m.xs).astype(np.float32)
        m.Mc = m._cond(c, np.empty((len(c), 0))).astype(np.float32)
        m.__dict__.pop("_full_factor_cache", None)
        if hasattr(self, "aakr_settings"):
            from .aakr_runtime import fit_context

            fit_context(self)

    def refresh_memory(self, features, targets):
        if not hasattr(self, "aakr_settings"):
            return
        keep = self._memory_positions(features, targets)
        self.memory_f, self.memory_y = (
            features.iloc[keep].copy(),
            targets.iloc[keep].copy(),
        )
        from .aakr_memory import times

        self.aakr_fit_end = max(self.aakr_fit_end, times(features).max())
        self._rebuild_memory()

    def tune_bandwidth(self, features, targets):
        if (
            hasattr(self, "aakr_settings")
            and self.aakr_settings["bandwidth"] != "fixed"
        ):
            from .aakr_runtime import tune

            tune(self, features, targets)

    def expected(self, features, actual, **kwargs):
        med, spread = super().expected(features, actual, **kwargs)
        if hasattr(self, "_aakr_query_support"):
            med.attrs["aakr_support"] = self._aakr_query_support.to_dict("records")
        return med, spread

    def _predict_core(
        self,
        features,
        actual,
        med,
        spread,
        prediction_input=None,
        diagnostic_start=None,
    ):
        n = len(features)
        c = self._numeric_features(features)
        chunk = (
            max(1, min(32, 2000000 // max(1, len(self.kernel.Mx) * len(self.targets))))
            if getattr(self, "sensor_input_mode", None) in ("all_other", "all")
            else 32
        )
        if hasattr(self, "aakr_settings"):
            import pandas as pd

            from .aakr_runtime import query_context

            width = (
                len(getattr(self.kernel, "distance_columns", ()))
                if self.kernel.mode == "conditions_only"
                else len(self.targets)
            )
            chunk = max(
                1, min(32, 2000000 // max(1, len(self.kernel.Mx) * max(1, width)))
            )
            context_chunk = max(
                chunk, min(128, 1_000_000 // max(1, len(self.kernel.Mx)))
            )
            support = []
            y = self._query_values(actual)
            for start in range(0, n, context_chunk):
                sl = slice(start, min(start + context_chunk, n))
                offset, h, diagnostics = query_context(self, features.iloc[sl])
                med[sl], spread[sl] = self.kernel.predict(
                    y[sl],
                    c[sl],
                    np.empty((len(c[sl]), 0)),
                    chunk=chunk,
                    distance_offset=offset,
                    h=h,
                )
                if getattr(self, "uses_local_spread", False):
                    spread[sl] = np.where(
                        diagnostics["aakr_supported"].to_numpy()[:, None],
                        spread[sl],
                        np.nan,
                    )
                    diagnostics["aakr_local_scale_coverage"] = np.isfinite(
                        spread[sl]
                    ).mean(axis=1)
                support.append(diagnostics)
            self._aakr_query_support = (
                pd.concat(support) if support else pd.DataFrame(index=features.index)
            )
        else:
            med, spread = self.kernel.predict(
                self._query_values(actual),
                c,
                np.empty((n, 0)),
                chunk=chunk,
            )
        spread = np.maximum(spread, self.floor)
        return (med, spread, [])

    def _query_values(self, actual):
        values = actual.reindex(columns=self.targets).to_numpy(float, copy=True)
        for sensor in getattr(self, "prediction_excluded_targets", ()):
            values[:, self.targets.index(sensor)] = np.nan
        return values
