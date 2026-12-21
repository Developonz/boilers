"""Shared predictor lifecycle and compatibility with serialized NormalModel states."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from ..preprocessing.encoding import FrozenEncoder
from ..progress import PredictionProgress, phase
from .sampling import balanced_rows


class NormalModel(object):
    """Shared fitted state, memory, validation and calibration contract."""

    algorithm = None
    incremental = True
    rebuild_after_update = True
    shared_prediction_inputs = False

    def __new__(cls, method=None, cfg=None):
        if cls is NormalModel and method is not None:
            from .registry import predictor_class

            return object.__new__(predictor_class(method))
        return object.__new__(cls)

    def __init__(self, method, cfg=None):
        if cfg is None:
            cfg = method
            method = self.algorithm
        self.method, self.cfg = (method, deepcopy(cfg))
        self.updates = 0

    def __setstate__(self, state):
        if type(self) is NormalModel:
            from .registry import predictor_class

            self.__class__ = predictor_class(state["method"])
        self.__dict__.update(state)

    def _numeric_features(self, features):
        return self.encoder.numeric(features)

    def fit_initial(self, features, targets):
        self.encoder = FrozenEncoder.fit(features)
        self.targets = list(targets)
        self.counts = targets.count().to_numpy(copy=True)
        q = targets.quantile([0.005, 0.25, 0.5, 0.75, 0.995])
        self.centers = q.loc[0.5].fillna(0).to_numpy(float)
        sc = ((q.loc[0.75] - q.loc[0.25]) / 1.349).fillna(targets.std()).fillna(0).to_numpy(float)
        self.scale = np.maximum(sc, np.maximum(np.abs(self.centers) * 0.001, 0.001))
        self.floor = np.maximum(self.scale * 0.1, 1e-06)
        rules = (
            json.loads(Path(self.cfg["sensor_rules"]).read_text(encoding="utf-8"))
            if Path(self.cfg["sensor_rules"]).exists()
            else {}
        )
        effective = [
            {**rules.get("defaults", {}), **rules.get("sensors", {}).get(c, {})}
            for c in self.targets
        ]
        self.target_kinds = {
            c: rule.get("kind", "unreviewed") for c, rule in zip(self.targets, effective)
        }
        limits = [
            max(float(rule.get("scale_floor", 0)), float(rule.get("resolution", 0)))
            for rule in effective
        ]
        self.floor = np.maximum(self.floor, limits)
        self.instrument_floor = np.maximum(limits, 1e-06)
        self.engineering_floor = self.floor.copy()
        keep = self._memory_positions(features, targets)
        self.memory_f = features.iloc[keep].copy()
        self.memory_y = targets.iloc[keep].copy()
        self._fit_backend(features, targets)
        return self

    def update(self, features, targets, *, memory_history=None):
        if not len(features):
            return self
        if list(targets) != self.targets or list(features) != self.encoder.columns:
            raise ValueError("Schema changed: incremental update cannot reinterpret old features")
        if not self.incremental:
            return self
        self._update_backend(features, targets)
        with phase(f"обновление памяти примеров: лимит {self._memory_limit()} строк"):
            self.counts += targets.count().to_numpy()
            if memory_history is not None:
                self.refresh_memory(*memory_history)
            else:
                self.memory_f = pd.concat([self.memory_f, features])
                self.memory_y = pd.concat([self.memory_y, targets])
                keep = self._memory_positions(self.memory_f, self.memory_y)
                self.memory_f, self.memory_y = (self.memory_f.iloc[keep], self.memory_y.iloc[keep])
                if self.rebuild_after_update:
                    self._rebuild_memory()
            self.updates += 1
        return self

    def _fit_backend(self, features, targets):
        raise NotImplementedError("Initial fitting is not implemented")

    def _memory_positions(self, features, targets=None):
        return balanced_rows(features, self.cfg["memory_rows"])

    def _memory_limit(self):
        return self.cfg["memory_rows"]

    def _update_backend(self, features, targets):
        raise NotImplementedError("Incremental update is not implemented")

    def _predict_core(
        self, features, actual, med, spread, prediction_input=None, diagnostic_start=None
    ):
        raise NotImplementedError("Prediction is not implemented")

    def _rebuild_memory(self):
        return self._rebuild_backend()

    def _rebuild_backend(self):
        return None

    def expected(self, features, actual, *, prediction_input=None, diagnostic_start=None):
        n, p = (len(features), len(self.targets))
        med, spread = (np.full((n, p), np.nan), np.full((n, p), np.nan))
        diagnostics = []
        med, spread, diagnostics = self._predict_core(
            features, actual, med, spread, prediction_input, diagnostic_start
        )
        valid = self.counts >= self.cfg["min_sensor_rows"]
        med[:, ~valid], spread[:, ~valid] = (np.nan, np.nan)
        center = pd.DataFrame(med, index=features.index, columns=self.targets)
        center.attrs["prediction_diagnostics"] = diagnostics
        return (center, pd.DataFrame(spread, index=features.index, columns=self.targets))

    def errors(self, features, actual):
        med, spread = self.expected(features, actual)
        return (
            actual.reindex(columns=self.targets)
            .sub(med)
            .div(spread)
            .replace([np.inf, -np.inf], np.nan)
        )

    def tree_counts(self):
        return {
            c: int(m.tree_count_)
            for c, (kind, m) in getattr(self, "predictors", {}).items()
            if kind == "catboost"
        }

    def interval_diagnostics(self, features, actual):
        """Raw quantile crossing and empirical central-50% coverage, evaluated out of sample."""
        rows = []
        if self.method not in ("CatBoost", "HistGradientBoosting"):
            return rows
        if not len(features):
            return rows
        tree_input = (
            self._tree_prediction_input(features)
            if any((kind in ("catboost", "hist") for kind, _ in self.predictors.values()))
            else None
        )
        reporter = PredictionProgress(len(self.predictors), len(features))
        for j, (col, (kind, model)) in enumerate(self.predictors.items(), 1):
            if kind in ("constant", "reference"):
                continue
            reporter.start(j, col)
            pred = (
                model.predict(tree_input, thread_count=self.cfg["threads"])
                if kind == "catboost"
                else np.column_stack([m.predict(tree_input) for m in model])
            )
            reporter.done("interval_diagnostics")
            good = actual[col].notna().to_numpy() & np.isfinite(pred).all(axis=1)
            if not good.any():
                continue
            crossing = np.any(np.diff(pred[good], axis=1) < 0, axis=1)
            ordered = np.sort(pred[good], axis=1)
            y = actual[col].to_numpy()[good]
            rows.append(
                dict(
                    sensor=col,
                    observed=int(good.sum()),
                    raw_crossing_fraction=float(crossing.mean()),
                    central50_coverage=float(((y >= ordered[:, 0]) & (y <= ordered[:, 2])).mean()),
                    median_interval_width=float(np.median(ordered[:, 2] - ordered[:, 0])),
                    median_absolute_error=float(np.median(abs(y - ordered[:, 1]))),
                )
            )
        return rows
