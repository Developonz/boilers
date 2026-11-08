"""Shared per-target tree lifecycle."""

import numpy as np
import pandas as pd

from ..reporting.progress import PredictionProgress, phase
from .base import NormalModel
from .sampling import balanced_rows


class TreePredictor(NormalModel):
    """Common missing-target handling and quantile interval prediction."""

    rebuild_after_update = False
    shared_prediction_inputs = True

    def _fit_backend(self, features, targets):
        self.predictors = {}
        self._fit_trees(features, targets, initial=True)

    def _fit_trees(self, features, targets, initial):
        from ..artifacts.targets import TargetProgress, current_store
        from ..reporting.progress import current_progress

        native = self.encoder.native(features)
        cats = list(self.encoder.categories)
        reporter = TargetProgress(current_progress(), self.method, len(self.targets), initial)
        reporter.inputs(native, cats, self.cfg)
        store = current_store() if initial else None
        scope = store.scope(self.method, native, targets, self.cfg) if store else None
        variation = {}
        for j, col in enumerate(self.targets):
            good = targets[col].notna() & np.isfinite(targets[col])
            trees = self.cfg["cb_initial_trees"] if initial else self.cfg["cb_update_trees"]
            reporter.start(j + 1, col, int(good.sum()), trees)
            saved = store.restore(scope, col) if store else None
            if saved is not None:
                if saved["predictor"] is not None:
                    self.predictors[col] = saved["predictor"]
                reporter.done(saved["status"], cached=True)
                continue
            if good.sum() < self.cfg["min_sensor_rows"]:
                if store:
                    store.save(scope, col, None, "insufficient_data")
                reporter.done("insufficient_data")
                continue
            y = targets.loc[good, col].to_numpy(float)
            previous = self.predictors.get(col)
            if np.ptp(y) <= 1e-12 and (not (previous and previous[0] == "catboost")):
                self.predictors.setdefault(col, ("constant", float(np.median(y))))
                if store:
                    store.save(scope, col, self.predictors[col], "constant")
                reporter.done("constant")
                continue
            mask_key = np.packbits(good.to_numpy()).tobytes()
            if mask_key not in variation:
                variation[mask_key] = any(
                    (native.loc[good, c].nunique(dropna=False) > 1 for c in native.columns)
                )
            if not variation[mask_key]:
                self.predictors.setdefault(col, ("reference", float(np.median(y))))
                if store:
                    store.save(scope, col, self.predictors[col], "constant_inputs")
                reporter.done("constant_inputs")
                continue
            previous = self.predictors.get(col)
            if not self._fit_target(
                col, native, good, y, previous, trees, cats, reporter, initial, features
            ):
                reporter.done("tree_capacity_reached")
                continue
            if store:
                store.save(scope, col, self.predictors[col], "trained")
            reporter.done("trained")

    def _update_backend(self, features, targets):
        with phase("подготовка новых строк и старых примеров"):
            keep = balanced_rows(self.memory_f, self.cfg["replay_rows"])
            combined_f = pd.concat([self.memory_f.iloc[keep], features]).sort_index(kind="stable")
            combined_y = pd.concat([self.memory_y.iloc[keep], targets]).reindex(combined_f.index)
        self._fit_trees(combined_f, combined_y, initial=False)

    def _tree_prediction_input(self, features):
        with phase(
            f"подготовка входов прогноза {self.method}: {len(features)} строк, {len(features.columns)} входов"
        ):
            return self._encode_prediction_input(features)

    def _predict_core(
        self, features, actual, med, spread, prediction_input=None, diagnostic_start=None
    ):
        n, p = med.shape
        diagnostics = []
        tree_input = prediction_input
        if (
            n
            and tree_input is None
            and any((kind in ("catboost", "hist") for kind, _ in self.predictors.values()))
        ):
            tree_input = self._tree_prediction_input(features)
        reporter = PredictionProgress(p, n)
        for j, col in enumerate(self.targets):
            if not n:
                break
            reporter.start(j + 1, col)
            item = self.predictors.get(col)
            if item is None:
                reporter.done("no_model")
                continue
            kind, model = item
            if kind in ("constant", "reference"):
                med[:, j], spread[:, j] = (model, max(self.scale[j], self.floor[j]))
                reporter.done(kind)
                continue
            pred = (
                model.predict(tree_input, thread_count=self.cfg["threads"])
                if kind == "catboost"
                else np.column_stack([m.predict(tree_input) for m in model])
            )
            good = (
                actual[col].notna().to_numpy() & np.isfinite(pred).all(axis=1)
                if col in actual
                else np.zeros(n, bool)
            )
            if diagnostic_start is not None:
                good &= features.index >= pd.Timestamp(diagnostic_start)
            crossing = np.any(np.diff(pred, axis=1) < 0, axis=1)
            pred = np.sort(pred, axis=1)
            if good.any():
                truth = actual[col].to_numpy()[good]
                ordered = pred[good]
                diagnostics.append(
                    dict(
                        sensor=col,
                        observed=int(good.sum()),
                        raw_crossing_fraction=float(crossing[good].mean()),
                        central50_coverage=float(
                            ((truth >= ordered[:, 0]) & (truth <= ordered[:, 2])).mean()
                        ),
                        median_interval_width=float(np.median(ordered[:, 2] - ordered[:, 0])),
                        median_absolute_error=float(np.median(abs(truth - ordered[:, 1]))),
                    )
                )
            med[:, j], spread[:, j] = (
                pred[:, 1],
                np.maximum((pred[:, 2] - pred[:, 0]) / 1.349, self.floor[j]),
            )
            reporter.done()
        return (med, spread, diagnostics)
