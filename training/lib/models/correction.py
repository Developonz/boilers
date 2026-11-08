"""Two-stage reference and residual-correction compositions."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from .base import NormalModel
from .kernel import KernelPredictor
from .related import RelatedModel
from .sampling import balanced_rows


class CorrectionKernelBase(KernelPredictor):
    """Conditional kernel regression: measured outputs never enter similarities.

    MSET uses the existing regularized local solver (20 dictionary vectors),
    avoiding one dense full-memory inverse per output in a related chain.
    """

    sensor_input_mode = "correction_inputs_only"

    def fit_initial(self, features, targets):
        super().fit_initial(features, targets)
        from sklearn.neighbors import NearestNeighbors

        self.nn = NearestNeighbors(n_neighbors=min(self.cfg["neighbors"], len(self.memory_f))).fit(
            self.encoder.numeric(self.memory_f)
        )
        return self

    def expected(self, features, actual, **kwargs):
        dummy = pd.DataFrame(np.nan, index=features.index, columns=self.targets)
        return super().expected(features, dummy, **kwargs)


def correction_reference(method, cfg):
    if method == "analogs":
        return NormalModel("analogs", cfg)
    if method in ("AAKR", "MSET"):
        return CorrectionKernelBase(method, cfg)
    raise ValueError("Unknown correction base: " + str(method))


class AnalogCorrection:
    """CatBoost predicts out-of-sample analog bias, never the current observed error."""

    method = "CatBoostCorrection"

    def __init__(self, cfg, base_method="analogs"):
        self.cfg, self.updates = (cfg, 0)
        self.base_method = base_method

    def _correction_inputs(self, features):
        dummy = pd.DataFrame(np.nan, index=features.index, columns=self.targets)
        med, _ = self.base.expected(features, dummy)
        f = features.copy()
        distance, _ = self.base.nn.kneighbors(self.base.encoder.numeric(features))
        f["analog_distance"] = distance.mean(axis=1)
        for c in med:
            f["expected::" + c] = med[c]
        return (f, med)

    def fit_initial(self, features, targets):
        times = features.index.get_level_values(0)
        split = times[int(len(times) * 0.7)]
        first = times < split
        if np.sum(~first) < self.cfg["min_sensor_rows"]:
            raise ValueError("Insufficient out-of-sample healthy analog residuals")
        self.targets = list(targets)
        self.base = correction_reference(self.base_method, self.cfg).fit_initial(
            features.loc[first], targets.loc[first]
        )
        self.centers = self.base.centers.copy()
        cf, med = self._correction_inputs(features.loc[~first])
        self.correction = NormalModel("CatBoost", self.cfg).fit_initial(
            cf, targets.loc[~first] - med
        )
        self.scale = self.base.scale
        self.floor = self.base.floor.copy()
        self.engineering_floor = self.base.engineering_floor.copy()
        rows = balanced_rows(features, self.cfg["memory_rows"])
        self.memory_f, self.memory_y = (features.iloc[rows], targets.iloc[rows])
        return self

    def update(self, features, targets):
        cf, med = self._correction_inputs(features)
        self.correction.update(cf, targets - med)
        f = pd.concat([self.memory_f, features])
        y = pd.concat([self.memory_y, targets])
        rows = balanced_rows(f, self.cfg["memory_rows"])
        self.memory_f, self.memory_y = (f.iloc[rows], y.iloc[rows])
        self.updates += 1
        return self

    def expected(self, features, actual):
        cf, med = self._correction_inputs(features)
        bias, _ = self.correction.expected(cf, actual)
        _, spread = self.base.expected(features, actual)
        return (med + bias, spread.clip(lower=pd.Series(self.floor, index=self.targets), axis=1))

    def errors(self, features, actual):
        med, spread = self.expected(features, actual)
        return (actual[self.targets] - med) / spread

    def tree_counts(self):
        return self.correction.tree_counts()

    candidate = NormalModel.candidate


class RelatedAnalogCorrection(AnalogCorrection):
    """One output; deferred bootstrap and strictly later correction examples."""

    def __init__(self, cfg, selection_end, base_method="analogs"):
        super().__init__(deepcopy(cfg), base_method)
        self.selection_end = pd.Timestamp(selection_end)

    def fit_initial(self, features, targets):
        if len(targets.columns) != 1:
            raise ValueError("Related correction requires one output per chain")
        self.targets = list(targets)
        self.input_columns = list(features)
        if "sensor::" + self.targets[0] in features:
            raise ValueError("Own current sensor cannot enter an analog/correction chain")
        self.base = None
        self.correction = None
        finite = targets.replace([np.inf, -np.inf], np.nan)
        self.centers = finite.median().fillna(0).to_numpy(float)
        self.scale = finite.std().fillna(0).clip(lower=0.001).to_numpy(float)
        rules = (
            json.loads(Path(self.cfg["sensor_rules"]).read_text(encoding="utf-8"))
            if Path(self.cfg["sensor_rules"]).exists()
            else {}
        )
        rule = {**rules.get("defaults", {}), **rules.get("sensors", {}).get(self.targets[0], {})}
        self.floor = np.maximum(
            self.scale * 0.1,
            max(float(rule.get("scale_floor", 0)), float(rule.get("resolution", 0))),
        )
        self.engineering_floor = self.floor.copy()
        self.pending_f = features.iloc[:0].copy()
        self.pending_y = finite.iloc[:0].copy()
        self.bootstrap_audit = dict(
            status="waiting_for_measurements", base_rows=0, correction_rows=0
        )
        self._bootstrap(features, finite)
        return self

    def _bootstrap(self, features, targets):
        observed = np.isfinite(targets[self.targets[0]])
        f = pd.concat([self.pending_f, features.loc[observed]]).sort_index(kind="stable")
        y = pd.concat([self.pending_y, targets.loc[observed]]).reindex(f.index)
        keep = ~f.index.duplicated(keep="last")
        f = f.loc[keep]
        y = y.loc[keep]
        times = f.index.get_level_values(0)
        minimum = self.cfg["min_sensor_rows"]
        n = len(f)
        boundaries = np.flatnonzero(np.asarray(times[1:] != times[:-1])) + 1
        choices = boundaries[(boundaries >= minimum) & (n - boundaries >= minimum)]
        choices = np.array([k for k in choices if times[k] >= self.selection_end], dtype=int)
        if len(choices):
            split = int(choices[np.argmin(abs(choices - 0.7 * n))])
            self.base = correction_reference(
                getattr(self, "base_method", "analogs"), self.cfg
            ).fit_initial(f.iloc[:split], y.iloc[:split])
            cf, med = self._correction_inputs(f.iloc[split:])
            self.correction = NormalModel("CatBoost", self.cfg).fit_initial(
                cf, y.iloc[split:] - med
            )
            self.centers = self.base.centers.copy()
            self.scale = self.base.scale.copy()
            self.floor = self.base.floor.copy()
            self.engineering_floor = self.base.engineering_floor.copy()
            self.bootstrap_audit = dict(
                status="trained",
                base_rows=split,
                correction_rows=n - split,
                base_last_time=str(times[split - 1]),
                correction_first_time=str(times[split]),
                selection_end=str(self.selection_end),
            )
            rows = balanced_rows(f, self.cfg["memory_rows"])
            self.memory_f, self.memory_y = (f.iloc[rows].copy(), y.iloc[rows].copy())
            self.pending_f = f.iloc[:0].copy()
            self.pending_y = y.iloc[:0].copy()
        else:
            limit = max(2 * minimum, int(np.ceil(minimum / 0.3)) + 1)
            self.pending_f = f.tail(limit).copy()
            self.pending_y = y.reindex(self.pending_f.index).copy()
            self.bootstrap_audit = dict(
                status="waiting_for_measurements",
                observed_rows=n,
                buffered_rows=len(self.pending_f),
                required_each_partition=minimum,
                selection_end=str(self.selection_end),
            )

    def update(self, features, targets):
        if list(features) != self.input_columns or list(targets) != self.targets:
            raise ValueError("Schema changed: related correction cannot reinterpret old inputs")
        if not len(features):
            return self
        targets = targets.replace([np.inf, -np.inf], np.nan)
        if self.base is None:
            self._bootstrap(features, targets)
            self.updates += 1
        else:
            observed = targets[self.targets[0]].notna()
            if observed.any():
                super().update(features.loc[observed], targets.loc[observed])
        return self

    def expected(self, features, actual):
        if self.base is None or not len(features):
            empty = pd.DataFrame(np.nan, index=features.index, columns=self.targets)
            return (empty, empty.copy())
        return super().expected(features, actual)

    def tree_counts(self):
        return (
            super().tree_counts() if self.correction is not None else {c: 0 for c in self.targets}
        )


class RelatedCorrectionModel(RelatedModel):
    """Independent analog/correction chains with frozen, self-free sibling inputs."""

    def __init__(self, cfg, related, base_method="analogs"):
        super().__init__(cfg, related)
        self.base_method = base_method
        self.method = (
            "CatBoostCorrection"
            if base_method == "analogs"
            else base_method + "+CatBoostCorrection"
        ) + "-related"

    def _select_related(self, features, targets):
        times = features.index.get_level_values(0)
        self.selection_end = pd.Timestamp(times[min(len(times) - 1, int(len(times) * 0.7))])
        first = times < self.selection_end
        super()._select_related(features.loc[first], targets.loc[first])
        for row in self.related_diagnostics:
            row["selection_end"] = str(self.selection_end)

    def _new_member(self):
        return RelatedAnalogCorrection(
            self.cfg, self.selection_end, getattr(self, "base_method", "analogs")
        )

    def update(self, features, targets):
        super().update(features, targets)
        self.scale = np.array([self.members[c].scale[0] for c in self.targets])
        return self

    def target_availability(self):
        return [dict(sensor=c, **self.members[c].bootstrap_audit) for c in self.targets]
