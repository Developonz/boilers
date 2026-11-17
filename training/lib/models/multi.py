"""Shared multi-output CatBoost and late-target bootstrapping."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..preprocessing.encoding import FrozenEncoder
from .base import NormalModel
from .catboost import CatBoostModel
from .sampling import balanced_rows


class MultiTargetModel(NormalModel):
    """Shared trees; observed target coordinates only, frozen output scaling."""

    def fit_initial(self, features, targets):
        targets = targets.replace([np.inf, -np.inf], np.nan)
        self.targets = list(targets)
        self.encoder = FrozenEncoder.fit(features)
        self.counts = targets.count().to_numpy(copy=True)
        self.centers = targets.median().fillna(0).to_numpy(float)
        self.scale = targets.std().fillna(0).clip(lower=0.001).to_numpy(float)
        self.floor = self.scale * 0.1
        rules = (
            json.loads(Path(self.cfg["sensor_rules"]).read_text(encoding="utf-8"))
            if Path(self.cfg["sensor_rules"]).exists()
            else {}
        )
        policies = [
            {**rules.get("defaults", {}), **rules.get("sensors", {}).get(c, {})}
            for c in self.targets
        ]
        self.floor = np.maximum(
            self.floor,
            [max(float(p.get("scale_floor", 0)), float(p.get("resolution", 0))) for p in policies],
        )
        self.engineering_floor = self.floor.copy()
        self.shared_targets = [
            c for c in targets if targets[c].count() >= self.cfg["min_sensor_rows"]
        ]
        self.late_models = {}
        self.shared = None
        self._fit_shared(features, targets, None)
        rows = balanced_rows(features, self.cfg["memory_rows"])
        self.memory_f, self.memory_y = (features.iloc[rows], targets.iloc[rows])
        return self

    def _fit_shared(self, f, y, old):
        from catboost import CatBoostRegressor

        columns = getattr(self, "shared_targets", self.targets)
        if not columns:
            return
        y = y[columns].replace([np.inf, -np.inf], np.nan)
        observed = y.notna().any(axis=1)
        if not observed.any():
            self.shared = old
            return
        n = self.cfg["cb_initial_trees"] if old is None else self.cfg["cb_update_trees"]
        if old is not None and old.tree_count_ + n > self.cfg["cb_max_trees"]:
            self.shared = old
            return
        self.shared = CatBoostRegressor(
            loss_function="MultiRMSEWithMissingValues",
            iterations=n,
            depth=self.cfg["cb_depth"],
            learning_rate=self.cfg["learning_rate"],
            has_time=True,
            random_seed=self.cfg["seed"],
            thread_count=self.cfg["threads"],
            allow_writing_files=False,
            verbose=False,
            allow_const_label=True,
            boost_from_average=False if old is not None else None,
        )
        from .continuation import fit_continued

        scales = pd.Series(self.scale, index=self.targets).loc[columns]
        self.shared = fit_continued(
            self.shared,
            self.encoder.native(f.loc[observed]),
            y.loc[observed].div(scales),
            old,
            cat_features=list(self.encoder.categories),
        )

    def update(self, features, targets):
        if list(targets) != self.targets or list(features) != self.encoder.columns:
            raise ValueError("Schema changed: incremental update cannot reinterpret old features")
        targets = targets.replace([np.inf, -np.inf], np.nan)
        if not hasattr(self, "late_models"):
            self.late_models = {}
        rows = balanced_rows(self.memory_f, self.cfg["replay_rows"])
        f = pd.concat([self.memory_f.iloc[rows], features]).sort_index()
        y = pd.concat([self.memory_y.iloc[rows], targets]).reindex(f.index)
        self._fit_shared(f, y, self.shared)
        for c, model in self.late_models.items():
            model.update(features, targets[[c]])
        for c in self.targets:
            if c in getattr(self, "shared_targets", self.targets) or c in self.late_models:
                continue
            if y[c].count() < self.cfg["min_sensor_rows"]:
                continue
            model = CatBoostModel(self.cfg).fit_initial(f, y[[c]])
            self.late_models[c] = model
            j = self.targets.index(c)
            self.centers[j] = model.centers[0]
            self.scale[j] = model.scale[0]
            self.floor[j] = model.floor[0]
            self.engineering_floor[j] = model.engineering_floor[0]
        self.counts += targets.count().to_numpy()
        f = pd.concat([self.memory_f, features])
        y = pd.concat([self.memory_y, targets])
        rows = balanced_rows(f, self.cfg["memory_rows"])
        self.memory_f, self.memory_y = (f.iloc[rows], y.iloc[rows])
        self.updates += 1
        return self

    def expected(self, features, actual):
        med = pd.DataFrame(np.nan, index=features.index, columns=self.targets)
        spread = med.copy()
        columns = getattr(self, "shared_targets", self.targets)
        if len(features) and self.shared is not None:
            scale = pd.Series(self.scale, index=self.targets).loc[columns]
            med[columns] = (
                np.asarray(
                    self.shared.predict(
                        self.encoder.native(features), thread_count=self.cfg["threads"]
                    )
                ).reshape(len(features), len(columns))
                * scale.to_numpy()
            )
            spread[columns] = np.broadcast_to(
                pd.Series(np.maximum(self.scale, self.floor), index=self.targets).loc[columns],
                (len(features), len(columns)),
            )
        for c, model in getattr(self, "late_models", {}).items():
            m, s = model.expected(features, actual[[c]])
            med[c] = m[c]
            spread[c] = np.maximum(s[c], self.floor[self.targets.index(c)])
        med.loc[:, self.counts < self.cfg["min_sensor_rows"]] = np.nan
        return (med, spread)

    def tree_counts(self):
        counts = {"shared": self.shared.tree_count_} if self.shared is not None else {}
        for c, model in getattr(self, "late_models", {}).items():
            counts.update(model.tree_counts())
        for c in self.targets:
            if c not in getattr(self, "shared_targets", self.targets) and c not in getattr(
                self, "late_models", {}
            ):
                counts[c] = 0
        return counts

    def target_availability(self):
        shared = getattr(self, "shared_targets", self.targets)
        return [
            dict(
                sensor=c,
                observed_rows=int(self.counts[j]),
                status="shared"
                if c in shared
                else "individual_late"
                if c in getattr(self, "late_models", {})
                else "waiting_for_measurements",
            )
            for j, c in enumerate(self.targets)
        ]
