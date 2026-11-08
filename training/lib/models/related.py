"""Per-target regressors with frozen self-excluded sibling features."""

from copy import deepcopy

import numpy as np
import pandas as pd

from ..reporting.progress import phase
from .base import NormalModel
from .sampling import balanced_rows


class RelatedModel:
    """Frozen sibling inputs, selected on training data; explicit lists take priority."""

    def __init__(self, cfg, related):
        self.cfg, self.related = (deepcopy(cfg), deepcopy(related))
        self.method = "CatBoost-related"
        self.updates = 0

    def _inputs(self, f, target):
        keep = [c for c in f if not c.startswith("sensor::")]
        siblings = self.related.get(target, [])
        if target in siblings:
            raise ValueError(f"Related inputs for {target} must exclude the target")
        return f[keep + ["sensor::" + c for c in siblings]]

    def _select_related(self, features, targets):
        from ..config import DEFAULTS

        policy = {**DEFAULTS["related_policy"], **self.cfg.get("related_policy", {})}
        available = {c.removeprefix("sensor::") for c in features if c.startswith("sensor::")}
        rows = np.linspace(0, len(features) - 1, min(len(features), policy["sample_rows"])).astype(
            int
        )
        sample = targets.iloc[rows].replace([np.inf, -np.inf], np.nan)
        correlations = (
            sample.corr(method="spearman", min_periods=self.cfg["min_sensor_rows"])
            if policy["mode"] == "auto"
            else None
        )
        self.related_diagnostics = []
        for target in self.targets:
            if target in self.related:
                chosen = list(dict.fromkeys(self.related[target]))
                source = "manual"
                if target in chosen or set(chosen) - available:
                    raise ValueError(
                        f"Invalid related inputs for {target}: self input or unavailable sensor"
                    )
            elif policy["mode"] == "manual":
                raise ValueError(
                    f'No related_inputs for {target}; provide a list or use related_policy.mode="auto"'
                )
            else:
                candidates = correlations[target].drop(labels=[target]).dropna()
                candidates = candidates.loc[
                    candidates.index.isin(available)
                    & candidates.abs().ge(policy["min_abs_correlation"])
                ]
                chosen = sorted(candidates.index, key=lambda c: (-abs(candidates[c]), c))[
                    : policy["max_inputs"]
                ]
                source = "training_spearman" if chosen else "conditions_fallback"
            self.related[target] = chosen
            if not chosen:
                self.related_diagnostics.append(
                    dict(target=target, input="", source=source, correlation=np.nan)
                )
            for sibling in chosen:
                self.related_diagnostics.append(
                    dict(
                        target=target,
                        input=sibling,
                        source=source,
                        correlation=float(correlations.loc[target, sibling])
                        if correlations is not None and sibling in correlations
                        else np.nan,
                    )
                )

    def _new_member(self):
        return NormalModel("CatBoost", self.cfg)

    def fit_initial(self, features, targets):
        self.targets = list(targets)
        self._select_related(features, targets)
        self.members = {}
        for number, c in enumerate(self.targets, 1):
            with phase(f"{self.method}: цель {number}/{len(self.targets)} «{c}»"):
                self.members[c] = self._new_member().fit_initial(
                    self._inputs(features, c), targets[[c]]
                )
        self.scale = np.array([self.members[c].scale[0] for c in targets])
        self.memory_f = features.iloc[balanced_rows(features, self.cfg["memory_rows"])].copy()
        self.memory_y = targets.reindex(self.memory_f.index)
        return self

    def update(self, features, targets):
        for c, model in self.members.items():
            model.update(self._inputs(features, c), targets[[c]])
        f = pd.concat([self.memory_f, features]).sort_index()
        y = pd.concat([self.memory_y, targets]).reindex(f.index)
        keep = balanced_rows(f, self.cfg["memory_rows"])
        self.memory_f, self.memory_y = (f.iloc[keep], y.iloc[keep])
        self.updates += 1
        return self

    def expected(self, features, actual):
        predictions = [
            self.members[c].expected(self._inputs(features, c), actual[[c]]) for c in self.targets
        ]
        return (
            pd.concat([p[0] for p in predictions], axis=1),
            pd.concat([p[1] for p in predictions], axis=1),
        )

    def errors(self, features, actual):
        med, spread = self.expected(features, actual)
        return actual[self.targets].sub(med).div(spread)

    def tree_counts(self):
        return {c: m.tree_counts().get(c, 0) for c, m in self.members.items()}

    candidate = NormalModel.candidate
