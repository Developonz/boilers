"""Fitted self-free condition heads; no dependency on training or notebooks."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..preprocessing.condition_inputs import inputs, target_values


@dataclass
class ConditionHead:
    target: str
    columns: list
    neighbors: list
    horizon: float
    model: object
    ingested: set = field(default_factory=set)
    status: str = "initial"
    calibrated: bool = False
    calibration_rows: int = 0
    kernel_neighbors: bool = False

    def features(self, context):
        return inputs(
            context,
            self.target,
            self.columns,
            () if self.kernel_neighbors else self.neighbors,
            self.horizon,
        )

    @property
    def training_targets(self):
        return [self.target] + (self.neighbors if self.kernel_neighbors else [])


@dataclass
class ConditionMonitor:
    heads: dict = field(default_factory=dict)
    diagnostics: list = field(default_factory=list)
    states: object = None
    contract: int = 1

    @property
    def targets(self):
        return list(self.heads)

    def expected(self, context):
        med, spread = [], []
        actual = pd.DataFrame(index=context["frame"].index)
        for sensor, head in self.heads.items():
            query = target_values(context, head.training_targets, head.horizon)
            actual[sensor] = query[sensor]
            m, s = head.model.expected(head.features(context), query)
            m, s = m[[sensor]], s[[sensor]]
            if not head.calibrated:
                s.loc[:, :] = np.nan
            m.attrs = {}
            med.append(m)
            spread.append(s)
        empty = pd.DataFrame(index=context["frame"].index)
        return (
            pd.concat(med, axis=1) if med else empty.copy(),
            pd.concat(spread, axis=1) if spread else empty.copy(),
            actual,
        )

    def description(self):
        return dict(
            contract=self.contract,
            diagnostics=self.diagnostics,
            heads={
                s: dict(
                    inputs=h.columns,
                    neighbors=h.neighbors,
                    horizon=h.horizon,
                    method=h.model.method,
                    status=h.status,
                    calibrated=h.calibrated,
                    calibration_rows=h.calibration_rows,
                    neighbor_source="kernel_targets" if h.kernel_neighbors else "features",
                    model_targets=h.training_targets,
                    features=list(h.model.memory_f.columns),
                    feature_types={c: str(t) for c, t in h.model.memory_f.dtypes.items()},
                )
                for s, h in self.heads.items()
            },
            states=self.states.description() if self.states is not None else [],
        )


def snapshot_monitor(monitor):
    if monitor is None:
        return None
    from copy import deepcopy

    from .snapshots import snapshot_model

    if getattr(monitor, "shared_memory", False):
        return deepcopy(monitor)  # metadata only: no dictionary or native estimator

    # Explicit traversal ensures that native CatBoost estimators never reach a
    # generic deepcopy even though heads are stored in dataclasses.
    result = ConditionMonitor(
        diagnostics=deepcopy(monitor.diagnostics), states=deepcopy(monitor.states)
    )
    for s, h in monitor.heads.items():
        result.heads[s] = ConditionHead(
            target=s,
            columns=list(h.columns),
            neighbors=list(h.neighbors),
            horizon=h.horizon,
            model=snapshot_model(h.model),
            ingested=set(h.ingested),
            status=h.status,
            calibrated=h.calibrated,
            calibration_rows=h.calibration_rows,
            kernel_neighbors=h.kernel_neighbors,
        )
    return result


def expected_with_conditions(state, context, features, actual, **kwargs):
    med, spread = state["model"].expected(features, actual, **kwargs)
    monitor = state.get("condition_monitor")
    if monitor is None or not monitor.heads:
        return med, spread, actual
    m, s, y = (
        monitor.expected(context, state["model"], features)
        if getattr(monitor, "shared_memory", False)
        else monitor.expected(context)
    )
    if set(m).intersection(med):
        raise ValueError("A sensor cannot be scored twice")
    attrs = med.attrs.copy()
    med.attrs = {}
    med = pd.concat([med, m], axis=1)
    med.attrs = attrs
    return med, pd.concat([spread, s], axis=1), pd.concat([actual, y], axis=1)
