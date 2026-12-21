"""Condition metadata and calibration attached to a single AAKR dictionary."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..preprocessing.condition_inputs import target_values
from .kernels.conditional import ConditionalQueries


@dataclass
class ConditionView:
    target: str
    columns: list
    neighbors: list
    horizon: float = 0
    normal_scale: float = 1.0
    engineering_floor: float = 1e-6
    floor: float = 1e-6
    support_limit: float = 1.0
    density_reference: float | None = None
    calibrated: bool = False
    calibration_rows: int = 0
    status: str = "shared_memory"
    feature_types: dict = field(default_factory=dict)


@dataclass
class SharedConditionMonitor:
    heads: dict = field(default_factory=dict)
    diagnostics: list = field(default_factory=list)
    states: object = None
    method: str = "AAKR"
    memory_rows: int = 0
    contract: int = 2
    shared_memory: bool = True
    input_order: list = field(default_factory=list)

    @property
    def targets(self):
        return list(self.heads)

    def expected(self, context, model, features):
        actual = target_values(context, self.targets)
        features = features.copy(deep=False)
        features.attrs["condition_unit"] = context["unit"]
        med, spread = ConditionalQueries(model, self.heads).predict(features, context["cleaned"])
        for j, head in enumerate(self.heads.values()):
            if not head.calibrated:
                spread[:, j] = np.nan
        return (
            pd.DataFrame(med, index=features.index, columns=self.targets),
            pd.DataFrame(spread, index=features.index, columns=self.targets),
            actual,
        )

    def description(self):
        return dict(
            contract=self.contract,
            storage="shared_aakr_dictionary",
            condition_models=0,
            memory_rows=self.memory_rows,
            input_order=self.input_order,
            diagnostics=self.diagnostics,
            heads={
                s: dict(
                    inputs=h.columns,
                    features=h.columns + ["neighbor::" + c for c in h.neighbors],
                    feature_types=h.feature_types,
                    neighbors=h.neighbors,
                    neighbor_source="shared_dictionary",
                    horizon=h.horizon,
                    method=self.method,
                    status=h.status,
                    calibrated=h.calibrated,
                    calibration_rows=h.calibration_rows,
                    model_targets=[s],
                    support_limit=h.support_limit,
                )
                for s, h in self.heads.items()
            },
            states=self.states.description() if self.states is not None else [],
        )
