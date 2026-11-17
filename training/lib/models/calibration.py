"""Residual calibration is computed without changing the fitted predictor."""

from copy import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .related import RelatedModel


@dataclass(frozen=True)
class ResidualCalibration:
    errors: pd.DataFrame
    floor: np.ndarray | None = None
    members: dict = field(default_factory=dict)

    def apply(self, model):
        """Commit fitted floors only to an owned candidate, never a published version."""
        if self.floor is not None:
            model.floor = self.floor.copy()
        for target, fitted in self.members.items():
            fitted.apply(model.members[target])


def fit_residual_calibration(model, features, actual, fit_index=None):
    """An out-of-training measured floor complements explicit instrument scales."""
    if not len(features):
        return ResidualCalibration(
            pd.DataFrame(index=features.index, columns=model.targets, dtype=float)
        )
    if isinstance(model, RelatedModel):
        parts = [
            fit_residual_calibration(
                m, model._inputs(features, c), actual[[c]], fit_index=fit_index
            )
            for c, m in model.members.items()
        ]
        result = pd.concat([p.errors for p in parts], axis=1)
        result.attrs["calibration_sensor_diagnostics"] = [
            r for p in parts for r in p.errors.attrs.get("calibration_sensor_diagnostics", [])
        ]
        return ResidualCalibration(result, members=dict(zip(model.members, parts)))
    prediction_model = copy(model)
    if hasattr(model, "floor"):
        prediction_model.floor = getattr(model, "engineering_floor", model.floor).copy()
    med, spread = prediction_model.expected(features, actual)
    floor = None
    med.attrs.pop("aakr_support", None)
    if hasattr(model, "floor") and not getattr(model, "uses_local_spread", False):
        residual = actual.reindex(columns=model.targets).sub(med)
        measured = (
            residual.loc[fit_index].abs().median().to_numpy() / 0.67448975
            if fit_index is not None
            else residual.abs().median().to_numpy() / 0.67448975
        )
        floor = np.maximum(
            getattr(model, "engineering_floor", model.floor), np.nan_to_num(measured, nan=0.0)
        )
        spread = spread.clip(lower=pd.Series(floor, index=model.targets), axis=1)
    elif getattr(model, "uses_local_spread", False):
        floor = model.engineering_floor.copy()
    actual = actual.reindex(columns=model.targets)
    error = actual.sub(med)
    result = error.div(spread).replace([np.inf, -np.inf], np.nan)
    diagnostics = []
    units = (
        features.index.get_level_values("unit").unique()
        if isinstance(features.index, pd.MultiIndex)
        else [""]
    )
    centers = pd.Series(
        getattr(model, "centers", np.full(len(model.targets), np.nan)), index=model.targets
    )
    for unit in units:
        mask = (
            features.index.get_level_values("unit") == unit
            if isinstance(features.index, pd.MultiIndex)
            else np.ones(len(features), bool)
        )
        for sensor in model.targets:
            absolute = float(error.loc[mask, sensor].abs().median())
            baseline = float(actual.loc[mask, sensor].sub(centers[sensor]).abs().median())
            diagnostics.append(
                dict(
                    unit=unit,
                    sensor=sensor,
                    observed=int(actual.loc[mask, sensor].notna().sum()),
                    median_absolute_error=absolute,
                    median_spread=float(spread.loc[mask, sensor].median()),
                    constant_baseline_error=baseline,
                    skill_vs_constant=1 - absolute / baseline if baseline > 1e-09 else None,
                    status="no_observations"
                    if not actual.loc[mask, sensor].notna().any()
                    else "no_prediction"
                    if not np.isfinite(absolute)
                    else "weak_predictability"
                    if baseline > 1e-09 and absolute >= baseline
                    else "constant_or_predictable",
                )
            )
    result.attrs["calibration_sensor_diagnostics"] = diagnostics
    return ResidualCalibration(result, floor)


def calibration_errors(model, features, actual, fit_index=None):
    """Fit and commit residual calibration; retained for callers requesting that lifecycle."""
    fitted = fit_residual_calibration(model, features, actual, fit_index)
    fitted.apply(model)
    return fitted.errors
