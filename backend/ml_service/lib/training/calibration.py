"""Fit residual scales and alarm policies on the reserved past calibration hours."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..alarms.scoring import score_views, sensor_scale
from ..alarms.thresholds import calibration_parts, fit_thresholds
from ..preprocessing.rules import read_rules


@dataclass(frozen=True)
class DetectorCalibration:
    errors: pd.DataFrame
    scale: pd.Series
    reference_scale: pd.Series
    thresholds: dict
    adaptive_thresholds: dict
    groups: dict
    event_sensors: list
    parts: pd.Series
    ready_units: list
    sensor_diagnostics: list = field(default_factory=list)


class DetectorCalibrator:
    def __init__(self, config, errors):
        self.config, self.residual_fitter = config, errors

    def fit(self, fitted, batch, contexts, spec, phase):
        model, reference = fitted.model, fitted.reference
        cfg = self.config
        f, y, cal = batch.history.features, batch.history.targets, batch.split.calibration
        errors, ref_errors = ({}, {})
        parts = calibration_parts(f.loc[cal].index, cfg)
        fit_index = parts.index[parts.eq("fit")]
        with phase("ошибки калибровки · обновляемая модель · вся отложенная история"):
            residuals = self.residual_fitter(model, f.loc[cal], y.loc[cal], fit_index=fit_index)
            residuals.apply(model)
            all_errors = residuals.errors
            diagnostics = all_errors.attrs.pop("calibration_sensor_diagnostics", [])
        if reference is model:
            all_reference_errors = all_errors.copy(deep=False)
        else:
            with phase("ошибки калибровки · исходная эталонная модель · вся отложенная история"):
                fitted_reference = self.residual_fitter(
                    reference, f.loc[cal], y.loc[cal], fit_index=fit_index
                )
                fitted_reference.apply(reference)
                all_reference_errors = fitted_reference.errors
                all_reference_errors.attrs.clear()
        from ..models.conditions import snapshot_monitor
        from .conditions import calibration_errors as condition_errors

        current_condition_errors = None
        for monitor, name in (
            (fitted.condition_monitor, "updated"),
            (fitted.reference_condition_monitor, "reference"),
        ):
            if monitor is None or not monitor.heads:
                continue
            with phase("ошибки калибровки · условия · " + name):
                if (
                    name == "reference"
                    and batch.previous is None
                    and current_condition_errors is not None
                ):
                    # Initial reference has identical weights. Reuse the initial
                    # residuals and copy calibrated metadata instead of predicting twice.
                    calibrated = snapshot_monitor(fitted.condition_monitor)
                    monitor.heads, monitor.diagnostics = calibrated.heads, calibrated.diagnostics
                    extra = current_condition_errors.copy(deep=False)
                else:
                    extra = condition_errors(
                        monitor,
                        contexts,
                        spec,
                        f.loc[cal].index,
                        fit_index,
                        model=model if name == "updated" else reference,
                        features=f.loc[cal],
                    )
                    if name == "updated":
                        current_condition_errors = extra.copy(deep=False)
                base = all_errors if name == "updated" else all_reference_errors
                if name == "updated":
                    diagnostics += extra.attrs.get("calibration_sensor_diagnostics", [])
                base = base.copy(deep=False)
                base.attrs = {}
                extra.attrs = {}
                combined = pd.concat([base, extra], axis=1)
                if name == "updated":
                    all_errors = combined
                else:
                    all_reference_errors = combined
        for u in spec["sources"]:
            source = all_errors.index.get_level_values("unit") == u
            e = all_errors.loc[source].droplevel("unit")
            reference_error = all_reference_errors.loc[source].droplevel("unit")
            errors[u] = e
            ref_errors[u] = reference_error
        scale = sensor_scale(all_errors.loc[fit_index])
        ref_scale = sensor_scale(all_reference_errors.loc[fit_index])
        rules = read_rules(cfg["sensor_rules"])
        groups = {col: rules.get("sensors", {}).get(col, {}).get("group", "") for col in all_errors}
        event_sensors = [
            c
            for c in model.targets
            if rules.get("sensors", {}).get(c, {}).get("kind") in ("rare", "discrete")
        ]
        thresholds = {}
        adaptive_thresholds = {}
        for u, e in errors.items():
            with phase(f"{u} · подбор порогов тревог"):
                changed = pd.DataFrame(
                    {c: contexts[u]["changes"][c + "::changed"] for c in event_sensors}
                )
                views, _ = score_views(e, scale, cfg, groups, event_sensors, changed)
                unit_parts = parts.loc[parts.index.get_level_values("unit") == u].droplevel("unit")
                thresholds[u], adaptive_thresholds[u] = fit_thresholds(
                    views, contexts[u], cfg, unit_parts
                )
        ready = [
            u
            for u, t in thresholds.items()
            if np.isfinite(t["mean::instant"][str(cfg["alarm_budget"])]["threshold"])
        ]
        if not ready:
            return DetectorCalibration(
                all_errors,
                scale,
                ref_scale,
                thresholds,
                adaptive_thresholds,
                groups,
                event_sensors,
                parts,
                ready,
                diagnostics,
            )
        for u in thresholds:
            for view in thresholds[u]:
                for budget in cfg["alarm_budgets"]:
                    key = str(budget)
                    if np.isfinite(thresholds[u][view][key]["threshold"]):
                        continue
                    donors = [
                        thresholds[v][view][key]
                        for v in ready
                        if np.isfinite(thresholds[v][view][key]["threshold"])
                    ]
                    if donors:
                        thresholds[u][view][key] = dict(
                            threshold=max((d["threshold"] for d in donors)),
                            status="borrowed_donor_calibration",
                            hours=sum((d["hours"] for d in donors)),
                            donors=ready,
                        )
        return DetectorCalibration(
            all_errors,
            scale,
            ref_scale,
            thresholds,
            adaptive_thresholds,
            groups,
            event_sensors,
            parts,
            ready,
            diagnostics,
        )
