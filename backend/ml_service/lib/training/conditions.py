"""Independent monthly heads use the main train/validation/calibration boundaries."""

import numpy as np
import pandas as pd

from ..models.calibration import fit_residual_calibration
from ..models.conditions import ConditionHead, ConditionMonitor, snapshot_monitor
from ..models.registry import ModelFactory
from ..models.sampling import balanced_rows
from ..models.state_consistency import StateConsistencyMonitor, unit_times
from ..preprocessing.condition_inputs import inputs, monitored_conditions, safe_columns
from ..preprocessing.datasets import _pooled
from .updates import update_candidate


def pooled_inputs(contexts, units, target, columns, neighbors, horizon, index):
    tables = {
        u: inputs(contexts[u], target, columns, neighbors, horizon).reindex(unit_times(index, u))
        for u in units
    }
    return _pooled(tables).reindex(index)


def condition_targets(contexts, units, columns, index):
    tables = {
        u: contexts[u]["cleaned"].reindex(index=unit_times(index, u), columns=columns)
        for u in units
    }
    return _pooled(tables).reindex(index)


def _neighbors(contexts, spec, target, index, cfg):
    if spec["variant"] not in ("conditions_neighbors", "related"):
        return []
    common = set.intersection(*(set(contexts[u]["targets"]) for u in spec["sources"]))
    table = condition_targets(contexts, spec["sources"], [target] + sorted(common), index)
    policy = cfg["related_policy"]
    if len(table) > policy["sample_rows"]:
        table = table.iloc[np.linspace(0, len(table) - 1, policy["sample_rows"]).astype(int)]
    corr = table.corrwith(table[target], method="spearman").drop(target).dropna()
    counts = table.notna().mul(table[target].notna(), axis=0).sum()
    corr = corr[counts.reindex(corr.index).ge(cfg["min_sensor_rows"])]
    corr = corr[corr.abs() >= policy["min_abs_correlation"]]
    limit = (
        min(10, policy["max_inputs"])
        if ModelFactory.kernel_family(spec["method"]) == "AAKR"
        else policy["max_inputs"]
    )
    return sorted(corr.index, key=lambda s: (-abs(corr[s]), s))[:limit]


class ConditionMonitorTrainer:
    def __init__(self, cfg):
        self.cfg = cfg

    def fit(
        self,
        batch,
        contexts,
        spec,
        phase,
        recalibrate_only=False,
        primary_model=None,
        reference_model=None,
    ):
        cfg, o = self.cfg, self.cfg["condition_monitor"]
        if not o["enabled"]:
            return None, None
        if ModelFactory.kernel_family(spec["method"]) == "AAKR" and primary_model is not None:
            from .shared_conditions import fit_shared_monitor

            return fit_shared_monitor(
                batch, contexts, spec, cfg, primary_model, reference_model, phase, recalibrate_only
            )
        previous = batch.previous or {}
        monitor = snapshot_monitor(previous.get("condition_monitor")) or ConditionMonitor()
        reference = snapshot_monitor(previous.get("reference_condition_monitor"))
        if recalibrate_only:
            return monitor, reference
        monitor.diagnostics = []
        ix = batch.history.features.index
        train_ix, val_ix, cal_ix = (
            ix[batch.split.train],
            ix[batch.split.validation],
            ix[batch.split.calibration],
        )
        targets = monitored_conditions(contexts, spec, o)
        monitor.heads = {s: h for s, h in monitor.heads.items() if s in targets}
        for n, sensor in enumerate(targets, 1):
            with phase(f"проверка условий · {n}/{len(targets)} · {sensor}"):
                head = monitor.heads.get(sensor)
                if head is not None and head.ingested - set(ix):
                    head = None
                if head is None:
                    columns = sorted(
                        set.intersection(
                            *(set(safe_columns(contexts[u], sensor)) for u in spec["sources"])
                        )
                    )
                    neighbors = _neighbors(contexts, spec, sensor, train_ix, cfg)
                    variant = (
                        "conditions_neighbors"
                        if ModelFactory.supports(spec["method"], "conditions_neighbors")
                        and spec["variant"] in ("conditions_neighbors", "related")
                        else "conditions"
                    )
                    head_cfg = {
                        **cfg,
                        "aakr_policy": {
                            **cfg["aakr_policy"],
                            "regime_inputs": [
                                c for c in cfg["aakr_policy"]["regime_inputs"] if c in columns
                            ],
                        },
                    }
                    model = ModelFactory.create(
                        {**spec, "variant": variant, "horizon": 0}, head_cfg
                    )
                    head = ConditionHead(sensor, columns, neighbors, spec["horizon"], model)
                    head.kernel_neighbors = (
                        bool(neighbors) and ModelFactory.kernel_family(spec["method"]) == "AAKR"
                    )
                    if head.kernel_neighbors:
                        head.model.prediction_excluded_targets = [sensor]
                f = pooled_inputs(
                    contexts,
                    spec["sources"],
                    sensor,
                    head.columns,
                    () if head.kernel_neighbors else head.neighbors,
                    head.horizon,
                    ix,
                )
                y = condition_targets(contexts, spec["sources"], head.training_targets, ix)
                fitting = batch.split.train & y[sensor].notna().to_numpy()
                good_ix = ix[fitting]
                if len(good_ix) < cfg["min_sensor_rows"]:
                    monitor.diagnostics.append(
                        dict(sensor=sensor, status="insufficient_training_rows", rows=len(good_ix))
                    )
                    continue
                if not head.ingested:
                    head.model.fit_initial(f.loc[good_ix], y.loc[good_ix])
                    if head.kernel_neighbors:
                        head.model.kernel.nb[0] = np.arange(1, len(head.training_targets))
                        head.model.kernel.__dict__.pop("_A", None)
                    head.ingested = set(good_ix)
                    tuning = batch.split.tuning & y[sensor].notna().to_numpy()
                    if tuning.any() and hasattr(head.model, "tune_bandwidth"):
                        head.model.tune_bandwidth(f.loc[tuning], y.loc[tuning])
                    monitor.heads[sensor] = head
                else:
                    if not getattr(head.model, "incremental", True):
                        head.status = "frozen_comparison_baseline"
                        monitor.diagnostics.append(
                            dict(sensor=sensor, status=head.status, train_rows=len(good_ix))
                        )
                        continue
                    new = good_ix[[key not in head.ingested for key in good_ix]]
                    if len(new) > cfg["update_rows"]:
                        new = new[balanced_rows(f.loc[new], cfg["update_rows"])]
                    if len(new) and (
                        not cfg["validate_candidate"] or len(val_ix) >= cfg["min_sensor_rows"]
                    ):
                        extra = {}
                        if hasattr(head.model, "aakr_settings"):
                            extra["memory_history"] = (f.loc[good_ix], y.loc[good_ix])
                        candidate, audit = update_candidate(
                            head.model,
                            f.loc[new],
                            y.loc[new],
                            f.loc[val_ix],
                            y.loc[val_ix],
                            **extra,
                        )
                        head.status = "updated" if audit["accepted"] else "candidate_rejected"
                        if audit["accepted"]:
                            head.model = candidate
                            head.ingested.update(good_ix if extra else new)
                    else:
                        head.status = "previous_retained"
                monitor.diagnostics.append(
                    dict(
                        sensor=sensor,
                        status=head.status,
                        train_rows=len(good_ix),
                        inputs=len(head.columns),
                        neighbors=list(head.neighbors),
                    )
                )
        if o["state_checks"]:
            with phase("согласованность состояний и токов · обучение и калибровка"):
                monitor.states = StateConsistencyMonitor.fit(
                    contexts, spec["sources"], train_ix, cal_ix, cfg, monitor.states
                )
        else:
            monitor.states = None
        if reference is None:
            reference = snapshot_monitor(monitor)
        # Late heads get an initial reference too; other reference weights remain frozen.
        for s in monitor.heads.keys() - reference.heads.keys():
            reference.heads[s] = snapshot_monitor(
                ConditionMonitor(heads={s: monitor.heads[s]})
            ).heads[s]
        return monitor, reference


def calibration_errors(
    monitor,
    contexts,
    spec,
    index,
    fit_index,
    residual_fitter=fit_residual_calibration,
    *,
    model=None,
    features=None,
):
    if monitor is None:
        return pd.DataFrame(index=index)
    if getattr(monitor, "shared_memory", False):
        from .shared_conditions import calibrate_shared_monitor

        if model is None:
            raise ValueError("Shared AAKR condition calibration requires the primary model")
        return calibrate_shared_monitor(monitor, model, contexts, spec, index, fit_index, features)
    errors, diagnostics = [], []
    for sensor, head in monitor.heads.items():
        f = pooled_inputs(
            contexts,
            spec["sources"],
            sensor,
            head.columns,
            () if head.kernel_neighbors else head.neighbors,
            head.horizon,
            index,
        )
        y = condition_targets(contexts, spec["sources"], head.training_targets, index)
        fitted = residual_fitter(head.model, f, y, fit_index=fit_index)
        fitted.apply(head.model)
        head.calibration_rows = int(np.isfinite(fitted.errors.loc[fit_index, sensor]).sum())
        head.calibrated = head.calibration_rows >= head.model.cfg["min_sensor_rows"]
        if not head.calibrated:
            fitted.errors.loc[:, sensor] = np.nan
        for row in monitor.diagnostics:
            if row["sensor"] == sensor:
                row.update(
                    calibration_rows=head.calibration_rows,
                    calibration_status="ready"
                    if head.calibrated
                    else "insufficient_valid_calibration",
                )
        errors.append(fitted.errors[[sensor]])
        diagnostics.extend(
            d
            for d in fitted.errors.attrs.get("calibration_sensor_diagnostics", [])
            if d["sensor"] == sensor
        )
    for e in errors:
        e.attrs = {}
    result = pd.concat(errors, axis=1) if errors else pd.DataFrame(index=index)
    result.attrs["calibration_sensor_diagnostics"] = diagnostics
    return result
