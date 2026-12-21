"""Explicit monthly model fitting, calibration and state assembly."""

import uuid
from contextlib import nullcontext
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..alarms.thresholds import signature as threshold_signature
from ..models import snapshot_model
from ..models.protocols import NormalPredictor
from ..models.registry import ModelFactory
from .batches import MonthBatch, MonthDataPlanner
from .calibration import DetectorCalibration, DetectorCalibrator
from .updates import update_candidate


@dataclass(frozen=True)
class FittedDetector:
    model: NormalPredictor
    reference: NormalPredictor
    ingested: set
    audit: dict
    condition_monitor: object = None
    reference_condition_monitor: object = None


def retain_previous(batch, audit, cfg):
    original_previous, retracted = batch.original_previous, batch.retracted
    cutoff = batch.cutoff
    audit.update(
        retracted_normal_rows=len(retracted),
        previous_retained=original_previous is not None,
    )
    if original_previous is not None and ("journal_comparison" in cfg or "detector_policy" in cfg):
        reason = audit["status"]
        audit.update(
            status="using_previous_model",
            update_unavailable_reason=reason,
            using_previous_model=True,
            accepted=False,
            new_rows=0,
        )
        retained = {
            **original_previous,
            "cutoff": pd.Timestamp(cutoff),
            "unsafe_normal": bool(retracted) or original_previous.get("unsafe_normal", False),
            "audit": {**original_previous["audit"], **audit},
        }
        return (retained, audit)
    if retracted:
        audit["unavailable_reason"] = audit["status"]
        audit["status"] = "unsafe_retracted_normal_history"
        retained = {
            **original_previous,
            "cutoff": pd.Timestamp(cutoff),
            "unsafe_normal": True,
            "audit": {**original_previous["audit"], **audit},
        }
        return (retained, audit)
    return (None, audit)


class MonthlyTrainer:
    def __init__(self, config, select_rows=None, residual_fitter=None):
        from ..models.calibration import fit_residual_calibration as errors
        from ..models.sampling import balanced_rows

        self.config = config
        self.select_rows = select_rows if select_rows is not None else balanced_rows
        self.planner = MonthDataPlanner(config)
        self.calibrator = DetectorCalibrator(config, residual_fitter or errors)

    def update(self, contexts, spec, cutoff, previous=None, progress=None, recalibrate_only=False):
        batch = self.planner.prepare(contexts, spec, cutoff, previous, recalibrate_only)
        if batch.problem is not None:
            return retain_previous(batch, batch.problem, self.config)
        tag = f"{spec['method']} · {'+'.join(spec['sources'])} · {pd.Timestamp(cutoff):%Y-%m}"
        phase = lambda text: progress.stage(tag + " · " + text) if progress else nullcontext()
        split = batch.split
        fitted = self._fit_or_update(batch, spec, recalibrate_only, phase)
        model, reference = fitted.model, fitted.reference
        # Calibration changes residual floors, never a previously published object.
        if batch.previous is not None:
            if model is batch.previous["model"]:
                model = snapshot_model(model)
            reference = snapshot_model(reference)
        fitted = replace(fitted, model=model, reference=reference)
        from .conditions import ConditionMonitorTrainer

        monitor, reference_monitor = ConditionMonitorTrainer(self.config).fit(
            batch,
            contexts,
            spec,
            phase,
            recalibrate_only=recalibrate_only,
            primary_model=model,
            reference_model=reference,
        )
        fitted = replace(
            fitted, condition_monitor=monitor, reference_condition_monitor=reference_monitor
        )
        calibration = self.calibrator.fit(fitted, batch, contexts, spec, phase)
        if not calibration.ready_units:
            return retain_previous(
                batch,
                dict(
                    status="insufficient_valid_calibration_scores",
                    cutoff=str(cutoff),
                    **split.audit,
                    calibration_status={
                        u: t["mean::instant"][str(self.config["alarm_budget"])]
                        for u, t in calibration.thresholds.items()
                    },
                ),
                self.config,
            )
        if reference is model:
            reference = snapshot_model(model)
        return self._assemble_state(batch, replace(fitted, reference=reference), calibration)

    def _assemble_state(
        self, batch: MonthBatch, fitted: FittedDetector, calibration: DetectorCalibration
    ):
        cfg, cutoff = self.config, batch.cutoff
        f = batch.history.features
        train, val, cal = batch.split.train, batch.split.validation, batch.split.calibration
        reserved_cal, reserved_val = (
            batch.split.reserved_calibration,
            batch.split.reserved_validation,
        )
        reserved_kernel, partition_audit = batch.split.reserved_kernel, batch.split.audit
        admission, vector_missingness = batch.history.admission, batch.history.vector_missingness
        classical = batch.history.classical
        previous, original_previous = batch.previous, batch.original_previous
        mature_end = batch.mature_end
        times = f.index.get_level_values("time")
        cal_start = times[cal].min()
        model, reference = fitted.model, fitted.reference
        ingested, audit = fitted.ingested, fitted.audit
        scale, ref_scale = calibration.scale, calibration.reference_scale
        thresholds, adaptive_thresholds = calibration.thresholds, calibration.adaptive_thresholds
        groups, event_sensors = calibration.groups, calibration.event_sensors
        parts, ready = calibration.parts, calibration.ready_units
        audit.update(
            cutoff=str(cutoff),
            calibration_start=str(cal_start),
            mature_end=str(mature_end),
            train_rows=int(train.sum()),
            validation_rows=int(val.sum()),
            calibration_rows=int(cal.sum()),
            inherited_from=str(original_previous["cutoff"]) if original_previous else None,
            trees=model.tree_counts(),
            incremental_updates=model.updates,
            **{
                k: v
                for k, v in partition_audit.items()
                if k not in ("train", "validation", "calibration")
            },
            last_train_time=str(max((k[0] for k in ingested))),
            calibration_ready_units=ready,
            validation_recent_rows=int(val.sum()),
            calibration_by_unit=thresholds,
            admission_by_unit=admission,
        )
        audit["calibration_sensor_diagnostics"] = calibration.sensor_diagnostics
        audit["threshold_partitions"] = parts.value_counts().to_dict()
        if fitted.condition_monitor is not None:
            audit["condition_monitor"] = fitted.condition_monitor.description()
        if hasattr(model, "aakr_settings"):
            audit["aakr"] = dict(
                h=model.kernel.h,
                memory_rows=len(model.memory_f),
                tuning_status=model.aakr_tuning_status,
                robust=model.method == "AAKRRobust",
            )
        if classical:
            audit["complete_vector_missingness"] = vector_missingness
        audit["model_fitted_at"] = (
            str(cutoff)
            if previous is None or audit.get("accepted")
            else previous["audit"].get("model_fitted_at", str(previous["cutoff"]))
        )
        audit["calibration_last_time"] = str(times[cal].max())
        weights_revision = (
            previous.get("weights_revision")
            if previous is not None and (not audit.get("accepted"))
            else None
        ) or uuid.uuid4().hex
        frozen = original_previous.get("frozen") if original_previous else None
        if (
            frozen is not None
            and pd.Timestamp(frozen["cutoff"]) == pd.Timestamp(cutoff)
            and (frozen.get("threshold_policy_signature") != threshold_signature(cfg))
        ):
            frozen = None
        if frozen is None:
            frozen_model = snapshot_model(model)
            frozen = dict(
                model=frozen_model,
                reference=frozen_model,
                scale=scale.copy(),
                reference_scale=scale.copy(),
                cutoff=pd.Timestamp(cutoff),
                thresholds=thresholds,
                adaptive_thresholds=adaptive_thresholds,
                threshold_policy_signature=threshold_signature(cfg),
                groups=groups,
                event_sensors=event_sensors,
                audit=dict(audit),
            )
            from ..models.conditions import snapshot_monitor

            frozen["condition_monitor"] = snapshot_monitor(fitted.condition_monitor)
        return (
            dict(
                model=model,
                reference=reference,
                ingested=ingested,
                cutoff=pd.Timestamp(cutoff),
                frozen=frozen,
                weights_revision=weights_revision,
                reserved_calibration=reserved_cal,
                reserved_validation=reserved_val,
                reserved_kernel=reserved_kernel,
                scale=scale,
                reference_scale=ref_scale,
                thresholds=thresholds,
                adaptive_thresholds=adaptive_thresholds,
                threshold_policy_signature=threshold_signature(cfg),
                groups=groups,
                event_sensors=event_sensors,
                audit=audit,
                condition_monitor=fitted.condition_monitor,
                reference_condition_monitor=fitted.reference_condition_monitor,
            ),
            audit,
        )

    def _fit_or_update(self, batch: MonthBatch, spec, recalibrate_only, phase) -> FittedDetector:
        f, y = batch.history.features, batch.history.targets
        train, val, tuning = batch.split.train, batch.split.validation, batch.split.tuning
        previous, retracted = batch.previous, batch.retracted
        cfg = self.config
        balanced_rows = self.select_rows
        if previous is None:
            model = ModelFactory.create(spec, cfg)
            with phase(
                f"первоначальное обучение: {int(train.sum())} строк, {len(y.columns)} целей"
            ):
                model.fit_initial(f.loc[train], y.loc[train])
                if tuning is not None and tuning.any():
                    with phase("AAKR · подбор ширины ядра на независимой норме"):
                        model.tune_bandwidth(f.loc[tuning], y.loc[tuning])
                reference = model
            ingested = set(f.index[train].tolist())
            audit = dict(
                status="rebuilt_after_normal_retraction" if retracted else "initial",
                accepted=True,
                new_rows=int(train.sum()),
                retracted_normal_rows=len(retracted),
            )
        else:
            model, reference, ingested = (
                previous["model"],
                previous["reference"],
                set(previous["ingested"]),
            )
            if not recalibrate_only:
                new = train & np.array([key not in ingested for key in f.index])
                nf, ny = (f.loc[new], y.loc[new])
                if len(nf) > cfg["update_rows"]:
                    keep = balanced_rows(nf, cfg["update_rows"])
                    nf, ny = (nf.iloc[keep], ny.iloc[keep])
            if recalibrate_only:
                audit = dict(
                    status="thresholds_recalibrated",
                    accepted=False,
                    new_rows=0,
                    previous_retained=True,
                )
            elif not len(nf):
                audit = dict(status="no_new_admitted_rows", accepted=False, new_rows=0)
            elif spec["method"] == "HistGradientBoosting":
                audit = dict(status="frozen_comparison_baseline", accepted=False, new_rows=0)
            elif model.tree_counts() and all(
                (
                    n + cfg["cb_update_trees"] > cfg["cb_max_trees"]
                    for n in model.tree_counts().values()
                )
            ):
                audit = dict(
                    status="tree_capacity_reached",
                    accepted=False,
                    new_rows=0,
                    trees=model.tree_counts(),
                )
            elif cfg["validate_candidate"] and val.sum() < cfg["min_sensor_rows"]:
                audit = dict(
                    status="insufficient_unseen_validation",
                    accepted=False,
                    new_rows=0,
                    waiting_new_rows=len(nf),
                    required_validation=cfg["min_sensor_rows"],
                    previous_retained=True,
                )
            else:
                vf = vy = None
                if cfg["validate_candidate"]:
                    old = reference.memory_f.iloc[
                        balanced_rows(reference.memory_f, min(100, cfg["replay_rows"]))
                    ]
                    old_y = reference.memory_y.reindex(old.index)
                    vf, vy = (
                        pd.concat([f.loc[val], old]).sort_index(),
                        pd.concat([y.loc[val], old_y]).sort_index(),
                    )
                label = (
                    "обновление и проверка кандидата"
                    if cfg["validate_candidate"]
                    else "обновление без проверки кандидата"
                )
                with phase(f"{label}: {len(nf)} новых строк"):
                    extra = {}
                    if ModelFactory.kernel_family(spec["method"]) == "AAKR" and hasattr(
                        model, "aakr_settings"
                    ):
                        extra["memory_history"] = (f.loc[train], y.loc[train])
                        if tuning is not None and tuning.any():
                            extra["tuning_data"] = (f.loc[tuning], y.loc[tuning])
                    model, audit = update_candidate(model, nf, ny, vf, vy, **extra)
                audit.update(
                    status="updated" if audit["accepted"] else "candidate_rejected",
                    new_rows=len(nf),
                )
                if audit["accepted"]:
                    ingested.update(
                        f.index[train].tolist()
                        if extra.get("memory_history") is not None
                        else nf.index.tolist()
                    )
        return FittedDetector(model, reference, ingested, audit)


def train_month(contexts, spec, cutoff, cfg, previous=None, progress=None, recalibrate_only=False):
    """Standalone monthly entry point, independent of pipeline orchestration."""
    from ..config.detectors import experiment_config

    cfg = experiment_config(cfg, spec)
    return MonthlyTrainer(cfg).update(contexts, spec, cutoff, previous, progress, recalibrate_only)
