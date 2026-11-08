"""Monthly model lifecycle, admission and calibration."""

import uuid
from contextlib import nullcontext

import numpy as np
import pandas as pd

from ..alarms.scoring import score_views, sensor_scale
from ..alarms.thresholds import calibration_parts, fit_thresholds
from ..alarms.thresholds import signature as threshold_signature
from ..models import CORRECTION_BASES, RelatedKernelModel, snapshot_model
from ..models.registry import ModelFactory
from ..preprocessing.history import healthy
from ..preprocessing.rules import read_rules
from .datasets import _pooled, dataset
from .partitioning import partition_history


class MonthlyTrainer:
    """Admit past normal hours, update one model and calibrate its alarm policies."""

    def __init__(self, config, select_rows=None, calibration_errors=None):
        from ..models.sampling import balanced_rows
        from .scoring import calibration_errors as errors

        self.config = config
        self.select_rows = select_rows if select_rows is not None else balanced_rows
        self.calibration_errors = calibration_errors if calibration_errors is not None else errors

    def update(self, contexts, spec, cutoff, previous=None, progress=None, recalibrate_only=False):
        cfg = self.config
        calibration_errors = self.calibration_errors
        tag = f"{spec['method']} · {'+'.join(spec['sources'])} · {pd.Timestamp(cutoff):%Y-%m}"
        phase = lambda text: progress.stage(tag + " · " + text) if progress else nullcontext()
        f, y, admission, vector_missingness, classical = self._normal_history(
            contexts, spec, cutoff
        )
        original_previous = previous
        retracted = set(previous.get("ingested", ())) - set(f.index) if previous else set()
        if previous:
            retracted |= set(getattr(previous["model"], "aakr_tuning_indices", ())) - set(f.index)
        if retracted and (not recalibrate_only):
            previous = None

        def unavailable(audit):
            audit.update(
                retracted_normal_rows=len(retracted),
                previous_retained=original_previous is not None,
            )
            if original_previous is not None and (
                "journal_comparison" in cfg or "detector_policy" in cfg
            ):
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
                    "unsafe_normal": bool(retracted)
                    or original_previous.get("unsafe_normal", False),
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

        if recalibrate_only and (previous is None or retracted):
            raise ValueError(
                "Нельзя только перекалибровать пороги: отсутствует модель или изменился допуск нормальной истории. Повторите обычный запуск."
            )
        mature_end = pd.Timestamp(cutoff) - pd.Timedelta(days=cfg["admission_delay_days"])
        times = f.index.get_level_values("time")
        small = cfg.get("journal_comparison", cfg.get("detector_policy", {}))
        if small.get("allow_small_samples", False) and previous is None:
            first_normal = times.min() if len(times) else pd.NaT
            earliest = (
                first_normal + pd.DateOffset(months=small.get("minimum_history_months", 1))
                if pd.notna(first_normal)
                else pd.NaT
            )
            if pd.isna(earliest) or pd.Timestamp(cutoff) < earliest:
                return unavailable(
                    dict(
                        status="waiting_for_normal_history_month",
                        cutoff=str(cutoff),
                        available_healthy_rows=len(f),
                        first_normal_at=str(first_normal),
                        earliest_test_at=str(earliest),
                        admission_by_unit=admission,
                    )
                )
        required_train = max(
            cfg["min_train_rows"],
            2 if small.get("allow_small_samples") and spec["method"] in CORRECTION_BASES else 1,
        )
        partition_cfg = (
            {**cfg, "min_train_rows": required_train}
            if required_train != cfg["min_train_rows"]
            else cfg
        )
        train, val, cal, reserved_cal, reserved_val, partition_audit = partition_history(
            f, partition_cfg, original_previous
        )
        tuning = np.zeros(len(f), bool)
        reserved_kernel = (
            set(original_previous.get("reserved_kernel", ())) if original_previous else set()
        )
        modern_aakr = ModelFactory.kernel_family(spec["method"]) == "AAKR" and cfg.get(
            "aakr_policy", {}
        ).get("enabled")
        if modern_aakr and not recalibrate_only:
            from .aakr import reserve_tuning

            train, tuning, reserved_kernel = reserve_tuning(
                f, train, partition_cfg, original_previous
            )
            partition_audit.update(train=int(train.sum()), kernel_tuning=int(tuning.sum()))
        if train.sum() < required_train or cal.sum() < cfg["calibration_rows"]:
            reason = (
                "insufficient_training_data"
                if train.sum() < required_train
                else "insufficient_unseen_calibration"
            )
            if classical:
                reason = (
                    "insufficient_complete_training_vectors"
                    if train.sum() < required_train
                    else "insufficient_complete_calibration_vectors"
                )
            return unavailable(
                dict(
                    status=reason,
                    cutoff=str(cutoff),
                    **partition_audit,
                    required_train=required_train,
                    required_calibration=cfg["calibration_rows"],
                    complete_vector_missingness=vector_missingness,
                    admission_by_unit=admission,
                )
            )
        cal_start = times[cal].min()
        model, reference, ingested, audit = self._fit_or_update(
            f, y, train, val, spec, previous, retracted, recalibrate_only, phase, tuning=tuning
        )
        errors, ref_errors = ({}, {})
        parts = calibration_parts(f.loc[cal].index, cfg)
        fit_index = parts.index[parts.eq("fit")]
        with phase("ошибки калибровки · обновляемая модель · вся отложенная история"):
            all_errors = calibration_errors(model, f.loc[cal], y.loc[cal], fit_index=fit_index)
        if reference is model:
            reference = snapshot_model(model)
            all_reference_errors = all_errors.copy(deep=False)
        else:
            with phase("ошибки калибровки · исходная эталонная модель · вся отложенная история"):
                all_reference_errors = calibration_errors(
                    reference, f.loc[cal], y.loc[cal], fit_index=fit_index
                )
        for u in spec["sources"]:
            source = all_errors.index.get_level_values("unit") == u
            e = all_errors.loc[source].droplevel("unit")
            reference_error = all_reference_errors.loc[source].droplevel("unit")
            errors[u] = e
            ref_errors[u] = reference_error
        scale = sensor_scale(all_errors.loc[fit_index])
        ref_scale = sensor_scale(all_reference_errors.loc[fit_index])
        rules = read_rules(cfg["sensor_rules"])
        groups = {
            col: rules.get("sensors", {}).get(col, {}).get("group", "") for col in model.targets
        }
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
            return unavailable(
                dict(
                    status="insufficient_valid_calibration_scores",
                    cutoff=str(cutoff),
                    **partition_audit,
                    previous_retained=previous is not None,
                    calibration_status={
                        u: t["mean::instant"][str(cfg["alarm_budget"])]
                        for u, t in thresholds.items()
                    },
                )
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
        audit["calibration_sensor_diagnostics"] = all_errors.attrs.get(
            "calibration_sensor_diagnostics", []
        )
        audit["threshold_partitions"] = parts.value_counts().to_dict()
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
            ),
            audit,
        )

    def _normal_history(self, contexts, spec, cutoff):
        cfg = self.config
        fparts, yparts, admission = ({}, {}, {})
        classical = ModelFactory.classical_kernel(spec["method"], spec["variant"])
        vector_missingness = []
        for u in spec["sources"]:
            c = contexts[u]
            f, y = dataset(c, spec["variant"], spec["horizon"], cfg, method=spec["method"])
            mask = healthy(c, cutoff, cfg) & y.notna().mean(axis=1).ge(cfg["minimum_coverage"])
            past = c["frame"].index < pd.Timestamp(cutoff)
            required = [
                name for name, role in c["roles"].items() if role in ("load", "condition", "state")
            ]
            admission[u] = dict(
                source_past_rows=int(past.sum()),
                operating_rows=int((past & c["eligible"]).sum()),
                enough_target_rows=int(
                    (
                        past & c["eligible"] & y.notna().mean(axis=1).ge(cfg["minimum_coverage"])
                    ).sum()
                ),
                missing_input_rows=int(
                    (
                        past
                        & c["eligible"]
                        & c["cleaned"][required].notna().mean(axis=1).lt(cfg["minimum_coverage"])
                    ).sum()
                ),
                admitted_normal_rows=int(mask.sum()),
            )
            if classical:
                complete = RelatedKernelModel.complete_vectors(f, y)
                admission[u].update(
                    complete_normal_rows=int((mask & complete).sum()),
                    excluded_incomplete_normal_rows=int((mask & ~complete).sum()),
                )
                for kind, values in [("input", RelatedKernelModel._conditions(f)), ("target", y)]:
                    for sensor, count in values.loc[mask].isna().sum().items():
                        if count:
                            vector_missingness.append(
                                dict(unit=u, sensor=sensor, role=kind, missing_rows=int(count))
                            )
                mask &= complete
            fparts[u], yparts[u] = (f.loc[mask], y.loc[mask])
        f, y = (_pooled(fparts), _pooled(yparts))
        return (f, y, admission, vector_missingness, classical)

    def _fit_or_update(
        self, f, y, train, val, spec, previous, retracted, recalibrate_only, phase, tuning=None
    ):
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
                snapshot_model(previous["model"]),
                snapshot_model(previous["reference"]),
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
                    model, audit = model.candidate(nf, ny, vf, vy, **extra)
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
        return (model, reference, ingested, audit)
