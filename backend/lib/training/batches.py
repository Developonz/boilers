"""Past-only admission and explicit monthly train/validation/calibration selections."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..models import CORRECTION_BASES, RelatedKernelModel
from ..models.registry import ModelFactory
from ..preprocessing.datasets import _pooled, dataset
from ..preprocessing.history import healthy
from .partitioning import partition_history


@dataclass(frozen=True)
class NormalHistory:
    features: pd.DataFrame
    targets: pd.DataFrame
    admission: dict
    vector_missingness: list
    classical: bool


@dataclass(frozen=True)
class HistorySplit:
    train: np.ndarray
    validation: np.ndarray
    calibration: np.ndarray
    tuning: np.ndarray
    reserved_calibration: set
    reserved_validation: set
    reserved_kernel: set
    audit: dict


@dataclass
class MonthBatch:
    history: NormalHistory
    cutoff: pd.Timestamp
    previous: dict | None
    original_previous: dict | None
    retracted: set
    mature_end: pd.Timestamp
    split: HistorySplit | None = None
    problem: dict | None = None

    def unavailable(self, reason):
        self.problem = reason
        return self


class MonthDataPlanner:
    def __init__(self, config):
        self.config = config

    def prepare(self, contexts, spec, cutoff, previous=None, recalibrate_only=False) -> MonthBatch:
        cfg = self.config
        history = self.normal_history(contexts, spec, cutoff)
        f = history.features
        admission, vector_missingness, classical = (
            history.admission,
            history.vector_missingness,
            history.classical,
        )
        original_previous = previous
        retracted = set(previous.get("ingested", ())) - set(f.index) if previous else set()
        if previous:
            retracted |= set(getattr(previous["model"], "aakr_tuning_indices", ())) - set(f.index)
        if retracted and (not recalibrate_only):
            previous = None

        batch = MonthBatch(
            history,
            pd.Timestamp(cutoff),
            previous,
            original_previous,
            retracted,
            pd.Timestamp(cutoff) - pd.Timedelta(days=cfg["admission_delay_days"]),
        )
        if recalibrate_only and (previous is None or retracted):
            raise ValueError(
                "Нельзя только перекалибровать пороги: отсутствует модель или изменился допуск нормальной истории. Повторите обычный запуск."
            )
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
                return batch.unavailable(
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
            return batch.unavailable(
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
        batch.split = HistorySplit(
            train, val, cal, tuning, reserved_cal, reserved_val, reserved_kernel, partition_audit
        )
        return batch

    def normal_history(self, contexts, spec, cutoff):
        cfg = self.config
        fparts, yparts, admission = ({}, {}, {})
        classical = ModelFactory.classical_kernel(spec["method"], spec["variant"])
        vector_missingness = []
        for u in spec["sources"]:
            c = contexts[u]
            f, y = dataset(c, spec["variant"], spec["horizon"], cfg, method=spec["method"])
            observed = c.get("observed_cleaned")
            availability = y if observed is None else observed[y.columns]
            enough = availability.notna().mean(axis=1).ge(cfg["minimum_coverage"])
            mask = healthy(c, cutoff, cfg) & enough
            if observed is not None:
                mask &= y.notna().any(axis=1)
            past = c["frame"].index < pd.Timestamp(cutoff)
            required = [
                name for name, role in c["roles"].items() if role in ("load", "condition", "state")
            ]
            admission[u] = dict(
                source_past_rows=int(past.sum()),
                operating_rows=int((past & c["eligible"]).sum()),
                enough_target_rows=int((past & c["eligible"] & enough).sum()),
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
        return NormalHistory(f, y, admission, vector_missingness, classical)
