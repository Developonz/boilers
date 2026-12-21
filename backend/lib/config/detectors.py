"""Explicit notebook-02 defaults, without changing ordinary pipeline configurations."""

from copy import deepcopy
from itertools import product

from ..events.journal import options
from ..models.registry import CORRECTION_BASES, ModelFactory
from .core import resolve

CONTRACT = 1
DEFAULTS = dict(
    enabled=True,
    use_journal=False,
    use_event_journal=False,
    allow_small_samples=True,
    minimum_history_months=1,
    start=None,
    stop=None,
    anomaly_buffer_hours=5.0,
    drop_empty_initial=True,
    threshold_methods=["global"],
)


def detector_config(cfg, profile=None):
    profile = deepcopy(profile or {})
    extra = set(profile) - set(DEFAULTS)
    if extra:
        raise ValueError("Unknown PROFILE keys: " + str(sorted(extra)))
    profile = {**deepcopy(DEFAULTS), **profile}
    if not isinstance(profile["enabled"], bool):
        raise ValueError("PROFILE.enabled must be bool")
    if not profile["enabled"]:
        return resolve(cfg)
    effective = deepcopy(cfg)
    if "journal_comparison" in effective:
        raise ValueError("02 uses one dataset; remove journal_comparison from SETTINGS")
    effective["detector_policy"] = {
        k: v for k, v in profile.items() if k not in ("enabled", "threshold_methods")
    }
    if not profile["use_event_journal"]:
        effective["detector_policy"].pop("use_event_journal")
    if profile["allow_small_samples"]:
        effective.update(min_train_rows=1, calibration_rows=1, min_sensor_rows=1, validate_rows=1)
    effective["history_policy"] = {**effective["history_policy"], "bootstrap": False}
    effective["threshold_policy"] = {
        **effective["threshold_policy"],
        "methods": list(profile["threshold_methods"]),
    }
    effective = resolve(effective)
    options(effective)
    return effective


def experiments(cfg):
    policy = cfg.get("aakr_policy", {})
    from ..models.aakr_policy import options as aakr_options

    policy = aakr_options(policy, allow_grid=True)
    fields = ("spread_mode", "memory_selection")
    grid = any(isinstance(policy[k], list) for k in fields)
    for group, members in cfg["groups"].items():
        for scenario in cfg["scenarios"]:
            sources = [[u] for u in members] if scenario in ("local", "transfer") else [members]
            for donors in sources:
                targets = (
                    donors
                    if scenario == "local"
                    else [u for u in members if u not in donors]
                    if scenario == "transfer"
                    else members
                )
                if not targets:
                    continue
                methods = list(
                    dict.fromkeys(
                        (
                            m
                            for chosen in cfg["models"]
                            for m in (
                                CORRECTION_BASES if chosen == "CatBoostCorrection" else (chosen,)
                            )
                        )
                    )
                )
                for method in methods:
                    for variant in cfg["feature_sets"]:
                        if not ModelFactory.supports(method, variant):
                            continue
                        for horizon in cfg["horizons"] if variant == "forecast" else [0]:
                            spec = dict(
                                group=group,
                                scenario=scenario,
                                sources=donors,
                                recipients=targets,
                                method=method,
                                variant=variant,
                                horizon=horizon,
                            )
                            if ModelFactory.kernel_family(method) != "AAKR" or not grid:
                                yield spec
                                continue
                            for spread, memory in product(
                                *[
                                    policy[k] if isinstance(policy[k], list) else [policy[k]]
                                    for k in fields
                                ],
                            ):
                                yield {
                                    **spec,
                                    "aakr_policy": dict(
                                        spread_mode=spread, memory_selection=memory
                                    ),
                                }


def experiment_config(cfg, spec):
    """Resolve one scalar policy, independently of the other experiments in a run."""
    effective = deepcopy(cfg)
    from ..models.aakr_policy import DEFAULTS as DEFAULTS_AAKR
    from ..models.aakr_policy import options as aakr_options

    effective["aakr_policy"] = aakr_options(effective["aakr_policy"], allow_grid=True)
    overrides = spec.get("aakr_policy", {})
    if overrides:
        if ModelFactory.kernel_family(spec["method"]) != "AAKR" or set(overrides) - {
            "spread_mode",
            "memory_selection",
        }:
            raise ValueError("Invalid AAKR experiment policy")
        effective["aakr_policy"] = {**effective["aakr_policy"], **overrides}
    policy = aakr_options(effective["aakr_policy"], allow_grid=True)
    for field in ("spread_mode", "memory_selection"):
        if isinstance(policy[field], list):
            if len(policy[field]) != 1:
                if ModelFactory.kernel_family(spec["method"]) != "AAKR":
                    policy[field] = DEFAULTS_AAKR[field]
                    continue
                raise ValueError("Select one AAKR experiment before fitting: " + field)
            policy[field] = policy[field][0]
    effective["aakr_policy"] = aakr_options(policy)
    return effective
