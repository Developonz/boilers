"""One chronological lifecycle; legacy fast/refit settings are intentionally absent."""

import math
from copy import deepcopy
from numbers import Real

import pandas as pd


def lifetime_options(overrides=None, *, validate_regressor=True):
    """One configuration contract for notebook 04 and portable inference."""
    from ..models.registry import ModelFactory

    overrides = dict(overrides or {})
    # Configuration compatibility only; implementations and module names stay canonical.
    for old in list(overrides):
        if old.startswith("aakr_"):
            new = "regressor_" + old[5:]
            if new in overrides and overrides[new] != overrides[old]:
                raise ValueError(f"Противоречивые параметры {old} и {new}")
            overrides[new] = overrides.pop(old)
    if overrides.get("trigger") == "aakr":
        overrides["trigger"] = "regressor"
    if "feature_sets" in overrides:
        overrides["feature_sets"] = [
            "sensors_regressor" if v == "sensors_aakr" else v for v in overrides["feature_sets"]
        ]
    defaults = dict(
        methods=["unit", "group"],
        models=["Empirical", "SurvivalAFT", "CompetingRisk"],
        feature_sets=["sensors", "sensors_regressor"],
        trigger="regressor",
        landmark_hours=6,
        train_step_hours=24,
        horizon_hours=720,
        bin_hours=6,
        horizons=[24, 72, 168, 720],
        train_end=None,
        validation_end=None,
        test_end=None,
        validation_days=90,
        test_days=90,
        evaluation="calendar",
        test_months=3,
        initial_train_events=3,
        initial_validation_events=1,
        minimum_test_events=2,
        max_validation_days=730,
        evaluation_leads_hours=[6, 12, 24, 48, 72, 168],
        embargo_hours=24,
        iterations=300,
        depth=4,
        learning_rate=0.05,
        threads=2,
        seed=42,
        early_stopping_rounds=40,
        aft_scales=[0.5, 1.0, 2.0],
        max_features=128,
        max_matrix_mb=768,
        max_expanded_rows=500000,
        restore=True,
        include_since_start=True,
        minimum_numeric_coverage=0.7,
        regressor_root="runs/incremental",
        regressor_method="AAKR",
        regressor_scenario="local",
        regressor_variant="related",
        regressor_horizon=0,
        regressor_view="mean::instant",
        regressor_experiments={},
    )
    extra = set(overrides or {}) - set(defaults)
    if extra:
        raise ValueError("Неизвестные параметры 04: " + str(sorted(extra)))
    o = {**defaults, **(overrides or {})}
    for key in ("methods", "models", "feature_sets"):
        allowed = (
            {"unit", "group"}
            if key == "methods"
            else (
                set(ModelFactory.lifetime_classes())
                if key == "models"
                else {"sensors", "sensors_regressor"}
            )
        )
        if not o[key] or not set(o[key]).issubset(allowed):
            raise ValueError(f"{key}: допустимы {sorted(allowed)}")
    if o["trigger"] not in {"regressor", "continuous"}:
        raise ValueError("trigger: regressor или continuous")
    if o["evaluation"] not in {"calendar", "rolling_events"}:
        raise ValueError("evaluation: calendar или rolling_events")
    for key in (
        "test_months",
        "initial_train_events",
        "initial_validation_events",
        "minimum_test_events",
        "max_validation_days",
    ):
        if (
            isinstance(o[key], bool)
            or not isinstance(o[key], Real)
            or not math.isfinite(o[key])
            or o[key] < 1
            or int(o[key]) != o[key]
        ):
            raise ValueError(key + " должен быть целым >= 1")
    if o["trigger"] == "regressor" or "sensors_regressor" in o["feature_sets"]:
        if validate_regressor and (
            o["regressor_method"] not in ModelFactory.known_methods()
            or not ModelFactory.supports(o["regressor_method"], o["regressor_variant"])
        ):
            raise ValueError(
                "Неподдерживаемый источник отклонений: "
                + str((o["regressor_method"], o["regressor_variant"]))
            )
        if o["regressor_scenario"] not in {"local", "pooled", "transfer"}:
            raise ValueError("regressor_scenario: local, pooled или transfer")
        h = o["regressor_horizon"]
        if isinstance(h, bool) or not isinstance(h, Real) or not math.isfinite(h) or h < 0:
            raise ValueError("regressor_horizon: конечное неотрицательное число часов")
        if (o["regressor_variant"] == "forecast") != (h > 0):
            raise ValueError(
                "Для forecast задайте regressor_horizon > 0, для остальных вариантов — 0"
            )
        if not isinstance(o["regressor_experiments"], dict):
            raise ValueError("regressor_experiments: словарь котёл → папка эксперимента")
    for key in (
        "landmark_hours",
        "train_step_hours",
        "horizon_hours",
        "bin_hours",
        "validation_days",
        "test_days",
        "iterations",
        "depth",
        "threads",
        "max_features",
        "max_matrix_mb",
        "max_expanded_rows",
        "early_stopping_rounds",
    ):
        if (
            isinstance(o[key], bool)
            or not isinstance(o[key], Real)
            or not math.isfinite(o[key])
            or o[key] <= 0
        ):
            raise ValueError(key + " должен быть положительным")
    if "evaluation_leads_hours" not in overrides:
        o["evaluation_leads_hours"] = [
            h for h in defaults["evaluation_leads_hours"] if h <= o["horizon_hours"]
        ] or [o["horizon_hours"]]
    if "max_validation_days" not in overrides:
        o["max_validation_days"] = max(o["max_validation_days"], o["validation_days"])
    if o["max_validation_days"] < o["validation_days"]:
        raise ValueError("max_validation_days меньше validation_days")
    if (
        not isinstance(o["evaluation_leads_hours"], (list, tuple))
        or not o["evaluation_leads_hours"]
        or any(
            isinstance(h, bool)
            or not isinstance(h, Real)
            or not math.isfinite(h)
            or not 0 < h <= o["horizon_hours"]
            for h in o["evaluation_leads_hours"]
        )
    ):
        raise ValueError("evaluation_leads_hours: сроки внутри horizon_hours")
    if o["horizon_hours"] % o["bin_hours"] or o["train_step_hours"] % o["landmark_hours"]:
        raise ValueError("horizon_hours кратен bin_hours; train_step_hours кратен landmark_hours")
    if o["embargo_hours"] < 24 or not 0 < o["minimum_numeric_coverage"] <= 1:
        raise ValueError("embargo_hours >= 24; minimum_numeric_coverage в (0, 1]")
    if any(not 0 < h <= o["horizon_hours"] for h in o["horizons"]):
        raise ValueError("Горизонты оценки должны быть внутри horizon_hours")
    if not o["horizons"] or any(h % o["bin_hours"] for h in o["horizons"]):
        raise ValueError("Горизонты оценки должны быть кратны bin_hours")
    for key in (
        "iterations",
        "depth",
        "threads",
        "seed",
        "max_features",
        "max_expanded_rows",
        "early_stopping_rounds",
    ):
        if not isinstance(o[key], Real) or not math.isfinite(o[key]) or int(o[key]) != o[key]:
            raise ValueError(key + " должен быть целым")
    if not o["aft_scales"] or any(not math.isfinite(s) or s <= 0 for s in o["aft_scales"]):
        raise ValueError("aft_scales: положительные конечные значения")
    if (o["train_end"] and not o["validation_end"]) or (
        o["evaluation"] == "calendar" and bool(o["train_end"]) != bool(o["validation_end"])
    ):
        raise ValueError("Укажите обе даты train_end / validation_end либо оставьте обе None")
    for key in ("train_end", "validation_end", "test_end"):
        if o[key] is not None:
            value = pd.Timestamp(o[key])
            if pd.isna(value) or value.tz is not None:
                raise ValueError(key + ": нужна локальная дата без timezone")
    if o["train_end"] and pd.Timestamp(o["train_end"]) >= pd.Timestamp(o["validation_end"]):
        raise ValueError("train_end должен быть раньше validation_end")
    if not 0 < o["learning_rate"] <= 1:
        raise ValueError("learning_rate в (0, 1]")
    return deepcopy(o)
