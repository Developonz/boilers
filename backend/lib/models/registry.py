"""Public model names and concrete predictor construction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from .protocols import NormalPredictor

CORRECTION_BASES = {
    "CatBoostCorrection": "analogs",
    "AAKR+CatBoostCorrection": "AAKR",
    "MSET+CatBoostCorrection": "MSET",
}

_CONDITIONS = frozenset({"conditions"})
_RELATED = frozenset({"conditions", "related"})
_AAKR_INPUTS = _RELATED | {"conditions_neighbors"}
_BUILTIN_VARIANTS = {
    "analogs": _CONDITIONS,
    "AAKR": _AAKR_INPUTS,
    "AAKRRobust": _AAKR_INPUTS,
    "MSET": _RELATED,
    "CatBoost": frozenset({"conditions", "related", "forecast"}),
    "HistGradientBoosting": _CONDITIONS,
    "CatBoostMulti": _CONDITIONS,
    **{name: _RELATED for name in CORRECTION_BASES},
}


def predictor_class(method):
    from .aakr import AAKRModel, RobustAAKRModel
    from .analogs import AnalogsModel
    from .catboost import CatBoostModel
    from .histogram import HistogramModel
    from .mset import MSETModel

    classes = {
        "AAKR": AAKRModel,
        "AAKRRobust": RobustAAKRModel,
        "MSET": MSETModel,
        "analogs": AnalogsModel,
        "CatBoost": CatBoostModel,
        "HistGradientBoosting": HistogramModel,
    }
    if method not in classes:
        raise ValueError("Unknown predictor: " + str(method))
    return classes[method]


class ModelFactory:
    """Construct one model from an experiment specification."""

    _extensions: dict[tuple[str, str | None], Callable[[dict, dict], NormalPredictor]] = {}

    @staticmethod
    def kernel_family(method):
        return {"AAKR": "AAKR", "AAKRRobust": "AAKR", "MSET": "MSET"}.get(method)

    @classmethod
    def classical_kernel(cls, method, variant):
        return variant == "related" and cls.kernel_family(method) is not None

    @staticmethod
    def lifetime_classes():
        """Time-to-failure task has its own outputs, outside detector variants."""
        from ..risk.lifetime.models import CompetingRiskModel, EmpiricalModel, SurvivalAFTModel

        return {
            "SurvivalAFT": SurvivalAFTModel,
            "CompetingRisk": CompetingRiskModel,
            "Empirical": EmpiricalModel,
        }

    @classmethod
    def create_lifetime(cls, method, options):
        classes = cls.lifetime_classes()
        if method not in classes:
            raise ValueError("Unknown time-to-failure model: " + str(method))
        return classes[method](options)

    @classmethod
    def known_methods(cls) -> set[str]:
        return set(_BUILTIN_VARIANTS) | {method for method, _ in cls._extensions}

    @classmethod
    def known_variants(cls) -> set[str]:
        return set().union(*_BUILTIN_VARIANTS.values()) | {
            variant for _, variant in cls._extensions if variant is not None
        }

    @classmethod
    def supports(cls, method: str, variant: str) -> bool:
        if (method, variant) in cls._extensions or (method, None) in cls._extensions:
            return variant in cls.known_variants()
        return variant in _BUILTIN_VARIANTS.get(method, ())

    @classmethod
    def register(
        cls,
        method: str,
        builder: Callable[[dict, dict], NormalPredictor],
        *,
        variant: str | None = None,
        replace: bool = False,
    ) -> None:
        """Register builder(spec, cfg) before starting a training run.

        An exact variant wins over a method-wide registration. Built-in models
        keep their established construction unless explicitly overridden here.
        Register an exact variant when the builder supports only that input type;
        a method-wide builder handles every selected standard input type.
        """
        if (
            not isinstance(method, str)
            or not method
            or ".." in method
            or any(c in method for c in '<>:"/\\|?*')
        ):
            raise ValueError("A model name must be a safe, nonempty path component")
        if variant is not None and variant not in cls.known_variants():
            raise ValueError("Unknown model input variant")
        if not callable(builder):
            raise TypeError("A model builder must be callable")
        key = (method, variant)
        if key in cls._extensions and not replace:
            raise ValueError("A model builder is already registered: " + str(key))
        cls._extensions[key] = builder

    @classmethod
    def create(cls, spec, cfg):
        if spec.get("aakr_policy") or any(
            isinstance(cfg.get("aakr_policy", {}).get(k), list)
            for k in ("spread_mode", "memory_selection")
        ):
            from ..config.detectors import experiment_config

            cfg = experiment_config(cfg, spec)
        if spec["method"] == "AAKRRobust" and not cfg.get("aakr_policy", {}).get("enabled", True):
            raise ValueError("AAKRRobust requires aakr_policy.enabled=True")
        if not cls.supports(spec["method"], spec["variant"]):
            raise ValueError(
                f"Unsupported model/input combination: {spec['method']}/{spec['variant']}"
            )
        builder = cls._extensions.get((spec["method"], spec["variant"]))
        if builder is None:
            builder = cls._extensions.get((spec["method"], None))
        if builder is not None:
            return builder(spec, cfg)
        from .correction import AnalogCorrection, RelatedCorrectionModel
        from .multi import MultiTargetModel
        from .related import RelatedModel
        from .related_kernel import RelatedKernelModel, RobustRelatedKernelModel

        method, variant = (spec["method"], spec["variant"])
        if cls.classical_kernel(method, variant):
            if method == "AAKRRobust":
                return RobustRelatedKernelModel(method, cfg)
            return RelatedKernelModel(method, cfg)
        if variant == "related" and method in CORRECTION_BASES:
            return RelatedCorrectionModel(cfg, cfg["related_inputs"], CORRECTION_BASES[method])
        if variant == "related":
            return RelatedModel(cfg, cfg["related_inputs"])
        if method in CORRECTION_BASES:
            return AnalogCorrection(cfg, CORRECTION_BASES[method])
        if method == "CatBoostMulti":
            return MultiTargetModel(method, cfg)
        model = predictor_class(method)(cfg)
        if cls.kernel_family(method) == "AAKR":
            # Instance-only: old joblib objects without this flag retain their
            # historical neighbour-based reconstruction when merely loaded.
            model.sensor_input_mode = (
                "conditions_only" if variant == "conditions" else "conditions_neighbors"
            )
        return model
