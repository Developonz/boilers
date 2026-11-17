"""Copy mutable state, retaining immutable native estimators."""

from copy import deepcopy


def snapshot_model(model):
    """Copy mutable pipeline state, retaining immutable fitted CatBoost estimators.

    Every continuation fits a NEW estimator with init_model; it never calls fit
    on a retained estimator. Avoid CatBoost.__deepcopy__ and its native reload
    path before continuation (upstream issue catboost/catboost#2905).
    """
    from catboost import CatBoost

    from .base import NormalModel
    from .correction import AnalogCorrection
    from .related import RelatedModel

    memo = {}
    seen = set()

    def preserve(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, CatBoost):
            memo[id(value)] = value
        elif isinstance(value, dict):
            for child in value.values():
                preserve(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                preserve(child)
        elif isinstance(value, (NormalModel, RelatedModel, AnalogCorrection)) or (
            callable(getattr(value, "tree_counts", None))
            and isinstance(getattr(value, "cfg", None), dict)
        ):
            preserve(vars(value))

    preserve(model)
    return deepcopy(model, memo)
