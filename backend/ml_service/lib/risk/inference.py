"""Inference for sensor-window risk classification."""

import numpy as np
import pandas as pd

from .features import direct_native


def direct_predict(package, features):
    from catboost import Pool

    times = (
        pd.DatetimeIndex(features.index.get_level_values("time"))
        if isinstance(features.index, pd.MultiIndex)
        else pd.DatetimeIndex(features.index)
    )
    if len(times) and times.min() < pd.Timestamp(package["available_at"]):
        raise ValueError(
            "Модель ещё не была доступна на запрошенную дату: " + package["available_at"]
        )
    x = direct_native(features, package["columns"], package["categorical"])
    score = package["model"].predict_proba(
        Pool(x, cat_features=package["categorical"]), thread_count=package["options"]["threads"]
    )[:, 1]
    available = np.isfinite(package["threshold"])
    return pd.DataFrame(
        dict(
            score=score,
            prediction=score >= package["threshold"] if available else pd.NA,
            prediction_available=available,
        ),
        index=features.index,
    )
