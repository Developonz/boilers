"""Hours and cumulative failure probabilities, with explicit competing outcomes."""

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import norm

from ..features import direct_native
from .dataset import cohort_weights


def native(features, categorical):
    return direct_native(features, list(features.columns), categorical)


def aft_labels(meta):
    duration = meta.duration_hours.to_numpy(float)
    return np.column_stack([duration, np.where(meta.outcome.eq(1), duration, -1.0)])


class SurvivalAFTModel:
    estimand = "time_if_no_competing_stop"

    def __init__(self, options):
        self.options = options

    def fit(self, x, y, categorical, validation=None, scale=1.0):
        from catboost import CatBoostRegressor, Pool

        self.categorical, self.scale = list(categorical), float(scale)
        o = self.options
        self.model = CatBoostRegressor(
            loss_function=f"SurvivalAft:dist=Normal;scale={scale}",
            iterations=int(o["iterations"]),
            depth=int(o["depth"]),
            learning_rate=o["learning_rate"],
            thread_count=int(o["threads"]),
            random_seed=int(o["seed"]),
            allow_writing_files=False,
            allow_const_label=True,
            verbose=False,
        )
        train = Pool(
            native(x, categorical),
            aft_labels(y),
            cat_features=categorical,
            weight=cohort_weights(y),
        )
        kwargs = {}
        if validation is not None and len(validation[0]):
            vx, vy = validation
            kwargs = dict(
                eval_set=Pool(
                    native(vx, categorical),
                    aft_labels(vy),
                    cat_features=categorical,
                    weight=cohort_weights(vy),
                ),
                early_stopping_rounds=int(o["early_stopping_rounds"]),
            )
        self.model.fit(train, **kwargs)
        return self

    def cdf(self, x, grid):
        from catboost import Pool

        location = np.asarray(
            self.model.predict(
                Pool(native(x, self.categorical), cat_features=self.categorical),
                prediction_type="RawFormulaVal",
                thread_count=int(self.options["threads"]),
            )
        )
        return ndtr((np.log(np.asarray(grid))[None, :] - location[:, None]) / self.scale)

    def importance(self):
        return np.asarray(self.model.feature_importances_, dtype=float)

    def validation_loss(self, x, meta):
        grid = np.maximum(meta.duration_hours.to_numpy(float), 1e-6)
        from catboost import Pool

        mu = np.asarray(
            self.model.predict(
                Pool(native(x, self.categorical), cat_features=self.categorical),
                prediction_type="RawFormulaVal",
                thread_count=int(self.options["threads"]),
            )
        )
        z = (np.log(grid) - mu) / self.scale
        logp = np.where(
            meta.outcome.eq(1), norm.logpdf(z) - np.log(grid * self.scale), norm.logsf(z)
        )
        return float(np.average(-logp, weights=cohort_weights(meta)))


def period_rows(x, meta, categorical, options):
    """One row per completely observed interval, plus an observed terminal event."""
    width = float(options["bin_hours"])
    duration = meta.duration_hours.to_numpy(float)
    count = np.floor(duration / width).astype(int)
    event = meta.outcome.to_numpy(int) > 0
    count[event] = np.ceil(duration[event] / width).astype(int)
    total = int(count.sum())
    estimate_mb = (
        (x.memory_usage(index=False, deep=True).sum() / max(1, len(x)) + 32) * total * 2 / 1024**2
    )
    if total > options["max_expanded_rows"] or estimate_mb > options["max_matrix_mb"]:
        raise MemoryError(
            f"Развёртка: {total:,} строк, оценка {estimate_mb:.0f} МиБ; увеличьте train_step_hours/bin_hours или лимит памяти"
        )
    positions = np.repeat(np.arange(len(x)), count)
    bins = (
        np.concatenate([np.arange(1, n + 1) for n in count]) if total else np.array([], dtype=int)
    )
    expanded = x.iloc[positions].reset_index(drop=True)
    expanded["forecast_bin_hours"] = (bins * width).astype("float32")
    labels = np.zeros(total, dtype=int)
    terminal = np.cumsum(count) - 1
    valid = event & (count > 0)
    labels[terminal[valid]] = meta.outcome.to_numpy(int)[valid]
    return expanded, labels, cohort_weights(meta)[positions]


class CompetingRiskModel:
    estimand = "failure_before_other_stop"

    def __init__(self, options):
        self.options = options

    def fit(self, x, y, categorical, validation=None, scale=None):
        from catboost import CatBoostClassifier, Pool

        o = self.options
        self.categorical = list(categorical)
        xx, yy, weights = period_rows(x, y, categorical, o)
        if len(np.unique(yy)) < 2:
            raise ValueError(
                "Для интервальной модели нужен хотя бы один останов и наблюдаемые интервалы продолжения работы"
            )
        self.model = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=int(o["iterations"]),
            depth=int(o["depth"]),
            learning_rate=o["learning_rate"],
            thread_count=int(o["threads"]),
            random_seed=int(o["seed"]),
            allow_writing_files=False,
            verbose=False,
        )
        kwargs = {}
        if validation is not None and len(validation[0]):
            vx, vy, vw = period_rows(*validation, categorical, o)
            if len(vx) and set(np.unique(vy)).issubset(np.unique(yy)):
                kwargs = dict(
                    eval_set=Pool(native(vx, categorical), vy, cat_features=categorical, weight=vw),
                    early_stopping_rounds=int(o["early_stopping_rounds"]),
                )
        self.model.fit(
            Pool(native(xx, categorical), yy, cat_features=categorical, weight=weights), **kwargs
        )
        return self

    def cdf(self, x, grid):
        from catboost import Pool

        # Bound prediction memory as well as fitting, including long horizons.
        grid = np.asarray(grid, dtype=float)
        per_landmark = (
            (x.memory_usage(index=False, deep=True).sum() / max(1, len(x)) + 32) * len(grid) * 2
        )
        budget = self.options["max_matrix_mb"] * 1024**2
        if per_landmark > budget:
            raise MemoryError(
                "Даже один прогноз превышает лимит памяти; увеличьте bin_hours или уменьшите горизонт"
            )
        chunk_size = max(1, min(256, int(budget / max(1.0, per_landmark))))
        all_rows = []
        for start in range(0, len(x), chunk_size):
            chunk = x.iloc[start : start + chunk_size]
            xx = chunk.iloc[np.repeat(np.arange(len(chunk)), len(grid))].reset_index(drop=True)
            xx["forecast_bin_hours"] = np.tile(grid, len(chunk)).astype("float32")
            p = self.model.predict_proba(
                Pool(native(xx, self.categorical), cat_features=self.categorical),
                thread_count=int(self.options["threads"]),
            )
            padded = np.zeros((len(xx), 3))
            padded[:, np.asarray(self.model.classes_, dtype=int)] = p
            p = padded.reshape(len(chunk), len(grid), 3)
            survival = np.cumprod(np.column_stack([np.ones(len(chunk)), p[:, :-1, 0]]), axis=1)
            all_rows.append(np.cumsum(survival * p[:, :, 1], axis=1))
        return np.concatenate(all_rows) if all_rows else np.empty((0, len(grid)))

    def importance(self):
        return np.asarray(self.model.feature_importances_[:-1], dtype=float)


class EmpiricalModel:
    """Weighted Aalen–Johansen baseline: no sensor information."""

    estimand = "failure_before_other_stop"

    def __init__(self, options):
        self.options = options

    def fit(self, x, y, categorical, validation=None, scale=None):
        self.times, self.probabilities = [], []
        w = cohort_weights(y)
        duration = y.duration_hours.to_numpy(float)
        survival, failure = 1.0, 0.0
        for time in np.unique(duration):
            risk = w[duration >= time].sum()
            at = duration == time
            d1 = w[at & y.outcome.eq(1).to_numpy()].sum() / risk
            d2 = w[at & y.outcome.eq(2).to_numpy()].sum() / risk
            failure += survival * d1
            survival *= max(0.0, 1 - d1 - d2)
            self.times.append(time)
            self.probabilities.append(failure)
        self.n_features = x.shape[1]
        return self

    def cdf(self, x, grid):
        positions = np.searchsorted(self.times, grid, side="right") - 1
        probabilities = np.r_[0.0, self.probabilities][positions + 1]
        return np.tile(probabilities, (len(x), 1))

    def importance(self):
        return np.zeros(self.n_features)


def predictions(model, x, options):
    grid = np.arange(options["bin_hours"], options["horizon_hours"] + 1e-6, options["bin_hours"])
    cdf = np.clip(model.cdf(x, grid), 0.0, 1.0) if len(x) else np.empty((0, len(grid)))

    def quantile(level, conditional=False):
        threshold = cdf[:, -1] * level if conditional else np.full(len(x), level)
        reached = cdf >= threshold[:, None]
        value = grid[reached.argmax(axis=1)].astype(float)
        value[~reached.any(axis=1) | (cdf[:, -1] <= 1e-12)] = np.nan
        return value

    out = pd.DataFrame(
        dict(
            predicted_hours=quantile(0.5),
            lower_hours=quantile(0.1),
            upper_hours=quantile(0.9),
            conditional_hours=quantile(0.5, True),
            probability_within_horizon=cdf[:, -1],
            estimand=model.estimand,
        ),
        index=x.index,
    )
    out["predicted_days"] = out.predicted_hours / 24
    for horizon in options["horizons"]:
        pos = np.searchsorted(grid, horizon, side="right") - 1
        # A shorter-than-bin horizon is deliberately not extrapolated.
        out[f"risk_{horizon}h"] = cdf[:, pos] if pos >= 0 else np.nan
    out["time_status"] = np.where(
        out.predicted_hours.notna(), "estimated", "median_not_reached_within_horizon"
    )
    return out
