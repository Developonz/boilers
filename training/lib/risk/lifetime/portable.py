"""Inference from frozen telemetry and the chosen regressor's causal history."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from ...artifacts.serialization import load_artifact
from ...config import lifetime_options
from ..portable import Model as WindowModel
from .dataset import feature_options
from .models import predictions
from .regressor import regressor_features, source_spec, validate_scores


class Model:
    def __init__(self, folder):
        self.package = load_artifact(Path(folder) / "state.joblib")

    def predict(
        self,
        raw,
        unit,
        at,
        regressor_scores=None,
        regressor_errors=None,
        aliases=None,
        regressor_source=None,
        **legacy,
    ):
        for old, value in legacy.items():
            if old not in {"aakr_scores", "aakr_errors"}:
                raise TypeError("Неизвестный аргумент: " + old)
            if old == "aakr_scores":
                if regressor_scores is not None:
                    raise ValueError("Передайте только один набор оценок регрессора")
                regressor_scores = value
            else:
                if regressor_errors is not None:
                    raise ValueError("Передайте только один набор ошибок регрессора")
                regressor_errors = value
        p = self.package
        # Frozen inference consumes residuals, not the original detector builder.
        options = lifetime_options(p["options"], validate_regressor=False)
        feature_set = (
            "sensors_regressor" if p["feature_set"] == "sensors_aakr" else p["feature_set"]
        )
        if unit not in p["units"]:
            raise ValueError("Котёл не входит в пакет: " + unit)
        at = pd.Timestamp(at)
        if at < pd.Timestamp(p["available_at"]):
            raise ValueError("Эта версия модели ещё не была доступна")
        frozen = p["deployment_preparation"]
        config = {
            **frozen,
            "options": feature_options(options),
            "available_at": p["available_at"],
            "columns": [c for c in p["columns"] if not c.startswith(("regressor::", "aakr::"))],
        }
        # Reuse exactly the raw-to-window contract of 05, without loading its classifier.
        x, meta, missing = WindowModel.features(
            SimpleNamespace(config=config), raw, unit, at, aliases=aliases
        )
        if not bool(meta.loc[at, "eligible"]):
            return pd.DataFrame([dict(status="not_operating_or_insufficient_inputs")], index=[at])
        needs = options["trigger"] == "regressor" or feature_set == "sensors_regressor"
        if needs:
            if regressor_scores is None or at not in regressor_scores.index:
                raise ValueError(
                    "Нужна причинная история выбранного регрессора, включая выбранный час"
                )
            if regressor_source is not None:
                regressor_scores = regressor_scores.copy()
                if (
                    regressor_scores.attrs.get("regressor_source", regressor_source)
                    != regressor_source
                ):
                    raise ValueError("Противоречивые описания источника отклонений")
                regressor_scores.attrs["regressor_source"] = regressor_source
                if (
                    regressor_errors is not None
                    and "regressor_source" not in regressor_errors.attrs
                ):
                    regressor_errors = regressor_errors.copy()
                    regressor_errors.attrs["regressor_source"] = regressor_source
            expected = p.get("regressor_sources", {}).get(unit) or source_spec(options)
            validate_scores(
                regressor_scores, expected, require_source=bool(p.get("regressor_sources"))
            )
            history = regressor_scores.loc[:at]
            expected_start = p.get("regressor_history_start", p.get("aakr_history_start", {})).get(
                unit
            )
            if expected_start and history.index.min() > pd.Timestamp(expected_start):
                raise ValueError(
                    "Для восстановления длительности тревоги нужна история регрессора с "
                    + expected_start
                )
            af, active, _ = regressor_features(
                history, regressor_errors, history.index, frozen["preparation"]["step"]
            )
            if options["trigger"] == "regressor" and not bool(active.loc[at]):
                return pd.DataFrame([dict(status="no_active_regressor_alarm")], index=[at])
            if any(c.startswith("aakr::") for c in p["columns"]):
                # Historical weight files retain their original CatBoost feature names.
                af = af.rename(columns=lambda c: c.replace("regressor::", "aakr::", 1))
            x = pd.concat([x, af.reindex(x.index)], axis=1)
        absent = set(p["columns"]) - set(x)
        if absent:
            raise ValueError("Не хватает входов: " + str(sorted(absent)))
        out = predictions(p["model"], x.loc[[at], p["columns"]], p["options"])
        out["unit"], out["status"], out["missing_sensors"] = unit, "predicted", ", ".join(missing)
        return out
