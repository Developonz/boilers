"""Settings for expert spreadsheets; no training settings are changed."""

import math
from pathlib import Path

import pandas as pd


def expert_review_options(cfg, settings=None):
    result = dict(
        output=str(Path(cfg["output"]) / "expert_review"),
        view="mean::instant",
        budget=cfg["alarm_budget"],
        units=None,
        experiments=None,
        start=None,
        end=None,
        overwrite=False,
    )
    supplied = dict(settings or {})
    unknown = set(supplied) - set(result)
    if unknown:
        raise ValueError("Неизвестные параметры выгрузки: " + ", ".join(sorted(unknown)))
    result.update(supplied)
    if not isinstance(result["view"], str) or result["view"].endswith("::event"):
        raise ValueError(
            "Выберите схему отклонений, например mean::instant; события — не регрессия"
        )
    budget = result["budget"]
    if (
        isinstance(budget, bool)
        or not isinstance(budget, (int, float))
        or not math.isfinite(budget)
        or budget < 0
    ):
        raise ValueError("budget должен быть конечным неотрицательным числом")
    result["budget"] = float(budget)
    for key in ("units", "experiments"):
        value = result[key]
        if value is not None and (
            not isinstance(value, (list, tuple)) or not all(isinstance(x, str) for x in value)
        ):
            raise ValueError(key + ": укажите список строк или None")
    for key in ("start", "end"):
        if result[key] is not None:
            original = result[key]
            result[key] = pd.Timestamp(original)
            if pd.isna(result[key]) or result[key].tzinfo is not None:
                raise ValueError(key + ": нужна дата без часового пояса, как в исходном датасете")
            if key == "end" and isinstance(original, str) and len(original.strip()) == 10:
                result[key] += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    if (
        result["start"] is not None
        and result["end"] is not None
        and result["start"] > result["end"]
    ):
        raise ValueError("start должен быть не позже end (обе границы включены)")
    if not isinstance(result["overwrite"], bool):
        raise ValueError("overwrite должен быть True или False")
    if not str(result["output"]).strip():
        raise ValueError("Укажите папку output для выгрузки")
    return result
