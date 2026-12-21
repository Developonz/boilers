"""Signal taxonomy, formatting and descriptive statistics."""

from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from ml_service.regression.types import M_PRESTOP, M_RUN, M_START, M_STOP

EQUIPMENT_RE = re.compile(r"^([КK][АA][-\s]?\d+)", re.IGNORECASE)

TREND_ARROW = {"increasing": "▲ растёт", "decreasing": "▼ падает", "stable": "→ стабильно"}

TREND_LABEL = {"increasing": "рост", "decreasing": "снижение", "stable": "стабильно"}

RISK_ORDER = ("A", "B", "V", "G", "N")

RISK_TITLES = {
    "A": "критический",
    "B": "высокий",
    "V": "значимый",
    "G": "норма",
    "N": "не оценивается",
}

MODE_LABELS = {M_RUN: "Работа", M_PRESTOP: "Перед остановом", M_START: "Пуск", M_STOP: "Остановлен"}

CATEGORY_LABELS = {
    "Pressure": "Давление",
    "Temperature": "Температура",
    "Flow": "Расход",
    "Current": "Токи",
    "Gases": "Газы",
    "State": "Состояние",
    "Other": "Прочее",
}

CATEGORY_UNITS = {
    "Pressure": "кгс/см²",
    "Temperature": "°C",
    "Flow": "т/ч",
    "Current": "А",
    "Gases": "%",
}


def fnum(value: Any, digits: int = 4) -> Optional[float]:
    """Число для JSON: None вместо NaN/inf и нечисел."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if math.isfinite(v) else None


def fmt(value: Any, unit: str = "") -> str:
    """Число для текста причин и рекомендаций."""
    v = fnum(value, 6)
    if v is None:
        return "—"
    digits = 1 if abs(v) >= 100 else 2 if abs(v) >= 1 else 3
    return f"{v:.{digits}f} {unit}".strip()


def iso(value: Any) -> Optional[str]:
    return pd.Timestamp(value).isoformat() if value is not None and not pd.isna(value) else None


def detect_equipment(columns: List[str]) -> str:
    for col in columns:
        match = EQUIPMENT_RE.match(str(col))
        if match:
            return match.group(1).replace(" ", "-")
    return os.getenv("UNIT_NAME", "КА-2").strip()


def display_name(col: str, prefix: str = "") -> str:
    """Убирает префикс оборудования из имени колонки."""
    name = col
    if prefix and name.startswith(prefix):
        name = name[len(prefix) :]
    name = name.strip().lstrip("-—: ").strip()
    return name or col


def is_state_name(col: str) -> bool:
    low = col.lower()
    return "состо" in low or "state" in low or "режим" in low


def categorize_column(col: str) -> str:
    low = str(col).lower()
    if is_state_name(col):
        return "State"
    if re.search(r"\bток(?:а|и|ов|ом|у|е)?\b|\bcurrent\b|\bamperage\b", low):
        return "Current"
    if "давлен" in low or "press" in low:
        return "Pressure"
    if "расход" in low or "flow" in low:
        return "Flow"
    if "содержан" in low or re.search(r"о2|o2", low):
        return "Gases"
    if "темпера" in low or re.search(r"(^|\s)т\.?\s", low):
        return "Temperature"
    # Instrument tag: F / FT / FIC, T / TE / TT / TIC, P / PT / PIC, I / IT / IIC.
    # Require a separate tag or a following digit; words like Fan are not F tags.
    tag = re.search(
        r"(?<![a-zа-яё0-9])([ftpi])(?:[a-z]{0,4})(?=\d)|(?<![a-zа-яё0-9])([ftpi])(?:[a-z]{0,4})(?=[\s._:/#(\-]|$)",
        low,
    )
    if tag:
        token = tag.group(0).upper()
        if token in {
            "F",
            "FE",
            "FT",
            "FI",
            "FIC",
            "FC",
            "FQ",
            "FQI",
            "T",
            "TE",
            "TT",
            "TI",
            "TIC",
            "TC",
            "TS",
            "P",
            "PE",
            "PT",
            "PI",
            "PIC",
            "PC",
            "PS",
            "PDT",
            "PDI",
            "I",
            "II",
            "IT",
            "IC",
            "IIC",
        }:
            return {"f": "Flow", "t": "Temperature", "p": "Pressure", "i": "Current"}[token[0].lower()]
    return "Other"


def guess_unit(col: str) -> str:
    if categorize_column(col) == "Current" and re.search(r"(?i)(?<![a-zа-яё])(?:ma|ма)(?![a-zа-яё])", col):
        return "мА"
    return CATEGORY_UNITS.get(categorize_column(col), "")


def icon_for(category: str) -> str:
    return {
        "Pressure": "pressure",
        "Temperature": "temperature",
        "Flow": "flow",
        "Current": "current",
        "Gases": "gas",
        "State": "state",
    }.get(category, "other")


def calculate_trend(values: List[float]) -> str:
    """Направление тренда по знаку наклона линейной регрессии (справочно, на оценку не влияет)."""
    n = len(values)
    if n < 2:
        return "stable"
    sum_x = sum(range(n))
    sum_y = sum(values)
    sum_xy = sum(i * values[i] for i in range(n))
    sum_x2 = sum(i * i for i in range(n))
    denom = n * sum_x2 - sum_x * sum_x
    mean_value = sum_y / n
    if denom == 0 or not mean_value:
        return "stable"
    relative_slope = ((n * sum_xy - sum_x * sum_y) / denom) / abs(mean_value) * 100
    if relative_slope > 0.5:
        return "increasing"
    if relative_slope < -0.5:
        return "decreasing"
    return "stable"


def calculate_statistics(series: pd.Series) -> Dict[str, Any]:
    """Описательная статистика окна показа (справочно)."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) == 0:
        return {
            "current": None,
            "first": None,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
            "range": None,
            "count": 0,
            "trend": "stable",
            "changeAbs": None,
            "changePct": None,
            "volatility": None,
        }
    values = [float(v) for v in clean.tolist()]
    mean_value = sum(values) / len(values)
    std_value = float(clean.std(ddof=0)) if len(values) > 1 else 0.0
    first_value, last_value = values[0], values[-1]
    change_abs = last_value - first_value
    if abs(first_value) > 1e-9:
        change_pct = change_abs / abs(first_value) * 100
    else:
        change_pct = 0.0 if abs(change_abs) < 1e-9 else 100.0
    return {
        "current": fnum(last_value),
        "first": fnum(first_value),
        "min": fnum(min(values)),
        "max": fnum(max(values)),
        "mean": fnum(mean_value),
        "median": fnum(float(clean.median())),
        "std": fnum(std_value),
        "range": fnum(max(values) - min(values)),
        "count": len(values),
        "trend": calculate_trend(values),
        "changeAbs": fnum(change_abs),
        "changePct": fnum(change_pct, 2),
        "volatility": fnum(std_value / abs(mean_value) * 100, 2) if abs(mean_value) > 1e-9 else 0.0,
    }
