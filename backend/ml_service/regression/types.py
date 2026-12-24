"""Result types and thresholds shared by the regressor engine."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

TIME_COL = "TimeValue"
FEATURE_RX = re.compile(r"__(min|max|std|n)$")
LABEL_COLS = ("Состояние",)
COND_PREFIX = "условие: "
M_STOP, M_START, M_RUN, M_PRESTOP = "стоит", "пуск", "работа", "перед остановом"
FROZEN_MIN_H = 24
FROZEN_MIN_CHANGE_RATE = 0.9
SPIKE_K = 8
CLEAN_LOOKBACK_D = 3


class DataUnavailable(RuntimeError):
    """Нет файла данных, модели или нужных столбцов — сообщение показывается пользователю как есть."""


class HistoricalModelUnavailable(DataUnavailable):
    """The installed packages contain no causally available model for this hour."""


def _finite(value: Any) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def no_estimate_reason(mode, lm, inputs, hour, missing=()):
    """Explain the model output without changing its eligibility or thresholds."""
    load = lm.cfg.get("run_col")
    if load and pd.isna(inputs.get(load)):
        return f"нет значения нагрузки за этот час ({load})"
    if mode == M_STOP:
        return "котёл стоит"
    if mode == M_START:
        duration = lm.cfg.get("startup_steps")
        return f"пуск котла (первые {duration} ч после включения)" if duration else "пуск котла"
    if mode not in (M_RUN, M_PRESTOP):
        return "не определён рабочий режим котла"
    if _finite(hour.get("aakr_local_scale_coverage")) == 0:
        distance = _finite(hour.get("aakr_context_distance"))
        limit = _finite(hour.get("aakr_support_limit"))
        if distance is not None and limit is not None and distance > limit:
            return f"ААКР: режим вне обученной области (расстояние {distance:.3g}, предел {limit:.3g})"
        if _finite(hour.get("aakr_supported")) == 1:
            return "ААКР: режим распознан, но локальный разброс недоступен для всех каналов"
    reasons = []
    coverage = _finite(hour.get("покрытие"))
    if coverage is not None:
        reasons.append(f"покрытие оценки {coverage:.1%}")
    columns = [c for c in lm.checked if not c.startswith(COND_PREFIX)]
    if columns:
        present = sum(pd.notna(inputs.get(c)) for c in columns)
        reasons.append(f"есть показания {present} из {len(columns)} проверяемых каналов")
    if len(missing):
        reasons.append(f"не найдено входов модели: {len(missing)}")
    if pd.isna(hour.get("порог")) and "порог" in hour:
        reasons.append("нет порога для режима")
    if reasons:
        return "модель не выдала оценку. " + ", ".join(reasons)
    return "модель не выдала оценку для этого часа"


def health_from_ratio(ratio: Optional[float], good: float, zero: float) -> Optional[int]:
    """Коэффициент технического состояния 0…100 из отношения «сглаженная ошибка / порог модели»:
    ≤ good -> 100; порог (1) -> 50; ≥ zero -> 0; между точками — линейно. Ниже 50 — модель видит аномалию."""
    r = _finite(ratio)
    if r is None:
        return None
    if r <= good:
        value = 100.0
    elif r <= 1.0:
        value = 100.0 - 50.0 * (r - good) / (1.0 - good)
    elif r >= zero:
        value = 0.0
    else:
        value = 50.0 - 50.0 * (r - 1.0) / (zero - 1.0)
    return int(round(value))


@dataclass
class LoadedModel:
    folder: Path
    model: Any  # объект модели из model.py папки (score(df) -> Result)
    module: Any  # сам model.py (detect_mode и константы — те же, что у модели)
    cfg: Dict[str, Any]
    view: Dict[str, Any]  # выбранный вид: name, top, slow_h, thr, качество на проверке
    roles: Dict[str, str]  # датчик -> роль из sensors.csv (проверяется / условие / …)
    q: Dict[str, float]  # датчик -> обычная ошибка для выбранного вида
    bools: List[Tuple[str, str]]  # текстовые датчики, которые модель видит: (датчик, обычное состояние)
    scaler_num: List[str]  # числовые входы модели (из scaler.json)

    @property
    def declared_units(self):
        inner = getattr(self.model, "core", self.model)
        units = self.cfg.get("declared_units") or getattr(inner, "declared_units", {})
        aliases = self.cfg.get("input_aliases", {})
        return {c: units.get(aliases.get(c, c)) for c in self.inputs if units.get(aliases.get(c, c))}

    @property
    def run_col(self) -> str:
        return self.cfg["run_col"]

    @property
    def mills(self) -> List[str]:
        return list((self.cfg.get("cond_spec") or {}).get("mills") or {})

    @property
    def checked(self) -> List[str]:
        return [c for c, role in self.roles.items() if role == "проверяется"]

    @property
    def conditions(self) -> List[str]:
        return [c for c, role in self.roles.items() if role == "условие" and not c.startswith(COND_PREFIX)]

    @property
    def state_columns(self) -> set:
        """State roles are authoritative; old bools are optional reference labels."""
        return {
            c
            for c, role in self.roles.items()
            if str(role).strip().casefold() in {"состояние механизма", "состояние", "state"}
        } | {c for c, _ in self.bools}

    @property
    def inputs(self) -> set:
        """Числовые датчики, которые модель получает на вход (без производных условий), и датчик нагрузки."""
        cols = self.scaler_num or list(self.roles)
        return {c for c in cols if not c.startswith(COND_PREFIX)} | {self.run_col} | self.state_columns

    @property
    def trained_until(self) -> Optional[pd.Timestamp]:
        value = self.cfg.get("trained_until")
        return pd.Timestamp(value) if value else None


@dataclass
class SensorEval:
    """Оценка одного числового датчика на момент at."""

    column: str
    role: str  # checked — проверяется моделью; condition — условие режима; none — не в модели
    evaluated: bool = False
    reason: str = ""  # почему не оценивается
    level: str = "N"  # A / B / V / G; N — не оценивается
    ratio: Optional[float] = None  # ошибка / обычная ошибка, среднее за smooth_h (по нему уровень)
    ratio_now: Optional[float] = None  # то же за последний час
    fact: Optional[float] = None  # значение, которое видела модель (после очистки)
    expected: Optional[float] = None  # ожидание для текущего режима
    spread: Optional[float] = None  # разброс аналогов
    low: Optional[float] = None  # коридор нормы режима: ожидание ± обычная ошибка × разброс
    high: Optional[float] = None
    share: Optional[float] = None  # доля датчика в отклонении котла, %
    main_in_alarm: bool = False  # среди главных датчиков идущей тревоги


@dataclass
class Evaluation:
    at: pd.Timestamp
    lm: LoadedModel  # модель, которая считала этот момент (итоговая или модель месяца)
    hist: pd.DataFrame  # сырые данные истории модели (до at включительно)
    window: pd.DataFrame  # сырые данные окна показа
    numeric: List[str]
    text: List[str]
    mode: pd.Series  # режим котла по часам истории
    ratio: pd.Series  # сглаженная ошибка / порог (1 — порог)
    alarm: pd.Series  # тревога модели (выше порога persist ч подряд)
    health: pd.Series  # коэффициент технического состояния по часам (NaN — не оценивается)
    errors: Optional[pd.DataFrame]  # ошибка / обычная по часам и датчикам (невалидные значения — NaN)
    errors_smooth: Optional[pd.DataFrame]
    expected: Optional[pd.DataFrame]  # (датчик, ожидание/разброс/факт) по оценённым часам
    episodes: List[Dict[str, Any]]
    sensors: Dict[str, SensorEval]
    frozen_hours: Dict[str, int]  # залипшие на at датчики -> часов подряд одно значение
    missing: List[str]  # нужных модели датчиков нет в данных
    mode_now: str
    ratio_now: Optional[float]
    alarm_now: bool
    health_now: Optional[int]
    not_scored_reason: str = ""  # почему час at не оценён моделью
    alarm_sensors: List[Tuple[str, float]] = field(default_factory=list)
    score_now: Optional[float] = None  # агрегированное сглаженное отклонение до деления на порог
    threshold_now: Optional[float] = None  # фактический порог именно этого часа
    state_checks: dict = field(default_factory=dict)
    health_window_start: Optional[pd.Timestamp] = None
    history_source_key: Optional[object] = None
    history_start: Optional[pd.Timestamp] = None
