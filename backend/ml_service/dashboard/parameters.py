"""Present sensor values, mechanism states and alarm details."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

import pandas as pd

from ml_service.regression.types import M_START, M_STOP, Evaluation
from shared.telemetry.mechanism_states import historical_reference, state_value

from .equipment import equipment_line, unique_equipment
from .signals import (
    CATEGORY_LABELS,
    TREND_ARROW,
    TREND_LABEL,
    calculate_statistics,
    categorize_column,
    display_name,
    fmt,
    fnum,
    guess_unit,
    icon_for,
    iso,
)


def index_parameters(items):
    """Keep equally named channels separate after shortening or catalog lookup."""
    counts = Counter(p["name"] for p in items)
    reserved = set(counts) | {p["column"] for p in items}
    result = {}
    for p in items:
        name = p["name"]
        if counts[name] > 1:
            column = p["column"]
            if column == name or (column not in counts and column not in result):
                name = column
            else:
                label = f"{name} ({column})"
                name = label
                suffix = 2
                while name in reserved or name in result:
                    name = f"{label} ({suffix})"
                    suffix += 1
            p["name"] = name
        result[name] = p
    return result


def position_text(se, unit: str, smooth: int) -> str:
    """Где значение относительно нормы режима (для рекомендации и текста предупреждения)."""
    fact = se.fact
    if fact is None or se.low is None or se.high is None:
        return f"Отклонение ×{se.ratio:.1f} от обычного."
    if fact > se.high:
        return f"Выше верхней границы нормы режима ({fmt(se.high, unit)}) на {fmt(fact - se.high, unit)}."
    if fact < se.low:
        return f"Ниже нижней границы нормы режима ({fmt(se.low, unit)}) на {fmt(se.low - fact, unit)}."
    return f"Сейчас в пределах нормы режима, но за последние {smooth} ч отклонение в среднем ×{se.ratio:.1f} от обычного."


def smooth_hours(ev: Evaluation) -> int:
    return int(ev.lm.cfg.get("smooth_steps", 6))


def not_evaluated_advice(ev: Evaluation, se) -> str:
    """Что делать, если для параметра в этот час нет оценки."""
    if ev.mode_now in (M_STOP, M_START):
        return "Оценка появится после выхода котла в рабочий режим."
    if se.reason.startswith("нетипичный режим"):
        return "Наблюдать за параметром: для такого режима нормы нет."
    if se.reason.startswith("одиночный скачок"):
        return "Наблюдать за параметром."
    if se.reason.startswith("мало данных по датчику"):
        return "Норма появится, когда по датчику наберётся достаточно данных."
    return "Проверить поступление данных по датчику."


def model_block(se) -> Dict[str, Any]:
    return {
        "role": se.role,
        "roleLabel": "режимный параметр" if se.role == "condition" else "",
        "evaluated": se.evaluated,
        "notEvaluatedReason": se.reason or None,
        "expected": fnum(se.expected),
        "spread": fnum(se.spread),
        "low": fnum(se.low),
        "high": fnum(se.high),
        "fact": fnum(se.fact),
        "deviation": fnum(se.fact - se.expected) if se.fact is not None and se.expected is not None else None,
        "errorRatio": fnum(se.ratio, 3),
        "errorRatioNow": fnum(se.ratio_now, 3),
        "contributionPct": fnum(se.share, 1),
        "mainInAlarm": se.main_in_alarm,
    }


def equipment_recommendation(equipment, fallback="Проверить оборудование, связанное с параметром."):
    return f"Проверить оборудование: {equipment_line(equipment)}." if equipment else fallback


def parameter_timeline(ev: Evaluation, col: str) -> List[Dict[str, Any]]:
    """Ряд окна показа: значение, ожидание и коридор нормы режима, отклонение (×) по часам."""
    lm = ev.lm
    q = fnum(lm.q.get(col), 9)
    exp = ev.expected
    has_exp = exp is not None and (col, "ожидание") in exp.columns
    has_err = ev.errors_smooth is not None and col in ev.errors_smooth.columns
    points: List[Dict[str, Any]] = []
    for t in ev.window.index:
        point: Dict[str, Any] = {"time": t.isoformat(), "value": fnum(ev.window.at[t, col])}
        if has_exp and t in exp.index:
            e, s = fnum(exp.at[t, (col, "ожидание")]), fnum(exp.at[t, (col, "разброс")])
            if e is not None:
                point["expected"] = e
                if s is not None and q is not None:
                    point["low"], point["high"] = fnum(e - q * s), fnum(e + q * s)
        if has_err and t in ev.errors_smooth.index:
            point["error"] = fnum(ev.errors_smooth.at[t, col], 3)
        points.append(point)
    return points


class SensorPresentation:
    def __init__(self, equipment):
        self.equipment = equipment

    def equipment_of(self, column, prefix=""):
        return self.equipment.lookup(column, prefix)

    def numeric_parameter(self, ev: Evaluation, col: str, prefix: str, lookup=None) -> Dict[str, Any]:
        category = categorize_column(col)
        unit = getattr(ev.lm, "declared_units", {}).get(col) or guess_unit(col)
        stats = calculate_statistics(ev.window[col])
        se = ev.sensors[col]
        frozen_h = ev.frozen_hours.get(col)
        smooth = smooth_hours(ev)
        equipment = (lookup or self.equipment_of)(col, prefix)
        model = model_block(se)

        reasons: List[str] = []
        if se.evaluated:
            if se.expected is not None:
                line = (
                    f"сейчас {fmt(se.fact, unit)} при ожидаемых {fmt(se.expected, unit)} для текущего режима"
                )
                if se.low is not None:
                    line += f"; норма режима {fmt(se.low)}…{fmt(se.high, unit)}"
                reasons.append(line)
            reasons.append(
                f"отклонение ×{se.ratio:.2f} от обычного в среднем за {smooth} ч (больше 1 — вне нормы)"
            )
            if model["contributionPct"] is not None:
                contribution = f"{model['contributionPct']:g}".replace(".", ",")
                reasons.append(f"вклад в отклонение котла {contribution}%")
            if se.main_in_alarm:
                reasons.append("один из главных параметров текущей тревоги")
            outside = se.fact is not None and se.low is not None and not (se.low <= se.fact <= se.high)
            if se.level in ("A", "B", "V") or outside:
                recommendation = equipment_recommendation(equipment)
            else:
                recommendation = "Проверка оборудования не требуется."
        else:
            if se.reason:
                reasons.append(se.reason)
            recommendation = equipment_recommendation(equipment)
        if frozen_h:
            reasons.append(f"значение не меняется {frozen_h} ч подряд — возможен отказ датчика")
            recommendation = equipment_recommendation(equipment)

        norm = None
        if se.low is not None and se.high is not None:
            norm = {
                "low": fnum(se.low),
                "high": fnum(se.high),
                "label": f"{fmt(se.low)}…{fmt(se.high, unit)}",
            }
        return {
            "column": col,
            "name": display_name(col, prefix),
            "unit": unit,
            "category": category,
            "categoryLabel": CATEGORY_LABELS.get(category, CATEGORY_LABELS["Other"]),
            "icon": icon_for(category),
            "type": "numeric",
            "equipment": equipment,
            **{k: v for k, v in stats.items() if k != "trend"},
            "trend": TREND_ARROW[stats["trend"]],
            "trendDirection": stats["trend"],
            "trendLabel": TREND_LABEL[stats["trend"]],
            "frozen": frozen_h is not None,
            "frozenHours": frozen_h,
            "riskLevel": se.level,
            "riskScore": fnum(se.ratio, 3) if se.evaluated else None,
            "riskReasons": reasons,
            "norm": norm,
            "recommendation": recommendation,
            "model": model,
            "sparkline": [fnum(v) for v in pd.to_numeric(ev.window[col], errors="coerce").dropna().tolist()],
        }

    def state_parameter(
        self, ev: Evaluation, col: str, prefix: str, usual: Dict[str, str], lookup=None
    ) -> Dict[str, Any]:
        """Текстовое состояние механизма; модель видит его как часть режима («не в обычном состоянии»)."""
        values = ev.window[col]
        equipment = (lookup or self.equipment_of)(col, prefix)
        current = state_value(values.iloc[-1]) if len(values) else None
        distribution: Dict[str, int] = {}
        for value in values.tolist():
            key = state_value(value) or "нет данных"
            distribution[key] = distribution.get(key, 0) + 1
        usual_state = state_value(usual.get(col))
        source = "model" if usual_state else None
        if usual_state is None:
            usual_state = historical_reference(ev, col)
            source = "history" if usual_state else None
        unusual = bool(usual_state and current is not None and current != usual_state)
        check = getattr(ev, "state_checks", {}).get(col)
        return {
            "column": col,
            "name": display_name(col, prefix),
            "unit": "",
            "category": "State",
            "categoryLabel": CATEGORY_LABELS["State"],
            "icon": "state",
            "type": "categorical",
            "current": current,
            "currentLabel": current,
            "usualState": usual_state,
            "usualStateSource": source,
            "stateCheck": check,
            "unusual": unusual,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
            "range": None,
            "count": int(values.notna().sum()),
            "trend": TREND_ARROW["stable"],
            "trendDirection": "stable",
            "trendLabel": TREND_LABEL["stable"],
            "changeAbs": None,
            "changePct": None,
            "volatility": None,
            "frozen": False,
            "frozenHours": None,
            "riskLevel": "N",
            "riskScore": None,
            "riskReasons": [],
            "norm": None,
            "equipment": equipment,
            "recommendation": equipment_recommendation(equipment)
            if (check and check["status"] in {"mismatch", "alert"}) or (unusual and source == "model")
            else None,
            "model": None,
            "distribution": distribution,
        }

    def episode_sensors(
        self,
        ev: Evaluation,
        start: pd.Timestamp,
        end: pd.Timestamp,
        prefix: str,
        lookup=None,
    ) -> List[Dict[str, Any]]:
        """Три главных датчика эпизода: 90-й процентиль «ошибка / обычная» за эпизод (как в model.py)."""
        if ev.errors is None:
            return []
        part = ev.errors.loc[(ev.errors.index >= start) & (ev.errors.index < end)]
        if not len(part):
            return []
        top = part.quantile(0.9).dropna().nlargest(3)
        return [
            {
                "name": display_name(c, prefix),
                "column": c,
                "ratio": fnum(v, 2),
                "equipment": (lookup or self.equipment_of)(c, prefix),
            }
            for c, v in top.items()
            if v > 0
        ]

    def build_alerts(
        self,
        ev: Evaluation,
        prefix: str,
        parameters: Dict[str, Any],
        kpi_names: set,
        lookup=None,
    ) -> List[Dict[str, Any]]:
        alerts: List[Dict[str, Any]] = []
        smooth = smooth_hours(ev)
        win0 = ev.window.index[0]
        step = pd.Timedelta("1h")
        for ep in ev.episodes:
            if ep["end"] <= win0 and not ep["active"]:
                continue
            active = ep["active"]
            end = min(ep["end"], ev.at + step)
            hours = int(round((end - ep["start"]) / step))
            sensors = self.episode_sensors(ev, ep["start"], end, prefix, lookup)
            episode_equipment = unique_equipment(sensors)
            span = ev.health.loc[(ev.health.index >= ep["start"]) & (ev.health.index < end)]
            health_min = fnum(span.min(), 0) if span.notna().any() else None
            when = (
                f"с {ep['start']:%d.%m %H:%M}, идёт {hours} ч"
                if active
                else f"{ep['start']:%d.%m %H:%M} — {ep['end']:%d.%m %H:%M} ({hours} ч), завершилась"
            )
            alerts.append(
                {
                    "kind": "model",
                    "id": f"model-{ep['start']:%Y%m%d%H}",
                    "parameter": "Тревога" if active else "Тревога (завершилась)",
                    "column": None,
                    "value": ev.health_now if active else health_min,
                    "valueLabel": "Коэффициент технического состояния"
                    if active
                    else "Минимальный коэффициент технического состояния",
                    "unit": "",
                    "riskLevel": "A" if active else "V",
                    "riskScore": ep["peak"],
                    "changePct": None,
                    "category": "Boiler",
                    "categoryLabel": "Котёл",
                    "isKpi": False,
                    "active": active,
                    "start": iso(ep["start"]),
                    "end": iso(ep["end"]),
                    "hours": hours,
                    "peak": fnum(ep["peak"], 2),
                    "sensors": sensors,
                    "equipment": episode_equipment,
                    "message": f"Устойчивое отклонение от нормы режима {when}.",
                    "reasons": [f"{s['name']}: отклонение ×{s['ratio']:.1f} от обычного" for s in sensors],
                    "recommendation": equipment_recommendation(
                        episode_equipment, "Проверить оборудование котлоагрегата."
                    ),
                }
            )
        if not ev.alarm_now and ev.ratio_now is not None and ev.ratio_now > 1:
            persist = ev.lm.cfg.get("persist_steps", 3)
            alerts.append(
                {
                    "kind": "model",
                    "id": "model-over",
                    "parameter": "Отклонение выше допустимого",
                    "column": None,
                    "value": ev.health_now,
                    "valueLabel": "Коэффициент технического состояния",
                    "unit": "",
                    "riskLevel": "B",
                    "riskScore": ev.ratio_now,
                    "changePct": None,
                    "category": "Boiler",
                    "categoryLabel": "Котёл",
                    "isKpi": False,
                    "active": True,
                    "sensors": self.episode_sensors(ev, ev.at, ev.at + step, prefix, lookup),
                    "message": f"Коэффициент технического состояния ниже 50: тревога, если отклонение продержится {persist} ч подряд.",
                    "reasons": [],
                    "recommendation": "Проверить оборудование котлоагрегата.",
                }
            )
        for name, param in parameters.items():
            model = param.get("model") or {}
            if (
                param.get("type") != "numeric"
                or not model.get("evaluated")
                or param["riskLevel"] not in ("A", "B", "V")
            ):
                continue
            se = ev.sensors[param["column"]]
            alerts.append(
                {
                    "kind": "sensor",
                    "id": param["column"],
                    "parameter": name,
                    "column": param["column"],
                    "value": param["current"],
                    "unit": param["unit"],
                    "riskLevel": param["riskLevel"],
                    "riskScore": param["riskScore"],
                    "changePct": param["changePct"],
                    "deviation": model.get("deviation"),
                    "expected": model.get("expected"),
                    "norm": param["norm"],
                    "category": param["category"],
                    "categoryLabel": param["categoryLabel"],
                    "isKpi": name in kpi_names,
                    "equipment": param.get("equipment") or [],
                    "message": position_text(se, param["unit"], smooth),
                    "reasons": param["riskReasons"],
                    "recommendation": equipment_recommendation(param.get("equipment")),
                }
            )
        weight = {"A": 0, "B": 1, "V": 2}
        alerts.sort(
            key=lambda a: (
                weight.get(a["riskLevel"], 3),
                a["kind"] != "model",
                -(a["riskScore"] or 0),
                a["parameter"],
            )
        )
        return alerts
