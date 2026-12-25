"""Boiler and station summaries, independent of HTTP and persistence."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ml_service.regression.types import M_PRESTOP, M_RUN, M_START, M_STOP, Evaluation
from shared.telemetry.steam_load import steam_load

from .equipment import unique_equipment
from .parameters import equipment_recommendation
from .signals import CATEGORY_LABELS, MODE_LABELS, RISK_ORDER, display_name, fnum

KEY_SPECS: List[Tuple[str, List[str]]] = [
    ("Давление острого пара", ["давление острого пара"]),
    ("Давление в барабане", ["давление в барабане"]),
    ("Давление питательной воды", ["давление питательной воды"]),
    ("Расход острого пара", ["расход острого пара за котлом"]),
    ("Расход питательной воды", ["расход питательной воды"]),
    ("Температура свежего пара", ["температура свежего пара"]),
    ("Температура питательной воды", ["температура питательной воды"]),
    ("Температура мазута", ["температура мазута"]),
    ("O₂ слева", ["содержание о2", "слева"]),
    ("O₂ справа", ["содержание о2", "справа"]),
]


def find_column(columns: List[str], prefix: str, keywords: List[str]) -> Optional[str]:
    for col in columns:
        name = display_name(col, prefix).lower()
        if all(keyword in name for keyword in keywords):
            return col
    return None


def build_kpis(ev: Evaluation, prefix: str, parameters: Dict[str, Any]) -> List[Dict[str, Any]]:
    kpis: List[Dict[str, Any]] = []
    used: set = set()
    by_column = {p["column"]: p for p in parameters.values()}
    for label, keywords in KEY_SPECS:
        col = find_column(ev.numeric, prefix, keywords)
        if not col or col in used:
            continue
        used.add(col)
        param = by_column.get(col)
        if not param:
            continue
        kpis.append(
            {
                "id": f"kpi-{len(kpis)}",
                "name": label,
                "parameterName": param["name"],
                "column": col,
                "value": param["current"],
                "unit": param["unit"],
                "trend": param["trend"],
                "trendDirection": param["trendDirection"],
                "changePct": param["changePct"],
                "riskLevel": param["riskLevel"],
                "riskScore": param["riskScore"],
                "alarmSuppressed": param.get("alarmSuppressed", False),
                "min": param["min"],
                "max": param["max"],
                "norm": param["norm"],
                "expected": (param.get("model") or {}).get("expected"),
                "role": (param.get("model") or {}).get("role"),
                "sparkline": param["sparkline"],
            }
        )
    return kpis


def technical_state(ev: Evaluation) -> Dict[str, Any]:
    """Режим и техсостояние агрегата на момент at — только из модели."""
    mode_label = MODE_LABELS.get(ev.mode_now, ev.mode_now)
    operating_mode = "stopped" if ev.mode_now == M_STOP else "running"
    ratio = ev.ratio_now
    persist = ev.lm.cfg.get("persist_steps", 3)
    if ev.not_scored_reason:
        status, level = "unknown", "N"
        label = {M_STOP: "Котёл стоит", M_START: "Пуск котла"}.get(ev.mode_now, "Нет данных")
        trend = ev.not_scored_reason[:1].upper() + ev.not_scored_reason[1:]
    elif ev.alarm_now:
        status, label, level = "critical", "Тревога", "A"
        trend = "Устойчивое отклонение от нормы режима"
    elif ratio is not None and ratio > 1:
        status, label, level = "warning", "Отклонение", "B"
        trend = f"Отклонение выше допустимого — тревога, если продержится {persist} ч"
    else:
        status, label, level = "normal", "Норма", "G"
        trend = "Параметры в пределах нормы режима"
    return {
        "operatingMode": operating_mode,
        "operatingModeLabel": mode_label,
        "operatingState": {
            M_RUN: "working",
            M_START: "startup",
            M_PRESTOP: "prestop",
            M_STOP: "stopped",
        }.get(ev.mode_now, "unknown"),
        "operatingStateLabel": mode_label,
        "operatingStateSource": "telemetry",
        "technicalStatus": status,
        "technicalStatusLabel": label,
        "riskLevel": level,
        "healthScore": ev.health_now,
        "kos": getattr(ev, "kos", None),
        "healthMethod": getattr(ev,"health_method",""),
        "healthTrend": trend,
        "modelRatio": fnum(ratio, 3),
        "modelAlarm": ev.alarm_now,
        "statusCritical": status == "critical",
    }


def health_series(ev: Evaluation, hours: Optional[int] = None) -> List[Dict[str, Any]]:
    # The KTS chart has its own horizon; sensor statistics retain WINDOW_HOURS.
    part = (
        ev.health.loc[ev.window.index]
        if hours is None
        else ev.health.loc[ev.at - pd.Timedelta(hours=hours - 1) : ev.at]
    )
    start = getattr(ev, "health_window_start", None)
    return [
        {"time": t.isoformat(), "value": fnum(v, 0) if start is None or t >= start else None}
        for t, v in part.items()
    ]


def parameter_summary(parameters, alerts):
    numeric = {n: p for n, p in parameters.items() if p.get("type") == "numeric"}
    by_risk = {level: 0 for level in RISK_ORDER}
    for param in numeric.values():
        by_risk[param["riskLevel"]] = by_risk.get(param["riskLevel"], 0) + 1

    by_category: List[Dict[str, Any]] = []
    for category, label in CATEGORY_LABELS.items():
        items = [p for p in numeric.values() if p["category"] == category]
        if not items:
            continue
        scored = [p for p in items if p["riskLevel"] != "N"]
        worst = min(scored, key=lambda p: RISK_ORDER.index(p["riskLevel"]))["riskLevel"] if scored else "N"
        by_category.append(
            {
                "category": category,
                "label": label,
                "total": len(items),
                "evaluated": len(scored),
                "alerts": sum(1 for p in items if p["riskLevel"] in ("A", "B", "V")),
                "worstRisk": worst,
                "risky": sum(1 for p in items if p["riskLevel"] in ("A", "B")),
            }
        )

    trend_counts = {"increasing": 0, "decreasing": 0, "stable": 0}
    for param in numeric.values():
        trend_counts[param["trendDirection"]] += 1

    evaluated = [p for p in numeric.values() if (p.get("model") or {}).get("evaluated")]
    candidates = [p for p in evaluated if not p.get("alarmSuppressed")]
    worst = max(candidates, key=lambda p: p["riskScore"] or 0) if candidates else None
    return dict(
        byRisk=by_risk,
        byCategory=by_category,
        trendCounts=trend_counts,
        totalParameters=len(numeric),
        checkedParameters=sum(1 for p in numeric.values() if (p.get("model") or {}).get("role") == "checked"),
        evaluatedParameters=len(evaluated),
        frozen=[
            dict(
                name=p["name"],
                value=p["current"],
                unit=p["unit"],
                categoryLabel=p["categoryLabel"],
                hours=p["frozenHours"],
                inModel=(p.get("model") or {}).get("role") == "checked",
            )
            for p in numeric.values()
            if p.get("frozen") and not p.get("alarmSuppressed")
        ],
        worst=(
            {key: worst[key] for key in ("name", "riskLevel", "riskScore", "current", "unit")}
            if worst
            else None
        ),
        alertsTotal=len(alerts),
        suppressedCount=sum(bool(p.get("alarmSuppressed")) for p in numeric.values()),
    )


def build_summary(ev, prefix, parameters, states, alerts, state):
    return {
        **state,
        "status": state.get("operatingStateLabel", state["operatingModeLabel"]),
        "equipment": prefix,
        **parameter_summary(parameters, alerts),
        "states": states,
        "unavailable": [
            dict(name=display_name(c, prefix), column=c) for c in ev.window if ev.window[c].isna().all()
        ],
        "missing": [dict(name=display_name(c, prefix), column=c) for c in ev.missing],
        "healthSeries": health_series(ev, hours=168),
    }


def classifier_alert(risk):
    if not risk.get("confirmed"):
        return None
    return dict(
        kind="classifier",
        id="classifier-" + str(risk.get("horizonHours")),
        parameter="Предаварийный риск",
        column=None,
        value=None,
        valueLabel="Предаварийный риск",
        unit="",
        riskLevel="B",
        riskScore=risk.get("score"),
        category="Boiler",
        categoryLabel="Котёл",
        isKpi=False,
        active=True,
        sensors=[],
        horizonHours=risk.get("horizonHours"),
        persistHours=risk.get("persistHours"),
        message="Устойчивое превышение порога классификатора; горизонт "
        + str(risk.get("horizonHours"))
        + " ч.",
        reasons=[],
        recommendation="Проверить оборудование котлоагрегата.",
    )


def model_brief(service, lm=None) -> Dict[str, Any]:
    info = service.model_info(lm)
    return {
        key: info[key]
        for key in (
            "folder",
            "title",
            "view",
            "threshold",
            "trainedUntil",
            "quality",
            "smoothHours",
            "persistHours",
            "historyHours",
            "windowHours",
            "levelThresholds",
            "spikeMasking",
        )
    }


def data_source_label() -> str:
    return "архив данных"


def overview_of(bundle: Dict[str, Any]) -> Dict[str, Any]:
    ev, state = bundle["ev"], bundle["state"]
    load = steam_load(ev.hist, ev.at, ev.lm, bundle["unit"].get("loadSources"))
    return {
        "steamOutputTph": fnum(load["value"]),
        "steamLoadSources": load["sources"],
        "equipmentName": bundle["unit"]["name"],
        "equipmentType": "Котлоагрегат",
        **state,
        "status": state.get("operatingStateLabel", state["operatingModeLabel"]),
        "asOf": ev.at.isoformat(),
        "lastUpdate": ev.at.isoformat(),
        "firstUpdate": ev.window.index[0].isoformat(),
        "observationHours": len(ev.window),
        "dataPoints": int(len(ev.window)),
        "columns": int(len(ev.window.columns)),
        "dataRange": bundle["service"].data_range(),
        "dataSource": "hourly",
        "dataSourceLabel": data_source_label(),
        "model": model_brief(bundle["service"], ev.lm),
        "classifier": bundle.get("classifier"),
        "assessment": bundle.get("classifier"),
        "tppId": bundle["tpp"]["id"],
        "tppName": bundle["tpp"]["name"],
        "kaId": bundle["unit"]["id"],
        "kaDescription": bundle["unit"]["description"],
        "modelAccuracy": bundle["unit"].get("modelAccuracy"),
        "modelAccuracyMetric": bundle["unit"].get("modelAccuracyMetric", "precision"),
        "storage": bundle.get("storage"),
    }


def unit_card(bundle: Dict[str, Any]) -> Dict[str, Any]:
    ev, state = bundle["ev"], bundle["state"]
    parameters = bundle["parameters"]

    def find(*variants: Tuple[str, ...]) -> Optional[Dict[str, Any]]:
        for fragments in variants:
            for param in parameters.values():
                name = str(param["name"]).casefold()
                if param.get("type") == "numeric" and all(f in name for f in fragments):
                    return param
        return None

    power = find(("электр", "мощност"), ("активн", "мощност"))
    load = find(("нагрузк",))
    efficiency = find(("кпд", "брутто"))
    steam = steam_load(ev.hist, ev.at, ev.lm, bundle["unit"].get("loadSources"))
    sensors = []
    for kpi in bundle["kpis"][:4]:
        param = parameters[kpi["parameterName"]]
        level = param["riskLevel"]
        sensors.append(
            {
                "id": param["column"],
                "name": param["name"],
                "shortName": kpi["name"],
                "value": param["current"],
                "unit": param["unit"],
                "status": "reviewed"
                if param.get("alarmSuppressed")
                else "critical"
                if level == "A"
                else "warning"
                if level in ("B", "V")
                else "normal",
                "alarmSuppressed": param.get("alarmSuppressed", False),
                "riskLevel": level,
                "norm": param["norm"],
                "role": (param.get("model") or {}).get("role"),
                "sparkline": param["sparkline"],
            }
        )
    series = health_series(ev)
    return {
        "id": bundle["unit"]["id"],
        "name": bundle["unit"]["name"],
        "description": bundle["unit"]["description"],
        "dataAvailable": True,
        "dataError": None,
        "classifier": bundle.get("classifier"),
        "assessment": bundle.get("classifier"),
        **state,
        "status": state["technicalStatus"],
        "statusLabel": state["technicalStatusLabel"],
        "online": state["operatingMode"] == "running",
        "activeAlerts": len(bundle["alerts"]),
        "capacityMw": None,
        "outputMw": power["current"] if power else None,
        "steamOutputTph": fnum(steam["value"]),
        "steamLoadSources": steam["sources"],
        "loadPct": load["current"] if load and load["unit"] == "%" else None,
        "efficiencyPct": efficiency["current"] if efficiency else None,
        "boilerGrossEfficiencyPct": efficiency["current"] if efficiency else None,
        "sparkline": [p["value"] for p in series],
        "series": series,
        "sensors": sensors,
        "lastUpdate": ev.at.isoformat(),
    }


def empty_unit(unit: Dict[str, str], error: Optional[str]) -> Dict[str, Any]:
    return {
        "id": unit["id"],
        "name": unit["name"],
        "description": unit.get("description", ""),
        "dataAvailable": False,
        "dataError": error,
        "healthScore": None,
        "healthTrend": None,
        "modelRatio": None,
        "modelAlarm": False,
        "status": "unknown",
        "statusLabel": "Нет данных",
        "technicalStatus": "unknown",
        "technicalStatusLabel": "Нет данных",
        "operatingMode": "unknown",
        "operatingModeLabel": "Нет данных",
        "riskLevel": "N",
        "statusCritical": False,
        "online": False,
        "activeAlerts": 0,
        "capacityMw": None,
        "outputMw": None,
        "steamOutputTph": None,
        "loadPct": None,
        "efficiencyPct": None,
        "boilerGrossEfficiencyPct": None,
        "sparkline": [],
        "series": [],
        "sensors": [],
        "lastUpdate": None,
    }


def _average(values: List[Optional[float]], digits: int = 1) -> Optional[float]:
    valid = [float(value) for value in values if value is not None]
    return round(sum(valid) / len(valid), digits) if valid else None


def _sum_or_none(values: List[Optional[float]]) -> Optional[float]:
    valid = [float(value) for value in values if value is not None]
    return round(sum(valid), 1) if valid else None


def aggregate_trend(units):
    points = {}
    for unit in units:
        for point in unit.get("series", []):
            if point.get("value") is not None:
                points.setdefault(point["time"], []).append(point["value"])
    return [dict(time=time, value=_average(values)) for time, values in sorted(points.items())]


def station_overview(tpp, units):
    available = [u for u in units if u["dataAvailable"]]
    running = [u for u in available if u["operatingMode"] == "running"]
    critical = sum(u["technicalStatus"] == "critical" for u in available)
    warning = sum(u["technicalStatus"] == "warning" for u in available)
    if critical:
        station_status, station_label = "critical", "Есть тревоги"
    elif warning:
        station_status, station_label = "warning", "Есть отклонения"
    elif any(u["technicalStatus"] == "normal" for u in available):
        station_status, station_label = "normal", "Норма"
    else:
        station_status, station_label = "unknown", "Нет оценки" if available else "Нет данных"
    health = _average([u["healthScore"] for u in available if u.get("healthMethod")=="aakr-ratio-v1"], 0)
    trend = aggregate_trend(units)
    station = {
        "id": tpp["id"],
        "name": tpp["name"],
        "healthScore": health,
        "status": station_status,
        "statusLabel": station_label,
        "unitCount": len(units),
        "dataAvailableCount": len(available),
        "onlineCount": len(running),
        "runningCount": len(running),
        "normalCount": sum(u["technicalStatus"] == "normal" for u in available),
        "attentionCount": warning,
        "criticalCount": critical,
        "reserveCount": sum(u.get("operatingState") == "cold_reserve" for u in units),
        "activeAlerts": sum(u["activeAlerts"] for u in available),
        "capacityMw": None,
        "generationMw": _sum_or_none([u.get("outputMw") for u in available]),
        "electricPowerMw": _sum_or_none([u.get("outputMw") for u in available]),
        "steamOutputTph": _sum_or_none([u.get("steamOutputTph") for u in available]),
        "loadPct": _average([u.get("loadPct") for u in available]),
        "efficiencyPct": _average([u.get("efficiencyPct") for u in available]),
        "boilerGrossEfficiencyPct": _average([u.get("boilerGrossEfficiencyPct") for u in available]),
        "trend": [p["value"] for p in trend],
        "healthTrend": trend,
        "lastUpdate": max((u["lastUpdate"] for u in available if u["lastUpdate"]), default=None),
        "units": units,
    }
    return station


def filter_reviewed_alerts(alerts, suppressed):
    if not suppressed:
        return alerts
    visible = []
    for alert in alerts:
        if alert.get("column") in suppressed:
            continue
        if alert.get("kind") == "model":
            sensors = [p for p in alert.get("sensors", []) if p.get("column") not in suppressed]
            equipment = unique_equipment(sensors)
            alert = dict(
                alert,
                sensors=sensors,
                equipment=equipment,
                reasons=[f"{p['name']}: отклонение ×{p['ratio']:.1f}" for p in sensors],
                recommendation=equipment_recommendation(equipment, "Проверить оборудование котлоагрегата."),
            )
        visible.append(alert)
    return visible


def public_dashboard_payload(payload):
    result = {key: value for key, value in payload.items() if not key.startswith("_")}
    excluded = {
        "current",
        "first",
        "min",
        "max",
        "mean",
        "median",
        "std",
        "range",
        "sparkline",
        "norm",
        "changeAbs",
        "changePct",
        "volatility",
        "distribution",
        "riskReasons",
    }
    parameters = {}
    for name, param in payload.get("parameters", {}).items():
        p = {k: v for k, v in param.items() if k not in excluded and not k.startswith("_")}
        if p.get("model"):
            p["model"] = {
                k: v
                for k, v in p["model"].items()
                if k
                in ("role", "evaluated", "notEvaluatedReason", "errorRatio", "contributionPct", "mainInAlarm")
            }
            model = param["model"]
            if model.get("evaluated") and param.get("type") == "numeric":
                fact = model.get("fact")
                if fact is None:
                    fact = param.get("current")
                expected = model.get("expected")
                if fact is not None and expected is not None:
                    p["model"].update(fact=fnum(fact), deviation=fnum(fact - expected))
        parameters[name] = p
    result["parameters"] = parameters
    if "summary" in result:
        summary = dict(result["summary"])
        if summary.get("worst"):
            summary["worst"] = {k: v for k, v in summary["worst"].items() if k != "current"}
        if "frozen" in summary:
            summary["frozen"] = [{k: v for k, v in p.items() if k != "value"} for p in summary["frozen"]]
        if "states" in summary:
            summary["states"] = [parameters.get(p["name"], p) for p in summary["states"]]
        result["summary"] = summary
    result["kpis"] = []
    if "unit" in result:
        result["unit"] = dict(result["unit"], sensors=[])
    result["alerts"] = [
        {
            k: v
            for k, v in alert.items()
            if k not in ("value", "expected", "norm", "deviation", "reasons", "changePct")
            and not k.startswith("_")
        }
        if alert.get("kind") == "sensor"
        else alert
        for alert in result.get("alerts", [])
    ]
    for alert in result["alerts"]:
        if alert.get("kind") == "sensor":
            alert["message"] = (
                f"Отклонение ×{alert['riskScore']:.2f}" if alert.get("riskScore") is not None else ""
            )
    return result
