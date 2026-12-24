"""Convert calculations into dashboard responses and apply current reviews."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict

import pandas as pd

from ml_service.regression.operating_policy import assessment_paused
from ml_service.regression.types import Evaluation
from shared.storage.database import DatabaseUnavailable
from shared.storage.reviews import review_json
from shared.telemetry.mechanism_states import frequent_state
from shared.telemetry.postgres_source import PostgresTelemetry

from .equipment import unique_equipment
from .health_history import health_points, paused_health_hours
from .parameters import SensorPresentation, equipment_recommendation, index_parameters
from .signals import (
    CATEGORY_LABELS,
    TREND_ARROW,
    TREND_LABEL,
    categorize_column,
    detect_equipment,
    fmt,
    fnum,
    guess_unit,
    icon_for,
)
from .views import (
    build_kpis,
    build_summary,
    classifier_alert,
    data_source_label,
    empty_unit,
    filter_reviewed_alerts,
    parameter_summary,
    technical_state,
)


class DashboardPresenter:
    def __init__(self, store, repairs, persistence, equipment):
        self.store = store
        self.repairs = repairs
        self.persistence = persistence
        self.sensors = SensorPresentation(equipment)

    def present_bundle(self, bundle, boiler):
        """Apply current expert decisions outside the model/global cache locks."""
        if not self.store.enabled:
            bundle["storage"] = {"status": "disabled", "reason": "PostgreSQL не настроен"}
            return bundle
        result = self.persistence.annotate(bundle, boiler)
        parameters = result["parameters"]
        if not any(p.get("alarmSuppressed") for p in parameters.values()):
            return result
        ev, prefix = result["ev"], result["prefix"]
        suppressed = {p["column"] for p in parameters.values() if p.get("alarmSuppressed")}
        kpis = build_kpis(ev, prefix, parameters)
        alerts = self.sensors.build_alerts(ev, prefix, parameters, {p["parameterName"] for p in kpis})
        for alert in alerts:
            if alert.get("kind") != "model":
                continue
            sensors = [p for p in alert.get("sensors", []) if p.get("column") not in suppressed]
            alert["sensors"] = sensors
            alert["equipment"] = unique_equipment(sensors)
            alert["reasons"] = [f"{p['name']}: отклонение ×{p['ratio']:.1f}" for p in sensors]
            alert["recommendation"] = equipment_recommendation(
                alert["equipment"], "Проверить оборудование котлоагрегата."
            )
        warning = classifier_alert(result.get("classifier") or {})
        if warning:
            alerts.append(warning)
        result.update(
            kpis=kpis,
            alerts=alerts,
            summary=build_summary(ev, prefix, parameters, result["states"], alerts, result["state"]),
        )
        result["summary"]["classifier"] = result.get("classifier")
        return result

    def build_bundle(self, ev: Evaluation, boiler, repair_state=None) -> Dict[str, Any]:
        cat = dict(tpp=boiler.tpp, unit=boiler.unit)
        unit_name = boiler.unit["name"]
        prefix = (
            unit_name
            if any(str(c).startswith(unit_name) for c in ev.numeric)
            else detect_equipment(ev.numeric)
        )
        usual = dict(ev.lm.bools)
        source = getattr(boiler.service, "telemetry_source", None)
        catalog = (
            {name.strip(): channel for name, channel in source.catalog.items()}
            if source is not None
            else getattr(boiler, "catalog", None)
        )

        def lookup(column, prefix):
            if catalog is None:
                return self.sensors.equipment_of(column, prefix)
            return catalog.get(column.strip(), {}).get("equipment", [])

        states = [self.sensors.state_parameter(ev, col, prefix, usual, lookup) for col in ev.text]
        numeric = [self.sensors.numeric_parameter(ev, col, prefix, lookup) for col in ev.numeric]
        parameters = index_parameters([*states, *numeric])
        kpis = build_kpis(ev, prefix, parameters)
        alerts = self.sensors.build_alerts(ev, prefix, parameters, {k["parameterName"] for k in kpis}, lookup)
        state = technical_state(ev)
        state.update(repair_state or {})
        summary = build_summary(ev, prefix, parameters, states, alerts, state)
        return {
            "ev": ev,
            "service": boiler.service,
            "prefix": prefix,
            "parameters": parameters,
            "states": states,
            "kpis": kpis,
            "alerts": alerts,
            "summary": summary,
            "state": state,
            "tpp": cat["tpp"],
            "unit": cat["unit"],
        }

    def render_hourly_dashboard(self, store, boiler, at, data_range, hour):
        """Render from normalized results. Telemetry arrays are only read by detail routes."""
        meta = hour["dashboard_meta"]
        state = dict(
            meta["state"], healthScore=fnum(hour["health_coefficient"], 0), modelAlarm=hour["is_anomaly"]
        )
        status = state.get("operatingModeLabel", "Нет данных")
        channels = {}
        for row in hour["sensors"]:
            col = row["channel_name"]
            p = channels.get(row["sensor_ref"])
            if p is None:
                saved = row["display"]
                categorical = row["signal_type"] == "categorical"
                category = "State" if categorical else categorize_column(col)
                direction = saved.get("trendDirection", "stable")
                score = fnum(row["sensor_deviation"], 3)
                unit = "" if categorical else row["unit"] or guess_unit(col)
                low, high = row["norm_low"], row["norm_high"]
                norm = (
                    dict(low=fnum(low), high=fnum(high), label=f"{fmt(low)}…{fmt(high, unit)}")
                    if low is not None and high is not None
                    else None
                )
                label = row.get("value_text") if categorical else None
                if label is None:
                    label = saved.get("currentLabel")
                p = dict(
                    column=col,
                    name=row["name"],
                    unit=unit,
                    category=category,
                    categoryLabel=CATEGORY_LABELS.get(category, CATEGORY_LABELS["Other"]),
                    icon=icon_for(category),
                    type=row["signal_type"],
                    riskLevel=saved.get("riskLevel", "N"),
                    riskScore=score,
                    current=label if categorical else fnum(row.get("value_numeric")),
                    changePct=None,
                    sparkline=[],
                    norm=norm,
                    trendDirection=direction,
                    trend=TREND_ARROW[direction],
                    trendLabel=TREND_LABEL[direction],
                    frozen=bool(saved.get("frozenHours")),
                    frozenHours=saved.get("frozenHours"),
                    equipment=[],
                    observations=[],
                    alarmSuppressed=False,
                    currentLabel=label,
                    usualState=saved.get("usualState"),
                    usualStateSource=saved.get("usualStateSource"),
                    stateCheck=saved.get("stateCheck"),
                    unusual=bool(saved.get("unusual")),
                    riskReasons=[],
                    model=None
                    if categorical
                    else dict(
                        role=saved.get("role"),
                        evaluated=score is not None,
                        notEvaluatedReason=saved.get("notEvaluatedReason"),
                        errorRatio=score,
                        expected=fnum(row["expected"]),
                        low=fnum(low),
                        high=fnum(high),
                        contributionPct=fnum(row["contribution"], 1),
                        mainInAlarm=bool(saved.get("mainInAlarm")),
                    ),
                    _sensor_ref=row["sensor_ref"],
                    _count=saved.get("count"),
                    _old_state_reference=categorical and "usualStateSource" not in saved,
                )
                channels[row["sensor_ref"]] = p
            p["observations"].append(
                {
                    key: row[key]
                    for key in (
                        "observation_id",
                        "calculation_id",
                        "sensor_id",
                        "equipment_id",
                        "equipment_code",
                        "equipment_name",
                    )
                }
            )
            if row["equipment_id"] is not None:
                p["equipment"].append(dict(code=row["equipment_code"], name=row["equipment_name"]))
        parameters = index_parameters(list(channels.values()))
        old_states = [p for p in parameters.values() if p["_old_state_reference"] and p["usualState"] is None]
        mode = state.get("operatingState")
        if (
            old_states
            and mode in {"working", "startup", "prestop", "stopped"}
            and not assessment_paused(self.repairs.lookup(boiler.tpp, boiler.unit, at))
        ):
            history = store.previous_mechanism_states(
                hour["id"], [p["_sensor_ref"] for p in old_states], at, mode
            )
            for p in old_states:
                usual = frequent_state(history.get(p["_sensor_ref"], []))
                if usual is not None:
                    p.update(
                        usualState=usual,
                        usualStateSource="history",
                        unusual=p["currentLabel"] is not None and p["currentLabel"] != usual,
                    )
        alerts = list(meta["alerts"])
        for p in parameters.values():
            check = p.get("stateCheck") or {}
            p["recommendation"] = (
                equipment_recommendation(p["equipment"])
                if (
                    p["type"] == "numeric"
                    or check.get("status") in {"mismatch", "alert"}
                    or (p["unusual"] and p["usualStateSource"] == "model")
                )
                else None
            )
            if p["riskLevel"] in ("A", "B", "V") and p["riskScore"] is not None:
                alerts.append(
                    dict(
                        kind="sensor",
                        id=p["column"][:60],
                        parameter=p["name"],
                        column=p["column"],
                        riskLevel=p["riskLevel"],
                        riskScore=p["riskScore"],
                        category=p["category"],
                        categoryLabel=p["categoryLabel"],
                        equipment=p["equipment"],
                        message=f"Отклонение ×{p['riskScore']:.2f}",
                        recommendation=p["recommendation"],
                    )
                )
        risk = hour["classifier"] or {"risk": None, **meta["risk_status"]}
        warning = classifier_alert(risk)
        if warning:
            alerts.append(warning)
        settings = {k: v for k, v in hour["settings"].items() if k != "review_key"}
        source = boiler.service.hourly_path
        start = max(pd.Timestamp(data_range["start"]), at - pd.Timedelta(hours=167))
        paused = paused_health_hours(self.repairs, boiler, pd.date_range(start, at, freq="h"))
        points, history_pending = health_points(
            store,
            boiler.key,
            at,
            data_range,
            settings,
            state["healthScore"],
            preview=meta.get("health_preview", ()),
            paused=paused,
            source=source if isinstance(source, PostgresTelemetry) else None,
            with_pending=True,
        )
        strip_points = points[-boiler.service.window_h :]
        storage = dict(status="ok", modelKey=hour["settings"].get("review_key"), calculationId=hour["id"])
        overview = dict(
            meta["overview"],
            **state,
            equipmentName=boiler.unit["name"],
            equipmentType="Котлоагрегат",
            asOf=at.isoformat(),
            lastUpdate=at.isoformat(),
            dataRange=data_range,
            dataSource="hourly",
            dataSourceLabel=data_source_label(),
            tppId=boiler.tpp["id"],
            tppName=boiler.tpp["name"],
            kaId=boiler.unit["id"],
            kaDescription=boiler.unit.get("description", ""),
            modelAccuracy=boiler.unit.get("modelAccuracy"),
            modelAccuracyMetric=boiler.unit.get("modelAccuracyMetric", "precision"),
            classifier=risk,
            assessment=risk,
            storage=storage,
            status=status,
        )
        summary = dict(
            state,
            **parameter_summary(parameters, alerts),
            status=status,
            equipment=meta["prefix"],
            states=[p for p in parameters.values() if p["type"] == "categorical"],
            missing=meta["missing"],
            unavailable=[
                dict(name=p["name"], column=p["column"]) for p in parameters.values() if p["_count"] == 0
            ],
            healthSeries=points,
            healthHistoryPending=history_pending,
            classifier=risk,
        )
        unit = dict(
            {**empty_unit(boiler.unit, None), **(meta.get("unit") or {})},
            **state,
            id=boiler.unit["id"],
            name=boiler.unit["name"],
            description=boiler.unit.get("description", ""),
            dataAvailable=True,
            dataError=None,
            classifier=risk,
            assessment=risk,
            status=state.get("technicalStatus", "unknown"),
            statusLabel=state.get("technicalStatusLabel", status),
            online=state.get("operatingMode") == "running",
            activeAlerts=len(alerts),
            steamOutputTph=overview.get("steamOutputTph"),
            steamLoadSources=overview.get("steamLoadSources"),
            lastUpdate=at.isoformat(),
            sensors=[],
            series=strip_points,
            sparkline=[point["value"] for point in strip_points],
        )
        return dict(
            overview=overview,
            summary=summary,
            unit=unit,
            parameters=parameters,
            kpis=[],
            alerts=alerts,
            storage=storage,
            classifier=risk,
            assessment=risk,
            cacheSource="postgresql",
            _telemetry_state=state,
            _boiler_key=list(boiler.key),
            _review_model_key=storage["modelKey"],
            _risk_revision=meta["risk_revision"],
            _hourly_calculation=hour["id"],
            _waiting_retry=hour.get("waiting_retry", False),
        )

    def dashboard_operating_state(self, snapshot, boiler):
        state = snapshot.get("_telemetry_state")
        if not state:
            return {}
        return {
            **state,
            **self.repairs.lookup(boiler.tpp, boiler.unit, pd.Timestamp(snapshot["overview"]["asOf"])),
        }

    def present_fleet_snapshot(self, snapshot, boiler, reviews):
        """Render station cards and alerts without copying all sensor cards."""
        if reviews is None:
            return self.present_dashboard_snapshot(snapshot, boiler)
        rejected = {sensor for sensor, review in reviews.items() if review["decision"] == "rejected"}
        suppressed = set()
        if rejected:
            for parameter in snapshot.get("parameters", {}).values():
                observations = parameter.get("observations") or []
                if observations and observations[0]["sensor_id"] in rejected:
                    suppressed.add(parameter["column"])
        alerts = filter_reviewed_alerts(snapshot.get("alerts", []), suppressed)
        unit = {
            **snapshot["unit"],
            **self.dashboard_operating_state(snapshot, boiler),
            "activeAlerts": len(alerts),
        }
        return dict(unit=unit, overview=snapshot["overview"], alerts=alerts)

    def present_dashboard_snapshot(self, snapshot, boiler, reviews=None):
        # JSON-only copy; no native model, encoder or telemetry frame is copied.
        result = deepcopy({k: v for k, v in snapshot.items() if k not in ("_timelines", "_window_records")})
        for key in ("_timelines", "_window_records"):
            if key in snapshot:
                result[key] = snapshot[key]  # Read-only graph/data arrays.
        state = self.dashboard_operating_state(snapshot, boiler)
        if state:
            for key in ("overview", "summary", "unit"):
                result[key].update(state)
            for key in ("overview", "summary"):
                result[key]["status"] = state.get("operatingStateLabel", state.get("operatingModeLabel"))
        parameters = result.get("parameters", {})
        parameters = {name: parameters[name] for name in result.get("_parameter_order", parameters)}
        result["parameters"] = parameters
        model_key = result.get("_review_model_key")
        known_by_column = {}
        reviews_current = reviews is not None
        if reviews is None and self.store.enabled and model_key:
            try:
                reviews = {r["sensor_id"]: r for r in self.store.reviews(boiler.key, model_key)}
                reviews_current = True
            except DatabaseUnavailable as exc:
                result["storage"] = {"status": "unavailable", "reason": str(exc)}
                with self.persistence._review_lock:
                    known_by_column = self.persistence._known_reviews.get((boiler.key, model_key), {})
        reviews = reviews or {}
        suppressed = set()
        for param in parameters.values():
            observations = param.get("observations") or []
            review = reviews.get(observations[0]["sensor_id"]) if observations else None
            if not reviews_current:
                review = known_by_column.get(param["column"])
            param["riskLevel"] = param.get("rawRiskLevel", param["riskLevel"])
            self.persistence._decorate(param, review_json(review) if review else None)
            if param["alarmSuppressed"]:
                suppressed.add(param["column"])
        if reviews_current and model_key:
            with self.persistence._review_lock:
                self.persistence._known_reviews[(boiler.key, model_key)] = {
                    p["column"]: p["expertReview"] for p in parameters.values()
                }
                self.persistence._known_reviews.move_to_end((boiler.key, model_key))
                while len(self.persistence._known_reviews) > 64:
                    self.persistence._known_reviews.popitem(last=False)
        alerts = filter_reviewed_alerts(result.get("alerts", []), suppressed)
        result["alerts"] = alerts
        if parameters:
            result["summary"].update(parameter_summary(parameters, alerts))
            result["summary"]["states"] = [
                parameters.get(p["name"], p) for p in result["summary"].get("states", [])
            ]
        for kpi in result.get("kpis", []):
            param = parameters.get(kpi["parameterName"])
            if param:
                kpi.update(riskLevel=param["riskLevel"], alarmSuppressed=param["alarmSuppressed"])
        by_column = {p["column"]: p for p in parameters.values()}
        for sensor in result.get("unit", {}).get("sensors", []):
            param = by_column.get(sensor["id"])
            if param:
                level = param["riskLevel"]
                suppressed_sensor = param["alarmSuppressed"]
                sensor.update(
                    riskLevel=level,
                    alarmSuppressed=suppressed_sensor,
                    status="reviewed"
                    if suppressed_sensor
                    else "critical"
                    if level == "A"
                    else "warning"
                    if level in ("B", "V")
                    else "normal",
                )
        result.get("unit", {})["activeAlerts"] = len(alerts)
        result["overview"]["storage"] = result.get("storage")
        result["overview"]["cacheSource"] = result.get("cacheSource")
        return result
