"""Assess a single boiler and restore model results from storage."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional

import pandas as pd
from fastapi import HTTPException

from ml_service.regression.kos import method
from shared.profiling import measure_stage
from ml_service.regression.operating_policy import assessment_paused, paused_evaluation
from ml_service.regression.types import DataUnavailable, HistoricalModelUnavailable
from ml_service.risk.classifier import unavailable as classifier_unavailable
from shared.storage.database import DatabaseUnavailable
from shared.storage.keys import digest
from shared.telemetry.access import file_version, telemetry_moment
from shared.telemetry.fingerprints import frame_identity

from .http import service_call
from .settings import configured_data_source
from .signals import detect_equipment, display_name
from .snapshot_cache import DashboardSnapshotCache
from .views import classifier_alert, empty_unit, overview_of, technical_state, unit_card


class SnapshotService:
    def __init__(self, fleet, presenter, database_catalog, mapping_path, residents, *, recompute=False):
        self.recompute = recompute
        self.fleet = fleet
        self.presenter = presenter
        self.database_catalog = database_catalog
        self.mapping_path = mapping_path
        self.residents = residents
        self._bundles = OrderedDict()
        self._bundle_lock = threading.Lock()
        self.cache = self.new_snapshot_cache()

    def assess_risk(self, boiler, at):
        started = time.perf_counter()
        try:
            moment = pd.Timestamp(at) if at is not None else telemetry_moment(boiler.service.hourly_path)[0]
            repair = self.presenter.repairs.lookup(boiler.tpp, boiler.unit, moment)
        except (OSError, ValueError, RuntimeError, AttributeError):
            repair = {}
        if assessment_paused(repair):
            boiler.service.last_performance.update(risk_seconds=0, risk_skipped=True)
            return {
                **classifier_unavailable(
                    "Оценка не выполняется: " + repair["operatingStateLabel"], "not_applicable"
                ),
                "kind": "classifier",
            }
        classifier = getattr(boiler, "classifier", None)
        with measure_stage("classifier", excluding=("postgres", "telemetry")):
            result = (
                classifier.evaluate(at)
                if classifier
                else classifier_unavailable("Классификатор не подключён", "disabled")
            )
        if result.get("status") == "ok" and result.get("horizonHours") != 168:
            result = classifier_unavailable(
                "Для риска котла нужен классификатор с горизонтом 168 часов", "not_configured"
            )
        boiler.service.last_performance.update(
            risk_seconds=round(time.perf_counter() - started, 4), risk_skipped=False
        )
        boiler.service.last_performance["risk_details"] = getattr(classifier, "last_performance", {})
        return {**result, "kind": "classifier"}

    def paused_bundle(self, boiler, moment, repair):
        reason = "Оценка не выполняется: " + repair["operatingStateLabel"]
        bundle = self.presenter.build_bundle(
            paused_evaluation(boiler.service, moment, reason), boiler, repair
        )
        risk = {**classifier_unavailable(reason, "not_applicable"), "kind": "classifier"}
        bundle.update(classifier=risk, assessment=risk)
        bundle["summary"]["classifier"] = risk
        return bundle

    def get_bundle(self, at: Optional[pd.Timestamp], boiler=None, apply_reviews=True) -> Dict[str, Any]:
        boiler = boiler or self.fleet.select()
        apply_reviews = apply_reviews and not self.recompute
        moment, _ = telemetry_moment(boiler.service.hourly_path, at)
        repair = self.presenter.repairs.lookup(boiler.tpp, boiler.unit, moment)
        if assessment_paused(repair):
            bundle = self.paused_bundle(boiler, moment, repair)
            return self.presenter.present_bundle(bundle, boiler) if apply_reviews else bundle
        with measure_stage("regressor", excluding=("postgres", "telemetry")):
            ev = boiler.service.evaluate(moment)
        repair_state = self.presenter.repairs.lookup(boiler.tpp, boiler.unit, ev.at)
        risk = self.assess_risk(boiler, ev.at)
        key = (*boiler.key, ev.at, self.presenter.repairs.version, repr(risk))
        with self._bundle_lock:
            cached = self._bundles.get(key)
            if cached is not None and cached["ev"] is ev:
                self._bundles.move_to_end(key)
            else:
                cached = None
        if cached is not None:
            return self.presenter.present_bundle(cached, boiler) if apply_reviews else cached
        bundle = self.presenter.build_bundle(ev, boiler, repair_state)
        bundle["classifier"] = risk
        bundle["assessment"] = risk
        bundle["summary"]["classifier"] = risk
        warning = classifier_alert(risk)
        if warning:
            bundle["alerts"].append(warning)
            bundle["summary"]["alertsTotal"] = len(bundle["alerts"])
        with self._bundle_lock:
            if boiler.service.history_h is None:
                for previous in list(self._bundles):
                    if previous[:2] == boiler.key:
                        del self._bundles[previous]
            self._bundles[key] = bundle
            while len(self._bundles) > max(8, len(self.fleet.boilers) * 2):
                self._bundles.popitem(last=False)
        return self.presenter.present_bundle(bundle, boiler) if apply_reviews else bundle

    def persist_without_regressor(self, boiler, at, risk):
        """Weekly risk remains recordable when the independent detector cannot score."""
        if self.recompute:
            return self.preview_storage()
        if not self.presenter.store.enabled:
            return {"status": "disabled", "reason": "PostgreSQL не настроен"}
        try:
            frame, numeric, text = boiler.service.data()
            at = boiler.service.clamp(at)
            name = boiler.unit["name"]
            prefix = name if any(str(c).startswith(name) for c in numeric) else detect_equipment(numeric)
            parameters = [
                dict(
                    column=c,
                    name=display_name(c, prefix),
                    deviation=None,
                    sensor_id=self.presenter.persistence.sensor_catalog(c, prefix)
                    if self.presenter.persistence.sensor_catalog
                    else None,
                    equipment=self.presenter.sensors.equipment_of(c, prefix),
                )
                for c in dict.fromkeys(numeric + text)
            ]
            records = self.presenter.store.observations(
                boiler.key,
                (boiler.tpp["name"], boiler.unit["name"], boiler.unit.get("description")),
                at,
                digest(["regressor_unavailable", boiler.key]),
                frame_identity(frame, at),
                parameters,
                details=dict(
                    method="unavailable",
                    status="no_estimate",
                    reason="Регрессор недоступен",
                    metadata=dict(inference_available=False),
                ),
            )
            return {
                "status": "ok",
                "reason": "Коэффициенты недоступного регрессора — NULL; риск хранится отдельно",
                "classifierCalculationId": risk.get("_calculation_id"),
                "sensors": len(records),
            }
        except (DatabaseUnavailable, DataUnavailable) as exc:
            return {"status": "unavailable", "reason": str(exc)}

    @staticmethod
    def preview_storage():
        return {"status": "preview", "reason": "Проверка моделей. Оценки рассчитаны без записи в БД."}

    def compute_dashboard_snapshot(self, at, boiler, *, allow_inference=True):
        """Calculate one boiler, independently of any fleet or HTTP request."""
        try:
            moment, _ = telemetry_moment(boiler.service.hourly_path, at)
            repair = self.presenter.repairs.lookup(boiler.tpp, boiler.unit, moment)
        except (DataUnavailable, OSError, ValueError):
            moment, repair = at, {}
        if assessment_paused(repair):
            bundle = self.paused_bundle(boiler, moment, repair)
        else:
            if not allow_inference:
                raise ValueError("Режим изменился; расчёт будет выполнен через общую очередь")
            bundle = None
        try:
            if bundle is None:
                bundle = service_call(self.get_bundle, moment, boiler, apply_reviews=False)
        except HTTPException as exc:
            if (
                exc.status_code != 503
                or (
                    not isinstance(exc.__cause__, HistoricalModelUnavailable)
                    and not boiler.classifier
                )
                or configured_data_source() != "hourly"
            ):
                raise
            risk = self.assess_risk(boiler, at)
            try:
                state_at = boiler.service.clamp(at)
                data_range = boiler.service.data_range()
                repair = self.presenter.repairs.lookup(boiler.tpp, boiler.unit, state_at)
            except DataUnavailable:
                state_at = at
                data_range = None
                repair = {}
            empty = empty_unit(boiler.unit, str(exc.detail))
            empty.update(repair)
            warning = classifier_alert(risk)
            warnings = [warning] if warning else []
            empty["activeAlerts"] = len(warnings)
            overview = {
                **empty,
                "equipmentName": boiler.unit["name"],
                "tppId": boiler.tpp["id"],
                "tppName": boiler.tpp["name"],
                "kaId": boiler.unit["id"],
                "asOf": state_at.isoformat() if state_at is not None else risk.get("asOf"),
                "dataRange": data_range,
                "classifier": risk,
                "observationHours": 0,
                "model": {"title": "Регрессор недоступен"},
                "modelAccuracy": boiler.unit.get("modelAccuracy"),
                "modelAccuracyMetric": boiler.unit.get("modelAccuracyMetric", "precision"),
            }
            overview["storage"] = self.persist_without_regressor(boiler, state_at, risk)
            if not isinstance(exc.__cause__, HistoricalModelUnavailable):
                overview["storage"]["retry"] = str(exc.detail)
            return dict(
                overview=overview,
                kpis=[],
                alerts=warnings,
                parameters={},
                classifier=risk,
                storage=overview["storage"],
                summary={"classifier": risk, "healthScore": None, "alertsTotal": len(warnings)},
                unit={**empty, "classifier": risk},
            )
        if self.recompute:
            # observations() also writes detector output, independently of the snapshot cache.
            annotated = {"parameters": {}, "storage": self.preview_storage()}
            review_key = None
        else:
            annotated = self.presenter.persistence.annotate(bundle, boiler, apply_reviews=False)
            review_key = self.presenter.persistence.detector_key(bundle, boiler)
        payload = {
            "overview": overview_of(bundle),
            "kpis": bundle["kpis"],
            "alerts": bundle["alerts"],
            "parameters": {
                name: dict(p, observations=annotated["parameters"].get(name, {}).get("observations", []))
                for name, p in bundle["parameters"].items()
            },
            "summary": bundle["summary"],
            "unit": unit_card(bundle),
            "classifier": bundle.get("classifier"),
            "assessment": bundle.get("classifier"),
            "storage": annotated["storage"],
            "_review_model_key": review_key,
            "_parameter_order": list(bundle["parameters"]),
            "_boiler_key": list(boiler.key),
            "_telemetry_state": technical_state(bundle["ev"]),
        }
        payload["overview"] = dict(payload["overview"], storage=payload["storage"])
        return payload

    def new_snapshot_cache(self):
        return DashboardSnapshotCache(
            self.presenter.store,
            presentation_files=[] if self.database_catalog else [self.mapping_path],
            operating_state=lambda b, at: self.presenter.repairs.lookup(b.tpp, b.unit, at),
            hourly_renderer=self.presenter.render_hourly_dashboard
            if hasattr(self.presenter.store, "dashboard_hour")
            else None,
            operating_revision=lambda: (
                file_version(self.presenter.repairs.path)
                if self.presenter.repairs.path and self.presenter.repairs.path.exists()
                else getattr(self.presenter.repairs, "version", None),
                self.presenter.repairs.shift_hours,
                self.presenter.repairs.max_age_hours,
                self.presenter.repairs.timezone,
                self.presenter.repairs.allow_single_station,
            ),
        )

    def dashboard_snapshot(self, at, boiler):
        cache = self.cache if self.cache.store is self.presenter.store else self.new_snapshot_cache()

        def calculate(moment):
            if self.database_catalog:
                with self.residents.using(boiler.service):
                    return self.compute_dashboard_snapshot(moment, boiler)
            return self.compute_dashboard_snapshot(moment, boiler)

        if self.recompute:
            result = calculate(at)
            result["cacheSource"] = "computed"
            # The series endpoint checks repair intervals and model boundaries for the whole week.
            result["summary"] = dict(result["summary"], healthHistoryPending=True)
            return result
        result = cache.get(at, boiler, calculate)
        return (
            self.refresh_snapshot_risk(result, boiler)
            if (
                result.get("cacheSource") in ("postgresql", "memory")
                and result.get("_risk_revision")
                != cache.risk_revision(boiler, pd.Timestamp(result["overview"]["asOf"]))
            )
            else result
        )

    def refresh_snapshot_risk(self, snapshot, boiler):
        """Risk has its own persistent cache and must not invalidate a detector."""
        result = dict(
            snapshot,
            parameters={name: dict(p) for name, p in snapshot.get("parameters", {}).items()},
            overview=dict(snapshot["overview"]),
            summary=dict(snapshot["summary"]),
            unit=dict(snapshot["unit"]),
        )
        at = pd.Timestamp(result["overview"]["asOf"])
        repair = self.presenter.repairs.lookup(boiler.tpp, boiler.unit, at)
        risk = (
            {
                **classifier_unavailable(
                    "Оценка не выполняется: " + repair["operatingStateLabel"], "not_applicable"
                ),
                "kind": "classifier",
            }
            if assessment_paused(repair)
            else self.assess_risk(boiler, at)
        )
        result.update(classifier=risk, assessment=risk)
        for key in ("overview", "summary", "unit"):
            result[key].update(classifier=risk, assessment=risk)
        alerts = [a for a in snapshot.get("alerts", []) if a.get("kind") != "classifier"]
        warning = classifier_alert(risk)
        if warning:
            alerts.append(warning)
        result["alerts"] = alerts
        result["summary"]["alertsTotal"] = len(alerts)
        result["unit"]["activeAlerts"] = len(alerts)
        # The classifier owns its calculation. A new risk result must not duplicate
        # existing sensor observations or change IDs referenced by expert decisions.
        result["_risk_revision"] = self.cache.risk_revision(boiler, at)
        if result.get("_hourly_calculation") and risk.get("status") not in ("error", "unavailable"):
            try:
                self.presenter.store.tag_hourly_classifier(
                    result["_hourly_calculation"], risk, result["_risk_revision"]
                )
            except DatabaseUnavailable:
                pass
        return result

    def restore_dashboard_snapshot(self, at, boiler):
        """Read a complete saved snapshot; a cache miss never starts native inference."""
        if self.recompute:
            return None
        cache = self.cache if self.cache.store is self.presenter.store else self.new_snapshot_cache()
        try:
            moment, _ = telemetry_moment(boiler.service.hourly_path, at)
            repair = self.presenter.repairs.lookup(boiler.tpp, boiler.unit, moment)
            # A repair without saved data can still show its raw parameters immediately.
            compute = None
            if assessment_paused(repair):

                def compute(hour):
                    return self.compute_dashboard_snapshot(hour, boiler, allow_inference=False)

            cached = cache.get(moment, boiler, compute, only_ready=True)
        except (OSError, ValueError, RuntimeError, AttributeError, DataUnavailable):
            return None
        # A failed classifier already scheduled for retry must not block a valid saved KTS.
        if cached and cached.get("_waiting_retry") and (cached.get("classifier") or {}).get("status") == "error":
            return cached
        if cached is not None and cached.get("_risk_revision") == cache.risk_revision(boiler, moment):
            return cached
        return None

    def forget_live_bundles(self, service):
        with self._bundle_lock:
            for key, bundle in list(self._bundles.items()):
                if bundle.get("service") is service:
                    del self._bundles[key]

    def backfill_recipe(self, boiler):
        service = boiler.service
        return digest(
            [
                method(service),
                service._model_stamp(include_scheduled=False),
                self.cache.risk_identity(boiler, base_only=True),
                service.view_name,
                service.history_h,
                service.window_h,
                service.model_unit,
                service.health_good,
                service.health_zero,
                service.levels,
            ]
        )
