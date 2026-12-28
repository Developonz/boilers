"""FastAPI routes for dashboard navigation, calculations and sensor inspection."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from starlette.concurrency import run_in_threadpool

from shared.auth import require_authentication
from ml_service.jobs.queue import Calculation
from ml_service.regression.operating_policy import assessment_paused
from ml_service.regression.service import regressor_settings
from ml_service.regression.types import DataUnavailable
from ml_service.risk.classifier import unavailable as classifier_unavailable
from shared.storage.database import DatabaseUnavailable
from shared.telemetry.access import telemetry_moment
from shared.telemetry.postgres_source import PostgresTelemetry

from .details import render_data
from .health_history import (
    calculate_health_series,
    chart_points,
    missing_health_hours,
    paused_health_hours,
    saved_health,
)
from .http import parse_at, service_call
from .signals import categorize_column
from .views import public_dashboard_payload


def monitoring_router(runtime):
    router = APIRouter()

    @router.get("/api/health")
    async def health_check(
        tpp_id: Optional[str] = Query(None),
        ka_id: Optional[str] = Query(None),
        deep: bool = Query(False, description="Проверить данные и выполнить расчёт модели"),
    ):
        """Docker checks process liveness; explicit deep checks also evaluate a model."""
        if not deep and not (tpp_id or ka_id):
            return {
                "status": "healthy",
                "timestamp": datetime.now().isoformat(),
                "source": "hourly",
                "boilers": len(runtime.fleet.boilers),
                "mlRecompute": runtime.settings.recompute,
            }
        try:
            boiler = runtime.check_selection(tpp_id, ka_id)
            return await runtime.run_diagnostic("health-check", boiler, runtime.deep_health_check)
        except HTTPException as exc:
            return {
                "status": "degraded",
                "error": str(exc.detail),
                "timestamp": datetime.now().isoformat(),
            }

    @router.get("/api/config", dependencies=[Depends(require_authentication)])
    async def get_config(tpp_id: Optional[str] = Query(None), ka_id: Optional[str] = Query(None)):
        """Конфигурация выбранного котла."""
        return await runtime.run_diagnostic(
            "boiler-config", runtime.check_selection(tpp_id, ka_id), runtime.render_config
        )

    @router.get("/api/data-range", dependencies=[Depends(require_authentication)])
    def get_data_range(
        tpp_id: Optional[str] = Query(None), ka_id: Optional[str] = Query(None), at: Optional[str] = None
    ):
        """Date navigation needs only timestamps, independently of models and their queue."""
        boiler = runtime.check_selection(tpp_id, ka_id)
        try:
            moment, data_range = telemetry_moment(boiler.service.hourly_path, parse_at(at))
        except (DataUnavailable, DatabaseUnavailable, OSError, ValueError, KeyError) as exc:
            raise HTTPException(503, "Не удалось прочитать даты исходных данных") from exc
        repair = runtime.presenter.repairs.lookup(boiler.tpp, boiler.unit, moment)
        paused = assessment_paused(repair)
        return dict(
            tppId=boiler.tpp["id"],
            kaId=boiler.unit["id"],
            dataRange=data_range,
            asOf=moment.isoformat(),
            equipmentName=boiler.unit["name"],
            tppName=boiler.tpp["name"],
            assessmentPaused=paused,
            **repair,
            classifier=(
                {
                    **classifier_unavailable(
                        "Оценка не выполняется: " + repair["operatingStateLabel"], "not_applicable"
                    ),
                    "kind": "classifier",
                }
                if paused
                else None
            ),
        )

    @router.get("/api/model", dependencies=[Depends(require_authentication)])
    async def get_model(tpp_id: Optional[str] = Query(None), ka_id: Optional[str] = Query(None)):
        """Модель: метод, вид, порог, условия, состояния механизмов, роли датчиков."""
        return await runtime.run_diagnostic(
            "boiler-model", runtime.check_selection(tpp_id, ka_id), runtime.render_model
        )

    @router.get("/api/tpps", dependencies=[Depends(require_authentication)])
    def get_tpps():
        return {"tpps": runtime.get_tpp_list()}

    @router.get("/api/fleet-overview", dependencies=[Depends(require_authentication)])
    async def get_fleet_overview(
        at: Optional[str] = Query(None, description="Момент ISO; пусто — конец файла"),
        progressive: bool = False,
        tpp_id: Optional[str] = None,
        ka_id: Optional[str] = None,
        run_id: Optional[str] = None,
        refresh: bool = False,
    ):
        moment = parse_at(at)
        if not progressive:
            return await runtime.build_fleet_overview(moment)
        primary = runtime.check_selection(tpp_id, ka_id)
        run, _ = await runtime.request_fleet(
            moment, primary, run_id=run_id, refresh=refresh, refresh_all=refresh, interactive=False
        )
        return await run_in_threadpool(runtime.fleet_response, run)

    @router.get("/api/tpps/{tpp_id}/kas", dependencies=[Depends(require_authentication)])
    def get_tpp_kas(tpp_id: str):
        if tpp_id not in {b.tpp["id"] for b in runtime.fleet.boilers}:
            raise HTTPException(status_code=404, detail="ТЭЦ не найдена")
        return {"tppId": tpp_id, "kas": runtime.get_ka_list(tpp_id)}

    @router.get("/api/calculations/{identifier}", dependencies=[Depends(require_authentication)])
    def calculation_status(identifier: str, fleet_id: Optional[str] = None):
        job = runtime.calculations.queue.find(identifier)
        if job is None:
            raise HTTPException(410, "Расчёт больше не хранится: обновите данные котла")
        return runtime.calculation_response(job, fleet_id)

    @router.get("/api/dashboard", dependencies=[Depends(require_authentication)])
    async def get_dashboard_data(
        tpp_id: Optional[str] = Query(None),
        ka_id: Optional[str] = Query(None),
        at: Optional[str] = Query(None),
        progressive: bool = False,
        include_fleet: bool = True,
        refresh: bool = False,
        client_id: Optional[str] = Query(None, max_length=80),
        focus_seq: int = Query(0, ge=0),
    ):
        boiler = runtime.check_selection(tpp_id, ka_id)
        moment = parse_at(at)
        if not progressive:
            payload = await runtime.dashboard_payload_async(moment, boiler)
            runtime.worker.prioritize_history(boiler, payload.get("overview", {}).get("asOf"))
            return await run_in_threadpool(public_dashboard_payload, payload)
        options = dict(
            refresh=refresh,
            client_id=client_id,
            focus_seq=focus_seq,
            on_focus=runtime.worker.prioritize_history,
        )
        if include_fleet:
            run, job = await runtime.request_fleet(moment, boiler, **options)
            return await run_in_threadpool(runtime.calculation_response, job, run.id)
        job = await run_in_threadpool(runtime.calculations.focus, moment, boiler, **options)
        return await run_in_threadpool(runtime.calculation_response, job)

    @router.get("/api/health-series", dependencies=[Depends(require_authentication)])
    def get_health_series(tpp_id: str, ka_id: str, at: str):
        boiler = runtime.check_selection(tpp_id, ka_id)
        path = boiler.service.hourly_path
        source = path if isinstance(path, PostgresTelemetry) else None
        requested_at = parse_at(at)
        try:
            moment, data_range = service_call(telemetry_moment, path, requested_at)
        except (DatabaseUnavailable, OSError, ValueError, KeyError) as exc:
            raise HTTPException(503, "Не удалось прочитать даты истории оценки") from exc
        start = max(pd.Timestamp(data_range["minAsOf"]), moment - pd.Timedelta(hours=167))
        hours = pd.date_range(start, moment, freq="h")
        store = runtime.presenter.store
        settings = regressor_settings(boiler.service)

        def history_window():
            paused = paused_health_hours(runtime.presenter.repairs, boiler, hours)
            saved = {}
            if store.enabled and not runtime.settings.recompute:
                try:
                    saved = saved_health(store, boiler.key, moment, settings, source)
                except DatabaseUnavailable:
                    pass
            try:
                pending = missing_health_hours(hours, saved, paused, source)
            except DatabaseUnavailable as exc:
                raise HTTPException(503, "Не удалось прочитать часы истории оценки") from exc
            return saved, paused, pending

        saved, paused, pending = history_window()
        if not pending:
            return {"healthSeries": chart_points(hours, saved, paused)}

        def calculate():
            # Backfill for the same boiler may have finished while this request was queued.
            saved, paused, pending = history_window()
            if not pending:
                return {"healthSeries": chart_points(hours, saved, paused)}
            with runtime.inference_resident(boiler):
                points = service_call(
                    calculate_health_series,
                    boiler.service,
                    hours,
                    saved,
                    paused,
                    pending,
                )
            return {"healthSeries": points}

        cache = (
            runtime.snapshots.cache
            if runtime.snapshots.cache.store is runtime.presenter.store
            else runtime.snapshots.new_snapshot_cache()
        )
        job = runtime.calculations.queue.request(
            ("health-series", *boiler.key, moment.isoformat()),
            boiler.key,
            calculate,
            revision=cache.revision(moment, boiler, include_risk=False),
            foreground=False,
            priority=True,
            visible=True,
        )
        return runtime.calculation_response(job)

    @router.get("/api/parameters", dependencies=[Depends(require_authentication)])
    async def get_parameters(
        tpp_id: Optional[str] = Query(None),
        ka_id: Optional[str] = Query(None),
        at: Optional[str] = Query(None),
    ):
        boiler = runtime.check_selection(tpp_id, ka_id)
        payload = await runtime.dashboard_payload_async(parse_at(at), boiler)
        return dict(
            parameters=payload["parameters"],
            states=payload["summary"].get("states", []),
            equipment=payload["overview"].get("equipmentName"),
            lastUpdate=payload["overview"].get("asOf"),
            totalRecords=payload["overview"].get("observationHours", 0),
        )

    @router.get("/api/parameter/{param_name:path}", dependencies=[Depends(require_authentication)])
    async def get_parameter_api(
        param_name: str,
        tpp_id: Optional[str] = Query(None),
        ka_id: Optional[str] = Query(None),
        at: Optional[str] = Query(None),
    ):
        boiler = runtime.check_selection(tpp_id, ka_id)
        payload = await runtime.dashboard_payload_async(parse_at(at), boiler)
        result = await run_in_threadpool(
            runtime.details.render_parameter, boiler, payload, param_name, defer_inference=True
        )
        return await runtime.wait_for_auxiliary_job(result) if isinstance(result, Calculation) else result

    @router.get("/api/columns", dependencies=[Depends(require_authentication)])
    async def get_columns(
        tpp_id: Optional[str] = Query(None),
        ka_id: Optional[str] = Query(None),
        at: Optional[str] = Query(None),
    ):
        boiler = runtime.check_selection(tpp_id, ka_id)
        payload = await runtime.dashboard_payload_async(parse_at(at), boiler)
        parameters = {p["column"]: p for p in payload["parameters"].values()}
        columns = []
        for col in payload.get("_window_columns", parameters):
            param = parameters.get(col, {})
            columns.append(
                dict(
                    name=col,
                    type="numeric" if param.get("type") == "numeric" else "state",
                    displayName=param.get("name", col),
                    category=param.get("category", categorize_column(col)),
                    unit=param.get("unit", ""),
                    hasData=bool(param.get("_count", param.get("count"))),
                    modelRole=(param.get("model") or {}).get("role"),
                )
            )
        return dict(columns=columns, equipment=payload["overview"].get("equipmentName"), total=len(columns))

    @router.get("/api/data", dependencies=[Depends(require_authentication)])
    async def get_data(
        tpp_id: Optional[str] = Query(None),
        ka_id: Optional[str] = Query(None),
        at: Optional[str] = Query(None),
        columns: Optional[str] = None,
        limit: int = Query(100, ge=1, le=5000),
        offset: int = Query(0, ge=0),
    ):
        """Часовые данные окна показа с постраничной выдачей."""
        boiler = runtime.check_selection(tpp_id, ka_id)
        payload = await runtime.dashboard_payload_async(parse_at(at), boiler)
        return await run_in_threadpool(render_data, boiler, payload, columns, limit, offset)

    return router
