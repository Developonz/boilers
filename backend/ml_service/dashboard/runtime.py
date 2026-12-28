"""Compose dependencies and manage the lifecycle of the monitoring application."""

from __future__ import annotations

import asyncio
import logging
import math
import os
from concurrent.futures import Future
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from shared.auth import KeycloakClient
from ml_service.jobs.backfill import HistoricalHours
from ml_service.jobs.history_batch import HistoricalBatch
from ml_service.jobs.observation_worker import ObservationWorker
from ml_service.jobs.queue import DashboardCalculations
from ml_service.jobs.resident_models import HistoryResidents
from ml_service.regression.types import DataUnavailable
from ml_service.risk.persistence import ClassifierCache
from shared.storage.database import PostgresStore
from shared.telemetry.access import telemetry_moment
from shared.telemetry.importer import TelemetryImportWorker
from shared.telemetry.postgres_source import PostgresTelemetry
from shared.telemetry.repair_states import RepairSnapshots
from shared.telemetry.sensor_ids import SensorIds

from .details import ParameterDetails
from .equipment import EquipmentMapping
from .fleet import FleetOverview
from .fleet_registry import load_fleet
from .http import await_shared, json_response, service_call, wait_for_job
from .persistence import DashboardPersistence
from .presentation import DashboardPresenter
from .settings import DashboardSettings, legacy_fleet_defaults
from .signals import CATEGORY_LABELS, RISK_TITLES, fnum
from .snapshots import SnapshotService
from .views import model_brief, public_dashboard_payload, technical_state


class DashboardRuntime:
    def __init__(self, settings, store, fleet, repairs, persistence, equipment):
        self.settings = settings
        self.fleet = fleet
        self.presenter = DashboardPresenter(store, repairs, persistence, equipment)
        self.fleet_overview = FleetOverview(fleet, self.presenter)
        residents = HistoryResidents(settings.bulk_workers)
        self.snapshots = SnapshotService(
            fleet, self.presenter, settings.database_catalog, settings.mapping_path, residents,
            recompute=settings.recompute,
        )
        residents.on_release = self.snapshots.forget_live_bundles
        self.calculations = DashboardCalculations(
            fleet,
            self.snapshots.dashboard_snapshot,
            revision=self.snapshots.cache.revision,
            restore=None if settings.recompute else self.snapshots.restore_dashboard_snapshot,
            resolve_hour=resolve_queue_hour,
        )
        self.history = HistoricalBatch(
            store,
            self.snapshots.cache,
            self.repair_at,
            technical_state,
            model_brief,
            residents=residents,
            repair_hours=self.repair_hours,
        )
        self.worker = ObservationWorker(
            store,
            fleet,
            self.calculations.automatic_hour,
            operating_state=self.repair_at,
            backlog=HistoricalHours(store, repairs) if settings.database_catalog and not settings.recompute else None,
            recipe=self.snapshots.backfill_recipe,
            calculate_batch=self.calculate_history_block if settings.bulk_history else None,
            can_schedule=self.calculations.queue.has_background_slot,
            parallelism=max(1, min(self.calculations.queue.workers - 1, store.settings.pool_size - 2)),
        )
        self.details = ParameterDetails(self)

    @classmethod
    def from_environment(cls, base_dir):
        store = PostgresStore()
        settings = DashboardSettings.from_environment(base_dir, store)
        fleet = load_fleet(
            base_dir,
            settings.fleet_config,
            {} if settings.database_catalog else legacy_fleet_defaults(settings),
            settings.service_defaults,
            store=store,
        )
        station = os.getenv("KHD_REPAIRS_STATION", "").strip() if os.getenv("KHD_REPAIRS_TABLE", "").strip() else ""
        if os.getenv("KHD_REPAIRS_TABLE", "").strip() and not station:
            raise ValueError("Укажите KHD_REPAIRS_STATION при загрузке заявок из КХД")
        repairs = RepairSnapshots(
            base_dir,
            "" if station else settings.repair_file,
            store=store if station else None, station=station,
            shift_hours=settings.repair_shift,
            max_age_hours=settings.repair_max_age,
            timezone=settings.timezone,
            allow_single_station=not station and len(fleet.stations()) == 1,
        )
        persistence = DashboardPersistence(
            store, None if settings.database_catalog else SensorIds(settings.mapping_path)
        )
        equipment = EquipmentMapping(None if settings.database_catalog else settings.mapping_path)
        for boiler in fleet.boilers:
            for head in getattr(boiler.classifier, "heads", []):
                head.persistence = None if settings.recompute else ClassifierCache(store, boiler.key)
        return cls(settings, store, fleet, repairs, persistence, equipment)

    def repair_at(self, boiler, at):
        return self.presenter.repairs.lookup(boiler.tpp, boiler.unit, at)

    def repair_hours(self, boiler, hours):
        return self.presenter.repairs.lookup_many(boiler.tpp, boiler.unit, hours)

    @asynccontextmanager
    async def dashboard_lifespan(self, application):
        importer = TelemetryImportWorker.from_env(
            self.presenter.store, self.settings.base_dir, self.settings.mapping_path
        )
        async with KeycloakClient().session() as keycloak:
            application.state.keycloak = keycloak
            try:
                async with self.inference_lifespan(importer):
                    yield
            finally:
                del application.state.keycloak

    @asynccontextmanager
    async def inference_lifespan(self, importer=None):
        if self.settings.recompute:
            logging.getLogger("uvicorn.error").info(
                "ML_RECOMPUTE=true. Расчёт по запросу без сохранённых оценок и фонового пересчёта"
            )
        else:
            self.worker.start()
        try:
            if importer is not None:
                importer.start()
            yield
        finally:
            self.worker.stop_event.set()
            if importer is not None:
                importer.stop_event.set()
            tasks = [asyncio.to_thread(self.calculations.close, 10), asyncio.to_thread(self.worker.stop)]
            if importer is not None:
                tasks.append(asyncio.to_thread(importer.stop))
            if any(await asyncio.gather(*tasks)):
                logging.getLogger("uvicorn.error").warning("Истекло ожидание завершения фоновых операций")
            await asyncio.to_thread(self.presenter.store.close)

    def get_tpp_list(self) -> List[Dict[str, Any]]:
        return self.fleet.stations()

    def get_ka_list(self, tpp_id: str) -> List[Dict[str, Any]]:
        return [dict(b.unit) for b in self.fleet.boilers if b.tpp["id"] == tpp_id]

    def check_selection(self, tpp_id: Optional[str], ka_id: Optional[str]):
        try:
            return self.fleet.select(tpp_id, ka_id)
        except DataUnavailable as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    async def build_fleet_overview(self, at):
        # Legacy callers still wait for all boilers, using the same persistent jobs.
        run, _ = await self.request_fleet(at, self.fleet.select(), interactive=False)
        await asyncio.gather(*(wait_for_job(job) for job in run.jobs.copy().values()), return_exceptions=True)
        return await run_in_threadpool(self.fleet_overview.progressive_fleet, run)

    def fleet_response(self, run):
        self.calculations.resume_fleet(run)
        return json_response(self.fleet_overview.progressive_fleet(run, retry_deferred=True))

    def deep_health_check(self, boiler):
        bundle = service_call(self.snapshots.get_bundle, None, boiler)
        ev = bundle["ev"]
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "source": "hourly",
            "file": str(boiler.service.hourly_path),
            "asOf": ev.at.isoformat(),
            "rows": int(len(ev.hist)),
            "performance": boiler.service.last_performance.copy(),
            "columns": int(ev.hist.shape[1]),
            "equipment": bundle["prefix"],
            "model": model_brief(bundle["service"], ev.lm),
            "missingSensors": len(ev.missing),
        }

    def render_config(self, boiler):
        service = boiler.service
        try:
            data_range = service.data_range()
        except DataUnavailable:
            data_range = None
        try:
            model = service.model_info()
        except DataUnavailable as exc:
            model = {"error": str(exc)}
        return {
            "equipment": boiler.unit["name"],
            "equipmentType": "Котлоагрегат",
            "categoryLabels": CATEGORY_LABELS,
            "riskTitles": RISK_TITLES,
            "tpps": self.get_tpp_list(),
            "dataSource": "hourly",
            "dataFile": str(service.hourly_path),
            "dataRange": data_range,
            "windowHours": service.window_h,
            "model": model,
            "modelAccuracy": boiler.unit.get("modelAccuracy"),
            "modelAccuracyMetric": boiler.unit.get("modelAccuracyMetric", "precision"),
        }

    @staticmethod
    def render_model(boiler):
        service = boiler.service
        lm = service_call(service.model)
        info = service_call(service.model_info, lm)
        info["sensors"] = [
            {"column": c, "role": r, "usualError": fnum(lm.q.get(c))} for c, r in lm.roles.items()
        ]
        return info

    def dashboard_payload(self, at, boiler):
        return self.presenter.present_dashboard_snapshot(
            self.calculations.foreground_hour(at, boiler), boiler
        )

    async def request_fleet(self, at, boiler, **options):
        run, selected = await run_in_threadpool(self.calculations.begin, at, boiler, wait=False, **options)
        if isinstance(run, Future):
            return self.calculations.join_run(await await_shared(run), boiler, selected)
        return run, selected

    async def wait_for_auxiliary_job(self, job):
        queue = self.calculations.queue
        try:
            return await wait_for_job(job)
        finally:
            if job.future.done():
                queue.discard_background_result(job)
            else:
                job.future.add_done_callback(lambda _: queue.discard_background_result(job))

    def inference_resident(self, boiler):
        if isinstance(boiler.service.hourly_path, PostgresTelemetry):
            return self.history.residents.using(boiler.service)
        return nullcontext()

    async def run_diagnostic(self, name, boiler, render):
        def calculate():
            with self.inference_resident(boiler):
                return render(boiler)

        job = self.calculations.queue.request(
            (name, *boiler.key), boiler.key, calculate, foreground=False, keep=False
        )
        return await self.wait_for_auxiliary_job(job)

    async def dashboard_payload_async(self, at, boiler):
        job = await run_in_threadpool(self.calculations.foreground_job, at, boiler)
        snapshot = await wait_for_job(job)
        return await run_in_threadpool(self.presenter.present_dashboard_snapshot, snapshot, boiler)

    def calculate_history_block(self, boiler, hours, token, *, priority=False):
        return self.calculations.automatic_block(self.history, boiler, hours, token, priority=priority)

    def calculation_response(self, job, fleet_id=None):
        progress = dict(job.progress(), fleetId=fleet_id)
        if progress["status"] in {"queued", "running"}:
            return JSONResponse(
                status_code=202,
                content={"calculation": progress},
                headers={
                    "Retry-After": str(math.ceil(progress["pollAfterMs"] / 1000)),
                    "Cache-Control": "no-store",
                },
            )
        if progress["status"] == "cancelled":
            raise HTTPException(410, "Расчёт отменён: выберите котёл повторно")
        payload = job.future.result()
        if payload.get("_boiler_key"):
            payload = self.presenter.present_dashboard_snapshot(
                payload, self.fleet.select(*payload["_boiler_key"])
            )
        return json_response(dict(public_dashboard_payload(payload), calculation=progress))


def resolve_queue_hour(at, boiler):
    try:
        return telemetry_moment(boiler.service.hourly_path, at)[0]
    except (OSError, ValueError, RuntimeError, KeyError, AttributeError):
        return at
