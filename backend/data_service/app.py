"""Ingest hourly data and serve typed, time-aligned model input."""

import logging
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import replace
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel
from shared.storage.database import DatabaseSettings, DatabaseUnavailable, PostgresStore
from shared.telemetry.importer import TelemetryImportWorker
from shared.telemetry.kos_source import kos_enabled
from shared.telemetry.postgres_source import PostgresTelemetry

from data_service.kos_import import kos_loop
from data_service.repair_import import repair_loop
from data_service.warehouse import WarehouseSettings, warehouse_enabled, warehouse_loop

ROOT = Path(__file__).resolve().parents[2]


@asynccontextmanager
async def lifespan(app):
    settings = replace(
        DatabaseSettings.from_env(),
        manage_schema=os.getenv("DATA_INIT_SCHEMA", "true").lower() in {"1", "true"},
    )
    enabled = warehouse_enabled()
    app.state.warehouse = {"state": "starting" if enabled else "disabled"}
    store = PostgresStore(settings)
    stop = threading.Event()
    threads = []
    table = os.getenv("KHD_REPAIRS_TABLE", "").strip()
    reason = "KHD_ENABLED=false" if not enabled else "KHD_REPAIRS_TABLE не задан"
    if enabled:
        app.state.warehouse["repairs"] = {"state": "disabled", "reason": reason}
    if not enabled or not table:
        logging.getLogger("uvicorn.error.repairs").warning("КХД: заявки отключены. %s", reason)
    importer = None
    warehouse = None
    app.state.diagnostics = None
    try:
        store.initialize()
        app.state.store = store
        importer = TelemetryImportWorker.from_env(
            store, ROOT, ROOT / "data" / "Связи_элементов_OPC_mapping.csv"
        )
        if enabled:
            if importer is not None:
                raise ValueError("KHD_ENABLED и TELEMETRY_IMPORT_ENABLED не включаются одновременно")
            warehouse = WarehouseSettings.from_env(settings.timezone)
            thread = threading.Thread(
                target=warehouse_loop, args=(store, warehouse, stop, app.state.warehouse),
                name="warehouse-import", daemon=True,
            )
            threads.append(thread)
            if kos_enabled() and os.getenv("KHD_KOS_TABLE", "").strip():
                kos_status = {"state": "starting"}
                app.state.warehouse["kos"] = kos_status
                threads.append(threading.Thread(
                    target=kos_loop, args=(store, warehouse, stop, kos_status),
                    name="kos-import", daemon=True,
                ))
            if table:
                status = app.state.warehouse["repairs"]
                status.clear()
                status.update(state="starting")
                logging.getLogger("uvicorn.error.repairs").info("КХД: заявки, запуск чтения %s", table)
                threads.append(threading.Thread(
                    target=repair_loop, args=(store, warehouse, table, stop, status),
                    name="repair-import", daemon=True,
                ))
            for worker in threads:
                worker.start()
        elif importer is not None:
            importer.start()
        book = os.getenv("DIAGNOSTIC_BOOK")
        if book:
            try:
                from data_service.diagnostic_service import Diagnostics
                service = Diagnostics(store, book)
                app.state.diagnostics = service
                worker = threading.Thread(target=service.worker, args=(warehouse, stop),
                                          name="diagnostics", daemon=True)
                threads.append(worker)
                worker.start()
            except Exception:
                logging.getLogger("uvicorn.error").exception("Диагностика КА: проверьте справочник")
        yield
    finally:
        stop.set()
        for worker in threads:
            worker.join(8)
        if importer is not None:
            importer.stop()
        if not any(worker.is_alive() for worker in threads) and not (importer and importer.thread.is_alive()):
            store.close()


app = FastAPI(lifespan=lifespan)


@app.get("/diagnostics")
def diagnostics(tpp_id: str, ka_id: str, at: str, request: Request):
    service = request.app.state.diagnostics
    if service is None:
        raise HTTPException(503, "Справочник диагностики не загружен")
    try:
        return service.read(tpp_id, ka_id, at)
    except ValueError as error:
        raise HTTPException(422, "Проверьте час и доступность телеметрии") from error
    except (DatabaseUnavailable, RuntimeError) as error:
        raise HTTPException(503, "Телеметрия обновляется или недоступна") from error


class Projection(BaseModel):
    columns: list[str] | None = None
    start: str | None = None
    end: str | None = None


@app.get("/health")
def health(request: Request):
    try:
        with request.app.state.store.connection() as connection:
            connection.execute("SELECT 1")
    except DatabaseUnavailable as error:
        raise HTTPException(503, "Telemetry database is unavailable") from error
    return {"status": "healthy", "warehouse": request.app.state.warehouse.copy()}


@app.post("/telemetry/{boiler_id}")
def read_frame(boiler_id: int, projection: Projection, request: Request):
    source = PostgresTelemetry(request.app.state.store, boiler_id, {})
    try:
        frame = source.read_local(projection.columns, start=projection.start, end=projection.end)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except DatabaseUnavailable as error:
        raise HTTPException(503, "Telemetry database is unavailable") from error
    stream = BytesIO()
    frame.to_parquet(stream, index=False)
    return Response(stream.getvalue(), media_type="application/vnd.apache.parquet")
