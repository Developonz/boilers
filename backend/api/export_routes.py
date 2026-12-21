"""Read-only CSV exports of catalogues and model results."""

import csv
import io
from datetime import datetime
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse, StreamingResponse
from psycopg import sql

from shared.storage.database import DatabaseUnavailable

# Table names and columns are an API contract. A request never supplies SQL.
EXPORTS = {
    "stations": ("id, external_id, name", "id", "catalog"),
    "boilers": ("id, station_id, external_id, name, description", "id", "catalog"),
    "sensors": (
        "id, boiler_id, kod_itemopc, name, unit, signal_type, source_column",
        "id", "catalog",
    ),
    "equipment": ("id, boiler_id, external_id AS equipment_code, name", "id", "catalog"),
    "sensor_equipment": ("r.id, r.sensor_id, r.equipment_id", "r.id", "catalog"),
    "model_packages": ("id, kind, path", "id", "catalog"),
    "boiler_model_assignments": (
        "boiler_id, package_kind, position, package_id",
        "boiler_id, package_kind, position", "catalog",
    ),
    "model_versions": ("id, kind, method, artifact_hash, available_at", "id", "catalog"),
    "calculations": (
        "r.id, r.boiler_id, r.model_version_id, r.timestamp, r.status, r.reason",
        "r.timestamp, r.id", "hourly",
    ),
    "regressor_results": (
        "r.calculation_id, r.score, r.threshold, r.health_coefficient, r.is_anomaly::text AS is_anomaly",
        "r.calculation_id", "hourly",
    ),
    "classifier_results": (
        "r.calculation_id, r.probability, r.threshold, r.threshold_rule, "
        "r.risk::text AS risk, r.confirmed::text AS confirmed",
        "r.calculation_id", "hourly",
    ),
    "sensor_observations": (
        "r.id, r.calculation_id, r.sensor_id, r.sensor_deviation, "
        "r.expected, r.norm_low, r.norm_high, r.contribution", "r.id", "hourly",
    ),
    "sensor_model_details": (
        "r.observation_id, r.expected, r.norm_low, r.norm_high, r.contribution",
        "r.observation_id", "hourly",
    ),
}
ARCHIVE_EXPORTS = tuple(name for name in EXPORTS if name != "sensor_model_details")


def export_query(table, start=None, end=None):
    fields, order, kind = EXPORTS[table]
    query = sql.SQL("SELECT {} FROM {} r").format(sql.SQL(fields), sql.Identifier(table))
    conditions, values = [], []
    if table == "sensors":
        conditions.append(sql.SQL("r.kod_itemopc IS NOT NULL"))
    elif table in {"sensor_equipment", "sensor_observations", "sensor_model_details"}:
        if table == "sensor_model_details":
            query += sql.SQL(" JOIN sensor_observations o ON o.id=r.observation_id"
                             " JOIN sensors s ON s.id=o.sensor_id")
        else:
            query += sql.SQL(" JOIN sensors s ON s.id=r.sensor_id")
        conditions.append(sql.SQL("s.kod_itemopc IS NOT NULL"))

    bounded = start is not None or end is not None
    if bounded and kind == "catalog":
        raise ValueError("Период задаётся только для почасовых расчётов")
    if table == "regressor_results" or (bounded and table != "calculations"):
        calculation = "o.calculation_id" if table == "sensor_model_details" else "r.calculation_id"
        query += sql.SQL(" JOIN calculations c ON c.id={}").format(sql.SQL(calculation))
    if table == "regressor_results":
        conditions.append(sql.SQL("c.status = 'ok' AND r.score IS NOT NULL AND r.threshold IS NOT NULL"))
    if bounded:
        stamp = "r.timestamp" if table == "calculations" else "c.timestamp"
        if start is not None:
            conditions.append(sql.SQL(stamp + " >= %s"))
            values.append(start)
        if end is not None:
            conditions.append(sql.SQL(stamp + " < %s"))
            values.append(end)
    if conditions:
        query += sql.SQL(" WHERE ") + sql.SQL(" AND ").join(conditions)
    query += sql.SQL(" ORDER BY ") + sql.SQL(order)
    return sql.SQL("COPY ({}) TO STDOUT WITH (FORMAT CSV, HEADER TRUE)").format(query), values


def copy_chunks(conn, statement, values):
    with conn.cursor().copy(statement, values) as copy:
        buffer = bytearray()
        for block in copy:
            buffer.extend(block)
            if len(buffer) >= 65_536:
                yield bytes(buffer)
                buffer.clear()
        if buffer:
            yield bytes(buffer)


def csv_chunks(store, statement, values):
    with store.connection() as conn:
        yield from copy_chunks(conn, statement, values)


class ZipStream:
    """Unseekable ZIP destination. The response drains it after each CSV chunk."""

    def __init__(self):
        self.buffer = bytearray()

    def write(self, data):
        self.buffer.extend(data)
        return len(data)

    def flush(self):
        pass

    def drain(self):
        if self.buffer:
            data = bytes(self.buffer)
            self.buffer.clear()
            yield data


def archive_chunks(store, start, end):
    stream = ZipStream()
    with store.connection() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for name in ARCHIVE_EXPORTS:
                _, _, kind = EXPORTS[name]
                bounds = (start, end) if kind == "hourly" else ()
                statement, values = export_query(name, *bounds)
                with archive.open(f"{name}.csv", "w", force_zip64=True) as member:
                    for data in copy_chunks(conn, statement, values):
                        member.write(data)
                        yield from stream.drain()
                yield from stream.drain()
    yield from stream.drain()


def export_bounds(store, start, end):
    bounds = tuple(store.timestamp(datetime.fromisoformat(value)) if value else None
                   for value in (start, end))
    left, right = bounds
    if left is not None and right is not None and left >= right:
        raise ValueError("Начало периода должно быть раньше конца")
    return bounds


def ensure_database(store):
    try:
        store.initialize()
    except DatabaseUnavailable as error:
        raise HTTPException(503, str(error)) from error


def export_router(store, authenticate):
    router = APIRouter(prefix="/api/export", dependencies=[Depends(authenticate)])
    no_store = {"Cache-Control": "private, no-store"}

    @router.get("")
    def list_tables(download_all: bool = Query(False, alias="all"),
                    start: str | None = Query(None, alias="from"),
                    end: str | None = Query(None, alias="to")):
        if download_all:
            try:
                left, right = export_bounds(store, start, end)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            ensure_database(store)
            return StreamingResponse(
                archive_chunks(store, left, right), media_type="application/zip",
                headers={**no_store, "Content-Disposition": 'attachment; filename="monitoring_csv.zip"'},
            )
        file = io.StringIO(newline="")
        writer = csv.writer(file)
        writer.writerow(("table", "kind", "url"))
        for name, (_, _, kind) in EXPORTS.items():
            writer.writerow((name, kind, f"/api/export/tables/{name}"))
        return PlainTextResponse(file.getvalue(), media_type="text/csv", headers=no_store)

    @router.get("/tables/{table}")
    def download(table: str, start: str | None = Query(None, alias="from"),
                 end: str | None = Query(None, alias="to")):
        if table not in EXPORTS:
            raise HTTPException(404, "Таблица выгрузки не найдена")
        try:
            left, right = export_bounds(store, start, end)
            statement, values = export_query(table, left, right)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        ensure_database(store)
        return StreamingResponse(
            csv_chunks(store, statement, values), media_type="text/csv",
            headers={**no_store, "Content-Disposition": f'attachment; filename="{table}.csv"'},
        )

    return router
