"""HTTP input validation and asynchronous coordination of shared work."""

from __future__ import annotations

import asyncio
import os
from typing import Optional

import pandas as pd
from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from ml_service.regression.types import DataUnavailable
from shared.telemetry.period import dashboard_start

from .settings import configured_data_source


def parse_at(value: Optional[str]) -> Optional[pd.Timestamp]:
    """Момент из запроса (ISO, например 2026-08-20T13:00); пусто — конец файла. Округляется вниз до часа."""
    if not value:
        return None
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Не удалось разобрать дату «{value}»") from exc
    if pd.isna(ts):
        raise HTTPException(422, "Дата должна быть определена")
    if ts.tzinfo is not None:
        ts = ts.tz_convert(os.getenv("DASHBOARD_TIMEZONE", "Asia/Irkutsk")).tz_localize(None)
    moment = ts.floor("h")
    start = dashboard_start()
    if start is not None and moment < start:
        raise HTTPException(422, f"Доступная история начинается с {start:%d.%m.%Y}")
    return moment


def service_call(func, *args, **kwargs):
    """Ошибки данных и модели -> понятный ответ 503 с текстом причины."""
    source = configured_data_source()
    if source != "hourly":
        raise HTTPException(
            status_code=503,
            detail=(
                f"Источник «{source}» пока не подключён к модели: модели нужна часовая таблица. "
                "Установите DATA_SOURCE=hourly (см. mssql_source.py — что нужно для БД)."
            ),
        )
    try:
        return func(*args, **kwargs)
    except DataUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


async def await_shared(future):
    future = asyncio.wrap_future(future)
    # A disconnected caller must not cancel work shared by other requests.
    future.add_done_callback(lambda done: None if done.cancelled() else done.exception())
    return await asyncio.shield(future)


async def wait_for_job(job):
    try:
        return await await_shared(job.future)
    except asyncio.CancelledError:
        if job.future.cancelled():
            raise HTTPException(410, "Расчёт отменён: выберите котёл повторно") from None
        raise


def json_response(payload):
    return JSONResponse(jsonable_encoder(payload))
