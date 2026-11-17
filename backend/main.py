# -*- coding: utf-8 -*-
"""
Предиктивный дашборд котлоагрегата — Backend API (FastAPI).

Данные — часовая таблица hourly.parquet (от opc_to_wide.py), оценка — модель из папки models/ (экспорт k2_deploy,
по умолчанию «Аналоги+», вид «несколько датчиков»). Норма, отклонения, уровни параметров, тревоги и коэффициент
технического состояния берутся только из модели; расчёт — на выбранный момент (параметр at, по умолчанию конец файла),
на экран выводится окно последних WINDOW_HOURS часов до него.

Как это считается:
  * норма параметра — коридор модели для текущего режима: ожидание ± обычная ошибка датчика × разброс аналогов;
  * отклонение параметра — ошибка / обычная ошибка датчика (1 — граница нормы), среднее за время сглаживания модели;
    уровень: Г < 1, В 1–2, Б 2–3, А ≥ 3 (LEVEL_V / LEVEL_B / LEVEL_A);
  * коэффициент технического состояния — из отношения «сглаженная ошибка модели / её порог»: ≤ 0.5 -> 100, порог -> 50, ≥ 3 -> 0;
  * техсостояние — тревога модели (выше порога PERSIST ч подряд) / превышение порога / норма; пока котёл стоит
    или идёт пуск, модель не оценивает.
Модели: после даты обучения итоговой модели момент считает она; раньше — модель месяца этого момента (обучена только
на прошлом, как онлайн-оценка в ноутбуке 02), если папки месяцев выгружены («<папка модели>_history/ГГГГ-ММ»).
Иначе итоговая модель «помнит» часы, на которых училась, и показывала бы их как норму.
На экран выводятся только датчики, которые модель получает на вход; тексты — без терминов модели.

Запуск:  python main.py    (по умолчанию http://localhost:8000)
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import asyncio
from contextlib import asynccontextmanager
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from k2_model import (
    M_PRESTOP,
    M_RUN,
    M_START,
    M_STOP,
    DataUnavailable,
    Evaluation,
    resolve_hourly_path,
)
from fleet_config import load_fleet
from steam_load import steam_load
from repair_states import RepairSnapshots
from classifier_service import unavailable as classifier_unavailable
from database import DatabaseUnavailable, PostgresStore, digest
from monitoring import ClassifierCache, DashboardPersistence, SensorIds, frame_identity, review_json
from expert_api import review_router
from observation_worker import ObservationWorker
from calculation_queue import CalculationBusy, DashboardCalculations
from dashboard_cache import DashboardSnapshotCache
from operating_policy import assessment_paused, paused_evaluation
from performance import file_version, telemetry_moment
from copy import deepcopy
import time

# ============================================================================
# Конфигурация
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DIST_DIR = BASE_DIR / "predictive_maintenance_dashboard" / "dist"
TPP_KA_CONFIG_FILE = DATA_DIR / "tpp_ka_config.json"
TIME_COLUMN = "TimeValue"


def load_local_env() -> None:
    """Read quoted passwords correctly; explicit process environment has priority."""
    env_file = BASE_DIR / "backend" / ".env"
    if not env_file.exists():
        return
    from dotenv import load_dotenv

    load_dotenv(env_file, override=False, encoding="utf-8-sig")


load_local_env()

# Load SSO settings after backend/.env; a missing auth module must not disable protection.
from auth import auth_settings, get_keycloak_client, require_authentication, get_current_user_id

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
DATA_SOURCE = os.getenv("DATA_SOURCE", "hourly").strip().lower()
HOURLY_PATH = os.getenv("HOURLY_PATH", "").strip()
MODEL_DIR = os.getenv("MODEL_DIR", "models").strip() or "models"
MODEL_VIEW = os.getenv("MODEL_VIEW", "Аналоги+: несколько датчиков").strip()
_history = os.getenv("MODEL_HISTORY_DAYS", "11").strip()
MODEL_HISTORY_DAYS = None if _history.lower() in ("all", "none", "null") else int(_history)
WINDOW_HOURS = int(os.getenv("WINDOW_HOURS", "24"))
HEALTH_RATIO_GOOD = float(os.getenv("HEALTH_RATIO_GOOD", "0.5"))
HEALTH_RATIO_ZERO = float(os.getenv("HEALTH_RATIO_ZERO", "3.0"))
LEVELS = (
    float(os.getenv("LEVEL_V", "1")),
    float(os.getenv("LEVEL_B", "2")),
    float(os.getenv("LEVEL_A", "3")),
)
MODEL_MONTHS_DIR = os.getenv(
    "MODEL_MONTHS_DIR", ""
).strip()  # пусто — «<папка модели>_history» рядом с ней
UNIT_NAME = os.getenv("UNIT_NAME", "КА-2").strip()
UNIT_TPP_ID = os.getenv("UNIT_TPP_ID", "").strip()

SERVICE_DEFAULTS = dict(
    view=MODEL_VIEW,
    history_days=MODEL_HISTORY_DAYS,
    window_hours=WINDOW_HOURS,
    health_good=HEALTH_RATIO_GOOD,
    health_zero=HEALTH_RATIO_ZERO,
    levels=LEVELS,
)

EQUIPMENT_RE = re.compile(r"^([КK][АA][-\s]?\d+)", re.IGNORECASE)  # «КА-8» и латиницей «KA-8»

TREND_ARROW = {"increasing": "▲ растёт", "decreasing": "▼ падает", "stable": "→ стабильно"}
TREND_LABEL = {"increasing": "рост", "decreasing": "снижение", "stable": "стабильно"}

RISK_ORDER = ("A", "B", "V", "G", "N")
RISK_TITLES = {
    "A": "критический",
    "B": "высокий",
    "V": "значимый",
    "G": "норма",
    "N": "не оценивается",
}
MODE_LABELS = {M_RUN: "Работа", M_PRESTOP: "Перед остановом", M_START: "Пуск", M_STOP: "Остановлен"}

CATEGORY_LABELS = {
    "Pressure": "Давление",
    "Temperature": "Температура",
    "Flow": "Расход",
    "Current": "Токи",
    "Gases": "Газы",
    "State": "Состояние",
    "Other": "Прочее",
}
CATEGORY_UNITS = {
    "Pressure": "кгс/см²",
    "Temperature": "°C",
    "Flow": "т/ч",
    "Current": "А",
    "Gases": "%",
}

# «Что проверить» при отклонении — подсказка по виду параметра (сам факт отклонения даёт модель)
RECOMMENDATIONS = {
    "Pressure": "регулятор давления, предохранительные клапаны и импульсные линии датчика.",
    "Temperature": "горелочные устройства, тепловосприятие поверхностей нагрева и датчик температуры.",
    "Flow": "расходомер, баланс пара/воды и работу регулирующей арматуры.",
    "Current": "нагрузку и состояние электродвигателя, цепи управления и датчик тока.",
    "Gases": "топочный режим, присосы и газоанализатор.",
    "State": "состояние механизма и цепи сигнализации.",
    "Other": "датчик и технологический режим.",
}

# ============================================================================
# Связь показателей с оборудованием: data/Связи_элементов_OPC_mapping.csv
# ============================================================================
OPC_MAPPING_FILE = DATA_DIR / "Связи_элементов_OPC_mapping.csv"

# имя показателя (нормализованное) -> [{"name": оборудование, "code": код}, ...]
_OPC_EQUIPMENT: Dict[str, List[Dict[str, Any]]] = {}


def _norm_key(text: Any) -> str:
    """Ключ сопоставления имени показателя: пробелы и регистр не важны."""
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _load_opc_equipment() -> None:
    """Читает файл связей показателей и оборудования (код, элемент, ItemID OPC)."""
    if not OPC_MAPPING_FILE.exists():
        return
    table = None
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            table = pd.read_csv(OPC_MAPPING_FILE, encoding=encoding, dtype=str)
            break
        except (UnicodeDecodeError, ValueError):
            continue
    if table is None:
        return
    for _, row in table.iterrows():
        name, eq = row.get("Наименование OPC-показателя"), row.get("Оборудование / элемент")
        if pd.isna(name) or pd.isna(eq) or not str(name).strip() or not str(eq).strip():
            continue
        entry = {
            "name": str(eq).strip(),
            "code": (str(row.get("Код оборудования", "")).strip() or None),
        }
        items = _OPC_EQUIPMENT.setdefault(_norm_key(name), [])
        if entry not in items:
            items.append(entry)


_load_opc_equipment()


def equipment_of(col: str, prefix: str = "") -> List[Dict[str, Any]]:
    """Оборудование, к которому относится показатель: ищем по полному имени колонки
    (как в файле связей, с префиксом «КА-N») и без префикса."""
    for key in (col, display_name(col, prefix)):
        if not key:
            continue
        found = _OPC_EQUIPMENT.get(_norm_key(key))
        if found:
            return found
    return []


def equipment_line(equipment: List[Dict[str, Any]]) -> str:
    """Оборудование одной строкой для текста рекомендации: «ВГД-1А (НИТ360081)»."""
    parts = [e["name"] + (f" ({e['code']})" if e.get("code") else "") for e in equipment]
    return ", ".join(parts)


# Ключевые параметры для KPI-карточек: (подпись, ключевые слова в имени)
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


@asynccontextmanager
async def dashboard_lifespan(application):
    HOUR_WORKER.start()
    try:
        yield
    finally:
        HOUR_WORKER.stop_event.set()
        await asyncio.to_thread(CALCULATIONS.close)
        await asyncio.to_thread(HOUR_WORKER.stop)
        STORE.close()


app = FastAPI(
    lifespan=dashboard_lifespan,
    title="Предиктивный дашборд API",
    version="4.0.0",
    description="Мониторинг котлоагрегата: часовые данные и модель аномалий",
)


@app.exception_handler(CalculationBusy)
async def calculation_busy(request, exc):
    return JSONResponse(status_code=429, content={"detail": str(exc)}, headers={"Retry-After": "3"})


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Keycloak SSO: routes and frontend contract from the supplied main.py
# ============================================================================
@app.get("/auth/login")
async def login(next: Optional[str] = Query(None)):
    """Редирект на Keycloak для SSO авторизации."""
    redirect_uri = f"{auth_settings.API_URL}/auth/callback"

    params = {
        "client_id": auth_settings.KEYCLOAK_CLIENT_ID,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": "openid profile email",
    }

    if next:
        params["state"] = next

    from urllib.parse import urlencode

    keycloak_login_url = (
        f"{auth_settings.KEYCLOAK_SERVER_URL}/realms/{auth_settings.KEYCLOAK_REALM}"
        f"/protocol/openid-connect/auth?{urlencode(params)}"
    )

    return RedirectResponse(url=keycloak_login_url)


@app.get("/auth/callback")
async def auth_callback(
    code: Optional[str] = Query(None),
    state: Optional[str] = Query(None),
    error: Optional[str] = Query(None),
    error_description: Optional[str] = Query(None),
):
    """
    OAuth2 callback endpoint.
    Обменивает code на токены Keycloak и возвращает HTML страницу,
    которая сохраняет токены и редиректит на приложение.
    """
    from fastapi.responses import HTMLResponse

    if error:
        error_msg = error_description or error
        redirect_url = f"/#/auth/error?error={error_msg}"
        return HTMLResponse(f"""
<!DOCTYPE html>
<html>
<head><title>Auth Error</title></head>
<body>
<script>
function deleteCookie(name) {{
    document.cookie = name + '=; path=/; expires=Thu, 01 Jan 1970 00:00:00 GMT';
}}
deleteCookie('access_token');
deleteCookie('refresh_token');
window.location.href = '{redirect_url}';
</script>
<p>Authentication error: {error_msg}</p>
<p>Redirecting...</p>
</body>
</html>
        """)

    if not code:
        return HTMLResponse(
            """
<!DOCTYPE html>
<html>
<head><title>Auth Error</title></head>
<body>
<script>
window.location.href = '/#/auth/error?error=missing_code';
</script>
<p>Missing authorization code</p>
</body>
</html>
        """,
            status_code=400,
        )

    try:
        keycloak = get_keycloak_client()
        redirect_uri = f"{auth_settings.API_URL}/auth/callback"

        import logging

        logger = logging.getLogger(__name__)
        logger.info(f"[CALLBACK] Exchanging code for token...")

        tokens = await keycloak.exchange_code_for_token(code, redirect_uri)

        access_token = tokens.get("access_token", "")
        refresh_token = tokens.get("refresh_token", "")

        logger.info("[CALLBACK] Tokens received")

        # Determine redirect URL (state param or root)
        redirect_target = state if state else "/"

        return HTMLResponse(f"""
<!DOCTYPE html>
<html>
<head><title>Authentication Successful</title></head>
<body>
<script>
(function() {{
    // Токены передаются сервером напрямую — НЕ из URL-параметров
    var accessToken = '{access_token}';
    var refreshToken = '{refresh_token}';
    
    // Функции для работы с cookie
    function setCookie(name, value, maxAgeSeconds) {{
        var expires = new Date(Date.now() + maxAgeSeconds * 1000).toUTCString();
        document.cookie = name + '=' + encodeURIComponent(value) + '; path=/; expires=' + expires + '; SameSite=Lax';
    }}
    
    var COOKIE_MAX_AGE = 7 * 24 * 60 * 60; // 7 дней
    
    if (accessToken) {{
        setCookie('access_token', accessToken, COOKIE_MAX_AGE);
    }}
    if (refreshToken) {{
        setCookie('refresh_token', refreshToken, COOKIE_MAX_AGE);
    }}
    
    // Clear URL parameters
    var redirectTo = '{redirect_target}';
    window.history.replaceState(null, '', window.location.pathname);
    
    // Redirect to app
    window.location.href = redirectTo;
}})();
</script>
<p>Authentication successful. Redirecting...</p>
</body>
</html>
        """)

    except Exception as e:
        import logging

        logging.error(f"Auth callback error: {e}")
        return HTMLResponse(f"""
<!DOCTYPE html>
<html>
<head><title>Auth Error</title></head>
<body>
<script>
function deleteCookie(name) {{
    document.cookie = name + '=; path=/; expires=Thu, 01 Jan 1970 00:00:00 GMT';
}}
deleteCookie('access_token');
deleteCookie('refresh_token');
window.location.href = '/#/auth/error?error=token_exchange_failed';
</script>
<p>Authentication failed: {e}</p>
<p>Redirecting...</p>
</body>
</html>
        """)


@app.get("/auth/error")
async def auth_error(error: Optional[str] = Query(None)):
    """Показывает ошибку авторизации."""
    from fastapi.responses import JSONResponse

    return JSONResponse(
        status_code=401, content={"error": error or "Unknown error", "authenticated": False}
    )


@app.post("/auth/refresh")
async def refresh_token(request: Request):
    """Обновление access token через refresh token."""
    try:
        body = await request.json()
        refresh_token = body.get("refresh_token")

        if not refresh_token:
            raise HTTPException(status_code=400, detail="Missing refresh_token")

        keycloak = get_keycloak_client()
        tokens = await keycloak.refresh_token(refresh_token)

        return {
            "access_token": tokens.get("access_token"),
            "refresh_token": tokens.get("refresh_token", refresh_token),
            "expires_in": tokens.get("expires_in"),
            "token_type": tokens.get("token_type", "Bearer"),
        }
    except HTTPException:
        raise
    except Exception as e:
        import logging

        logging.error(f"Token refresh error: {e}")
        raise HTTPException(
            status_code=getattr(e, "status_code", 503), detail="Failed to refresh token"
        )


@app.post("/auth/logout")
async def logout(request: Request):
    """Выход из системы - отзыв токена в Keycloak."""
    try:
        body = await request.json()
        refresh_token = body.get("refresh_token")

        if refresh_token:
            keycloak = get_keycloak_client()
            await keycloak.revoke_token(refresh_token, "refresh_token")

        return {"message": "Logged out successfully"}
    except Exception as e:
        import logging

        logging.error(f"Logout error: {e}")
        return {"message": "Logged out"}


@app.get("/auth/userinfo")
async def get_user_info(
    user_info: dict = Depends(require_authentication),
):
    """Получение информации о текущем пользователе."""
    return user_info


@app.get("/auth/debug")
async def auth_debug(
    user_id: Optional[str] = Depends(get_current_user_id),
    request: Request = None,
):
    """
    Диагностический эндпоинт — показывает, пришёл ли токен.
    Используйте в консоли браузера:
      fetch('/auth/debug').then(r=>r.json()).then(console.log)
    """
    import logging

    logger2 = logging.getLogger(__name__)

    # Читаем Authorization напрямую из заголовков запроса
    auth_header = None
    if request:
        auth_header = request.headers.get("authorization", None)

    logger2.warning(
        "[AUTH DEBUG] authenticated=%s, auth_header_received=%s",
        user_id is not None,
        bool(auth_header),
    )

    return {
        "user_id": user_id,
        "authenticated": user_id is not None,
        "auth_header_received": auth_header is not None,
        "auth_header_preview": None,
        "note": (
            "OK — токен отправляется"
            if user_id
            else "ОШИБКА: токен НЕ отправляется с запросом (auth_header=None)"
        ),
    }


@app.get("/auth/me")
async def get_current_user(
    user_id: Optional[str] = Depends(get_current_user_id),
):
    """Получение ID текущего пользователя (если авторизован)."""
    if user_id:
        return {"user_id": user_id, "authenticated": True}
    return {"authenticated": False}


@app.get("/auth/status")
async def auth_status(user_id: Optional[str] = Depends(get_current_user_id)):
    """Проверка статуса авторизации."""
    import logging

    logging.warning(f"[AUTH] /auth/status called — user_id: {user_id}")
    return {"authenticated": user_id is not None}


# ============================================================================
# Мелкие помощники
# ============================================================================
def fnum(value: Any, digits: int = 4) -> Optional[float]:
    """Число для JSON: None вместо NaN/inf и нечисел."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if math.isfinite(v) else None


def fmt(value: Any, unit: str = "") -> str:
    """Число для текста причин и рекомендаций."""
    v = fnum(value, 6)
    if v is None:
        return "—"
    digits = 1 if abs(v) >= 100 else 2 if abs(v) >= 1 else 3
    return f"{v:.{digits}f} {unit}".strip()


def iso(value: Any) -> Optional[str]:
    return pd.Timestamp(value).isoformat() if value is not None and not pd.isna(value) else None


def parse_at(value: Optional[str]) -> Optional[pd.Timestamp]:
    """Момент из запроса (ISO, например 2026-08-20T13:00); пусто — конец файла. Округляется вниз до часа."""
    if not value:
        return None
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Не удалось разобрать дату «{value}»") from exc
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.floor("h")


def service_call(func, *args, **kwargs):
    """Ошибки данных и модели -> понятный ответ 503 с текстом причины."""
    if DATA_SOURCE != "hourly":
        raise HTTPException(
            status_code=503,
            detail=(
                f"Источник «{DATA_SOURCE}» пока не подключён к модели: модели нужна часовая таблица. "
                "Установите DATA_SOURCE=hourly (см. mssql_source.py — что нужно для БД)."
            ),
        )
    try:
        return func(*args, **kwargs)
    except DataUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def detect_equipment(columns: List[str]) -> str:
    for col in columns:
        match = EQUIPMENT_RE.match(str(col))
        if match:
            return match.group(1).replace(" ", "-")
    return UNIT_NAME


def display_name(col: str, prefix: str = "") -> str:
    """Убирает префикс оборудования из имени колонки."""
    name = col
    if prefix and name.startswith(prefix):
        name = name[len(prefix) :]
    name = name.strip().lstrip("-—: ").strip()
    return name or col


def is_state_name(col: str) -> bool:
    low = col.lower()
    return "состо" in low or "state" in low or "режим" in low


def categorize_column(col: str) -> str:
    low = str(col).lower()
    if is_state_name(col):
        return "State"
    if re.search(r"\bток(?:а|и|ов|ом|у|е)?\b|\bcurrent\b|\bamperage\b", low):
        return "Current"
    if "давлен" in low or "press" in low:
        return "Pressure"
    if "расход" in low or "flow" in low:
        return "Flow"
    if "содержан" in low or re.search(r"о2|o2", low):
        return "Gases"
    if "темпера" in low or re.search(r"(^|\s)т\.?\s", low):
        return "Temperature"
    # Instrument tag: F / FT / FIC, T / TE / TT / TIC, P / PT / PIC, I / IT / IIC.
    # Require a separate tag or a following digit; words like Fan are not F tags.
    tag = re.search(
        r"(?<![a-zа-яё0-9])([ftpi])(?:[a-z]{0,4})(?=\d)|(?<![a-zа-яё0-9])([ftpi])(?:[a-z]{0,4})(?=[\s._:/#(\-]|$)",
        low,
    )
    if tag:
        token = tag.group(0).upper()
        if token in {
            "F",
            "FE",
            "FT",
            "FI",
            "FIC",
            "FC",
            "FQ",
            "FQI",
            "T",
            "TE",
            "TT",
            "TI",
            "TIC",
            "TC",
            "TS",
            "P",
            "PE",
            "PT",
            "PI",
            "PIC",
            "PC",
            "PS",
            "PDT",
            "PDI",
            "I",
            "II",
            "IT",
            "IC",
            "IIC",
        }:
            return {"f": "Flow", "t": "Temperature", "p": "Pressure", "i": "Current"}[
                token[0].lower()
            ]
    return "Other"


def guess_unit(col: str) -> str:
    if categorize_column(col) == "Current" and re.search(
        r"(?i)(?<![a-zа-яё])(?:ma|ма)(?![a-zа-яё])", col
    ):
        return "мА"
    return CATEGORY_UNITS.get(categorize_column(col), "")


def icon_for(category: str) -> str:
    return {
        "Pressure": "pressure",
        "Temperature": "temperature",
        "Flow": "flow",
        "Current": "current",
        "Gases": "gas",
        "State": "state",
    }.get(category, "other")


def calculate_trend(values: List[float]) -> str:
    """Направление тренда по знаку наклона линейной регрессии (справочно, на оценку не влияет)."""
    n = len(values)
    if n < 2:
        return "stable"
    sum_x = sum(range(n))
    sum_y = sum(values)
    sum_xy = sum(i * values[i] for i in range(n))
    sum_x2 = sum(i * i for i in range(n))
    denom = n * sum_x2 - sum_x * sum_x
    mean_value = sum_y / n
    if denom == 0 or not mean_value:
        return "stable"
    relative_slope = ((n * sum_xy - sum_x * sum_y) / denom) / abs(mean_value) * 100
    if relative_slope > 0.5:
        return "increasing"
    if relative_slope < -0.5:
        return "decreasing"
    return "stable"


def calculate_statistics(series: pd.Series) -> Dict[str, Any]:
    """Описательная статистика окна показа (справочно)."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) == 0:
        return {
            "current": None,
            "first": None,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
            "range": None,
            "count": 0,
            "trend": "stable",
            "changeAbs": None,
            "changePct": None,
            "volatility": None,
        }
    values = [float(v) for v in clean.tolist()]
    mean_value = sum(values) / len(values)
    std_value = float(clean.std(ddof=0)) if len(values) > 1 else 0.0
    first_value, last_value = values[0], values[-1]
    change_abs = last_value - first_value
    if abs(first_value) > 1e-9:
        change_pct = change_abs / abs(first_value) * 100
    else:
        change_pct = 0.0 if abs(change_abs) < 1e-9 else 100.0
    return {
        "current": fnum(last_value),
        "first": fnum(first_value),
        "min": fnum(min(values)),
        "max": fnum(max(values)),
        "mean": fnum(mean_value),
        "median": fnum(float(clean.median())),
        "std": fnum(std_value),
        "range": fnum(max(values) - min(values)),
        "count": len(values),
        "trend": calculate_trend(values),
        "changeAbs": fnum(change_abs),
        "changePct": fnum(change_pct, 2),
        "volatility": fnum(std_value / abs(mean_value) * 100, 2) if abs(mean_value) > 1e-9 else 0.0,
    }


# ============================================================================
# Каталог и независимые службы данных/моделей котлов
# ============================================================================
def legacy_catalog() -> Dict[str, Dict[str, str]]:
    """Станция и агрегат из data/tpp_ka_config.json: агрегат UNIT_NAME, станция UNIT_TPP_ID
    (по умолчанию — первая, где такой агрегат есть)."""
    tpp = {"id": "tpp-1", "name": "ТЭЦ"}
    unit = {"id": UNIT_NAME.lower(), "name": UNIT_NAME, "description": f"Котлоагрегат {UNIT_NAME}"}
    if TPP_KA_CONFIG_FILE.exists():
        config = json.loads(TPP_KA_CONFIG_FILE.read_text(encoding="utf-8"))
        for station in config.get("tpps", []):
            if UNIT_TPP_ID and station.get("id") != UNIT_TPP_ID:
                continue
            ka = next((k for k in station.get("kas", []) if k.get("name") == UNIT_NAME), None)
            if ka or UNIT_TPP_ID:
                tpp = {"id": str(station["id"]), "name": str(station.get("name", station["id"]))}
                if ka:
                    unit = {
                        "id": str(ka["id"]),
                        "name": str(ka["name"]),
                        "description": str(ka.get("description", "") or ""),
                    }
                break
    return {"tpp": tpp, "unit": unit}


_single = legacy_catalog()
FLEET = load_fleet(
    BASE_DIR,
    os.getenv("FLEET_CONFIG", "").strip(),
    dict(
        tpp_id=_single["tpp"]["id"],
        tpp_name=_single["tpp"]["name"],
        ka_id=_single["unit"]["id"],
        name=_single["unit"]["name"],
        description=_single["unit"]["description"],
        data_path=str(resolve_hourly_path(BASE_DIR, HOURLY_PATH)),
        model_dir=MODEL_DIR,
        classifier=(
            dict(
                model_dir=os.getenv("CLASSIFIER_MODEL_DIR"),
                unit=os.getenv("CLASSIFIER_UNIT") or None,
                threshold_rule=os.getenv("CLASSIFIER_THRESHOLD_RULE", "alarm_budget_recall"),
                threshold=os.getenv("CLASSIFIER_THRESHOLD") or None,
            )
            if os.getenv("CLASSIFIER_MODEL_DIR")
            else None
        ),
        history_dir=MODEL_MONTHS_DIR,
        model_unit=os.getenv("MODEL_UNIT", "").strip(),
    ),
    SERVICE_DEFAULTS,
)
REPAIRS = RepairSnapshots(
    BASE_DIR,
    os.getenv("REPAIRS_FILE", "").strip(),
    shift_hours=float(os.getenv("REPAIRS_SHIFT_H", "5")),
    max_age_hours=float(os.getenv("REPAIRS_MAX_AGE_HOURS", "24")),
    timezone=os.getenv("DASHBOARD_TIMEZONE", "Asia/Irkutsk"),
    allow_single_station=len(FLEET.stations()) == 1,
)
STORE = PostgresStore()
PERSISTENCE = DashboardPersistence(STORE, SensorIds(OPC_MAPPING_FILE))
for _boiler in FLEET.boilers:
    for _head in getattr(_boiler.classifier, "heads", []):
        _head.persistence = ClassifierCache(STORE, _boiler.key)
app.include_router(review_router(STORE, FLEET, require_authentication))


def get_tpp_list() -> List[Dict[str, Any]]:
    return FLEET.stations()


def get_ka_list(tpp_id: str) -> List[Dict[str, Any]]:
    return [dict(b.unit) for b in FLEET.boilers if b.tpp["id"] == tpp_id]


def check_selection(tpp_id: Optional[str], ka_id: Optional[str]):
    try:
        return FLEET.select(tpp_id, ka_id)
    except DataUnavailable as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ============================================================================
# Параметры
# ============================================================================
def position_text(se, unit: str, smooth: int) -> str:
    """Где значение относительно нормы режима (для рекомендации и текста предупреждения)."""
    fact = se.fact
    if fact is None or se.low is None or se.high is None:
        return f"Отклонение ×{se.ratio:.1f} от обычного."
    if fact > se.high:
        return f"Выше верхней границы нормы режима ({fmt(se.high, unit)}) на {fmt(fact - se.high, unit)}."
    if fact < se.low:
        return (
            f"Ниже нижней границы нормы режима ({fmt(se.low, unit)}) на {fmt(se.low - fact, unit)}."
        )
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
        "deviation": fnum(se.fact - se.expected)
        if se.fact is not None and se.expected is not None
        else None,
        "errorRatio": fnum(se.ratio, 3),
        "errorRatioNow": fnum(se.ratio_now, 3),
        "contributionPct": fnum(se.share, 1),
        "mainInAlarm": se.main_in_alarm,
    }


def equipment_recommendation(equipment, fallback="Проверить оборудование, связанное с параметром."):
    return f"Проверить оборудование: {equipment_line(equipment)}." if equipment else fallback


def numeric_parameter(ev: Evaluation, col: str, prefix: str) -> Dict[str, Any]:
    category = categorize_column(col)
    unit = guess_unit(col)
    stats = calculate_statistics(ev.window[col])
    se = ev.sensors[col]
    frozen_h = ev.frozen_hours.get(col)
    smooth = smooth_hours(ev)
    equipment = equipment_of(col, prefix)
    model = model_block(se)

    reasons: List[str] = []
    if se.evaluated:
        if se.expected is not None:
            line = f"сейчас {fmt(se.fact, unit)} при ожидаемых {fmt(se.expected, unit)} для текущего режима"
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
        "sparkline": [
            fnum(v) for v in pd.to_numeric(ev.window[col], errors="coerce").dropna().tolist()
        ],
    }


def state_value(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value) and float(value).is_integer():
        return str(int(value))
    return str(value)


def state_parameter(ev: Evaluation, col: str, prefix: str, usual: Dict[str, str]) -> Dict[str, Any]:
    """Текстовое состояние механизма; модель видит его как часть режима («не в обычном состоянии»)."""
    values = ev.window[col]
    equipment = equipment_of(col, prefix)
    current = state_value(values.iloc[-1]) if len(values) else None
    distribution: Dict[str, int] = {}
    for value in values.tolist():
        key = state_value(value) if value is not None and not pd.isna(value) else "нет данных"
        distribution[key] = distribution.get(key, 0) + 1
    usual_state = usual.get(col)
    unusual = bool(usual_state and current is not None and current != usual_state)
    reasons = [f"обычное состояние — «{usual_state}»"] if usual_state else []
    if unusual:
        reasons.append(f"сейчас не в обычном состоянии: «{current}»")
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
        "riskReasons": reasons,
        "norm": None,
        "equipment": equipment,
        "recommendation": equipment_recommendation(equipment)
        if unusual
        else "Проверка оборудования не требуется.",
        "model": None,
        "distribution": distribution,
    }


def find_column(columns: List[str], prefix: str, keywords: List[str]) -> Optional[str]:
    for col in columns:
        name = display_name(col, prefix).lower()
        if all(keyword in name for keyword in keywords):
            return col
    return None


def build_kpis(ev: Evaluation, prefix: str, parameters: Dict[str, Any]) -> List[Dict[str, Any]]:
    kpis: List[Dict[str, Any]] = []
    used: set = set()
    for label, keywords in KEY_SPECS:
        col = find_column(ev.numeric, prefix, keywords)
        if not col or col in used:
            continue
        used.add(col)
        param = parameters.get(display_name(col, prefix))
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


# ============================================================================
# Состояние агрегата, предупреждения, сводка
# ============================================================================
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
    return [{"time": t.isoformat(), "value": fnum(v, 0)} for t, v in part.items()]


def episode_sensors(
    ev: Evaluation, start: pd.Timestamp, end: pd.Timestamp, prefix: str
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
            "equipment": equipment_of(c, prefix),
        }
        for c, v in top.items()
        if v > 0
    ]


def unique_equipment(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Уникальное оборудование из списка датчиков эпизода (для тревоги по котлу)."""
    merged: List[Dict[str, Any]] = []
    for sensor in items:
        for eq in sensor.get("equipment") or []:
            if eq not in merged:
                merged.append(eq)
    return merged


def build_alerts(
    ev: Evaluation, prefix: str, parameters: Dict[str, Any], kpi_names: set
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
        sensors = episode_sensors(ev, ep["start"], end, prefix)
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
                "reasons": [
                    f"{s['name']}: отклонение ×{s['ratio']:.1f} от обычного" for s in sensors
                ],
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
                "sensors": episode_sensors(ev, ev.at, ev.at + step, prefix),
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
                "id": param["column"][:60],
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
        worst = (
            min(scored, key=lambda p: RISK_ORDER.index(p["riskLevel"]))["riskLevel"]
            if scored
            else "N"
        )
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
        checkedParameters=sum(
            1 for p in numeric.values() if (p.get("model") or {}).get("role") == "checked"
        ),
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
            dict(name=display_name(c, prefix), column=c)
            for c in ev.window
            if ev.window[c].isna().all()
        ],
        "missing": [dict(name=display_name(c, prefix), column=c) for c in ev.missing],
        "healthSeries": health_series(ev, hours=168),
    }


# ============================================================================
# Набор данных на момент (кэш)
# ============================================================================
_bundle_cache: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()
_bundle_lock = threading.Lock()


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


def assess_risk(boiler, at):
    started = time.perf_counter()
    classifier = getattr(boiler, "classifier", None)
    result = (
        classifier.evaluate(at)
        if classifier
        else classifier_unavailable("Классификатор не подключён", "disabled")
    )
    if result.get("status") == "ok" and result.get("horizonHours") != 168:
        result = classifier_unavailable(
            "Для риска котла нужен классификатор с горизонтом 168 часов"
        )
    kind = "classifier"
    boiler.service.last_performance["risk_seconds"] = round(time.perf_counter() - started, 4)
    selected = getattr(boiler, "lifetime" if kind == "lifetime" else "classifier", None)
    boiler.service.last_performance["risk_details"] = getattr(selected, "last_performance", {})
    return {**result, "kind": kind}


def get_bundle(at: Optional[pd.Timestamp], boiler=None, apply_reviews=True) -> Dict[str, Any]:
    boiler = boiler or FLEET.select()
    ev = boiler.service.evaluate(at)
    repair_state = REPAIRS.lookup(boiler.tpp, boiler.unit, ev.at)
    risk = assess_risk(boiler, ev.at)
    key = (*boiler.key, ev.at, REPAIRS.version, repr(risk))
    with _bundle_lock:
        cached = _bundle_cache.get(key)
        if cached is not None and cached["ev"] is ev:
            _bundle_cache.move_to_end(key)
        else:
            cached = None
    if cached is not None:
        return present_bundle(cached, boiler) if apply_reviews else cached
    bundle = build_bundle(ev, boiler, repair_state)
    bundle["classifier"] = risk
    bundle["assessment"] = risk
    bundle["summary"]["classifier"] = risk
    warning = classifier_alert(risk)
    if warning:
        bundle["alerts"].append(warning)
        bundle["summary"]["alertsTotal"] = len(bundle["alerts"])
    with _bundle_lock:
        if boiler.service.history_h is None:
            for previous in list(_bundle_cache):
                if previous[:2] == boiler.key:
                    del _bundle_cache[previous]
        _bundle_cache[key] = bundle
        while len(_bundle_cache) > max(8, len(FLEET.boilers) * 2):
            _bundle_cache.popitem(last=False)
    return present_bundle(bundle, boiler) if apply_reviews else bundle


def present_bundle(bundle, boiler):
    """Apply current expert decisions outside the model/global cache locks."""
    if not STORE.enabled:
        bundle["storage"] = {"status": "disabled", "reason": "PostgreSQL не настроен"}
        return bundle
    result = PERSISTENCE.annotate(bundle, boiler)
    parameters = result["parameters"]
    if not any(p.get("alarmSuppressed") for p in parameters.values()):
        return result
    ev, prefix = result["ev"], result["prefix"]
    suppressed = {p["column"] for p in parameters.values() if p.get("alarmSuppressed")}
    kpis = build_kpis(ev, prefix, parameters)
    alerts = build_alerts(ev, prefix, parameters, {p["parameterName"] for p in kpis})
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


def persist_without_regressor(boiler, at, risk):
    """Weekly risk remains recordable when the independent detector cannot score."""
    if not STORE.enabled:
        return {"status": "disabled", "reason": "PostgreSQL не настроен"}
    try:
        frame, numeric, text = boiler.service.data()
        at = boiler.service.clamp(at)
        name = boiler.unit["name"]
        prefix = (
            name if any(str(c).startswith(name) for c in numeric) else detect_equipment(numeric)
        )
        parameters = [
            dict(
                column=c,
                name=display_name(c, prefix),
                deviation=None,
                sensor_id=PERSISTENCE.sensor_catalog(c, prefix)
                if PERSISTENCE.sensor_catalog
                else None,
                equipment=equipment_of(c, prefix),
            )
            for c in dict.fromkeys(numeric + text)
        ]
        value = (
            risk.get("risk")
            if risk.get("status") == "ok" and risk.get("horizonHours") == 168
            else None
        )
        records = STORE.observations(
            boiler.key,
            (boiler.tpp["name"], boiler.unit["name"]),
            at,
            digest(["regressor_unavailable", str(boiler.service.model_root)]),
            digest([frame_identity(frame, at), risk.get("_persistentCacheKey"), value]),
            parameters,
            value,
        )
        return {
            "status": "ok",
            "reason": "Сохранён риск; коэффициенты недоступного регрессора — NULL",
            "sensors": len(records),
        }
    except (DatabaseUnavailable, DataUnavailable) as exc:
        return {"status": "unavailable", "reason": str(exc)}


def automatic_bundle(at, boiler):
    try:
        return dashboard_snapshot(at, boiler)
    except DataUnavailable:
        risk = assess_risk(boiler, at)
        return {"storage": persist_without_regressor(boiler, at, risk)}


# The queue is initialized below, after dashboard_payload is defined.


def build_bundle(ev: Evaluation, boiler, repair_state=None) -> Dict[str, Any]:
    cat = dict(tpp=boiler.tpp, unit=boiler.unit)
    unit_name = boiler.unit["name"]
    prefix = (
        unit_name
        if any(str(c).startswith(unit_name) for c in ev.numeric)
        else detect_equipment(ev.numeric)
    )
    usual = (
        dict(ev.lm.bools) if getattr(ev.lm, "inference_paused", False)
        else {**dict(boiler.service.model().bools), **dict(ev.lm.bools)}
    )
    parameters: Dict[str, Any] = {}
    states: List[Dict[str, Any]] = []
    for col in ev.text:
        param = state_parameter(ev, col, prefix, usual)
        parameters[param["name"]] = param
        states.append(param)
    for col in ev.numeric:
        param = numeric_parameter(ev, col, prefix)
        parameters[param["name"]] = param
    kpis = build_kpis(ev, prefix, parameters)
    alerts = build_alerts(ev, prefix, parameters, {k["parameterName"] for k in kpis})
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


def find_parameter(bundle: Dict[str, Any], key: str) -> Tuple[str, Dict[str, Any]]:
    target = key.strip().lower()
    for name, param in bundle["parameters"].items():
        if target in (name.lower(), str(param["column"]).lower()):
            return name, param
    for name, param in bundle["parameters"].items():
        if target in name.lower() or target in str(param["column"]).lower():
            return name, param
    raise HTTPException(status_code=404, detail=f"Параметр '{key}' не найден")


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


# ============================================================================
# Сводка всех настроенных станций и котлов
# ============================================================================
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


def empty_unit(unit: Dict[str, str], error: str) -> Dict[str, Any]:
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
    health = _average([u["healthScore"] for u in available], 0)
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
        "generationMw": _sum_or_none([u["outputMw"] for u in available]),
        "electricPowerMw": _sum_or_none([u["outputMw"] for u in available]),
        "steamOutputTph": _sum_or_none([u["steamOutputTph"] for u in available]),
        "loadPct": _average([u["loadPct"] for u in available]),
        "efficiencyPct": _average([u["efficiencyPct"] for u in available]),
        "boilerGrossEfficiencyPct": _average([u["boilerGrossEfficiencyPct"] for u in available]),
        "trend": [p["value"] for p in trend],
        "healthTrend": trend,
        "lastUpdate": max((u["lastUpdate"] for u in available if u["lastUpdate"]), default=None),
        "units": units,
    }
    return station


def build_fleet_overview(at):
    # Legacy callers still wait for all boilers, using the same persistent jobs.
    run, _ = CALCULATIONS.begin(at, FLEET.select(), interactive=False)
    for job in run.jobs.values():
        try:
            job.future.result()
        except Exception:
            pass  # The failed row and reason are rendered below.
    return progressive_fleet(run)


def progressive_fleet(run):
    """Render only finished jobs; pending boilers keep their places in the view."""
    units_by_station, alerts, notices, ranges = {}, [], [], []
    counts = dict(ready=0, failed=0, running=0, queued=0, cancelled=0)
    review_versions = [
        dict(
            tpp_id=boiler.key[0],
            boiler_id=boiler.key[1],
            model_key=run.jobs[boiler.key].future.result()["_review_model_key"],
        )
        for boiler in FLEET.boilers
        if run.jobs[boiler.key].status == "ready"
        and run.jobs[boiler.key].future.result().get("_review_model_key")
    ]
    fleet_reviews = {}
    review_read_failed = False
    if STORE.enabled and review_versions:
        try:
            for row in STORE.snapshot_reviews(review_versions):
                fleet_reviews.setdefault((row["tpp_id"], row["boiler_id"], row["model_key"]), {})[
                    row["sensor_id"]
                ] = row
        except DatabaseUnavailable:
            review_read_failed = True
    for boiler in FLEET.boilers:
        job = run.jobs[boiler.key]
        status = job.status
        counts[status] += 1
        if status == "ready":
            snapshot = job.future.result()
            reviews = (
                None
                if review_read_failed
                else fleet_reviews.get((*boiler.key, snapshot.get("_review_model_key")), {})
            )
            payload = (
                present_dashboard_snapshot(snapshot, boiler, reviews=reviews)
                if snapshot.get("_boiler_key")
                else snapshot
            )
            unit = dict(payload["unit"], calculationStatus="ready")
            data_range = payload.get("overview", {}).get("dataRange")
            if data_range:
                ranges.append(data_range)
            for alert in payload.get("alerts", []):
                alerts.append(
                    dict(
                        alert,
                        id=f"{boiler.tpp['id']}-{unit['id']}-{alert['id']}",
                        stationId=boiler.tpp["id"],
                        stationName=boiler.tpp["name"],
                        unitId=unit["id"],
                        unitName=unit["name"],
                        severity="critical" if alert["riskLevel"] == "A" else "warning",
                        title=alert["parameter"],
                        time=unit.get("lastUpdate"),
                    )
                )
        else:
            error = None
            if status == "failed":
                exc = job.future.exception()
                error = (
                    str(exc.detail) if isinstance(exc, HTTPException) else "Ошибка расчёта котла"
                )
                notices.append(f"{boiler.tpp['name']} / {boiler.unit['name']}: {error}")
            unit = dict(empty_unit(boiler.unit, error), calculationStatus=status)
        units_by_station.setdefault(boiler.tpp["id"], []).append(unit)
    result = assemble_fleet(units_by_station, alerts, notices, ranges)
    pending = counts["queued"] + counts["running"]
    result["calculation"] = dict(
        id=run.id, **counts, total=len(run.jobs), complete=pending == 0, pollAfterMs=1500
    )
    result["dataStatus"] = "calculating" if pending else result["dataStatus"]
    result["requestedAt"] = str(run.at) if run.at is not None else None
    return result


def assemble_fleet(units_by_station, alerts, notices, ranges):
    stations = [station_overview(tpp, units_by_station[tpp["id"]]) for tpp in FLEET.stations()]
    units = [u for station in stations for u in station["units"]]
    available = [u for u in units if u["dataAvailable"]]
    running = [u for u in available if u["operatingMode"] == "running"]
    critical = sum(u["technicalStatus"] == "critical" for u in available)
    warning = sum(u["technicalStatus"] == "warning" for u in available)
    normal = sum(u["technicalStatus"] == "normal" for u in available)
    reserve = sum(u.get("operatingState") == "cold_reserve" for u in units)
    trend = aggregate_trend(units)
    as_of = max((u["lastUpdate"] for u in available if u["lastUpdate"]), default=None)
    data_range = dict(
        start=min((r["start"] for r in ranges if r.get("start")), default=None),
        end=max((r["end"] for r in ranges if r.get("end")), default=None),
    )
    return {
        "generatedAt": as_of,
        "asOf": as_of,
        "dataRange": data_range,
        "dataSource": "hourly",
        "dataSourceLabel": data_source_label(),
        "isSynthetic": False,
        "dataStatus": "ok" if available else "no_data",
        "notice": "\n".join(notices) or None,
        "summary": {
            "stationsTotal": len(stations),
            "unitsTotal": len(units),
            "unitsWithData": len(available),
            "unitsOnline": len(running),
            "unitsRunning": len(running),
            "unitsNormal": normal,
            "unitsAttention": warning,
            "unitsCritical": critical,
            "unitsWithDeviations": warning + critical,
            "unitsReserve": reserve,
            "averageHealth": _average([u["healthScore"] for u in available], 0),
            "activeAlerts": len(alerts),
            "totalGenerationMw": _sum_or_none([u["outputMw"] for u in available]),
            "totalElectricPowerMw": _sum_or_none([u["outputMw"] for u in available]),
            "efficiencyPct": _average([u["efficiencyPct"] for u in available]),
            "averageBoilerGrossEfficiencyPct": _average(
                [u["boilerGrossEfficiencyPct"] for u in available]
            ),
            "availabilityPct": round(len(running) / len(available) * 100, 1) if available else None,
            "runningPct": round(len(running) / len(available) * 100, 1) if available else None,
        },
        "healthSparkline": [p["value"] for p in trend],
        "healthTrend": trend,
        "generationSparkline": [],
        "generationTrend": [],
        "stations": stations,
        "alerts": alerts,
    }


# ============================================================================
# REST API
# ============================================================================
@app.get("/api/health")
def health_check(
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
            "boilers": len(FLEET.boilers),
        }
    try:
        boiler = check_selection(tpp_id, ka_id)
        bundle = service_call(get_bundle, None, boiler)
        ev = bundle["ev"]
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "source": "hourly",
            "file": str(boiler.service.hourly_path),
            "asOf": ev.at.isoformat(),
            "rows": int(len(ev.hist)),
            "performance": boiler.service.last_performance,
            "columns": int(ev.hist.shape[1]),
            "equipment": bundle["prefix"],
            "model": model_brief(bundle["service"], ev.lm),
            "missingSensors": len(ev.missing),
        }
    except HTTPException as exc:
        return {
            "status": "degraded",
            "error": str(exc.detail),
            "timestamp": datetime.now().isoformat(),
        }


@app.get("/api/config", dependencies=[Depends(require_authentication)])
def get_config(tpp_id: Optional[str] = Query(None), ka_id: Optional[str] = Query(None)):
    """Конфигурация выбранного котла."""
    boiler = check_selection(tpp_id, ka_id)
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
        "tpps": get_tpp_list(),
        "dataSource": "hourly",
        "dataFile": str(service.hourly_path),
        "dataRange": data_range,
        "windowHours": service.window_h,
        "model": model,
        "modelAccuracy": boiler.unit.get("modelAccuracy"),
        "modelAccuracyMetric": boiler.unit.get("modelAccuracyMetric", "precision"),
    }


@app.get("/api/data-range", dependencies=[Depends(require_authentication)])
def get_data_range(tpp_id: Optional[str] = Query(None), ka_id: Optional[str] = Query(None)):
    """Date navigation needs only timestamps, independently of models and their queue."""
    boiler = check_selection(tpp_id, ka_id)
    try:
        _, data_range = telemetry_moment(boiler.service.hourly_path)
    except (DataUnavailable, OSError, ValueError, KeyError) as exc:
        raise HTTPException(503, "Не удалось прочитать даты исходных данных") from exc
    return dict(tppId=boiler.tpp["id"], kaId=boiler.unit["id"], dataRange=data_range)


@app.get("/api/model", dependencies=[Depends(require_authentication)])
def get_model(tpp_id: Optional[str] = Query(None), ka_id: Optional[str] = Query(None)):
    """Модель: метод, вид, порог, условия, состояния механизмов, роли датчиков."""
    service = check_selection(tpp_id, ka_id).service
    info = service_call(service.model_info)
    lm = service.model()
    info["sensors"] = [
        {"column": c, "role": r, "usualError": fnum(lm.q.get(c))} for c, r in lm.roles.items()
    ]
    return info


@app.get("/api/tpps", dependencies=[Depends(require_authentication)])
def get_tpps():
    return {"tpps": get_tpp_list()}


@app.get("/api/fleet-overview", dependencies=[Depends(require_authentication)])
def get_fleet_overview(
    at: Optional[str] = Query(None, description="Момент ISO; пусто — конец файла"),
    progressive: bool = False,
    tpp_id: Optional[str] = None,
    ka_id: Optional[str] = None,
    run_id: Optional[str] = None,
    refresh: bool = False,
):
    moment = parse_at(at)
    if not progressive:
        return build_fleet_overview(moment)
    primary = check_selection(tpp_id, ka_id)
    run, _ = CALCULATIONS.begin(
        moment, primary, run_id=run_id, refresh=refresh, refresh_all=refresh, interactive=False
    )
    return progressive_fleet(run)


@app.get("/api/tpps/{tpp_id}/kas", dependencies=[Depends(require_authentication)])
def get_tpp_kas(tpp_id: str):
    if tpp_id not in {b.tpp["id"] for b in FLEET.boilers}:
        raise HTTPException(status_code=404, detail="ТЭЦ не найдена")
    return {"tppId": tpp_id, "kas": get_ka_list(tpp_id)}


def compute_dashboard_snapshot(at, boiler):
    """Calculate one boiler, independently of any fleet or HTTP request."""
    try:
        moment, _ = telemetry_moment(boiler.service.hourly_path, at)
        repair = REPAIRS.lookup(boiler.tpp, boiler.unit, moment)
    except (DataUnavailable, OSError, ValueError):
        moment, repair = at, {}
    if assessment_paused(repair):
        reason = "Оценка не выполняется: " + repair["operatingStateLabel"]
        ev = paused_evaluation(boiler.service, moment, reason)
        bundle = build_bundle(ev, boiler, repair)
        risk = {**classifier_unavailable(reason, "not_applicable"), "kind": "classifier"}
        bundle.update(classifier=risk, assessment=risk)
        bundle["summary"]["classifier"] = risk
    else:
        bundle = None
    try:
        if bundle is None:
            bundle = service_call(get_bundle, moment, boiler, apply_reviews=False)
    except HTTPException as exc:
        if (
            exc.status_code != 503
            or not (boiler.classifier or getattr(boiler, "lifetime", None))
            or DATA_SOURCE != "hourly"
        ):
            raise
        risk = assess_risk(boiler, at)
        try:
            state_at = boiler.service.clamp(at)
            data_range = boiler.service.data_range()
            repair = REPAIRS.lookup(boiler.tpp, boiler.unit, state_at)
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
        overview["storage"] = persist_without_regressor(boiler, state_at, risk)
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
    annotated = PERSISTENCE.annotate(bundle, boiler, apply_reviews=False)
    payload = {
        "overview": overview_of(bundle),
        "kpis": bundle["kpis"],
        "alerts": bundle["alerts"],
        "parameters": {
            name: dict(p, observations=annotated["parameters"][name].get("observations", []))
            for name, p in bundle["parameters"].items()
        },
        "summary": bundle["summary"],
        "unit": unit_card(bundle),
        "classifier": bundle.get("classifier"),
        "assessment": bundle.get("classifier"),
        "storage": annotated["storage"],
        "_review_model_key": PERSISTENCE.detector_key(bundle, boiler),
        "_parameter_order": list(bundle["parameters"]),
        "_boiler_key": list(boiler.key),
        "_telemetry_state": technical_state(bundle["ev"]),
        "_observation_parameters": annotated.get("_observation_parameters"),
        "_observation_input_base": annotated.get("_observation_input_base"),
    }
    payload["overview"] = dict(payload["overview"], storage=payload["storage"])
    ev = bundle["ev"]
    payload["_timelines"] = {
        p["column"]: (
            parameter_timeline(ev, p["column"])
            if p.get("type") == "numeric"
            else [
                dict(time=t.isoformat(), value=state_value(v))
                for t, v in ev.window[p["column"]].items()
            ]
        )
        for p in payload["parameters"].values()
    }
    payload["_window_records"] = window_records(ev.window)
    payload["_window_columns"] = list(ev.window.columns)
    return payload


def new_snapshot_cache():
    root = Path(__file__).parent
    sources = [
        root / name
        for name in (
            "main.py",
            "k2_model.py",
            "classifier_service.py",
            "scoring_policy.py",
            "monitoring.py",
            "dashboard_cache.py",
            "inference_acceleration.py",
            "window_acceleration.py",
            "steam_load.py",
            "operating_policy.py",
            "repair_states.py",
        )
    ]
    return DashboardSnapshotCache(STORE, sources, [OPC_MAPPING_FILE],
        operating_state=lambda b, at: REPAIRS.lookup(b.tpp, b.unit, at),
        operating_revision=lambda: (
            file_version(REPAIRS.path) if REPAIRS.path and REPAIRS.path.exists() else None,
            REPAIRS.shift_hours, REPAIRS.max_age_hours, REPAIRS.timezone,
            REPAIRS.allow_single_station))


SNAPSHOTS = new_snapshot_cache()


def dashboard_snapshot(at, boiler):
    cache = SNAPSHOTS if SNAPSHOTS.store is STORE else new_snapshot_cache()
    result = cache.get(at, boiler, lambda moment: compute_dashboard_snapshot(moment, boiler))
    return (
        refresh_snapshot_risk(result, boiler)
        if (result.get("cacheSource") in ("postgresql", "memory")
            and result.get("_risk_revision") != cache.risk_identity(boiler))
        else result
    )


def refresh_snapshot_risk(snapshot, boiler):
    """Risk has its own persistent cache and must not invalidate a detector."""
    result = dict(
        snapshot,
        parameters={name: dict(p) for name, p in snapshot.get("parameters", {}).items()},
        overview=dict(snapshot["overview"]),
        summary=dict(snapshot["summary"]),
        unit=dict(snapshot["unit"]),
    )
    at = pd.Timestamp(result["overview"]["asOf"])
    repair = REPAIRS.lookup(boiler.tpp, boiler.unit, at)
    risk = (
        {**classifier_unavailable("Оценка не выполняется: " + repair["operatingStateLabel"],
                                 "not_applicable"), "kind": "classifier"}
        if assessment_paused(repair) else assess_risk(boiler, at)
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
    parameters = snapshot.get("_observation_parameters")
    if parameters is not None and snapshot.get("_review_model_key"):
        value = (
            risk.get("risk")
            if risk.get("status") == "ok" and risk.get("horizonHours") == 168
            else None
        )
        input_key = digest(
            [snapshot["_observation_input_base"], risk.get("_persistentCacheKey"), value]
        )
        try:
            records = STORE.observations(
                boiler.key,
                (boiler.tpp["name"], boiler.unit["name"]),
                at,
                snapshot["_review_model_key"],
                input_key,
                parameters,
                value,
            )
            for param in result["parameters"].values():
                param["observations"] = records.get(param["column"], [])
        except DatabaseUnavailable as exc:
            result["storage"] = {"status": "unavailable", "reason": str(exc)}
            for param in result["parameters"].values():
                param["observations"] = []
    return result


def present_dashboard_snapshot(snapshot, boiler, reviews=None):
    # JSON-only copy; no native model, encoder or telemetry frame is copied.
    result = deepcopy(
        {k: v for k, v in snapshot.items() if k not in ("_timelines", "_window_records")}
    )
    for key in ("_timelines", "_window_records"):
        if key in snapshot:
            result[key] = snapshot[key]  # Read-only graph/data arrays.
    if snapshot.get("_telemetry_state"):
        state = {
            **snapshot["_telemetry_state"],
            **REPAIRS.lookup(boiler.tpp, boiler.unit, pd.Timestamp(snapshot["overview"]["asOf"])),
        }
        for key in ("overview", "summary", "unit"):
            result[key].update(state)
        for key in ("overview", "summary"):
            result[key]["status"] = state.get(
                "operatingStateLabel", state.get("operatingModeLabel")
            )
    parameters = result.get("parameters", {})
    parameters = {name: parameters[name] for name in result.get("_parameter_order", parameters)}
    result["parameters"] = parameters
    model_key = result.get("_review_model_key")
    known_by_column = {}
    reviews_current = reviews is not None
    if reviews is None and STORE.enabled and model_key:
        try:
            reviews = {r["sensor_id"]: r for r in STORE.reviews(boiler.key, model_key)}
            reviews_current = True
        except DatabaseUnavailable as exc:
            result["storage"] = {"status": "unavailable", "reason": str(exc)}
            with PERSISTENCE._review_lock:
                known_by_column = PERSISTENCE._known_reviews.get((boiler.key, model_key), {})
    reviews = reviews or {}
    suppressed = set()
    for param in parameters.values():
        observations = param.get("observations") or []
        review = reviews.get(observations[0]["sensor_id"]) if observations else None
        if not reviews_current:
            review = known_by_column.get(param["column"])
        param["riskLevel"] = param.get("rawRiskLevel", param["riskLevel"])
        PERSISTENCE._decorate(param, review_json(review) if review else None)
        if param["alarmSuppressed"]:
            suppressed.add(param["column"])
    if reviews_current and model_key:
        with PERSISTENCE._review_lock:
            PERSISTENCE._known_reviews[(boiler.key, model_key)] = {
                p["column"]: p["expertReview"] for p in parameters.values()
            }
            PERSISTENCE._known_reviews.move_to_end((boiler.key, model_key))
            while len(PERSISTENCE._known_reviews) > 64:
                PERSISTENCE._known_reviews.popitem(last=False)
    alerts = []
    for alert in result.get("alerts", []):
        if alert.get("column") in suppressed:
            continue
        if alert.get("kind") == "model" and suppressed:
            sensors = [p for p in alert.get("sensors", []) if p.get("column") not in suppressed]
            alert["sensors"] = sensors
            alert["equipment"] = unique_equipment(sensors)
            alert["reasons"] = [f"{p['name']}: отклонение ×{p['ratio']:.1f}" for p in sensors]
            alert["recommendation"] = equipment_recommendation(
                alert["equipment"], "Проверить оборудование котлоагрегата."
            )
        alerts.append(alert)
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


def public_dashboard_payload(payload):
    return {key: value for key, value in payload.items() if not key.startswith("_")}


def dashboard_payload(at, boiler):
    return present_dashboard_snapshot(dashboard_snapshot(at, boiler), boiler)


def restore_dashboard_snapshot(at, boiler):
    """Read a complete saved snapshot; a cache miss never starts native inference."""
    cache = SNAPSHOTS if SNAPSHOTS.store is STORE else new_snapshot_cache()
    cached = cache.get(at, boiler, None)
    if cached is not None and cached.get("_risk_revision") == cache.risk_identity(boiler):
        return cached
    return None


CALCULATIONS = DashboardCalculations(FLEET, dashboard_snapshot, automatic_bundle,
    revision=lambda at, boiler: SNAPSHOTS.revision(at, boiler), restore=restore_dashboard_snapshot)
HOUR_WORKER = ObservationWorker(STORE, FLEET, CALCULATIONS.automatic_hour)


def calculation_response(job, fleet_id=None):
    progress = dict(job.progress(), fleetId=fleet_id)
    if not job.future.done():
        return JSONResponse(
            status_code=202,
            content={"calculation": progress},
            headers={"Retry-After": "1", "Cache-Control": "no-store"},
        )
    if job.future.cancelled():
        raise HTTPException(410, "Расчёт отменён: выберите котёл повторно")
    payload = job.future.result()
    if payload.get("_boiler_key"):
        payload = present_dashboard_snapshot(payload, FLEET.select(*payload["_boiler_key"]))
    return dict(public_dashboard_payload(payload), calculation=progress)


@app.get("/api/calculations/{identifier}", dependencies=[Depends(require_authentication)])
def calculation_status(identifier: str, fleet_id: Optional[str] = None):
    job = CALCULATIONS.queue.find(identifier)
    if job is None:
        raise HTTPException(410, "Расчёт больше не хранится: обновите данные котла")
    return calculation_response(job, fleet_id)


@app.get("/api/dashboard", dependencies=[Depends(require_authentication)])
def get_dashboard_data(
    tpp_id: Optional[str] = Query(None),
    ka_id: Optional[str] = Query(None),
    at: Optional[str] = Query(None),
    progressive: bool = False,
    refresh: bool = False,
    client_id: Optional[str] = Query(None, max_length=80),
    focus_seq: int = Query(0, ge=0),
):
    boiler = check_selection(tpp_id, ka_id)
    moment = parse_at(at)
    if not progressive:
        return public_dashboard_payload(dashboard_payload(moment, boiler))
    run, job = CALCULATIONS.begin(
        moment, boiler, refresh=refresh, client_id=client_id, focus_seq=focus_seq
    )
    return calculation_response(job, run.id)


@app.get("/api/parameters", dependencies=[Depends(require_authentication)])
def get_parameters(
    tpp_id: Optional[str] = Query(None),
    ka_id: Optional[str] = Query(None),
    at: Optional[str] = Query(None),
):
    boiler = check_selection(tpp_id, ka_id)
    payload = dashboard_payload(parse_at(at), boiler)
    return dict(
        parameters=payload["parameters"],
        states=payload["summary"].get("states", []),
        equipment=payload["overview"].get("equipmentName"),
        lastUpdate=payload["overview"].get("asOf"),
        totalRecords=payload["overview"].get("observationHours", 0),
    )


@app.get("/api/parameter/{param_name:path}", dependencies=[Depends(require_authentication)])
def get_parameter(
    param_name: str,
    tpp_id: Optional[str] = Query(None),
    ka_id: Optional[str] = Query(None),
    at: Optional[str] = Query(None),
):
    """Один параметр: оценка модели и ряд окна показа (значение, ожидание и коридор нормы режима)."""
    boiler = check_selection(tpp_id, ka_id)
    payload = dashboard_payload(parse_at(at), boiler)
    param = payload["parameters"].get(param_name) or next(
        (p for p in payload["parameters"].values() if p["column"] == param_name), None
    )
    if param is None:
        raise HTTPException(404, "Параметр не найден")
    result = dict(
        param,
        timeline=payload.get("_timelines", {}).get(param["column"], []),
        windowHours=payload["overview"].get("observationHours"),
        asOf=payload["overview"].get("asOf"),
    )
    return result


def window_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records = df.reset_index().to_dict(orient="records")
    for record in records:
        for key, value in record.items():
            if value is None or (not isinstance(value, str) and pd.isna(value)):
                record[key] = None
            elif isinstance(value, pd.Timestamp):
                record[key] = value.isoformat()
    return records


@app.get("/api/columns", dependencies=[Depends(require_authentication)])
def get_columns(
    tpp_id: Optional[str] = Query(None),
    ka_id: Optional[str] = Query(None),
    at: Optional[str] = Query(None),
):
    boiler = check_selection(tpp_id, ka_id)
    payload = dashboard_payload(parse_at(at), boiler)
    parameters = {p["column"]: p for p in payload["parameters"].values()}
    rows = payload.get("_window_records", [])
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
                hasData=any(row.get(col) is not None for row in rows),
                modelRole=(param.get("model") or {}).get("role"),
            )
        )
    return dict(
        columns=columns, equipment=payload["overview"].get("equipmentName"), total=len(columns)
    )


def snapshot_window(payload):
    frame = pd.DataFrame(payload.get("_window_records", []))
    if TIME_COLUMN in frame:
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop(TIME_COLUMN)), name=TIME_COLUMN)
    return frame.reindex(columns=payload.get("_window_columns", frame.columns))


@app.get("/api/data", dependencies=[Depends(require_authentication)])
def get_data(
    tpp_id: Optional[str] = Query(None),
    ka_id: Optional[str] = Query(None),
    at: Optional[str] = Query(None),
    columns: Optional[str] = None,
    limit: int = Query(100, ge=1, le=5000),
    offset: int = Query(0, ge=0),
):
    """Часовые данные окна показа с постраничной выдачей."""
    boiler = check_selection(tpp_id, ka_id)
    df = snapshot_window(dashboard_payload(parse_at(at), boiler))
    if columns:
        selected = [c.strip() for c in columns.split(",") if c.strip() in df.columns]
        if selected:
            df = df[selected]
    return {
        "data": window_records(df.iloc[offset : offset + limit]),
        "total": len(df),
        "limit": limit,
        "offset": offset,
    }


@app.get("/api/export", dependencies=[Depends(require_authentication)])
def export_data(
    tpp_id: Optional[str] = Query(None),
    ka_id: Optional[str] = Query(None),
    at: Optional[str] = Query(None),
    format: str = Query("json", pattern="^(json|csv)$"),
):
    """Экспорт часовых данных окна показа."""
    boiler = check_selection(tpp_id, ka_id)
    df = snapshot_window(dashboard_payload(parse_at(at), boiler))
    if format == "csv":
        return PlainTextResponse(
            content=df.reset_index().to_csv(index=False),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="ka_export.csv"'},
        )
    records = window_records(df)
    return {"data": records, "count": len(records)}


# ============================================================================
# Раздача собранного SPA (если выполнена сборка фронтенда)
# ============================================================================
if (DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=DIST_DIR / "assets"), name="assets")


@app.get("/", include_in_schema=False)
async def serve_index():
    """Отдаёт собранный SPA либо справочную информацию об API."""
    index_file = DIST_DIR / "index.html"
    if index_file.exists():
        return FileResponse(
            index_file, headers={"Cache-Control": "no-cache, max-age=0, must-revalidate"}
        )
    return {
        "name": "Предиктивный дашборд API",
        "version": app.version,
        "status": "running",
        "docs": "/docs",
        "hint": "Сборка фронтенда не найдена. Выполните: cd predictive_maintenance_dashboard && npm run build",
    }


@app.get("/{path:path}", include_in_schema=False)
async def serve_spa(path: str):
    """SPA fallback — отдаёт index.html для всех фронтенд-роутов (/login, /dashboard и т.д.)."""
    # Исключаем API-роуты и статику — они обрабатываются раньше
    if path.startswith("api/") or path.startswith("docs") or path.startswith("auth/"):
        # API и docs — вернуть 404 вместо index.html
        from fastapi.responses import PlainTextResponse

        return PlainTextResponse("Not Found", status_code=404)
    index_file = DIST_DIR / "index.html"
    if index_file.exists():
        return FileResponse(
            index_file, headers={"Cache-Control": "no-cache, max-age=0, must-revalidate"}
        )
    return PlainTextResponse("Not Found", status_code=404)


# ============================================================================
# Точка входа
# ============================================================================
if __name__ == "__main__":
    line = "=" * 62
    print(line)
    print("Предиктивный дашборд — Backend API")
    print(line)
    for boiler in FLEET.boilers:
        service = boiler.service
        print(f"{boiler.tpp['name']} / {boiler.unit['name']}")
        print(f"  Данные: {service.hourly_path}")
        print(f"  Модель: {service.model_root}; вид: {service.view_name}")
        print(f"  История: {service.history_h or 'вся доступная'} ч; окно: {service.window_h} ч")
        try:
            months = sorted(service.months())
            print(f"  Модели месяцев: {len(months)} (без них прошлые месяцы не оцениваются)")
        except DataUnavailable as exc:
            print(f"  Модель недоступна: {exc}")
    print(f"SPA (dist):  {'найден' if (DIST_DIR / 'index.html').exists() else 'не собран'}")
    print(f"Дашборд:    http://localhost:{PORT}")
    print(f"API-доки:   http://localhost:{PORT}/docs")
    print(line)
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
