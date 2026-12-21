"""Shared repair annotations for file and database dataset builders.

Unit-name matching and ticket-time readers intentionally stay in their source
adapters: those inputs have different parsing contracts.
"""

import ast
import json
import re

import pandas as pd

LAT2CYR = str.maketrans("ABCEHKMOPTX", "АВСЕНКМОРТХ")
RESERVE_TYPES = ("ХР", "ВПр", "ЗРР", "ИСП")

ST_NODATA, ST_WORK, ST_RES, ST_PLAN, ST_FAIL = (
    "Нет данных",
    "Работа",
    "Резерв",
    "Плановый ремонт",
    "Аварийный ремонт",
)

STATES = [
    ST_NODATA,
    ST_WORK,
    ST_RES,
    ST_PLAN,
    ST_FAIL,
]

TYPES = {
    "СР": "средний ремонт",
    "ТР": "текущий ремонт",
    "ХР": "холодный резерв",
    "КР": "капитальный ремонт",
    "ВПр": "вынужденный простой",
    "ЗРР": "заявленный режим работы",
    "АР": "аварийный ремонт",
    "ИСП": "испытания",
}

EXCLUDE_STATUS = r"отклон|отмен|аннул|удал"


def parse_json(v):
    """JSON из ячейки: обычный, с одинарными кавычками или «дважды закодированный» (строка внутри строки)."""
    for _ in range(3):
        if isinstance(v, (list, dict)) or v is None:
            return v
        if not isinstance(v, str) or not v.strip():
            return None
        try:
            v = json.loads(v)
        except Exception:
            try:
                v = ast.literal_eval(v)
            except Exception:
                return None
    return v if isinstance(v, (list, dict)) else None


def repair_type(s):
    """Тип заявки: сокращение («ТР», «ВПр») или полное название («Текущий ремонт») -> сокращение; иначе как есть."""
    s0 = re.sub(r"\s+", " ", str(s or "")).strip()
    k = s0.upper().translate(LAT2CYR).replace(".", "").replace(" ", "")
    for key, full in TYPES.items():
        if k == key.upper() or full in s0.lower():
            return key
    return s0


def repair_category(s):
    low = str(s or "").strip().lower()
    if low.startswith("внеплан"):
        return "Внеплановый"
    if low.startswith("план"):
        return "Плановый"
    if low in ("но", "н/о") or low.startswith("неотлож"):
        return "НО"
    if low in ("ав",) or low.startswith("аварий"):
        return "АВ"
    return str(s or "").strip()


def state_of(typ, cat):
    if typ in RESERVE_TYPES:
        return ST_RES
    return ST_PLAN if cat == "Плановый" else ST_FAIL


def snapshot_dates(s):
    """Столбец «Дата» файла заявок -> Timestamp. Каждая строка разбирается по своему виду: «2025-01-05[ 10:00]»
    (год первым) или «05.01.2024[ 10:00[:00]]» (день первым). Иначе pandas угадывает один формат по первым строкам,
    и строки в другом формате (например, за другие годы) молча пропадают, а «05.01» читается как 5 мая."""
    s = pd.Series(s, dtype=object).astype(str).str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    iso = s.str.match(r"^\d{4}-\d{1,2}-\d{1,2}")
    dot = s.str.match(r"^\d{1,2}\.\d{1,2}\.\d{2,4}")
    if iso.any():
        out[iso] = pd.to_datetime(s[iso], format="ISO8601", errors="coerce")
    if dot.any():
        out[dot] = pd.to_datetime(s[dot], format="mixed", dayfirst=True, errors="coerce")
    rest = ~iso & ~dot & s.ne("")
    if rest.any():
        out[rest] = pd.to_datetime(s[rest], format="mixed", dayfirst=True, errors="coerce")
    return out
