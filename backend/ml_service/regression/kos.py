"""Н-ИТЭЦ КА (КТС).xlsx, КА!V43:W50 и V52. Баллы на шкале 0…100."""

import os
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from shared.telemetry.kos_source import KosSource, kos_enabled, station_id
from shared.telemetry.repair_states import _unit

VERSION = "nitec-ka1-kos-v2"
# Первыми идут готовые фактические показатели. Вложенный кортеж — среднее всех точек.
SOURCES = {
    "КПД": (10, ("КПД", "КПД котла", "КПД брутто", "КПД котла брутто")),
    "Температура уходящих газов": (
        20,
        (
            "Тух средняя",
            "Тух",
            "Температура уходящих газов средняя",
            "Температура уходящих газов",
            ("Т газа слева после ВЗП", "Т газа справа после ВЗП"),
            (
                "Температура уходящих газов за ВЗП слева",
                "Температура уходящих газов за ВЗП посередине",
                "Температура уходящих газов за ВЗП справа",
            ),
        ),
    ),
    "Избыток воздуха за пароперегревателем": (
        20,
        (
            "Коэффициент избытка воздуха за пароперегревателем",
            "Избыток воздуха за пароперегревателем",
            "Коэффициент избытка воздуха за ПП",
            "Избыток воздуха за ПП",
            "Альфа ПП",
            "αпп",
            "Альфа",
        ),
    ),
    "Присосы воздуха в конвективную шахту": (
        20,
        (
            "Присосы воздуха в конвективную шахту",
            "Присос воздуха в конвективную шахту",
            "Присосы воздуха в КШ",
            "Присос воздуха в КШ",
            "Присосы в КШ",
            "Присосы в конвективную шахту",
            "Присосы воздуха в конвективной шахте",
            "Δαкш",
        ),
    ),
    "Разрежение вверху топки": (
        20,
        (("Разрежение в топке слева", "Разрежение в топке справа"),),
    ),
    "Потери тепла с механическим недожогом": (
        10,
        (
            "Q4",
            "Q4 факт",
            "Потери тепла с механическим недожогом",
            "Потери теплоты с механическим недожогом",
            "Потери тепла с механическим недожогом Q4",
        ),
    ),
}


def normalize(name):
    name = re.sub(r"^\s*(?:[кk][аa]?|кот[её]л)\s*[-–—№ ]*\d+\s*", "", name.casefold())
    name = name.replace("разряжение", "разрежение").replace("t", "т")
    name = re.sub(
        r"\b(факт|фактический|фактическая|фактическое|среднее значение)\b", "", name
    )
    return re.sub(r"[\W_]+", "", name)


@lru_cache(maxsize=32)
def resolve(names):
    lookup = {}
    for column, name in names:
        for label in (column, name):
            if label:
                lookup.setdefault(normalize(label), set()).add(column)
    result = {}
    for title, (_, alternatives) in SOURCES.items():
        result[title] = ()
        for option in alternatives:
            group = (option,) if isinstance(option, str) else option
            matches = [lookup.get(normalize(item), set()) for item in group]
            if all(matches):
                if all(len(m) == 1 for m in matches):
                    cols = tuple(next(iter(m)) for m in matches)
                    if len(set(cols)) == len(cols):
                        result[title] = cols
                break
    return result


def coefficients(values):
    efficiency, gas, alpha, leak, draft, q4 = values

    def lower(r, a, b, c):
        return np.select([r < a, r < b, r < c], [0, 0.4, 0.7], default=1.0)

    def upper(r, a, b, c):
        return np.select([r > a, r > b, r > c], [0, 0.4, 0.7], default=1.0)

    return (
        lower(efficiency / 91.54, 0.90, 0.95, 0.98),
        np.where(
            gas <= 141,
            lower(gas / 141, 0.75, 0.85, 0.95),
            upper(gas / 151.3, 1.40, 1.30, 1.15),
        ),
        np.where(
            alpha <= 1.24,
            lower(alpha / 1.24, 0.90, 0.95, 0.97),
            upper(alpha / 1.41, 1.50, 1.20, 1.10),
        ),
        # AH47 содержит текст «-». SUMPRODUCT учитывает его как ноль.
        np.where(leak <= 0.1, 0.0, upper(leak / 0.146, 3.5, 2.1, 1.4)),
        np.where(
            draft <= -5,
            upper(draft / -5, 2, 1.5, 1.2),
            lower(draft / -3, 0.05, 0.35, 0.67),
        ),
        upper(q4 / 0.37, 3.5, 2, 1.5),
    )


def target(station, name):
    return str(station) == station_id() and _unit(name) == "К-1"


def use_kos(service):
    return kos_enabled() and getattr(
        service, "use_kos", _unit(getattr(service, "model_unit", "")) == "К-1"
    )


def leakage_divisor():
    value = os.getenv("KHD_KOS_LEAKAGE_DIVISOR", "1").strip()
    if value not in {"1", "100"}:
        raise ValueError("KHD_KOS_LEAKAGE_DIVISOR должен быть 1 или 100")
    return int(value)


def method(service):
    if not use_kos(service):
        return "aakr-ratio-v1"
    source = KosSource.from_env()
    if not source:
        return VERSION + "-local"
    suffix = "-percent" if leakage_divisor() == 100 else ""
    return VERSION + "-" + source.key + suffix


def aakr_health(ratios, service):
    good, zero = service.health_good, service.health_zero
    x = ratios.to_numpy(dtype=float, na_value=np.nan)
    y = np.interp(x, [good, 1, zero], [100.0, 50.0, 0.0])
    return pd.Series(np.where(np.isfinite(x), np.rint(y), np.nan), index=ratios.index)


def external_facts(source, config, index):
    store = source.store
    with store.connection() as conn:
        rows = conn.execute(
            """SELECT at_hour,alpha,leakage FROM kos_hourly
            WHERE boiler_id=%s AND source_key=%s AND at_hour BETWEEN %s AND %s""",
            (
                source.boiler_id,
                config.key,
                store.timestamp(index.min()),
                store.timestamp(index.max()),
            ),
        ).fetchall()
    values = pd.DataFrame(rows, columns=["at_hour", "alpha", "leakage"])
    values.index = (
        pd.to_datetime(values.pop("at_hour"), utc=True)
        .dt.tz_convert(store.settings.timezone)
        .dt.tz_localize(None)
    )
    return values.reindex(index)


class Kos:
    def __init__(self, frame, source=None):
        catalog = getattr(source, "catalog", {})
        self.channels = resolve(
            tuple((c, (catalog.get(c) or {}).get("name")) for c in frame)
        )
        self.channels = self.channels.copy()
        config = KosSource.from_env() if hasattr(source, "store") else None
        extra = external_facts(source, config, frame.index) if config else None
        divisor = leakage_divisor() if config else 1
        facts = []
        for j, (title, cols) in enumerate(self.channels.items()):
            if extra is not None and j in (2, 3):
                name = config.alpha if j == 2 else config.leakage
                scale = divisor if j == 3 else 1
                self.channels[title] = ("КХД · " + name + (" ÷ 100" if scale == 100 else ""),)
                values = extra.iloc[:, j - 2].to_numpy(dtype=float, na_value=np.nan)
                facts.append(values / scale)
                continue
            if not cols:
                facts.append(np.full(len(frame), np.nan))
                continue
            data = frame[list(cols)].apply(pd.to_numeric, errors="coerce")
            facts.append(
                data.mean(axis=1, skipna=False).to_numpy(dtype=float, na_value=np.nan)
            )
        self.facts = np.array(facts)
        valid = np.isfinite(self.facts)
        weights = np.array([w for w, _ in SOURCES.values()])
        self.parts = np.where(valid, coefficients(self.facts), np.nan)
        self.coverage = weights @ valid
        self.minimum = np.rint(weights @ np.nan_to_num(self.parts)).astype(int)
        self.scores = pd.Series(
            np.where(self.coverage == 100, self.minimum, np.nan), index=frame.index
        )

    def details(self, i=-1):
        low = int(self.minimum[i])
        coverage = int(self.coverage[i])
        parts = []
        for j, (title, (weight, _)) in enumerate(SOURCES.items()):
            value = self.facts[j, i]
            parts.append(
                {
                    "title": title,
                    "weight": weight,
                    "columns": self.channels[title],
                    "fact": float(value) if np.isfinite(value) else None,
                    "coefficient": float(self.parts[j, i])
                    if np.isfinite(value)
                    else None,
                }
            )
        return {
            "coverage": coverage,
            "minimum": low,
            "maximum": low + 100 - coverage,
            "parts": parts,
        }
