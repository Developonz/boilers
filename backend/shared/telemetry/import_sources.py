"""Read and validate telemetry source metadata and sensor-to-equipment links."""

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from unicodedata import normalize

import pandas as pd
import pyarrow.parquet as pq


def key(value):
    return " ".join(str(value).strip().casefold().split())


def read_records(path):
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        frame = pd.read_excel(path, dtype=str, keep_default_na=False)
    else:
        for encoding in ("utf-8-sig", "cp1251"):
            try:
                frame = pd.read_csv(
                    path, encoding=encoding, sep=None, engine="python",
                    dtype=str, keep_default_na=False,
                )
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError(f"Не удалось прочитать {path}")
    return [{key(name): str(value).strip() for name, value in row.items()}
            for row in frame.to_dict("records")]


def field(row, *names):
    return next((row[name] for name in names if row.get(name)), "")


LABEL_COLUMNS = {"Состояние", "_Заявка", "_Тип", "_Категория"}
BOILER_PREFIX = re.compile(r"^(?:[КK][АA]?|котлоагрегат|кот[её]л)\s*[-–—№]?\s*(\d+)", re.IGNORECASE)


def boiler_number(name):
    match = BOILER_PREFIX.match(name.strip())
    return int(match[1]) if match else None


@dataclass(frozen=True)
class Sensor:
    opc: str
    column: str
    name: str
    unit: str | None
    kind: str
    position: int | None


@dataclass
class BoilerInput:
    registry_id: int
    station_id: str
    station_name: str
    boiler_id: str
    boiler_name: str
    data: Path
    sensors: list
    legacy_station_id: str | None = None

    @property
    def scope(self):
        return self.registry_id


def source_path(root, value):
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def input_paths(row, root):
    data = source_path(root, row["parquet_path"])
    registry = row["sensor_catalog_path"]
    return data, source_path(root, registry) if registry else data.with_name("sensors.csv")


def physical_sensors(path, registry):
    columns = pq.ParquetFile(path).schema_arrow.names
    if columns.count("TimeValue") != 1 or len({str(name).strip() for name in columns}) != len(columns):
        raise ValueError(f"{path}: ожидается одна колонка TimeValue и уникальные заголовки")
    reserved = LABEL_COLUMNS | {"TimeValue"}
    positions = {name: number for number, name in enumerate(columns) if name not in reserved}
    normalized = defaultdict(list)
    for name in positions:
        normalized[key(normalize("NFC", name))].append(name)
    channels = {}
    opcs = set()
    for row in read_records(registry):
        declared = field(row, "col", "source_column", "column")
        column = declared
        if column not in positions:
            matches = normalized.get(key(normalize("NFC", declared)), [])
            if len(matches) > 1:
                raise ValueError(f"{registry}: канал {declared!r} неоднозначен в {path.name}: {matches}")
            if matches:
                column = matches[0]
        opc = field(row, "kod_itemopc", "kod itemopc", "kod")
        kind = key(field(row, "kind", "signal_type"))
        if not declared or not opc or kind not in {"num", "text", "numeric", "categorical"}:
            raise ValueError(f"{registry}: для {column!r} нужны имя канала, Kod_ItemOPC и тип сигнала")
        if column in channels or opc in opcs or declared in reserved:
            raise ValueError(f"{registry}: повтор или служебное поле {column!r} / {opc!r}")
        channels[column] = Sensor(
            opc, column, field(row, "name", "sensor_name", "наименование opc-показателя") or declared,
            field(row, "unit", "ед. изм.") or None,
            "numeric" if kind in {"numeric", "num"} else "categorical", positions.get(column),
        )
        opcs.add(opc)
    unexpected = positions.keys() - channels.keys()
    if unexpected:
        raise ValueError(
            f"{path}: колонки без однозначного OPC-кода в {registry.name}: {sorted(unexpected)[:20]}. "
            "Проверьте, что реестр и Parquet относятся к одной выгрузке."
        )
    if not positions:
        raise ValueError(f"{path}: нет столбцов физических датчиков.")
    return sorted(channels.values(), key=lambda sensor: sensor.position if sensor.position is not None else len(columns))


def input_sources(store, boiler_ids):
    rows = store.catalog_import_sources(boiler_ids)
    missing = set(boiler_ids) - {row["registry_id"] for row in rows}
    if missing:
        raise ValueError(f"Нет boiler_import_sources для котлов: {sorted(missing)}")
    if not rows:
        raise ValueError("Сначала заполните boiler_import_sources в PostgreSQL")
    return rows


def load_inputs(store, root, boiler_ids=(), *, rows=None):
    boilers = []
    rows = input_sources(store, boiler_ids) if rows is None else rows
    for row in rows:
        data, registry = input_paths(row, root)
        boilers.append(BoilerInput(
            row["registry_id"], row["tpp_id"], row["tpp_name"], row["ka_id"], row["name"],
            data, physical_sensors(data, registry), row.get("legacy_station_id"),
        ))
    return boilers


def equipment_links(boilers, path):
    by_opc, by_name = defaultdict(list), defaultdict(list)
    boiler_numbers = {}
    for boiler in boilers:
        number = boiler_number(boiler.boiler_id)
        boiler_numbers[boiler.scope] = number if number is not None else boiler_number(boiler.boiler_name)
        for sensor in boiler.sensors:
            by_opc[sensor.opc].append((boiler, sensor))
            for name in {key(sensor.column), key(sensor.name)}:
                by_name[name].append((boiler, sensor))
    links = defaultdict(set)
    names = {}
    unmatched = []
    rows = read_records(path)
    if rows and not (
        {"kod_itemopc", "kod itemopc", "kod", "source_column", "col", "sensor_name",
         "наименование opc-показателя"} & rows[0].keys()
        and {"equipment_id", "equipment_code", "код оборудования"} & rows[0].keys()
        and {"equipment_name", "оборудование / элемент"} & rows[0].keys()
    ):
        raise ValueError(f"{path}: не найдены колонки канала, кода и названия оборудования")
    for line, row in enumerate(rows, 2):
        opc = field(row, "kod_itemopc", "kod itemopc", "kod")
        name = field(row, "source_column", "col", "sensor_name", "наименование opc-показателя")
        if not (opc or name):
            continue
        station_name = field(row, "station_name", "tpp_name", "тэц")
        old_station_id = field(row, "tpp_id") if not station_name else ""
        station = key(station_name or old_station_id or field(row, "station_id"))
        boiler_scope = key(field(row, "ka_id", "boiler_id", "котёл", "котлоагрегат"))
        number = boiler_number(boiler_scope or name)
        candidates = by_opc[opc] if opc else by_name[key(name)]
        if boiler_scope:
            exact = [(b, s) for b, s in candidates if boiler_scope in {key(b.boiler_id), key(b.boiler_name)}]
            candidates = exact or [(b, s) for b, s in candidates if number is not None
                                   and boiler_numbers[b.scope] == number]
        elif number is not None:
            candidates = [(b, s) for b, s in candidates if boiler_numbers[b.scope] == number]
        matches = candidates
        if station:
            legacy = [(b, s) for b, s in candidates if old_station_id and b.legacy_station_id
                      and station == key(b.legacy_station_id)]
            matches = legacy or [(b, s) for b, s in candidates if station in {key(b.station_id), key(b.station_name)}]
        if not matches:
            unmatched.append((line, f"{opc} ({name})" if opc and name else opc or name))
            continue
        if len(matches) > 1:
            scopes = ", ".join(f"{b.station_name} / {b.boiler_id}" for b, _ in matches)
            raise ValueError(
                f"{path}:{line}: неоднозначная привязка {opc or name!r} ({name!r}). "
                f"Подходящие котлы: {scopes}. Уточните ka_id или tpp_name."
            )
        boiler, sensor = matches[0]
        code = field(row, "equipment_id", "equipment_code", "код оборудования")
        equipment = field(row, "equipment_name", "оборудование / элемент")
        if not code and not equipment:
            continue
        if not code or not equipment:
            raise ValueError(f"{path}:{line}: у связанного оборудования должны быть код и название")
        scope = (boiler.registry_id, code)
        if names.setdefault(scope, equipment) != equipment:
            raise ValueError(f"{path}:{line}: у оборудования {scope} разные названия")
        links[boiler.scope].add((sensor.opc, code, equipment))
    return links, unmatched
