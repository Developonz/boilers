"""Merge new estimates into an existing pair of monitoring workbooks."""

from pathlib import Path

import pandas as pd

from ..reporting.monitoring import HEADERS, KTS_HEADERS

HOUR_KEY = ["timestamp", "station_name", "boiler_name"]
RISK_LABELS = {"Да": True, "Нет": False, "Нет оценки": pd.NA, None: pd.NA}
GROUPED_SUFFIX = "__grouped.xlsx"


def base_path(output, base_file):
    if base_file:
        path = Path(base_file).expanduser().resolve()
    else:
        choices = sorted(Path(output).glob("monitoring_*" + GROUPED_SUFFIX))
        if len(choices) != 1:
            raise ValueError(
                "Укажите MONITORING_BASE_FILE — конкретный файл __grouped.xlsx. "
                f"В папке вывода найдено подходящих файлов: {len(choices)}."
            )
        path = choices[0]
    if not path.name.endswith(GROUPED_SUFFIX):
        raise ValueError("Базовый файл должен оканчиваться на __grouped.xlsx")
    return path


def read_base(output, base_file):
    from openpyxl import load_workbook

    path = base_path(output, base_file)
    book = load_workbook(path, read_only=True, data_only=True)
    records = []
    try:
        for sheet in book:
            if sheet.title != "Мониторинг" and not sheet.title.startswith("Мониторинг "):
                continue
            values = iter(sheet.values)
            headers = list(next(values, ()))
            if headers not in (HEADERS, [*HEADERS, *KTS_HEADERS]):
                raise ValueError(f"{sheet.title}: неожиданные столбцы мониторинга в {path.name}")
            for row_number, row in enumerate(values, 2):
                if all(value is None for value in row):
                    continue
                padded = (*row, *([None] * (len(headers) - len(row))))
                when, station, unit, risk, equipment = padded[:5]
                moment = pd.Timestamp(when)
                if (
                    pd.isna(moment)
                    or moment != moment.floor("h")
                    or moment.tz is not None
                    or not station
                    or not unit
                    or risk not in RISK_LABELS
                ):
                    raise ValueError(
                        f"{sheet.title}, строка {row_number}: неверный час, котёл или риск"
                    )
                names = str(equipment).splitlines() if equipment else []
                boiler_kts, sensor_kts = padded[5:7] if len(headers) > 5 else (None, None)
                sensor_values = str(sensor_kts).splitlines() if sensor_kts is not None else []
                if sensor_values and len(sensor_values) != len(names):
                    raise ValueError(
                        f"{sheet.title}, строка {row_number}: КТС датчиков не совпадают со списком оборудования"
                    )
                scores = {name: _score(value) for name, value in zip(names, sensor_values)}
                records.append(
                    dict(
                        timestamp=moment,
                        station_name=str(station),
                        boiler_name=str(unit),
                        risk=RISK_LABELS[risk],
                        equipment_names=names,
                        boiler_kts=_score(boiler_kts),
                        sensor_kts={
                            name: value for name, value in scores.items() if value is not None
                        },
                    )
                )
    finally:
        book.close()
    if not records:
        raise ValueError(f"В {path.name} нет строк мониторинга")
    base = pd.DataFrame.from_records(records)
    if base.duplicated(HOUR_KEY).any():
        raise ValueError("У сгруппированного файла повторяется дата, ТЭЦ и котёл")
    base["risk"] = base["risk"].astype("boolean")
    base["boiler_kts"] = base["boiler_kts"].astype("Float64")
    return base, path.parent, path.name[: -len(GROUPED_SUFFIX)]


def _score(value):
    if value is None or str(value).strip() in {"", "—", "-"}:
        return None
    score = float(value)
    if not 0 <= score <= 100:
        raise ValueError(f"КТС вне диапазона 0–100: {value}")
    return int(score) if score.is_integer() else score


def merge_hours(base, calculated, mode):
    """Keep all original row keys and replace only successful requested outputs."""
    result = base.set_index(HOUR_KEY)
    updates = calculated.set_index(HOUR_KEY)
    common = result.index.intersection(updates.index)
    updates = updates.loc[common]
    if mode == "overwrite":
        known = updates["risk"].dropna()
        result.loc[known.index, "risk"] = known
        count = len(known)
    else:
        known = updates["boiler_kts"].dropna()
        result.loc[known.index, "boiler_kts"] = known
        for key, values in updates["sensor_kts"].items():
            if values:
                result.at[key, "sensor_kts"] = {**result.at[key, "sensor_kts"], **values}
        count = len(known)
    return result.reset_index(), count, len(common)
