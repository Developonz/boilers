"""Physical channel names, Excel roles and unit-aware dataset mapping."""

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import STATE_COL

IMBALANCE_RX = re.compile("\\bнебаланс\\s+пар\\s*/\\s*вода\\b", re.IGNORECASE)


def canonical_name(name, unit=None):
    text = unicodedata.normalize("NFKC", str(name))
    text = re.sub("[\u200b\u200c\u200d\u2060\ufeff]", "", text)
    text = " ".join(text.replace("\xa0", " ").split()).lower().replace("ё", "е")
    if is_imbalance_name(text):
        return "небаланс пар/вода"
    text = re.sub("^[кk][аa]?\\s*[-–]?\\s*\\d+\\s*", "", text)
    for short, full in [
        ("[тt]|темп\\.?|т-ра", "температура"),
        ("f|расх\\.?", "расход"),
        ("[рp]|давл\\.?", "давление"),
    ]:
        text = re.sub(f"^(?:{short})(?=\\s|$)", full, text)
    text = re.sub("n\\s*[сc]\\s*[тt]", "nст", text)
    if "небаланс" in text:
        text = re.sub("пар\\s*/\\s*вода", "пар/вода", text)
    number = re.search("\\d+", str(unit))
    if number:
        text = re.sub(
            f"\\b(дв|дс|дрг|мв|ммт|псу|вгд)\\s*-?\\s*{number[0]}(?=[а-яa-z\\s-]|$)", "\\1-#", text
        )
    return " ".join(text.split())


def is_imbalance_name(name):
    text = unicodedata.normalize("NFKC", str(name)).lower()
    text = re.sub("[\u200b\u200c\u200d\u2060\ufeff]", "", text)
    return bool(IMBALANCE_RX.search(text))


def read_roles(path, unit):
    import openpyxl

    number = re.search("\\d+", unit)[0]
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        sheets = [
            s for s in wb if re.search("\\d+", s.title) and re.search("\\d+", s.title)[0] == number
        ]
        if len(sheets) != 1:
            raise ValueError(f"{unit}: нужен один лист Excel, найдено {[s.title for s in sheets]}")
        rows = iter(sheets[0].values)
        header = {str(v).strip().lower(): i for i, v in enumerate(next(rows)) if v is not None}
        if not {"col", "роль"} <= set(header):
            raise ValueError("В Excel нужны столбцы col и роль.")
        result = []
        aliases = {
            "проверять": "target",
            "условие": "condition",
            "состояние": "state",
            "нагрузка": "load",
            "исключить": "exclude",
        }
        for values in rows:

            def get(key, default=None):
                return (
                    values[header[key]] if key in header and header[key] < len(values) else default
                )

            original = get("col")
            if not original:
                continue
            role = str(get("роль") or "проверять").strip().lower()
            role = aliases.get(role, role)
            if role not in {"target", "condition", "state", "load", "exclude"}:
                raise ValueError(f"{unit}: неизвестная роль {role}: {original}")
            declared_key = str(get("общий параметр") or original).strip()
            result.append(
                dict(
                    original=str(original).strip(),
                    role=role,
                    key=canonical_name(declared_key, unit),
                    declared_key=declared_key,
                    units=str(get("единица") or "").strip(),
                )
            )
        return result
    finally:
        wb.close()


def align_load_roles(rows_by_unit, enabled=True):
    """Align explicitly declared steam-load channels, keeping physical headers in the audit."""
    rows_by_unit = {unit: [dict(row) for row in rows] for unit, rows in rows_by_unit.items()}
    for unit, rows in rows_by_unit.items():
        components = [row for row in rows if row["role"] == "load"]
        if len(components) <= 1:
            continue
        declared = {row["units"].strip().casefold() for row in components if row["units"].strip()}
        if len(declared) > 1 or not all(any("расход" in canonical_name(row[field], unit)
                                            and "пар" in canonical_name(row[field], unit)
                                            for field in ("key", "original"))
                                        for row in components):
            raise ValueError(f"{unit}: суммировать можно только расходы пара в одинаковых единицах")
        sources = [row["original"] for row in components]
        if len(set(sources)) != len(sources):
            raise ValueError(f"{unit}: компонент нагрузки указан повторно")
        for row in components:
            row["role"] = "condition"
            if row["key"] == "нагрузка котла":
                row["key"] = canonical_name(row["original"], unit)
        rows.append(dict(original="Паровая нагрузка котла", key="нагрузка котла",
                         declared_key="нагрузка котла", role="load",
                         units=next(iter(declared), ""), sources=sources))
    loads = {unit: [r for r in rows if r["role"] == "load"] for unit, rows in rows_by_unit.items()}
    if any((len(rows) != 1 for rows in loads.values())):
        raise ValueError(
            "У каждого котла должна быть ровно одна роль «нагрузка»: "
            + "; ".join((f"{u}: {len(rows)}" for u, rows in loads.items()))
        )
    keys = {rows[0]["key"] for rows in loads.values()}
    if len(keys) == 1:
        return (rows_by_unit, False)
    detail = "; ".join((f"{u}: {rows[0]['original']}" for u, rows in loads.items()))
    steam_flow = all(
        (
            bool(rows[0].get("sources")) or (
                "расход" in canonical_name(rows[0]["original"], unit)
                and "пар" in canonical_name(rows[0]["original"], unit)
            )
            for unit, rows in loads.items()
        )
    )
    units = {
        rows[0]["units"].strip().lower() for rows in loads.values() if rows[0]["units"].strip()
    }
    if not enabled or not steam_flow or len(units) > 1:
        raise ValueError(
            "Не сопоставлены нагрузки группы. Проверьте общий параметр и единицы в Excel. " + detail
        )
    result = {
        unit: [dict(r, key="нагрузка котла") if r["role"] == "load" else dict(r) for r in rows]
        for unit, rows in rows_by_unit.items()
    }
    return (result, True)


def map_frame(raw, rows, unit):
    exact, normalized = ({}, {})
    imbalance_columns = [column for column in raw if is_imbalance_name(column)]
    for column in raw:
        exact.setdefault(" ".join(str(column).split()), []).append(column)
        normalized.setdefault(canonical_name(column, unit), []).append(column)
    mapping, roles, units, audit = ({}, {}, {}, [])
    derived = {}
    for row in rows:
        key = canonical_name(row["key"], unit)
        row = dict(row, key=key)
        if row.get("sources"):
            components = []
            for source in row["sources"]:
                found = (exact.get(" ".join(source.split()), [])
                         or normalized.get(canonical_name(source, unit), []))
                if len(found) != 1:
                    raise ValueError(f"{unit}: не найден однозначный компонент нагрузки {source}")
                components.append(found[0])
            from .load import load_from_components

            derived[key] = load_from_components(raw[components], {"column": key, "sources": components})[key]
            hits = [row["original"]]
        elif is_imbalance_name(row["original"]) or is_imbalance_name(key):
            hits = imbalance_columns
        else:
            hits = (
                exact.get(" ".join(row["original"].split()), [])
                or normalized.get(canonical_name(row["original"], unit), [])
                or normalized.get(key, [])
            )
        status = "excluded" if row["role"] == "exclude" else "matched" if hits else "missing"
        audit.append(dict(unit=unit, **row, source=" | ".join(hits), status=status))
        if status != "matched":
            continue
        if len(hits) != 1:
            raise ValueError(f"{unit}: неоднозначное имя {row['original']}: {hits}")
        if row["key"] in roles:
            previous = next((k for k, v in mapping.items() if v == row["key"]), None)
            if previous == hits[0] and roles[row["key"]] == row["role"]:
                audit[-1]["status"] = "alias_duplicate"
                continue
            raise ValueError(f"{unit}: общий параметр повторяется: {row['key']}")
        if hits[0] in mapping:
            raise ValueError(
                f"{unit}: одному датчику назначено несколько общих параметров: {hits[0]}"
            )
        mapping[hits[0]] = row["key"]
        roles[row["key"]] = row["role"]
        units[row["key"]] = row["units"]
    columns = {}
    originals = {key: original for original, key in mapping.items()}
    for key, role in roles.items():
        if key in derived:
            columns[key] = derived[key]
            continue
        values = raw[originals[key]]
        if role == "state":
            columns[key] = values.astype("category")
        else:
            values = pd.to_numeric(
                values.astype(str).str.replace(",", ".", regex=False), errors="coerce"
            )
            columns[key] = values.replace([np.inf, -np.inf], np.nan)
    for key in (STATE_COL, "_Тип"):
        if key in raw:
            columns[key] = raw[key]
    out = pd.DataFrame(columns, index=raw.index)
    if STATE_COL not in out:
        raise ValueError(f"{unit}: нет столбца {STATE_COL}")
    return (out, roles, units, mapping, audit)


class SensorSchema:
    """Read and map a declared physical schema, rejecting ambiguous channels."""

    def __init__(self, path):
        self.path = Path(path)

    def read(self, unit):
        return read_roles(self.path, unit)

    align_load_roles = staticmethod(align_load_roles)
    map_frame = staticmethod(map_frame)
    canonical_name = staticmethod(canonical_name)
