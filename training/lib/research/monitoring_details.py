"""Detailed monitoring inventory, monthly rows and lossless partial updates."""

import json
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from itertools import chain
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from ..reporting.monitoring_details import (
    BOILER_FIELDS,
    GROUPED_FIELDS,
    GROUPED_HEADERS,
    SHEETS,
    DetailedWorkbookWriter,
    assessment_label,
    read_sheet,
    report_rows,
)
from .monitoring_export import (
    _key,
    boiler_ratios,
    health_anchors,
    health_score,
    sensor_ratios,
)
from .monitoring_parts import DETAIL_FILES, MonitoringParts, dump_rows
from .monitoring_updates import HOUR_KEY, RISK_LABELS, read_base


def text(value):
    return (str(value).strip() or None) if pd.notna(value) else None


def inventory(boilers, fleet_file=None):
    fleet = []
    if fleet_file:
        config = json.loads(Path(fleet_file).read_text(encoding="utf-8-sig"))
        fleet = [{**config.get("defaults", {}), **row} for row in config["boilers"]]
    configured = {
        (row.get("tpp_name", row.get("tpp_id")), row["name"]): row for row in fleet
    }
    result = {}
    for scope in set(configured) | {(r["station"], r["unit"]) for r in boilers}:
        row = configured.get(scope, {})
        result[scope] = (
            text(row.get("tpp_id")),
            text(row.get("ka_id")),
            text(row.get("description")),
        )
    for row in boilers:
        scope = (row["station"], row["unit"])
        default = result[scope]
        result[scope] = tuple(
            text(row.get(key)) or value
            for key, value in zip(("station_id", "boiler_id", "description"), default)
        )
    return result


class EquipmentCatalog:
    def __init__(self, path=None):
        self.entries = defaultdict(list)
        if not path:
            return
        path = Path(path)
        if path.suffix.lower() in {".xlsx", ".xls"}:
            frame = pd.read_excel(path, dtype=str, keep_default_na=False)
        else:
            for encoding in ("utf-8-sig", "cp1251"):
                try:
                    frame = pd.read_csv(
                        path,
                        sep=None,
                        engine="python",
                        encoding=encoding,
                        dtype=str,
                        keep_default_na=False,
                    )
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError("Не удалось прочитать файл привязок")
        names = {_key(c): c for c in frame}

        def column(*alternatives):
            found = next((names[k] for k in alternatives if k in names), None)
            return frame[found].map(text) if found else [None] * len(frame)

        if not (
            {"sensor_name", "наименование opc-показателя"} & names.keys()
            and {"equipment_name", "оборудование / элемент"} & names.keys()
        ):
            raise ValueError("В файле привязок нужны названия датчика и оборудования")
        for sensor, opc, code, name, station, boiler in zip(
            column("sensor_name", "наименование opc-показателя"),
            column(
                "opc_id",
                "itemid opc",
                "opc itemid",
                "itemid",
                "id сенсора",
                "sensor_id",
            ),
            column("equipment_id", "equipment_code", "код оборудования"),
            column("equipment_name", "оборудование / элемент"),
            column("station_id", "tpp_id", "id тэц", "тэц"),
            column("boiler_id", "ka_id", "id котла", "котёл", "котел", "котлоагрегат"),
        ):
            if sensor:
                self.entries[_key(sensor)].append((opc, code, name, station, boiler))

    def find(self, original, canonical, row, ids):
        keys = [original, canonical]
        for prefix in (
            row["unit"],
            row["unit"].replace("К-", "КА-"),
            row["unit"].replace("К-", "KA-"),
        ):
            if _key(original).startswith(_key(prefix)):
                suffix = original[len(prefix) :]
                if suffix and suffix[0] in "-—:._ ":
                    keys.append(suffix.lstrip("-—:._ "))
        station_keys = {_key(row["station"]), _key(ids[0])}
        boiler_keys = {_key(row["unit"]), _key(ids[1])}
        for name in dict.fromkeys(keys):
            candidates = [
                (opc, code, equipment)
                for opc, code, equipment, st, bo in self.entries.get(_key(name), ())
                if (st is None or _key(st) in station_keys)
                and (bo is None or _key(bo) in boiler_keys)
            ]
            if candidates:
                opcs = {opc for opc, _, _ in candidates if opc}
                # No guessing where an unscoped name points at several channels.
                if len(opcs) > 1:
                    return None, set()
                equipment = {(code, name) for _, code, name in candidates if name}
                return next(iter(opcs), None), equipment
        return None, set()


class DetailedMonitoring:
    def __init__(self, boilers, equipment_file, fleet_file, sensor_scope):
        if sensor_scope not in {"all", "deviations"}:
            raise ValueError("sensor_scope должен быть all или deviations")
        self.inventory = inventory(boilers, fleet_file)
        self.catalog = EquipmentCatalog(equipment_file)
        self.sensor_scope = sensor_scope
        self.files = {}
        self.completed = []
        self.descriptions = {}
        self.old_normalized = None
        self.old_grouped = None
        self.old_detailed = False

    def __enter__(self):
        self.stack = ExitStack()
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def start(self, output, stem, mode, left, right):
        base = [self.old_grouped, self.old_normalized] if self.old_grouped else []
        self.parts = MonitoringParts(
            output, stem, mode, left, right, self.sensor_scope, base
        )

    def checkpoint_path(self, row, histories):
        scope = (row["station"], row["unit"])
        return self.parts.target(
            row, histories, self.inventory[scope], self.catalog.entries
        )

    def restore(self, path):
        restored = self.parts.restore(path)
        if restored is not None:
            table, metadata = restored
            self.completed.append((path, metadata))
            return table, metadata["issues"], metadata["versions"]
        return None

    def begin_boiler(self):
        self.boiler_stack = self.stack.enter_context(ExitStack())
        self.staging = self.boiler_stack.enter_context(self.parts.staging())
        self.streams = self.boiler_stack.enter_context(ExitStack())
        self.files = {
            name: self.streams.enter_context(
                (self.staging / filename).open("w+", encoding="utf-8")
            )
            for name, filename in DETAIL_FILES.items()
        }
        self.links = set()
        self.replaced = set()
        self.replaced_names = set()

    def finish_boiler(self, path, table, issues, versions, *, reusable):
        self.streams.close()
        # Keep partial results for examination but retry them on the next run.
        if not reusable:
            path = path.with_name(path.name + "-partial-" + uuid4().hex[:8])
        metadata = {
            "issues": issues,
            "versions": versions,
            "links": sorted(self.links, key=str),
            "replaced": sorted(self.replaced),
            "replaced_names": sorted(self.replaced_names),
        }
        saved = self.parts.publish(self.staging, path, table, metadata)
        self.boiler_stack.close()
        self.completed.append((saved, metadata))
        return saved

    def read_base(self, path):
        from openpyxl import load_workbook

        path = Path(path)
        self.old_grouped = path
        with_book = load_workbook(path, read_only=True, data_only=True)
        try:
            header = tuple(next(with_book["Мониторинг"].values))
            if header == GROUPED_HEADERS:
                names = [key for key, _ in GROUPED_FIELDS]
                base = pd.DataFrame.from_records(
                    read_sheet(with_book, "Мониторинг", header), columns=names
                )
                for key in ("risk", "anomaly"):
                    if not base[key].isin(RISK_LABELS).all():
                        raise ValueError(
                            f"Неизвестное значение в поле {key} старой выгрузки"
                        )
                    base[key] = base[key].map(RISK_LABELS).astype("boolean")
                base["equipment_names"] = base["equipment_names"].map(
                    lambda value: (
                        str(value).splitlines() if pd.notna(value) and value else []
                    )
                )
                self.old_detailed = True
            else:
                base, _, _ = read_base(path.parent, path)
        finally:
            with_book.close()
        self.old_normalized = path.with_name(
            path.name.removesuffix("__grouped.xlsx") + "__normalized.xlsx"
        )
        if self.old_detailed:
            if not self.old_normalized.is_file():
                raise FileNotFoundError(
                    f"Для сохранения деталей нужен файл {self.old_normalized.name}"
                )
            with _read_workbook(self.old_normalized) as original:
                self.descriptions = {
                    (st, boiler): description
                    for st, boiler, _, description in read_sheet(
                        original, "Котлы", SHEETS["Котлы"]
                    )
                }
        self.prepare(base, fill_ids=not self.old_detailed)
        dates = base["timestamp"]
        if (
            base.empty
            or dates.isna().any()
            or dates.dt.tz is not None
            or dates.ne(dates.dt.floor("h")).any()
            or base[["station_name", "boiler_name"]].isna().any().any()
            or base.duplicated(HOUR_KEY).any()
        ):
            raise ValueError(
                "Базовая выгрузка пуста или в ней повторяются дата, ТЭЦ и котёл"
            )
        return base

    def prepare(self, table, *, fill_ids=True):
        for column, default in (
            ("station_id", None),
            ("boiler_id", None),
            ("normalized_deviation", np.nan),
            ("anomaly", pd.NA),
        ):
            if column not in table:
                table[column] = default
        table["timestamp"] = pd.to_datetime(table["timestamp"])
        table["boiler_kts"] = pd.to_numeric(
            table["boiler_kts"], errors="coerce"
        ).astype("Float64")
        table["normalized_deviation"] = pd.to_numeric(
            table["normalized_deviation"], errors="coerce"
        ).astype("Float64")
        table["anomaly"] = table["anomaly"].astype("boolean")
        if fill_ids:
            scopes = list(zip(table.station_name, table.boiler_name))
            for pos, key in enumerate(("station_id", "boiler_id")):
                configured = pd.Series(
                    [
                        self.inventory.get(scope, (None, None, None))[pos]
                        for scope in scopes
                    ],
                    index=table.index,
                    dtype=object,
                )
                original = table[key].map(text)
                table[key] = original.where(original.notna(), configured)

    @staticmethod
    def merge(base, calculated, mode):
        result = base.set_index(HOUR_KEY)
        updates = calculated.set_index(HOUR_KEY)
        common = result.index.intersection(updates.index)
        field = "risk" if mode == "overwrite" else "boiler_kts"
        known = updates.loc[common, field].dropna()
        result.loc[known.index, field] = known
        if mode == "regressor_only":
            for key in ("normalized_deviation", "anomaly", "equipment_names"):
                result.loc[known.index, key] = updates.loc[known.index, key]
        return result.reset_index(), len(known), len(common)

    def evaluate(self, row, result, version, hours, measured, mode, ids, raw):
        ratio = boiler_ratios(result, row, hours).where(measured)
        good, zero = health_anchors(row)
        kts = ratio.map(lambda value: health_score(value, good, zero))
        if mode == "kts_only":
            return kts, ratio, None, []
        current = sensor_ratios(result, version.config, row, hours)
        if self.sensor_scope == "all":
            sensors = dict.fromkeys(
                [*version.config.get("checked_sensors", ()), *current.columns]
            )
            current = current.reindex(columns=list(sensors))
        eligible = (
            result.mode.reindex(hours).isin(["работа", "перед остановом"]) & measured
        )
        current = current.where(eligible, axis=0).replace([np.inf, -np.inf], np.nan)
        selected = (
            ratio.notna() if mode == "regressor_only" else pd.Series(True, index=hours)
        )
        flagged, missing = self._collect(
            row,
            current,
            result.expected,
            self._scales(version.folder, row.get("view", "mean::instant")),
            hours,
            measured,
            selected,
            ids,
            version.config,
            raw,
        )
        if mode == "regressor_only":
            updated_hours = hours[selected.to_numpy()]
            self.replaced.update((hour, *map(text, ids)) for hour in updated_hours)
            self.replaced_names.update(
                (hour, row["station"], row["unit"]) for hour in updated_hours
            )
        return kts, ratio, flagged, missing

    def unavailable(self, row, config, hours, raw, ids):
        if self.sensor_scope == "all" and config.get("checked_sensors"):
            current = pd.DataFrame(
                np.nan, index=hours, columns=config["checked_sensors"]
            )
            self._collect(
                row,
                current,
                None,
                {},
                hours,
                hours.isin(raw.index),
                pd.Series(True, index=hours),
                ids,
                config,
                raw,
            )

    def _collect(
        self,
        row,
        current,
        expected,
        scales,
        hours,
        measured,
        selected,
        ids,
        config,
        raw,
    ):
        positions = {name: file.tell() for name, file in self.files.items()}
        links = set()
        try:
            result = self._collect_rows(
                row,
                current,
                expected,
                scales,
                hours,
                measured,
                selected,
                ids,
                config,
                raw,
                links,
            )
        except BaseException:
            for name, position in positions.items():
                self.files[name].seek(position)
                self.files[name].truncate()
            raise
        self.links.update(links)
        return result

    def _collect_rows(
        self,
        row,
        current,
        expected,
        scales,
        hours,
        measured,
        selected,
        ids,
        config,
        raw,
        links,
    ):
        inverse = {
            canonical: original
            for original, canonical in config.get("input_aliases", {}).items()
        }
        rejected = {_key(name) for name in row.get("rejected_sensors", [])}
        linked = defaultdict(list)
        missing = set()
        ids = tuple(text(i) for i in ids)
        for sensor in current:
            original = inverse.get(sensor, sensor)
            opc, equipment = self.catalog.find(original, sensor, row, ids)
            if opc:
                links.update((*ids, opc, code) for code, _ in equipment if code)
            observations = current[sensor]
            if not opc and (self.sensor_scope == "all" or observations.gt(1).any()):
                missing.add(original)
            for key in equipment:
                linked[key].append(
                    observations
                    if not ({_key(original), _key(sensor)} & rejected)
                    else pd.Series(np.nan, index=hours)
                )
            if expected is None or expected.empty:
                fact = center = spread = pd.Series(np.nan, index=hours)
            else:
                aligned = expected.reindex(
                    index=hours,
                    columns=pd.MultiIndex.from_tuples(
                        [(sensor, field) for field in ("факт", "ожидание", "разброс")]
                    ),
                )
                fact, center, spread = (
                    pd.to_numeric(aligned[column], errors="coerce").where(measured)
                    for column in aligned
                )
            raw_col = next((name for name in (original, sensor) if name in raw), None)
            if raw_col is not None:
                actual = pd.to_numeric(raw[raw_col].reindex(hours), errors="coerce")
                fact = fact.fillna(actual.where(measured))
            width = spread * scales.get(sensor, np.nan)
            width = width.where(width.ge(0) & np.isfinite(width))
            keep = (
                selected & observations.gt(1)
                if self.sensor_scope == "deviations"
                else selected
            )
            columns = [fact, center, center - width, center + width, observations]
            rows = [
                (
                    hour,
                    *ids,
                    opc,
                    original,
                    actual,
                    median,
                    low,
                    high,
                    value,
                    assessment_label(value > 1 if pd.notna(value) else pd.NA),
                )
                for hour, actual, median, low, high, value in zip(
                    hours[keep.to_numpy()],
                    *(column.loc[keep].to_numpy() for column in columns),
                )
            ]
            if rows:
                dump_rows(self.files["Датчики"], rows)
        flagged = {hour: [] for hour in hours}
        for (code, name), channels in sorted(
            linked.items(), key=lambda item: (item[0][1], item[0][0] or "")
        ):
            matrix = pd.concat(channels, axis=1)
            any_above = matrix.gt(1).any(axis=1)
            assessed = matrix.notna().any(axis=1)
            states = any_above.astype("boolean").where(assessed, pd.NA)
            if any_above.any():
                for hour in hours[any_above.to_numpy()]:
                    flagged[hour].append(f"{code} · {name}" if code else name)
            rows = [
                (hour, *ids, code, name, assessment_label(value))
                for hour, value in states.loc[selected].items()
            ]
            if rows:
                dump_rows(self.files["Оборудование"], rows)
        return pd.Series(flagged, index=hours), sorted(missing)

    @staticmethod
    def _scales(folder, view):
        path = folder / "sensors.csv"
        if not path.is_file():
            return {}
        frame = pd.read_csv(path, encoding="utf-8-sig")
        field = f"обычная ошибка: {view}"
        if "датчик" not in frame or field not in frame:
            return {}
        return dict(zip(frame["датчик"], pd.to_numeric(frame[field], errors="coerce")))

    def _spool(self, name):
        for folder, _ in self.completed:
            yield from self.parts.rows(folder, name)

    def save(self, table, output, stem, *, base, progress):
        scope_columns = ["station_name", "boiler_name", "station_id", "boiler_id"]
        units = table.loc[:, scope_columns].drop_duplicates()
        replaced = {
            (pd.Timestamp(hour), st, unit)
            for _, metadata in self.completed
            for hour, st, unit in metadata["replaced"]
        }
        replaced_names = {
            (pd.Timestamp(hour), st, unit)
            for _, metadata in self.completed
            for hour, st, unit in metadata["replaced_names"]
        }
        if self.old_detailed and replaced:
            ambiguous = units[units.duplicated(["station_id", "boiler_id"], keep=False)]
            pairs = {
                (text(st_id), text(unit_id))
                for st_id, unit_id in ambiguous[["station_id", "boiler_id"]].itertuples(
                    index=False, name=None
                )
            }
            if any((st_id, unit_id) in pairs for _, st_id, unit_id in replaced):
                raise ValueError(
                    "Оценки обновляемого котла нельзя отличить по ID от другого котла. "
                    "Создайте выгрузку с уникальными парами ID ТЭЦ и котла."
                )
        stations = {
            (text(st_id), station)
            for station, _, st_id, _ in units.itertuples(index=False, name=None)
        }
        boilers = []
        for station, unit, st_id, unit_id in units.itertuples(index=False, name=None):
            ids = (text(st_id), text(unit_id))
            description = self.inventory.get((station, unit), (None, None, None))[
                2
            ] or self.descriptions.get(ids)
            boilers.append((*ids, unit, description))

        with ExitStack() as stack:
            old = (
                stack.enter_context(_read_workbook(self.old_normalized))
                if self.old_detailed
                else None
            )

            def retained(name):
                if old is not None:
                    for row in read_sheet(old, name, SHEETS[name]):
                        if (
                            pd.Timestamp(row[0]),
                            text(row[1]),
                            text(row[2]),
                        ) not in replaced:
                            yield row
                elif base is not None and name == "Оборудование":
                    for row in base.itertuples(index=False):
                        if (
                            row.timestamp,
                            row.station_name,
                            row.boiler_name,
                        ) not in replaced_names:
                            for equipment in row.equipment_names or ():
                                yield (
                                    row.timestamp,
                                    row.station_id,
                                    row.boiler_id,
                                    None,
                                    equipment,
                                    "Да",
                                )

            links = {
                tuple(link)
                for _, metadata in self.completed
                for link in metadata["links"]
            }
            if old is not None:
                links.update(read_sheet(old, "Привязки", SHEETS["Привязки"]))
            normalized = [
                (
                    "Оценки котлов",
                    SHEETS["Оценки котлов"],
                    report_rows(table, BOILER_FIELDS),
                ),
                (
                    "Датчики",
                    SHEETS["Датчики"],
                    chain(retained("Датчики"), self._spool("Датчики")),
                ),
                (
                    "Оборудование",
                    SHEETS["Оборудование"],
                    chain(retained("Оборудование"), self._spool("Оборудование")),
                ),
                ("ТЭЦ", SHEETS["ТЭЦ"], sorted(stations, key=str)),
                ("Котлы", SHEETS["Котлы"], sorted(boilers, key=str)),
                ("Привязки", SHEETS["Привязки"], sorted(links, key=str)),
            ]
            grouped = [
                ("Мониторинг", GROUPED_HEADERS, report_rows(table, GROUPED_FIELDS))
            ]
            return DetailedWorkbookWriter().save(
                output,
                stem,
                normalized,
                grouped,
                progress,
                before_replace=old.close if old else None,
            )


@contextmanager
def _read_workbook(path):
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        yield workbook
    finally:
        workbook.close()
