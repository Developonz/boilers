"""Monitoring hours from explicitly selected frozen model histories or packages.

No fit, calibration, dashboard server, PostgreSQL or expert workbook is involved.
Equipment names describe unrefuted sensor deviations, not predicted component failures.
"""

import gc
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..inference.history import ModelHistory
from ..inference.loader import load_classifier, load_detector
from ..preprocessing.tables import read_table
from ..threads import numerical_threads

COLUMNS = ["timestamp", "station_name", "boiler_name", "risk", "equipment_names"]
KTS_COLUMNS = ["boiler_kts", "sensor_kts"]


@dataclass
class MonitoringExport:
    table: pd.DataFrame
    issues: pd.DataFrame
    at: pd.Timestamp
    files: list
    normalized_table: pd.DataFrame
    versions: pd.DataFrame = field(default_factory=pd.DataFrame)
    period_start: pd.Timestamp | None = None
    period_end: pd.Timestamp | None = None
    updated_rows: int | None = None
    matched_rows: int | None = None
    details_preview: dict = field(default_factory=dict)

    @property
    def normalized_rows(self):
        if self.details_preview:
            return len(self.table)
        return int(self.table.equipment_names.map(lambda names: max(1, len(names or []))).sum())


def _key(value):
    return " ".join(str(value).strip().casefold().split())


def equipment_mapping(path):
    if path is None or not str(path).strip():
        raise ValueError("Укажите equipment_file с привязками датчиков к оборудованию")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Не найден файл привязок оборудования: " + str(path))
    if path.suffix.lower() in (".xlsx", ".xls"):
        data = pd.read_excel(path, dtype=str)
    else:
        for encoding in ("utf-8-sig", "cp1251"):
            try:
                data = pd.read_csv(path, sep=None, engine="python", encoding=encoding, dtype=str)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("Не удалось прочитать файл оборудования")
    columns = {_key(c): c for c in data}
    sensor = next(
        (columns[k] for k in ("sensor_name", "наименование opc-показателя") if k in columns), None
    )
    equipment = next(
        (columns[k] for k in ("equipment_name", "оборудование / элемент") if k in columns), None
    )
    if sensor is None or equipment is None:
        raise ValueError(
            "В файле нужны sensor_name/equipment_name или Наименование OPC-показателя/Оборудование / элемент"
        )
    result = {}
    for name, mechanism in data[[sensor, equipment]].itertuples(index=False, name=None):
        if pd.notna(name) and pd.notna(mechanism) and str(mechanism).strip():
            result.setdefault(_key(name), set()).add(str(mechanism).strip())
    return result


def _latest(path):
    path = Path(path)
    frame = (
        pd.read_parquet(path, columns=["TimeValue"])
        if path.suffix.lower() == ".parquet"
        else read_table(str(path))
    )
    stamps = pd.to_datetime(frame["TimeValue"], errors="coerce").dropna()
    if stamps.empty:
        raise ValueError("Нет временных меток в " + str(path))
    return stamps.max().floor("h")


def _folder(path, at):
    """An explicit package or the last causally available historical package."""
    root = Path(path).resolve()
    if (root / "config.json").is_file():
        return root
    if not root.is_dir():
        return root  # The verified loader supplies the missing-package error.
    selected = ModelHistory(root).select(at)
    if selected is None:
        raise ValueError("Нет доступной версии модели на выбранный час")
    return selected.folder


def _threshold(config, row):
    if row.get("classifier_threshold") is not None:
        value = float(row["classifier_threshold"])
    else:
        rule = row.get("threshold_rule", "alarm_budget_recall")
        saved = config.get("thresholds", {}).get(rule, {})
        value = saved.get("threshold") if saved.get("available", True) else None
        if value is None or not np.isfinite(value):
            value = config.get("threshold")
        value = 0.5 if value is None or not np.isfinite(value) else float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Порог классификатора должен быть от 0 до 1")
    return value


def _risk(raw, row, at):
    model = load_classifier(_folder(row["classifier_dir"], at))
    config = model.config
    if int(config["options"]["horizon_hours"]) != 168:
        raise ValueError("Для риска аварии в течение недели нужен классификатор с горизонтом 168 ч")
    scored, _ = model.predict(raw, row["unit"], at, aliases=row.get("aliases"))
    score = scored.loc[at, "score"] if at in scored.index else np.nan
    return (
        bool(score >= _threshold(config, row)) if pd.notna(score) and np.isfinite(score) else pd.NA
    )


def _equipment(raw, row, at, mapping):
    folder = _folder(row["regressor_dir"], at)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    available = config.get("available_at") or config.get("trained_until")
    if available is None or at < pd.Timestamp(available):
        raise ValueError("Регрессор ещё не доступен на выбранный час")
    model = load_detector(folder)
    if getattr(model, "unit", row["unit"]) != row["unit"]:
        raise ValueError(
            "Пакет регрессора экспортирован для другого котла; выберите пакет нужного получателя"
        )
    frame = model.normalize_input(raw)
    frame = frame.loc[:at]
    if at not in frame.index:
        raise ValueError("Нет измерений за выбранный час")
    start = at - pd.Timedelta(hours=max(48, int(config.get("smooth_steps", 6))))
    result = model.score(frame, period_start=start)
    view = row.get("view", "mean::instant")
    if view not in result.sensor_errors:
        raise ValueError("В регрессоре нет схемы " + view)
    if result.mode.get(at) not in ("работа", "перед остановом"):
        raise ValueError("Котёл вне режима оценки: " + str(result.mode.get(at)))
    if (view, "отношение") not in result.hourly or pd.isna(
        result.hourly.loc[at, (view, "отношение")]
    ):
        raise ValueError("Нет общей оценки регрессора за выбранный час")
    values, missing = equipment_series(result, config, row, mapping, pd.DatetimeIndex([at]))
    return values.iloc[0], missing


def equipment_series(result, config, row, mapping, index, existing_equipment=None):
    equipment, missing, _, _ = assessment_series(
        result, config, row, mapping, index, existing_equipment=existing_equipment
    )
    return equipment, missing


def health_anchors(row):
    good, zero = float(row.get("health_good", 0.5)), float(row.get("health_zero", 3.0))
    if not np.isfinite([good, zero]).all() or not 0 <= good < 1 < zero:
        raise ValueError("Для КТС требуется 0 <= health_good < 1 < health_zero")
    return good, zero


def health_score(ratio, good, zero):
    if not np.isfinite(ratio):
        return None
    if ratio <= 1:
        return round(100 - 50 * (max(good, ratio) - good) / (1 - good))
    return round(max(0, 50 - 50 * (ratio - 1) / (zero - 1)))


def boiler_ratios(result, row, index):
    view = row.get("view", "mean::instant")
    if (view, "отношение") not in result.hourly:
        raise ValueError("В регрессоре нет схемы " + view)
    ratios = pd.to_numeric(
        result.hourly[(view, "отношение")].reindex(index), errors="coerce"
    ).astype(float)
    valid = result.mode.reindex(index).isin(("работа", "перед остановом"))
    return ratios.where(valid & np.isfinite(ratios))


def sensor_ratios(result, config, row, index):
    view = row.get("view", "mean::instant")
    if view not in result.sensor_errors:
        raise ValueError("В регрессоре нет схемы " + view)
    deviations = result.sensor_errors[view].abs()
    if result.expected is not None and not result.expected.empty:
        fact = result.expected.xs("факт", axis=1, level=1).reindex_like(deviations)
        expected = result.expected.xs("ожидание", axis=1, level=1).reindex_like(deviations)
        spread = result.expected.xs("разброс", axis=1, level=1).reindex_like(deviations)
        deviations = deviations.where(fact.notna() & expected.notna() & spread.notna())
    smooth = deviations.rolling(f"{int(config.get('smooth_steps', 6))}h", min_periods=1).mean()
    # Exactly the same individual criterion as the dashboard, including the
    # requirement that the current hour itself has a valid sensor estimate.
    return smooth.reindex(index).where(deviations.reindex(index).notna())


def assessment_series(result, config, row, mapping, index, *, existing_equipment=None):
    """The same individual criterion for snapshots and batched historical hours."""
    ratios = boiler_ratios(result, row, index)
    valid = ratios.notna()
    current = sensor_ratios(result, config, row, index)
    good, zero = health_anchors(row)
    rejected = {_key(s) for s in row.get("rejected_sensors", [])}
    inverse = {
        canonical: original for original, canonical in config.get("input_aliases", {}).items()
    }
    bindings = {}
    missing = set()
    for sensor in current.columns:
        original = inverse.get(sensor, sensor)
        if _key(sensor) in rejected or _key(original) in rejected:
            bindings[sensor] = set()
            continue
        keys = [_key(original), _key(sensor)]
        for prefix in (row["unit"], row["unit"].replace("К-", "КА-")):
            if original.casefold().startswith(prefix.casefold()):
                keys.append(_key(original[len(prefix) :].lstrip("-—: ")))
        bindings[sensor] = next((mapping[k] for k in keys if k in mapping), None)
    rows, sensor_kts = [], []
    for moment, values in current.iterrows():
        if not valid.loc[moment]:
            rows.append(None)
            sensor_kts.append({})
            continue
        existing = None if existing_equipment is None else set(existing_equipment.get(moment) or [])
        worst, unmapped = {}, False
        candidates = values.gt(1) if existing is None else np.isfinite(values)
        for sensor, value in values.loc[candidates].items():
            found = bindings[sensor]
            if found is None:
                if value > 1:
                    unmapped = True
                    missing.add(inverse.get(sensor, sensor))
            else:
                for name in found if existing is None else found.intersection(existing):
                    worst[name] = max(worst.get(name, 0), value)
        rows.append(sorted(worst) if worst or not unmapped else None)
        sensor_kts.append({name: health_score(value, good, zero) for name, value in worst.items()})
    return (
        pd.Series(rows, index=index, dtype=object),
        sorted(missing),
        ratios.where(valid).map(lambda value: health_score(value, good, zero)),
        pd.Series(sensor_kts, index=index, dtype=object),
    )


def export_monitoring(
    boilers,
    *,
    equipment_file=None,
    at=None,
    start=None,
    end=None,
    period=False,
    output="runs/monitoring",
    threads=2,
    progress=None,
    mode="new",
    base_file=None,
    layout="legacy",
    fleet_file=None,
    sensor_scope="all",
):
    """Dated rows per boiler and two Excel layouts, without training.

    at=None selects a common latest timestamp across the chosen input sources.
    Every row explicitly selects its regressor and classifier; variants are
    never combined or chosen using test quality. Models are not modified.
    period=True or start/end exports every hour, selecting historical versions
    causally. normalized_table is a bounded notebook preview; files are complete.
    """
    if not boilers:
        raise ValueError("Заполните MONITORING_BOILERS: нужны выбранные модели и файлы данных")
    from .monitoring_updates import base_path, read_base

    model_keys = {
        "new": ("regressor_dir", "classifier_dir"),
        "overwrite": ("classifier_dir",),
        "kts_only": ("regressor_dir",),
        "regressor_only": ("regressor_dir",),
    }
    if mode not in model_keys:
        raise ValueError("mode должен быть new, overwrite, kts_only или regressor_only")
    if layout not in {"legacy", "detailed"}:
        raise ValueError("layout должен быть legacy или detailed")
    if mode == "regressor_only":
        layout = "detailed"
    if mode == "new" and base_file is not None:
        raise ValueError("base_file используется только при обновлении выгрузки")
    required = {"station", "unit", "data_path", *model_keys[mode]}
    for row in boilers:
        if any(not row.get(k) for k in required):
            raise ValueError("Для каждого котла укажите " + ", ".join(sorted(required)))
    if len({(r["station"], r["unit"]) for r in boilers}) != len(boilers):
        raise ValueError("ТЭЦ и котёл повторяются; выберите одну пару моделей для каждого котла")
    destination = Path(output).resolve()
    update_path = base_path(destination, base_file) if mode != "new" else None
    if update_path is not None:
        destination = update_path.parent
        period = True
    mapping = (
        equipment_mapping(equipment_file)
        if layout == "legacy" and "regressor_dir" in model_keys[mode]
        else {}
    )
    base, stem = None, None
    if mode != "new" and layout == "legacy":
        base, destination, stem = read_base(destination, base_file)
        period = True
    for row in boilers:
        if "regressor_dir" in model_keys[mode]:
            health_anchors(row)
        for key in model_keys[mode]:
            folder = Path(row[key]).resolve()
            if destination == folder or destination.is_relative_to(folder):
                raise ValueError("Выгрузку нельзя записывать внутрь выбранного пакета модели")
    if layout == "detailed":
        if at is not None:
            raise ValueError("Для детальной выгрузки укажите start/end, без at")
        if mode in {"new", "regressor_only"} and not equipment_file:
            raise ValueError("Укажите файл связей датчиков и оборудования")
        from .monitoring_details import DetailedMonitoring
        from .monitoring_period import period_export

        with DetailedMonitoring(
            boilers,
            equipment_file if mode in {"new", "regressor_only"} else None,
            fleet_file,
            sensor_scope,
        ) as detail:
            if update_path is not None:
                base = detail.read_base(update_path)
                stem = update_path.name.removesuffix("__grouped.xlsx")
            return period_export(
                boilers,
                {},
                start,
                end,
                destination,
                threads,
                progress,
                mode=mode,
                base=base,
                stem=stem,
                detail_writer=detail,
            )
    if period or start is not None or end is not None:
        if at is not None:
            raise ValueError("Для периода укажите start/end, без at")
        from .monitoring_period import period_export

        return period_export(
            boilers,
            mapping,
            start,
            end,
            destination,
            threads,
            progress,
            mode=mode,
            base=base,
            stem=stem,
        )
    moment = pd.Timestamp(at) if at is not None else min(_latest(r["data_path"]) for r in boilers)
    if pd.isna(moment) or moment.tz is not None or moment != moment.floor("h"):
        raise ValueError("at: укажите час без часового пояса, как в исходной телеметрии")
    rows, issues = [], []
    with numerical_threads(threads):
        for row in boilers:
            record = dict(
                timestamp=moment,
                station_name=row["station"],
                boiler_name=row["unit"],
                risk=pd.NA,
                equipment_names=None,
            )
            try:
                raw = read_table(str(row["data_path"]))
                # Each runtime gets only measurements available at the requested hour.
                stamps = pd.to_datetime(raw["TimeValue"], errors="coerce")
                raw = raw.loc[stamps.le(moment)]
                for part, fn in (("classifier", _risk), ("regressor", _equipment)):
                    try:
                        if part == "classifier":
                            record["risk"] = fn(raw, row, moment)
                            if pd.isna(record["risk"]):
                                issues.append(
                                    dict(
                                        station=row["station"],
                                        unit=row["unit"],
                                        stage=part,
                                        reason="Нет оценки классификатора за выбранный час",
                                    )
                                )
                        else:
                            record["equipment_names"], missing = fn(raw, row, moment, mapping)
                            if missing:
                                issues.append(
                                    dict(
                                        station=row["station"],
                                        unit=row["unit"],
                                        stage="equipment_mapping",
                                        reason="Нет привязки оборудования для датчиков с отклонениями: "
                                        + ", ".join(missing),
                                    )
                                )
                    except Exception as exc:
                        issues.append(
                            dict(
                                station=row["station"],
                                unit=row["unit"],
                                stage=part,
                                reason=type(exc).__name__ + ": " + str(exc),
                            )
                        )
                del raw
            except Exception as exc:
                issues.append(
                    dict(station=row["station"], unit=row["unit"], stage="data", reason=str(exc))
                )
            rows.append(record)
            gc.collect()
    table = pd.DataFrame(rows, columns=COLUMNS)
    table["risk"] = table["risk"].astype("boolean")
    from ..reporting.monitoring import MonitoringWorkbookWriter

    stem = "monitoring_" + moment.strftime("%Y-%m-%d_%H-%M")
    files, normalized = MonitoringWorkbookWriter().save(table, destination, stem)
    return MonitoringExport(table, pd.DataFrame(issues), moment, files, normalized)
