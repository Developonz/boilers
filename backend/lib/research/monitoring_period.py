"""Causal monitoring over multiple months, one loaded detector version at a time."""

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from ..inference.history import ModelHistory
from ..inference.loader import load_classifier, load_detector
from ..preprocessing.tables import read_table
from ..reporting.monitoring import MonitoringWorkbookWriter
from ..threads import numerical_threads


def _times(raw):
    if "TimeValue" not in raw:
        raise ValueError("В исходном файле нет TimeValue")
    stamps = pd.to_datetime(raw["TimeValue"], errors="coerce")
    if not pd.api.types.is_datetime64_dtype(stamps.dtype):
        raise ValueError("TimeValue должен содержать даты без часового пояса")
    return stamps


def _bound(value, default, end=False):
    if value is None:
        return default
    moment = pd.Timestamp(value)
    if pd.isna(moment) or moment.tz is not None or moment != moment.floor("h"):
        raise ValueError("Границы периода должны быть часами без часового пояса")
    if end and isinstance(value, str) and len(value.strip()) == 10:
        moment += pd.Timedelta(hours=23)
    return moment


def _source_bounds(path):
    path = Path(path)
    raw = (
        pd.read_parquet(path, columns=["TimeValue"])
        if path.suffix.lower() == ".parquet"
        else read_table(str(path))
    )
    stamps = _times(raw).dropna()
    if stamps.empty:
        raise ValueError("Нет временных меток в " + str(path))
    return stamps.min().ceil("h"), stamps.max().floor("h")


def period_export(
    boilers,
    mapping,
    start,
    end,
    destination,
    threads,
    progress,
    *,
    mode="new",
    base=None,
    stem=None,
    detail_writer=None,
):
    from .monitoring_export import (
        COLUMNS,
        KTS_COLUMNS,
        MonitoringExport,
        _threshold,
        assessment_series,
    )
    from .monitoring_updates import merge_hours

    if base is None:
        bounds = [_source_bounds(row["data_path"]) for row in boilers]
    else:
        bounds = [(base.timestamp.min(), base.timestamp.max())]
    left = _bound(start, min(v[0] for v in bounds))
    right = _bound(end, min(v[1] for v in bounds), end=True)
    if left > right:
        raise ValueError("Начало периода позже конца")
    if stem is None:
        stem = f"monitoring_{left:%Y-%m-%d_%H-%M}__{right:%Y-%m-%d_%H-%M}"
    if detail_writer is not None:
        detail_writer.start(destination, stem, mode, left, right)
    parts, issues, versions = [], [], []
    stages = {
        "new": (("regressor", "regressor_dir"), ("classifier", "classifier_dir")),
        "overwrite": (("classifier", "classifier_dir"),),
        "kts_only": (("regressor", "regressor_dir"),),
        "regressor_only": (("regressor", "regressor_dir"),),
    }
    base_days = {}
    if base is not None:
        for row in boilers:
            existing = base.loc[
                base.station_name.eq(row["station"])
                & base.boiler_name.eq(row["unit"])
                & base.timestamp.between(left, right)
            ].set_index("timestamp")
            if existing.empty:
                raise ValueError(
                    f"{row['station']} · {row['unit']}: в старом файле нет часов за этот период"
                )
            base_days[(row["station"], row["unit"])] = existing.sort_index()

    def issue(row, kind, ix, reason):
        issues.append(
            dict(
                station=row["station"],
                unit=row["unit"],
                stage=kind,
                start=ix[0],
                end=ix[-1],
                hours=len(ix),
                reason=reason,
            )
        )

    def collect_unavailable(row, config, ix, raw, stamps, ids):
        if (
            detail_writer is not None
            and mode == "new"
            and detail_writer.sensor_scope == "all"
        ):
            in_batch = stamps.between(ix[0], ix[-1]) & ~stamps.duplicated(keep="last")
            facts = raw.loc[in_batch].set_index(stamps.loc[in_batch])
            detail_writer.unavailable(row, config, ix, facts, ids)

    with numerical_threads(threads):
        for row in boilers:
            issues_start, versions_start = len(issues), len(versions)
            existing = base_days.get((row["station"], row["unit"]))
            index = (
                pd.DatetimeIndex(existing.index)
                if existing is not None
                else pd.date_range(left, right, freq="h")
            )
            histories = {}
            for kind, key in stages[mode]:
                try:
                    histories[kind] = ModelHistory(row[key])
                except (OSError, ValueError, KeyError) as error:
                    issue(row, kind, index, str(error))
            if detail_writer is not None:
                checkpoint = detail_writer.checkpoint_path(row, histories)
                restored = detail_writer.restore(checkpoint)
                if restored is not None:
                    previous, prior_issues, prior_versions = restored
                    parts.append(previous)
                    for records in (prior_issues, prior_versions):
                        for record in records:
                            for key in (
                                "start",
                                "end",
                                "available_at",
                                "effective_from",
                            ):
                                if key in record:
                                    record[key] = pd.Timestamp(record[key])
                    issues.extend(prior_issues)
                    versions.extend(prior_versions)
                    if progress:
                        progress(
                            f"{row['station']} · {row['unit']} · взяты сохранённые результаты"
                        )
                    continue
                detail_writer.begin_boiler()
            table = pd.DataFrame(index=index)
            table["timestamp"] = index
            table["station_name"] = row["station"]
            table["boiler_name"] = row["unit"]
            table["risk"] = pd.Series(pd.NA, index=index, dtype="boolean")
            table["equipment_names"] = pd.Series(
                [None] * len(index), index=index, dtype=object
            )
            table["boiler_kts"] = np.nan
            ids = None
            if detail_writer is None:
                table["sensor_kts"] = pd.Series(
                    [{} for _ in index], index=index, dtype=object
                )
            else:
                detail_writer.prepare(table)
                if existing is not None:
                    for column in ("station_id", "boiler_id"):
                        table[column] = existing[column].reindex(index)
                ids = (table["station_id"].iloc[0], table["boiler_id"].iloc[0])
            raw = read_table(str(row["data_path"]))
            stamps = _times(raw)
            measured_hours = pd.DatetimeIndex(stamps.dropna().unique())
            for kind, history in histories.items():
                active_folder, model = None, None
                for version, ix in history.batches(index):
                    if version is None:
                        issue(
                            row, kind, ix, "На эти часы ещё нет доступной версии модели"
                        )
                        if kind == "regressor":
                            collect_unavailable(
                                row, history.versions[0].config, ix, raw, stamps, ids
                            )
                        continue
                    detail = dict(
                        station=row["station"],
                        unit=row["unit"],
                        kind=kind,
                        start=ix[0],
                        end=ix[-1],
                        available_at=version.available_at,
                        effective_from=version.effective_from,
                        method=version.config.get("title")
                        or version.config.get("experiment", {}).get("method"),
                        folder=str(version.folder),
                        status="pending",
                    )
                    versions.append(detail)
                    observed = stamps.between(ix[0], ix[-1])
                    if not observed.any():
                        detail["status"] = "no_measurements"
                        issue(row, kind, ix, "Нет измерений за эти часы")
                        if kind == "regressor":
                            collect_unavailable(
                                row, version.config, ix, raw, stamps, ids
                            )
                        continue
                    stop = stamps.loc[observed].max()
                    if progress:
                        progress(
                            f"{row['station']} · {row['unit']} · {kind} · {ix[0]:%Y-%m-%d %H:%M} — {ix[-1]:%Y-%m-%d %H:%M} · {version.folder.name}"
                        )
                    try:
                        if active_folder != version.folder:
                            model = None
                            gc.collect()
                            model = (
                                load_detector
                                if kind == "regressor"
                                else load_classifier
                            )(version.folder)
                            active_folder = version.folder
                        prefix = raw.loc[stamps.le(stop)]
                        has_hour = ix.isin(measured_hours)
                        if kind == "classifier":
                            if int(model.config["options"]["horizon_hours"]) != 168:
                                raise ValueError(
                                    "Нужен классификатор с горизонтом 168 ч"
                                )
                            scored, _ = model.predict(
                                prefix,
                                row["unit"],
                                stop,
                                start=ix[0],
                                aliases=row.get("aliases"),
                            )
                            scores = pd.to_numeric(
                                scored["score"], errors="coerce"
                            ).reindex(ix)
                            risk = (scores >= _threshold(model.config, row)).astype(
                                "boolean"
                            )
                            risk = risk.where(np.isfinite(scores) & has_hour, pd.NA)
                            table.loc[ix, "risk"] = risk
                            unavailable_count = int(risk.isna().sum())
                            del scored
                        else:
                            if getattr(model, "unit", row["unit"]) != row["unit"]:
                                raise ValueError(
                                    "Пакет регрессора экспортирован для другого котла"
                                )
                            frame = model.normalize_input(prefix).loc[:stop]
                            warmup = max(48, int(version.config.get("smooth_steps", 6)))
                            result = model.score(
                                frame, period_start=ix[0] - pd.Timedelta(hours=warmup)
                            )
                            if detail_writer is not None:
                                boiler_kts, ratio, equipment, missing = (
                                    detail_writer.evaluate(
                                        row,
                                        result,
                                        version,
                                        ix,
                                        has_hour,
                                        mode,
                                        ids,
                                        frame,
                                    )
                                )
                                table.loc[ix, "normalized_deviation"] = ratio
                                table.loc[ix, "anomaly"] = (
                                    ratio.gt(1).astype("boolean").where(ratio.notna())
                                )
                                if equipment is not None:
                                    table.loc[ix, "equipment_names"] = equipment
                            else:
                                equipment, missing, boiler_kts, sensor_kts = (
                                    assessment_series(
                                        result,
                                        version.config,
                                        row,
                                        mapping,
                                        ix,
                                        existing_equipment=existing["equipment_names"]
                                        if existing is not None
                                        else None,
                                    )
                                )
                                equipment.loc[~has_hour] = None
                                table.loc[ix, "equipment_names"] = equipment
                                table.loc[ix, "sensor_kts"] = sensor_kts.where(
                                    has_hour
                                ).map(
                                    lambda value: (
                                        value if isinstance(value, dict) else {}
                                    )
                                )
                            table.loc[ix, "boiler_kts"] = boiler_kts.where(has_hour)
                            unavailable_count = int(
                                boiler_kts.where(has_hour).isna().sum()
                            )
                            if missing:
                                issue(
                                    row,
                                    "equipment_mapping",
                                    ix,
                                    (
                                        "Нет однозначного OPC_ID: "
                                        if detail_writer
                                        else "Нет привязок для датчиков с отклонениями: "
                                    )
                                    + ", ".join(missing),
                                )
                            del result, frame
                        detail["status"] = "ok"
                        if unavailable_count:
                            issue(
                                row,
                                kind,
                                ix,
                                f"Нет оценки для {unavailable_count} из {len(ix)} часов (нет измерений, останов, пуск или непригодные входы)",
                            )
                        del prefix
                    except Exception as error:
                        detail["status"] = "failed"
                        issue(row, kind, ix, type(error).__name__ + ": " + str(error))
                        if kind == "regressor":
                            collect_unavailable(
                                row, version.config, ix, raw, stamps, ids
                            )
                    gc.collect()
                model = None
                gc.collect()
            present = (
                table if detail_writer is not None else table[[*COLUMNS, *KTS_COLUMNS]]
            )
            present = present.reset_index(drop=True)
            parts.append(present)
            if detail_writer is not None:
                boiler_versions = versions[versions_start:]
                saved = detail_writer.finish_boiler(
                    checkpoint,
                    present,
                    issues[issues_start:],
                    boiler_versions,
                    reusable=len(histories) == len(stages[mode])
                    and all(item["status"] != "failed" for item in boiler_versions),
                )
                if progress:
                    progress(
                        f"{row['station']} · {row['unit']} · результаты сохранены в {saved.parent.name}/{saved.name}"
                    )
            del raw, table
            gc.collect()
    table = (
        pd.concat(parts, ignore_index=True)
        .sort_values(["timestamp", "station_name", "boiler_name"], kind="stable")
        .reset_index(drop=True)
    )
    updated, matched = None, None
    if base is not None:
        if detail_writer is not None:
            table, updated, matched = detail_writer.merge(base, table, mode)
        else:
            table, updated, matched = merge_hours(base, table, mode)
        if updated == 0:
            reason = (
                issues[0]["reason"] if issues else "модель не выдала ни одной оценки"
            )
            raise ValueError(
                f"В выбранных строках нет новых оценок. Excel остались прежними. {reason}"
            )
    preview = {}
    if detail_writer is not None:
        files, preview = detail_writer.save(
            table, destination, stem, base=base, progress=progress
        )
        normalized = preview["Оценки котлов"]
    else:
        files, normalized = MonitoringWorkbookWriter().save(
            table, destination, stem, progress=progress
        )
    if progress:
        progress(f"Готово: {len(table)} часов котлов; два Excel сохранены")
    return MonitoringExport(
        table,
        pd.DataFrame(issues),
        right,
        files,
        normalized,
        versions=pd.DataFrame(versions),
        period_start=left,
        period_end=right,
        updated_rows=updated,
        matched_rows=matched,
        details_preview=preview,
    )
