"""Prepare expert observations from causal saved scores, never refit or re-predict."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..artifacts.bundles import file_digest
from ..artifacts.detector_results import (
    load_timeline,
    saved_experiments,
    scored_months,
    timeline_from_months,
)
from ..events.evaluation import evaluation_events
from ..events.intervals import label_intervals
from ..events.journal import STATE, options as journal_options
from ..preprocessing.datasets import align_contexts, transfer_preparation


@dataclass
class ReviewVariant:
    name: str
    readings: pd.DataFrame
    deviations: pd.DataFrame
    status: pd.Series
    captions: dict
    metadata: dict
    warnings: list
    events: pd.DataFrame | None = None


class MissingReviewScores(ValueError):
    """The experiment has not yet produced saved hours for that view."""


def select_experiments(cfg, options):
    items = saved_experiments(cfg)
    selected = [
        item
        for item in items
        if (options["units"] is None or item["unit"] in options["units"])
        and (options["experiments"] is None or item["experiment"] in options["experiments"])
    ]
    return selected


def experiment_context(contexts, item, cfg):
    spec = item["spec"]
    required = (
        set(spec["sources"] + spec["recipients"])
        if spec["scenario"] in ("pooled", "transfer")
        else {item["unit"]}
    )
    missing = required - set(contexts)
    if missing:
        raise ValueError("Сначала подготовьте источники (раздел 2): " + ", ".join(sorted(missing)))
    if spec["scenario"] in ("pooled", "transfer"):
        members = sorted(set(spec["sources"] + spec["recipients"]))
        return transfer_preparation(align_contexts(contexts, members), spec, cfg)[item["unit"]]
    return contexts[item["unit"]]


def review_events(context, cfg):
    """Keep all stops, including labelled repairs/reserve merged by the registry.

    Event ends are exclusive: the first hour after a preceding event belongs to
    the review. Accident anchors use the same physical stop/start fallback as
    evaluation; no forecast or future calibration is needed.
    """
    columns = ["start", "stop", "end", "type"]
    events = evaluation_events(context, cfg).reindex(columns=columns)
    rows = events.to_dict("records")
    frame = context["frame"]
    state_columns = ["Состояние"]
    policy = journal_options(cfg)
    if policy is not None and policy["use_journal"]:
        state_columns.append(STATE)
    for column in state_columns:
        if column not in frame:
            continue
        for start, end, label in label_intervals(frame[column], pd.Timedelta(cfg["step"])):
            # Accident spans are already resolved by evaluation_events. Adding
            # their labels again could mistake a delayed repair for a new stop.
            text = label.strip().casefold()
            if "резерв" in text or ("ремонт" in text and "авар" not in text):
                rows.append(dict(start=start, stop=start, end=end, type=label))
    result = pd.DataFrame(rows, columns=columns)
    for column in ("start", "stop", "end"):
        result[column] = pd.to_datetime(result[column])
    result["stop"] = result["stop"].fillna(result["start"])
    return result.drop_duplicates().sort_values(["stop", "start"]).reset_index(drop=True)


def review_periods(index, events, max_rows=1_048_575):
    """One lead-up per accident, ending with its first hour (inclusive).

    The preceding reserve, repair or other stop is excluded in full. History
    after the last accident is not a review period. Windows use complete event
    history before clipping to the selected export dates.
    """
    if not len(index):
        return
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Часы выгрузки должны быть уникальными и упорядоченными")
    if max_rows < 1:
        raise ValueError("Число строк в файле должно быть положительным")
    if events.empty:
        return
    anchors = events.loc[events["type"].eq("Авария"), "stop"].dropna().drop_duplicates()
    beginnings = events[["start", "stop"]].min(axis=1)
    for anchor in sorted(anchors):
        # Never label an earlier measurement as the first accident hour when
        # that hour is absent, or export a truncated lead-up without its event.
        if anchor not in index:
            continue
        previous = events.loc[beginnings.lt(anchor) & events["stop"].ne(anchor), "end"]
        beginning = previous.dropna().max()
        left = index.searchsorted(min(beginning, anchor)) if pd.notna(beginning) else 0
        right = index.searchsorted(anchor, side="right")
        for start in range(int(left), int(right), max_rows):
            yield index[start : min(start + max_rows, right)]


def _read_calibration(directory, when, expected_cutoff=None):
    """Only that month's published package; never borrow a later calibration."""
    folder = directory / "model_history" / f"{when:%Y-%m}"
    paths = (folder / "sensors.csv", folder / "config.json")
    if not all(p.exists() for p in paths):
        return None
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for path in paths:
            if manifest.get(path.name) != file_digest(path):
                raise ValueError("Повреждены метаданные калибровки: " + str(path))
    metadata = json.loads(paths[1].read_text(encoding="utf-8"))
    available = pd.Timestamp(metadata["available_at"])
    if available > when or (expected_cutoff is not None and available != expected_cutoff):
        raise ValueError("Калибровка не соответствует сохранённой временной версии: " + str(folder))
    return pd.read_csv(paths[0], encoding="utf-8-sig"), metadata, file_digest(paths[0])


def prepare_variant(cfg, context, item, options, name):
    """Raw measurements + actual aggregate alarms + individual hourly deviations.

    Sensor colour uses abs(saved residual / that version's calibration scale).
    It deliberately describes this hour, not the smoothed aggregate alarm.
    """
    from .expert_sources import restore_review_source

    directory = Path(item["directory"])
    diagnostics, notes = [], []
    months = list(scored_months(item, cfg, context, diagnostics=diagnostics))
    cache_exists = any((directory.parent / "scored").glob("*/" + item["unit"] + "*.joblib"))
    if cache_exists and not months:
        failures = []
        for package in sorted((directory / "model_history").glob("*/config.json")):
            try:
                old_cfg, old_context = restore_review_source(package.parent, context, cfg)
                archived = list(scored_months(item, old_cfg, old_context, diagnostics=failures))
            except (OSError, ValueError, KeyError, AttributeError, ImportError) as error:
                failures.append(dict(reason=str(error)))
                continue
            if archived:
                cfg, context, months = old_cfg, old_context, archived
                diagnostics = failures
                notes.append("Использована исходная подготовка сохранённой модели; текущие роли и настройки не подменяют старые оценки")
                break
        if not months:
            reasons = list(dict.fromkeys(d.get("reason", "") for d in diagnostics + failures))
            raise ValueError("Нет совместимых сохранённых месяцев: " + item["experiment"]
                             + ". Причины: " + "; ".join(reasons[:5])
                             + ". Нужна исходная папка запуска со scored и model_history; обучение не запускалось.")
    accepted = {str(when) for when, _ in months}
    omitted = list(dict.fromkeys(d["month"] + ": " + d["reason"] for d in diagnostics
                                  if d.get("month") and d["month"] not in accepted))
    if omitted:
        notes.append("Месяцы без совместимой оценки: " + "; ".join(omitted[:8]))
    raw = context["frame"]
    if not raw.index.is_unique or not raw.index.is_monotonic_increasing:
        raise ValueError("Повторяющиеся/неупорядоченные часы: " + item["unit"])
    start = options["start"] if options["start"] is not None else pd.Timestamp(cfg["first_test"])
    ix = raw.loc[start : options["end"]].index
    # Saved classifier features and expected-value matrices are not needed here.
    months = [
        (
            when,
            {
                "errors": month.get("errors"),
                "views": {options["view"]: month["views"][options["view"]]}
                if options["view"] in month["views"]
                else {},
            },
        )
        for when, month in months
    ]
    if cache_exists:
        timeline = timeline_from_months(
            [m["views"][options["view"]] for _, m in months if options["view"] in m["views"]],
            options["view"],
            options["budget"],
            cfg,
            context,
        )
    else:
        timeline, _ = load_timeline(item, options["view"], options["budget"], cfg, context)
        if not timeline.empty:
            notes.append(
                "Использован итоговый архив без месячного кеша: соответствие исходного датасета проверить по отпечатку нельзя"
            )
        errors_path = directory / "prequential_errors.parquet"
        if errors_path.exists():
            errors = pd.read_parquet(errors_path)
            months = [
                (pd.Timestamp(period.start_time), {"errors": part, "views": {}})
                for period, part in errors.groupby(errors.index.to_period("M"))
            ]
    if timeline.empty:
        raise MissingReviewScores(
            "Нет сохранённой схемы " + options["view"] + " для " + item["experiment"]
        )
    if not timeline.index.is_unique:
        raise ValueError("Повторяющиеся часы в сохранённой оценке: " + item["experiment"])
    timeline = timeline.reindex(ix)
    ratio = pd.to_numeric(timeline["ratio"], errors="coerce")
    eligible = timeline.get("eligible", context["eligible"]).reindex(ix).fillna(False).astype(bool)
    status = pd.Series("Нет оценки", index=ix)
    valid = np.isfinite(ratio) & eligible & timeline["active"].notna()
    status.loc[valid] = np.where(timeline.loc[valid, "active"].astype(bool), "Аномалия", "Норма")
    pieces, schemas, versions = [], {}, []
    for when, month in months:
        errors = month.get("errors")
        if errors is None or errors.empty:
            continue
        if not errors.index.is_unique or not errors.columns.is_unique:
            raise ValueError("Повторяющиеся метки в ошибках: " + item["experiment"])
        if not (errors.index.to_period("M") == when.to_period("M")).all():
            raise ValueError("Сохранённые ошибки выходят за свой месяц: " + str(when))
        saved_view = month.get("views", {}).get(options["view"], pd.DataFrame())
        cutoffs = (
            pd.to_datetime(saved_view.get("model_cutoff", pd.Series(dtype="datetime64[ns]")))
            .dropna()
            .unique()
        )
        if len(cutoffs) > 1:
            raise ValueError("Несколько временных версий в одном сохранённом месяце")
        calibration = _read_calibration(
            directory, when, pd.Timestamp(cutoffs[0]) if len(cutoffs) else None
        )
        if calibration is None:
            notes.append(
                f"{when:%Y-%m}: нет исторической калибровки; цвета датчиков не восстановлены"
            )
            continue
        sensors, metadata, digest = calibration
        schemas.update(dict(zip(sensors["датчик"], sensors["роль"])))
        q_columns = [c for c in sensors if c.startswith("обычная ошибка: ")]
        preferred = "обычная ошибка: " + options["view"]
        if not q_columns:
            notes.append(f"{when:%Y-%m}: в пакете нет масштаба ошибок; цвета не восстановлены")
            continue
        scale = pd.to_numeric(
            sensors.set_index("датчик")[preferred if preferred in q_columns else q_columns[0]],
            errors="coerce",
        )
        scale = scale.where(np.isfinite(scale) & scale.gt(0))
        pieces.append(errors.div(scale.reindex(errors.columns), axis=1).abs())
        versions.append(
            dict(month=str(when), available_at=metadata["available_at"], calibration_sha256=digest)
        )
    if not schemas:
        schemas = {s: r for s, r in context["roles"].items() if r != "exclude"}
        notes.append("Состав датчиков взят из подготовки: исторические описания отсутствуют")
    columns = [s for s in schemas if s in raw and context["roles"].get(s) != "exclude"]
    if not columns:
        raise ValueError("Не найдены измерения датчиков модели: " + item["experiment"])
    readings = raw.reindex(index=ix, columns=columns)
    deviations = pd.concat(pieces).sort_index() if pieces else pd.DataFrame(index=ix)
    if not deviations.index.is_unique:
        raise ValueError("Сохранённые месяцы пересекаются")
    deviations = deviations.reindex(index=ix, columns=columns).where(valid, np.nan)
    # New exports may score conditions too; the frozen package is authoritative.
    targets = {s for s, role in schemas.items() if "проверя" in role} | set(context["targets"])
    deviations.loc[:, [s for s in columns if s not in targets]] = np.nan
    original = {r["key"]: r["original"] for r in context.get("original_roles", [])}
    captions = {}
    for sensor in columns:
        title = original.get(sensor, sensor)
        unit = context.get("declared_units", {}).get(sensor)
        captions[sensor] = title + (" [" + str(unit) + "]" if unit and not pd.isna(unit) else "")
    if len(set(captions.values())) != len(captions):
        raise ValueError("Названия датчиков после добавления единиц неоднозначны")
    return ReviewVariant(
        name,
        readings,
        deviations,
        status,
        captions,
        dict(
            experiment=item["experiment"],
            spec=item["spec"],
            view=options["view"],
            budget=options["budget"],
            versions=versions,
            captions=captions,
            targets=sorted(targets),
            source=str(context.get("path", "")),
        ),
        notes,
        review_events(context, cfg),
    )


def export_expert_review(cfg, contexts, settings=None, *, comparison=None):
    """Create boiler folders/period workbooks for saved single or comparison runs.

    Only imports/settings/source preparation are needed; training is never called.
    An existing workbook is kept unless overwrite=True was explicitly supplied.
    """
    from ..config.expert_review import expert_review_options
    from ..reporting.expert_review import ExpertWorkbookWriter, safe_component

    options = expert_review_options(cfg, settings)
    runs = (
        [
            (branch, comparison.configs[branch], comparison.contexts[branch])
            for branch in comparison.configs
        ]
        if comparison is not None
        else [("single", cfg, contexts)]
    )
    selected = [
        (branch, run_cfg, run_contexts, item)
        for branch, run_cfg, run_contexts in runs
        for item in select_experiments(run_cfg, options)
    ]
    if not selected:
        raise ValueError(
            "Нет выбранных сохранённых результатов. Проверьте output и настройки экспериментов."
        )
    if options["experiments"] is not None:
        absent = set(options["experiments"]) - {item["experiment"] for *_, item in selected}
        if absent:
            raise ValueError(
                "Не найдены выбранные сохранённые эксперименты: " + ", ".join(sorted(absent))
            )
    if options["units"] is not None:
        absent = set(options["units"]) - {item["unit"] for *_, item in selected}
        if absent:
            raise ValueError("Нет сохранённых результатов котлов: " + ", ".join(sorted(absent)))
    output = Path(options["output"]).resolve()
    writer = ExpertWorkbookWriter()
    rows, mapping, skipped = [], [], []
    for unit in sorted({item["unit"] for *_, item in selected}):
        variants, event_tables = [], []
        for branch, run_cfg, run_contexts, item in selected:
            if item["unit"] != unit:
                continue
            context = experiment_context(run_contexts, item, run_cfg)
            try:
                variant = prepare_variant(
                    run_cfg, context, item, options, f"Вариант {len(variants) + 1}"
                )
            except MissingReviewScores as error:
                skipped.append(
                    dict(
                        котёл=unit, ветка=branch, эксперимент=item["experiment"], причина=str(error)
                    )
                )
                continue
            variant.metadata["branch"] = branch
            variants.append(variant)
            mapping.append(
                dict(
                    котёл=unit,
                    лист=variant.name,
                    ветка=branch,
                    эксперимент=item["experiment"],
                    схема=options["view"],
                    бюджет=options["budget"],
                )
            )
            event_tables.append(variant.events if variant.events is not None else review_events(context, run_cfg))
        if not variants:
            continue
        index = pd.DatetimeIndex(sorted(set().union(*(set(v.readings.index) for v in variants))))
        if not len(index):
            raise ValueError("Нет часов в выбранном периоде для " + unit)
        events = pd.concat(event_tables, ignore_index=True).drop_duplicates()
        anchors = events.loc[events["type"].eq("Авария"), "stop"].dropna().drop_duplicates()
        unavailable = anchors.between(index[0], index[-1]) & ~anchors.isin(index)
        if unavailable.any():
            skipped.append(dict(котёл=unit, причина="Нет исходного часа начала аварии: "
                                + ", ".join(map(str, anchors[unavailable]))))
        if not anchors.isin(index).any():
            skipped.append(dict(котёл=unit, причина="Нет аварий в выбранном периоде выгрузки"))
        for hours in review_periods(index, events):
            filename = (f"Перед_аварией__{hours[0]:%Y-%m-%d_%H%M}__"
                        f"{hours[-1]:%Y-%m-%d_%H%M}.xlsx")
            path = output / safe_component(unit) / filename
            manifest = output / "_internal" / safe_component(unit) / (path.stem + ".json")
            status = writer.write(
                path, manifest, unit, variants, hours, overwrite=options["overwrite"]
            )
            rows.append(
                dict(
                    котёл=unit,
                    начало=hours[0],
                    конец=hours[-1],
                    часов=len(hours),
                    вариантов=len(variants),
                    файл=str(path),
                    статус=status,
                    замечания="; ".join(
                        dict.fromkeys(note for v in variants for note in v.warnings)
                    ),
                )
            )
    result = pd.DataFrame(rows, columns=[
        "котёл", "начало", "конец", "часов", "вариантов", "файл", "статус", "замечания"
    ])
    result.attrs.update(variants=mapping, skipped=skipped, output=str(output))
    return result
