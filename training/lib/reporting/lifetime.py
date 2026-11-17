"""Inline-only-on-demand plots and readable all-recipient time-to-failure reports."""

import json
from html import escape
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from ..config import lifetime_options
from ..risk.lifetime.regressor import load_regressor, validate_scores
from .html import details, figure_html, read_csv, show_html, table


def _sample_overview(partitions):
    fields = [c for c in ("rows", "cycles", "failures", "censored") if c in partitions]
    if partitions.empty or not {"unit", "partition"}.issubset(partitions):
        return pd.DataFrame()
    result = partitions.pivot_table(
        index="unit", columns="partition", values=fields, aggfunc="first"
    )
    ordered = [
        (field, phase)
        for phase in ("train", "validation", "test")
        for field in fields
        if (field, phase) in result
    ]
    result = result[ordered]
    names = {
        "rows": "примеров",
        "cycles": "циклов",
        "failures": "аварий",
        "censored": "неполных наблюдений",
    }
    result.columns = [phase + ": " + names[field] for field, phase in ordered]
    return result.reset_index().rename(columns={"unit": "котёл"})


def graph_guide():
    return (
        "<ol><li><b>Верх:</b> отклонение исходного регрессора и красный пунктир его порога. "
        "Это причина выбора момента, а не прогноз оставшихся часов.</li>"
        "<li><b>Середина:</b> синяя линия — медианный срок от текущего часа; чёрная — "
        "фактический остаток до зарегистрированной аварии. Чем ближе синяя к чёрной, тем лучше. "
        "Оранжевая — условный срок, если авария произойдёт внутри горизонта. Она не обещает аварию. "
        "Голубая полоса/вертикальные отрезки — квантили 10–90%, когда обе доступны.</li>"
        "<li><b>Низ:</b> вероятность аварии за следующие 24/72/168/720 часов от каждой точки. "
        "0,2 означает 20%. Кривая более длинного горизонта должна быть не ниже короткого. "
        "По календарному времени вероятности могут как расти, так и падать.</li>"
        "<li><b>Красная вертикаль:</b> авария; серая — другой известный останов. "
        "Точки — реальные моменты прогноза; разрывы не соединяются выдуманной историей.</li>"
        "<li><b>Нет синей линии:</b> вероятность за максимальный горизонт не достигла 50%. "
        "Нет полосы — не определена хотя бы одна из двух квантилей. "
        "Нет чёрной линии — в показанных примерах нет наблюдённой аварии.</li></ol>"
    )


def data_report(dataset, partitions, bounds):
    if bounds is None:
        ready = partitions.loc[partitions.status.eq("ready")]
        fields = ["training_method", "family", "feature_set"]
        overview = (
            ready.groupby(fields, sort=False)
            .agg(
                test_periods=("test_end", "size"),
                first_test=("validation_end", "min"),
                last_test=("test_end", "max"),
                initial_train_rows=("train_rows", "first"),
                initial_train_events=("train_events", "first"),
                initial_validation_rows=("validation_rows", "first"),
                initial_validation_events=("validation_events", "first"),
                total_test_rows=("test_rows", "sum"),
            )
            .reset_index()
            if not ready.empty
            else pd.DataFrame()
        )
        show_html(
            "<h3>Все доступные аварии и последовательная проверка</h3><p>Признаки используют прошлые 24 часа. Примеры берутся с заданным шагом обычной работы (по умолчанию 6 часов), в обучении — с прореживанием. Первые события нужны для обучения и настройки; последующие проверяются только моделью из прошлого. Циклы между train / validation / test не пересекаются. Число строк не равно числу независимых аварий.</p>"
            + table("План обучения и охват проверки", overview, True)
            + table("Источники и события", dataset.audit, True)
            + table("Технические временные границы и причины ожидания", partitions)
            + table(f"Признаки: {len(dataset.features.columns)}", dataset.schema)
            + table("Пример входных данных", dataset.features.head().iloc[:, :12].reset_index())
        )
        print(
            f"Матрица: {len(dataset.features):,} примеров × {len(dataset.features.columns):,} признаков"
        )
        return
    show_html(
        "<h3>Данные и общие календарные границы</h3>"
        + "<p>"
        + escape(str({k: str(v) for k, v in bounds.items()}))
        + "</p>"
        + "<p>Один пример — момент прогноза с окном прошлых 24 часов, а не один исходный час "
        "и не отдельная авария. Train прореживается; циклы между выборками не пересекаются. "
        "Неполное наблюдение означает неизвестный дальнейший исход, а не нормальную работу навсегда. "
        "В источниках failure_events относится ко всему реестру; failure_events_in_source_period — "
        "только к доступному периоду признаков/оценок регрессора.</p>"
        + table(
            "Сколько примеров реально в train / validation / test",
            _sample_overview(partitions),
            True,
        )
        + table("Источники и отдельные события по всем котлам", dataset.audit, True)
        + table("Подробный состав, даты и исключённые примеры", partitions)
        + table(f"Все признаки: {len(dataset.features.columns)}", dataset.schema)
        + table(
            "Пример входной строки: первые 12 признаков",
            dataset.features.head(5).drop(columns="unit").iloc[:, :12].reset_index(),
        )
    )
    print(
        f"Матрица моментов прогноза: {len(dataset.features):,} строк × {len(dataset.features.columns):,} признаков; "
        f"{dataset.features.memory_usage(deep=True).sum() / 1024**2:.1f} МиБ"
    )
    print("Размер группы определяется котлами; число независимых аварий не равно числу строк.")


def _plot(part, unit, target, regressor=None, landmark_hours=6):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True, constrained_layout=True)
    times = part.index.get_level_values("time")
    if regressor is not None:
        title = regressor.get("source", regressor["scores"].attrs.get("regressor_source", {})).get(
            "method", "регрессора"
        )
        score = regressor["scores"].loc[times.min() : times.max()]
        if {"smoothed", "threshold"}.issubset(score):
            axes[0].plot(
                score.index, score.smoothed, label="Сглаженное отклонение " + title, lw=0.8
            )
            axes[0].plot(
                score.index,
                score.threshold,
                color="red",
                linestyle="--",
                label="Выбранный порог " + title,
            )
        else:
            axes[0].plot(score.index, score.ratio, label="Отклонение " + title + " / порог", lw=0.8)
            axes[0].axhline(1.0, color="red", linestyle="--", label="Выбранный порог " + title)
    else:
        axes[0].text(
            0.02,
            0.5,
            "Оценки выбранного регрессора недоступны для графика",
            transform=axes[0].transAxes,
        )
    labeled = set()
    risk_fields = [c for c in part if c.startswith("risk_") and c.endswith("h")]
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {field: palette[i % len(palette)] for i, field in enumerate(risk_fields)}
    for _, cycle in part.groupby("cohort", sort=False):
        cycle = cycle.sort_index()
        stamps = cycle.index.get_level_values("time")
        groups = np.r_[
            True, np.diff(stamps.as_unit("ns").asi8) > pd.Timedelta(hours=landmark_hours).value
        ].cumsum()
        for _, segment in cycle.groupby(groups, sort=False):
            t = segment.index.get_level_values("time")

            def label(name):
                first = name not in labeled
                labeled.add(name)
                return name if first else "_nolegend_"

            axes[1].plot(
                t,
                segment.predicted_hours,
                color="tab:blue",
                marker="o",
                markersize=4,
                lw=0.7,
                label=label("Медиана"),
            )
            axes[1].plot(
                t,
                segment.conditional_hours,
                color="tab:orange",
                marker=".",
                linestyle=":",
                lw=0.7,
                label=label("Условный срок"),
            )
            known = segment.outcome.eq(1)
            axes[1].plot(
                t[known],
                segment.loc[known, "duration_hours"],
                color="black",
                marker=".",
                lw=1.2,
                label=label("Фактически до аварии"),
            )
            valid = segment.lower_hours.notna() & segment.upper_hours.notna()
            axes[1].fill_between(
                t,
                segment.lower_hours,
                segment.upper_hours,
                where=valid,
                color="tab:blue",
                alpha=0.13,
            )
            if valid.any():
                axes[1].vlines(
                    t[valid],
                    segment.lower_hours[valid],
                    segment.upper_hours[valid],
                    color="tab:blue",
                    alpha=0.3,
                    lw=1,
                )
            for field in risk_fields:
                axes[2].plot(
                    t,
                    segment[field],
                    color=colors[field],
                    marker="o",
                    markersize=3,
                    lw=0.7,
                    label=label(field),
                )
    if not part.predicted_hours.notna().any():
        axes[1].text(
            0.02,
            0.96,
            "Медиана не достигнута: вероятность внутри горизонта ниже 50%",
            transform=axes[1].transAxes,
            va="top",
            fontsize=9,
        )
    axes[2].axhline(0.5, color="grey", linestyle="--", alpha=0.5, lw=0.8)
    for row in (
        part.loc[part.outcome.gt(0), ["outcome_at", "outcome"]].drop_duplicates().itertuples()
    ):
        for ax in axes:
            ax.axvline(
                row.outcome_at, color="red" if row.outcome == 1 else "grey", alpha=0.5, lw=0.8
            )
    axes[0].set_title(unit + ": только будущая тестовая история")
    axes[0].set_ylabel("Отклонение регрессора")
    axes[1].set_ylabel("Осталось часов")
    axes[1].set_title(
        "Синий — медиана; полоса — 10–90%; чёрный — фактическое время до аварии; "
        "оранжевый — срок при условии аварии внутри горизонта",
        fontsize=9,
    )
    axes[2].set_ylabel("Вероятность аварии")
    axes[2].set_ylim(0, 1)
    for ax in axes:
        ax.grid(alpha=0.2)
    if regressor is not None:
        axes[0].legend(loc="upper right", fontsize=8)
    axes[2].legend(loc="upper right", fontsize=8)
    return figure_html(fig, target)


def render_lifetime(output, regressor=None, **legacy):
    from ..performance import PerformanceRecorder
    from .performance import performance_report

    with PerformanceRecorder(Path(output) / "notebook_report").measure(
        "Графики результатов", "reporting"
    ):
        result = _render_lifetime(output, regressor, **legacy)
    performance_report(output)
    return result


def _render_lifetime(output, regressor=None, **legacy):
    """Can run after kernel restart/interruption: no fitting, no source telemetry."""
    root = Path(output)
    if legacy:
        if set(legacy) != {"aakr"} or regressor is not None:
            raise TypeError("Передайте regressor= с выбранным источником отклонений")
        regressor = legacy["aakr"]
    if (root / "folds.csv").exists():
        return _render_events(root, regressor)
    index = read_csv(root / "experiment_index.csv")
    if index.empty:
        print("Пока нет сохранённых экспериментов.")
        return pd.DataFrame()
    preparation = read_csv(root / "partitions.csv")
    if not preparation.empty:
        show_html(
            table(
                "Состав выборок последнего подготовленного запуска",
                _sample_overview(preparation),
                True,
            )
        )
    show_html(details("Как читать три панели графика", graph_guide(), True))
    summary, candidates = [], []
    last_source, streams = None, {}
    for item in index.to_dict("records"):
        folder = Path(item["folder"])
        if not folder.is_dir():
            parts = (
                PureWindowsPath(item["folder"]).parts if "\\" in item["folder"] else folder.parts
            )
            if "experiments" in parts:
                folder = root.joinpath(*parts[parts.index("experiments") :])
        try:
            report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
            if report["fingerprint"] != item.get("fingerprint"):
                raise ValueError("Сохранённые отчёты относятся к другой версии весов")
            if any(
                report["bounds"][k] != item.get(k)
                for k in ("train_end", "validation_end", "test_end")
            ):
                raise ValueError("Тестовый период изменён; отчёт ещё не досчитан для новых границ")
            metrics = read_csv(folder / "metrics.csv")
            data = pd.read_parquet(folder / "predictions.parquet")
        except (OSError, ValueError, KeyError) as exc:
            show_html(
                details(
                    f"{item['training_method']} · {item['family']} · {item['model']} · {item['feature_set']}",
                    "<p>"
                    + escape(str(item.get("reason", str(exc))))
                    + "</p>"
                    + table("Сохранённая модель", pd.DataFrame([item])),
                )
            )
            continue
        identity = {key: item[key] for key in ("training_method", "family", "model", "feature_set")}
        identity["source_id"] = (
            item["source_id"] if pd.notna(item.get("source_id")) else "legacy_aakr"
        )
        identity["validation_end"] = item["validation_end"]
        wanted = {
            k: item.get("regressor_" + k)
            for k in ("method", "variant", "scenario", "horizon", "view")
        }
        valid_source = all(pd.notna(v) for v in wanted.values())
        identity.update({"regressor_" + k: v for k, v in wanted.items()})
        if last_source != identity["source_id"]:
            last_source, streams = identity["source_id"], {}
        for unit in json.loads(item["units"]):
            if unit in streams or not valid_source:
                continue
            provided = (regressor or {}).get(unit)
            try:
                if provided:
                    validate_scores(
                        provided["scores"], {**wanted, "unit": unit}, require_source=True
                    )
                    if (
                        provided["scores"].attrs["regressor_source"].get("selection_id")
                        == identity["source_id"]
                    ):
                        streams[unit] = provided
                        continue
            except ValueError:
                pass
            if pd.notna(item.get("regressor_root")):
                try:
                    opts = lifetime_options(
                        {"regressor_" + k: v for k, v in wanted.items()}
                        | {
                            "regressor_root": item["regressor_root"],
                            "regressor_experiments": json.loads(
                                item.get("regressor_experiments", "{}")
                            ),
                        }
                    )
                    loaded, _ = load_regressor({unit: None}, opts)
                    streams.update(loaded)
                except (OSError, ValueError, KeyError):
                    pass
        for key, value in identity.items():
            metrics[key] = value
        summary.append(metrics)
        validation = metrics.loc[
            metrics.partition.eq("validation")
            & metrics.unit.eq("ALL")
            & metrics["sample"].eq("all")
        ]
        if len(validation):
            cols = [c for c in validation if c.startswith("brier_")]
            score = validation[cols].mean(axis=1).iloc[0] if cols else np.nan
            candidates.append(
                dict(**identity, validation_brier=score, model_dir=item.get("model_dir"))
            )
        blocks = [
            "<p>Часы относятся к текущему рабочему циклу. Красные линии — аварийные остановы; "
            "серые — другие известные остановы. Оранжевый срок условный: если авария произойдёт внутри горизонта. "
            "Отсутствие медианы означает, что вероятность аварии до конца горизонта не достигла 50%.</p>"
        ]
        samples = read_csv(folder / "samples.csv")
        if not samples.empty:
            blocks.append(
                table("Примеры, циклы и аварии именно этой модели", _sample_overview(samples), True)
            )
            blocks.append(table("Подробные даты и состав выборок", samples))
        for unit in json.loads(item["units"]):
            selected = metrics.loc[metrics.unit.eq(unit) & metrics.partition.eq("test")]
            part = data.loc[
                (data.index.get_level_values("unit") == unit) & data.partition.eq("test")
            ]
            body = ""
            if not part.empty:
                finite = int(part.predicted_hours.notna().sum())
                failures = part.loc[part.outcome.eq(1), "event_id"].nunique()
                probability = pd.to_numeric(part.probability_within_horizon, errors="coerce")
                body += f"<p><b>Тест: {len(part)} примеров; наблюдаемых аварий: {failures}; медианный срок выдан: {finite}/{len(part)}.</b> "
                body += f"Вероятность внутри максимального горизонта: {probability.min():.1%}–{probability.max():.1%}.</p>"
                if not finite:
                    body += "<p>Синяя линия отсутствует, потому что медиана не достигнута. Условный оранжевый срок может существовать.</p>"
                if not failures:
                    body += "<p>Нет наблюдаемых аварий: фактический срок и MAE по авариям здесь не определены.</p>"
                elif failures == 1:
                    body += "<p>Несколько строк относятся к одной аварии; это не несколько независимых проверок.</p>"
            fields = [
                c
                for c in (
                    "unit",
                    "partition",
                    "rows",
                    "cycles",
                    "failure_events",
                    "censored_rows",
                    "failure_time_estimate_fraction",
                    "mae_hours",
                    "conditional_mae_hours",
                )
                if c in metrics
            ]
            counts = metrics.loc[metrics.unit.eq(unit) & metrics["sample"].eq("all"), fields]
            body += table("Validation / test: примеры и качество", counts, True)
            body += table("Все метрики и первое срабатывание", selected)
            if not part.empty:
                body += _plot(
                    part,
                    unit,
                    folder / (unit + "_test.png"),
                    streams.get(unit),
                    landmark_hours=report.get("landmark_hours", 6),
                )
                body += table(
                    "Примеры прогнозов и фактических исходов", part.reset_index().head(30)
                )
            else:
                body += "<p>В тесте нет подходящих моментов прогноза; котёл остаётся в отчёте.</p>"
            blocks.append(details(unit, body))
        blocks.append(table("Ненулевая важность признаков", read_csv(folder / "importance.csv")))
        caption = " · ".join(
            str(item[k]) for k in ("training_method", "family", "model", "feature_set")
        )
        caption += " · источник: " + (
            "без регрессора"
            if identity["source_id"] == "raw"
            else (
                " / ".join(
                    str(wanted[k]) for k in ("method", "variant", "scenario", "horizon", "view")
                )
                if valid_source
                else "AAKR (старый пакет)"
            )
        )
        show_html(details(caption, "".join(blocks)))
    result = pd.concat(summary, ignore_index=True) if summary else pd.DataFrame()
    if len(result):
        result.to_csv(root / "all_metrics.csv", index=False, encoding="utf-8-sig")
        test = result.loc[result.partition.eq("test") & result["sample"].eq("all")]
        fields = [
            c
            for c in (
                "training_method",
                "family",
                "model",
                "feature_set",
                "regressor_method",
                "regressor_variant",
                "regressor_scenario",
                "regressor_horizon",
                "regressor_view",
                "unit",
                "rows",
                "failure_events",
                "registry_failure_events",
                "gate_failure_event_coverage",
                "mae_hours",
                "conditional_mae_hours",
                "failure_time_estimate_fraction",
                "within_24h",
                "overestimate_24h_fraction",
                "brier_168h",
                "ap_168h",
                "random_ap_168h",
                "cause_specific_cindex",
            )
            if c in test
        ]
        show_html(table("Общая тестовая таблица: все котлы и группы", test[fields], True))
        choices = pd.DataFrame(candidates)
        if len(choices):
            choices = (
                choices.dropna(subset=["validation_brier"])
                .sort_values("validation_brier")
                .groupby(["training_method", "family", "source_id", "validation_end"], sort=False)
                .head(1)
            )
            choices.to_csv(root / "validation_choices.csv", index=False, encoding="utf-8-sig")
            show_html(table("Выбор по прошлой validation — test в выборе не участвует", choices))
    show_html(table("Все сохранённые пакеты", read_csv(root / "lifetime_models.csv")))
    return result


def _event_summary_view(frame, identity=True):
    fields = (
        ["training_method", "family", "model", "feature_set", "source_id"] if identity else []
    ) + [
        "unit",
        "training_versions",
        "all_test_rows",
        "test_events",
        "events_with_estimate",
        "estimate_coverage",
        "mae_hours",
        "conditional_mae_hours",
        "evaluation_status",
    ]
    view = frame[[c for c in fields if c in frame]].copy()
    for phase in ("train", "validation"):
        for field in ("rows", "failures"):
            low, high = phase + "_" + field + "_min", phase + "_" + field + "_max"
            if low in frame and high in frame:
                view[phase + ": " + ("примеров" if field == "rows" else "аварий")] = [
                    f"{a:g}–{b:g}" if pd.notna(a) and pd.notna(b) else "—"
                    for a, b in zip(frame[low], frame[high])
                ]
    return view.rename(
        columns={
            "unit": "котёл",
            "training_versions": "версий",
            "all_test_rows": "тестовых примеров",
            "test_events": "тестовых аварий",
            "events_with_estimate": "аварий с оценкой",
            "estimate_coverage": "доля выданных сроков",
            "mae_hours": "MAE, ч",
            "conditional_mae_hours": "условный MAE, ч",
        }
    )


def _render_events(root, regressor=None):
    """One model block across temporal versions, with an explicit per-failure ledger."""
    summary = read_csv(root / "event_metrics.csv")
    index = read_csv(root / "experiment_index.csv")
    show_html(
        "<p><b>MAE по авариям:</b> сначала средняя абсолютная ошибка всех доступных прогнозов перед одной аварией, затем среднее между авариями. События имеют одинаковый вес. Если срок не выдан, это пропуск оценки, а не нулевая ошибка; доля выданных оценок показана рядом. Conditional MAE относится к условному сроку и считается отдельно.</p>"
        + table(
            "Все модели и котлы: итог последовательной проверки",
            _event_summary_view(summary),
            True,
        )
    )
    show_html(details("Как читать графики", graph_guide()))
    if summary.empty:
        print("Пока нет проверенных прогнозов. Ниже показаны причины и готовность прошлых событий.")
    else:
        for folder, part in summary.groupby("report_folder", sort=False):
            target = Path(folder)
            if not target.exists():
                target = root.joinpath(
                    *PureWindowsPath(folder).parts[
                        PureWindowsPath(folder).parts.index("experiments") :
                    ]
                )
            events, examples = read_csv(target / "events.csv"), read_csv(target / "examples.csv")
            predictions = pd.read_parquet(target / "predictions.parquet")
            marker = (
                json.loads((target / "report.json").read_text(encoding="utf-8"))
                if (target / "report.json").exists()
                else {}
            )
            identity = part.iloc[0]
            body = table(
                "Количество примеров, аварий и качество модели",
                _event_summary_view(part, identity=False),
                True,
            )
            for unit in part.loc[~part.unit.eq("ALL"), "unit"]:
                cases = events.loc[events.unit.eq(unit)] if not events.empty else events
                points = examples.loc[examples.unit.eq(unit)] if not examples.empty else examples
                data = predictions.loc[predictions.index.get_level_values("unit") == unit]
                cases = cases.drop(columns=["physical_stop"], errors="ignore").rename(
                    columns={
                        "event_id": "авария",
                        "event_time": "дата аварии",
                        "test_points": "предаварийных примеров",
                        "issued_points": "выдано сроков",
                        "mae_hours": "MAE, ч",
                        "conditional_mae_hours": "условный MAE, ч",
                    }
                )
                if "status" in cases:
                    cases["status"] = cases.status.replace(
                        {
                            "evaluated": "оценён",
                            "no_median": "медиана не достигнута",
                            "unpaired_stop": "останов не подтверждён",
                            "no_causal_samples": "нет пригодных предаварийных точек",
                            "training_or_validation_event": "авария обучения / настройки",
                            "outcome_not_observed_within_horizon": "исход не наблюдался внутри горизонта",
                            "outside_test_or_unobserved_outcome": "вне теста / исход не наблюдён",
                        }
                    )
                unit_body = table("Каждая авария: ошибка и доступность прогноза", cases, True)
                points = points.drop(
                    columns=["physical_stop", "available_at"], errors="ignore"
                ).rename(
                    columns={
                        "event_id": "авария",
                        "event_time": "дата аварии",
                        "prediction_time": "момент прогноза",
                        "actual_hours": "фактически осталось, ч",
                        "predicted_hours": "прогноз, ч",
                        "absolute_error_hours": "абсолютная ошибка, ч",
                        "conditional_hours": "условный прогноз, ч",
                    }
                )
                unit_body += table(
                    "Прогноз и фактический срок за 6 / 12 / 24 / 48 / 72 / 168 часов до аварии",
                    points,
                    len(points) <= 30,
                )
                if not data.empty:
                    stream = (regressor or {}).get(unit)
                    if (
                        stream
                        and stream["scores"].attrs.get("regressor_source", {}).get("selection_id")
                        != identity.source_id
                    ):
                        stream = None
                    unit_body += _plot(
                        data,
                        unit,
                        target / (unit + "_test.png"),
                        stream,
                        landmark_hours=marker.get("landmark_hours", 6),
                    )
                    unit_body += table("Все тестовые прогнозы", data.reset_index())
                body += details(unit, unit_body)
            caption = " · ".join(
                str(identity[k])
                for k in ("training_method", "family", "model", "feature_set", "source_id")
            )
            show_html(details(caption, body))
    failed = index.loc[~index.status.eq("complete")] if not index.empty else index
    show_html(
        table("Не завершённые модели и причины", failed, not failed.empty)
        + table("Технические периоды обучения и состав выборок", read_csv(root / "folds.csv"))
        + table("Все версии и сохранённые пакеты", read_csv(root / "lifetime_models.csv"))
    )
    return summary
