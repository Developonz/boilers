"""Inline EDA report of regime-matched sensor changes before failures."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..research.prefailure import analyze_pre_failures
from .html import details, figure_html, show_html, table

STATUS = {
    "ready": "Есть сравнимая история",
    "no_recent_running_hours": "Нет работы рядом с датой аварии",
    "insufficient_comparable_history": "Недостаточно часов с сопоставимым режимом",
    "insufficient_sensor_coverage": "Недостаточно измерений датчика",
    "no_labeled_failures": "Нет размеченных аварий",
    "analyzed": "Разобрано",
    "source_not_loaded": "Источник не загружен — см. проблемы источников в разделе 2",
}
NAMES = {
    "unit": "Котёл",
    "event_id": "Событие",
    "anchor": "Дата аварии",
    "window_hours": "Окно, ч",
    "failure_events": "Аварий",
    "events_without_comparison": "Аварий без сравнимой истории",
    "events_with_changes": "Аварий с заметными изменениями",
    "sensors": "Числовых датчиков",
    "normal_reference_hours": "Фоновая работа, ч",
    "stable_hours": "Стабильная работа, ч",
    "status": "Результат",
    "sensor": "Датчик",
    "finding": "Наблюдение",
    "case_rows": "Рабочих строк перед аварией",
    "matched_rows": "Сопоставленных строк",
    "expected_rows": "Строк в полном окне",
    "coverage": "Доля покрытия",
    "reference_rows": "Строк в опорной истории",
    "ready_sensors": "Датчиков с достаточным покрытием",
    "anchor_source": "Источник даты аварии",
    "source": "Источник события",
    "observed_median": "Медиана перед аварией",
    "raw_reference_median": "Медиана всего фона",
    "raw_difference": "Сдвиг без поправки",
    "matched_reference_median": "Медиана сопоставимого фона",
    "matched_difference": "Сдвиг с поправкой",
    "effect": "Сдвиг / масштаб",
    "change_score": "Общий балл изменения",
    "fraction_outside": "Доля сильных отклонений",
    "trend_per_day": "Тренд остатка, ед./сут",
    "dispersion_ratio": "Разброс / опорный масштаб",
    "background_windows": "Сравнимых фоновых окон",
    "background_exceedance": "Доля фона с таким же/большим баллом",
    "comparable_events": "Сравнимых аварий",
    "changed_events": "Аварий с изменением",
    "increase_events": "Со сдвигом вверх",
    "decrease_events": "Со сдвигом вниз",
    "median_absolute_effect": "Медиана абсолютного сдвига / масштаб",
    "median_change_score": "Медиана балла изменения",
    "median_background_exceedance": "Типичная доля фона с таким же/большим баллом",
    "floor_used_fraction": "Доля часов с минимальным масштабом",
    "spike_fraction": "Доля подозрительных скачков",
    "frozen_fraction": "Доля плато",
    "load": "Датчик нагрузки",
    "load_tolerance_fraction": "Допуск сопоставления нагрузки, доля",
    "max_load_change_fraction_per_hour": "Допуск изменения нагрузки за час, доля",
    "state_sensors": "Сопоставленные категориальные состояния",
    "matching_scope": "Что сопоставляется",
    "known_state_rows": "Строк с известными выбранными состояниями",
    "fuel_matching": "Учёт вида топлива",
}

FINDINGS = {
    "insufficient_history": "Недостаточно сопоставимых измерений",
    "also_seen_in_background": "Изменение также часто встречается в фоне",
    "persists_after_matching": "Изменение сохраняется после сопоставления режима",
    "raw_shift_reduced": "Сдвиг к общей базе уменьшается после сопоставления режима",
    "no_large_change": "Выраженного изменения по выбранной шкале нет",
}


def _table(title, frame, opened=False, limit=200):
    data = frame.copy()
    if "status" in data:
        data["status"] = data.status.map(lambda value: STATUS.get(value, value))
    if "finding" in data:
        data["finding"] = data.finding.map(FINDINGS)
    if "matching_scope" in data:
        data["matching_scope"] = data.matching_scope.map(
            {"load_only": "Только нагрузка", "load_and_states": "Нагрузка и доступные состояния"}
        )
    if "fuel_matching" in data:
        data["fuel_matching"] = data.fuel_matching.map(
            {
                "enabled": "Учитывается",
                "not_available": "Не определяется: влияние топлива не исключено",
                "disabled": "Отключён настройкой",
            }
        )
    if len(data) > limit:
        title += f" · первые {limit} из {len(data)} строк; полностью — в PRE_FAILURE_ANALYSIS"
        data = data.head(limit)
    numeric = data.select_dtypes(include="number").columns
    data[numeric] = data[numeric].round(4)
    return table(title, data.rename(columns=NAMES), opened)


def _event_plot(trace, context, sensors, threshold, path):
    import matplotlib.pyplot as plt

    count = len(sensors)
    rows = 1 + int(np.ceil(count / 2))
    fig = plt.figure(figsize=(14, 2.8 * rows))
    grid = fig.add_gridspec(rows, 2)
    load_ax = fig.add_subplot(grid[0, :])
    start = trace.anchor - pd.Timedelta(
        hours=max(1.0, (trace.anchor - trace.observed.index.min()) / pd.Timedelta("1h"))
    )
    index = context["frame"].index
    index = index[(index >= start) & (index < trace.anchor)]
    hours = (index - trace.anchor).total_seconds() / 3600
    load_ax.plot(
        hours, context["cleaned"].loc[index, context["load"]], label="Нагрузка", color="tab:blue"
    )
    load_ax.axhline(context["threshold"], ls=":", color="tab:red", label="Порог работы котла")
    cats = context["cleaned"][
        [c for c, role in context["roles"].items() if role == "state"]
    ].reindex(index)
    if len(cats.columns):
        switches = (
            cats.notna().all(axis=1)
            & cats.shift().notna().all(axis=1)
            & cats.ne(cats.shift()).any(axis=1)
        )
        for hour in hours[switches.to_numpy()]:
            load_ax.axvline(hour, color="grey", alpha=0.25)
    load_ax.set(
        title=f"{trace.unit} · авария {trace.anchor:%Y-%m-%d %H:%M} · серые линии: переключения механизмов",
        ylabel="Нагрузка",
    )
    load_ax.legend(fontsize=8)
    for j, sensor in enumerate(sensors):
        ax = fig.add_subplot(grid[1 + j // 2, j % 2])
        # Keep missing comparisons as gaps, rather than connecting through them.
        times = trace.observed.index
        timeline = pd.date_range(
            times.min(),
            times.max(),
            freq=pd.Timedelta(context.get("preparation_config", {}).get("step", "1h")),
        )
        h = (timeline - trace.anchor).total_seconds() / 3600
        raw, expected, scale = (
            frame[sensor].reindex(timeline)
            for frame in (trace.observed, trace.expected, trace.scale)
        )
        ax.plot(h, raw, label="Измерено", linewidth=1.2)
        ax.plot(h, expected, label="Сопоставимый фон", linewidth=1.2, color="tab:orange")
        ax.fill_between(
            h,
            expected - threshold * scale,
            expected + threshold * scale,
            color="tab:orange",
            alpha=0.16,
            label=f"±{threshold:g} опорных масштабов",
        )
        ax.set(title=sensor, xlabel="Часы до аварии (0 — авария)", ylabel="Единицы датчика")
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    return figure_html(fig, path)


def render_prefailure(result, contexts, output):
    """No computation or training here: saved and inline views share one result."""
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    intro = (
        "<p><b>Что изменилось перед авариями без регрессора.</b> Каждый час сравнивается с прошлой работой "
        "того же котла при близкой нагрузке и точно совпадающих доступных состояниях механизмов/топлива. "
        "Опорные часы заканчиваются до начала самого длинного предаварийного окна. "
        "Пуски, переходы, неизвестные режимы, ремонты, окрестности остановов и журнальные аномалии "
        "не используются как фон. Предаварийные окна не пересекают остановы и разрывы истории.</p>"
        "<p>Измерения берутся до маскирования скачков и залипания; пропуски, бесконечности и заданные "
        "физические ограничения сохраняются. Долго постоянные датчики участвуют. "
        "Таблица сопоставления показывает, какие состояния реально доступны; неизвестное топливо "
        "не позволяет исключить его влияние.</p>"
        "<p><b>Как читать.</b> «Сдвиг без поправки» — отличие от всей опорной истории. "
        "«Сдвиг с поправкой» — медиана отличий от подобранных похожих часов. "
        "Масштаб = максимум из 1,4826 × MAD сопоставимого фона и минимального масштаба датчика. "
        "Без заданного scale_floor/resolution/scale_floors нижняя граница по умолчанию — 0,5% опорной медианы "
        "(параметр scale_floor_fraction), минимум 10⁻⁶. Это описательная шкала, не физический допуск. "
        "Общий балл — максимум абсолютного нормированного сдвига, относительного разброса остатка "
        "и нормированного изменения тренда за min(24 ч, окно). "
        "Порог балла служит для сортировки находок, это не настроенная аварийная сигнализация. "
        "Полоса на графике — опорный диапазон сравнения, не доверительный интервал.</p>"
        "<p>Фоновые окна не перекрываются между собой. Доля фона с большим баллом помогает отсеять "
        "обычную изменчивость, но при нескольких окнах оценка грубая; это не p-value. "
        "Отсутствие сравнимого фона не означает отсутствие изменений. Сдвиг может объясняться "
        "неучтённой погодой, качеством топлива, ремонтом датчика или другим фактором. "
        "Ретроспективная находка сама по себе не доказывает причину аварии или возможность её предсказать.</p>"
    )
    body = intro + _table("Все котлы: доступность анализа", result.units, True)
    body += _table("Какие режимные признаки и допуски использованы", result.matching)
    strongest = (
        result.repeats.loc[result.repeats.changed_events.gt(0)].head(30)
        if not result.repeats.empty
        else result.repeats
    )
    body += _table("Наиболее заметные изменения и их повторяемость по авариям", strongest, True)
    show_html(body)
    sections = [body]
    for unit in contexts:
        events = (
            result.events.loc[result.events.unit.eq(unit)]
            if not result.events.empty
            else pd.DataFrame()
        )
        changes = (
            result.changes.loc[result.changes.unit.eq(unit)]
            if not result.changes.empty
            else pd.DataFrame()
        )
        unit_body = _table("Окна всех аварий и покрытие", events, True)
        if not changes.empty:
            repeats = result.repeats.loc[result.repeats.unit.eq(unit)]
            unit_body += _table("Повторяемость по разным авариям", repeats)
            plotted = 0
            for event_id, event_rows in events.groupby("event_id", sort=False):
                trace = result.traces[(unit, event_id)]
                part = changes.loc[changes.event_id.eq(event_id)]
                valid = part.loc[part.status.eq("ready")].sort_values(
                    "change_score", ascending=False
                )
                columns = [
                    "sensor",
                    "window_hours",
                    "finding",
                    "coverage",
                    "observed_median",
                    "raw_reference_median",
                    "raw_difference",
                    "matched_reference_median",
                    "matched_difference",
                    "effect",
                    "change_score",
                    "dispersion_ratio",
                    "trend_per_day",
                    "background_windows",
                    "background_exceedance",
                    "floor_used_fraction",
                    "spike_fraction",
                    "frozen_fraction",
                ]
                top = valid.groupby("window_hours", group_keys=False).head(
                    result.options["top_sensors"]
                )
                event_body = _table("Наиболее заметные изменения в каждом окне", top[columns], True)
                selected = (
                    valid.drop_duplicates("sensor")
                    .sensor.head(result.options["top_sensors"])
                    .tolist()
                )
                if not selected and not trace.observed.empty:
                    # A missing reference must not hide the measurements themselves.
                    variation = (trace.observed.quantile(0.9) - trace.observed.quantile(0.1)).abs()
                    variation /= trace.observed.abs().median().clip(lower=1e-6)
                    selected = (
                        variation.dropna().nlargest(result.options["top_sensors"]).index.tolist()
                    )
                    event_body += (
                        "<p><b>Сопоставимой истории недостаточно.</b> Ниже показана только исходная динамика "
                        "датчиков с наибольшим относительным изменением в окне. "
                        "По ней нельзя отделить изменение датчика от влияния режима.</p>"
                    )
                if (
                    selected
                    and plotted < result.options["max_event_plots"]
                    and not trace.observed.empty
                ):
                    event_body += _event_plot(
                        trace,
                        contexts[unit],
                        selected,
                        result.options["effect_threshold"],
                        folder / unit / f"event_{plotted + 1:03d}.png",
                    )
                    plotted += 1
                elif selected:
                    event_body += "<p>Лимит графиков достигнут; расчёт этого события выполнен. Увеличьте max_event_plots.</p>"
                else:
                    event_body += "<p>Надёжно сопоставить измерения не удалось. Смотрите покрытие и источник даты аварии.</p>"
                event_body += _table(
                    "Все рассмотренные датчики: значения, качество и причины пропусков", part
                )
                unit_body += details(
                    f"Авария {trace.anchor:%Y-%m-%d %H:%M} · {event_id}", event_body
                )
        else:
            unit_body += "<p>Размеченных аварий для этого котла нет; остановы неизвестной причины не объявляются авариями.</p>"
        section = details(unit + " · датчики перед авариями", unit_body)
        show_html(section)
        sections.append(section)
    background = _table("Фоновые окна: те же расчёты без аварий", result.background)
    show_html(background)
    sections.append(background)
    (folder / "report.html").write_text(
        "<!doctype html><meta charset='utf-8'>" + "".join(sections), encoding="utf-8"
    )


def prefailure_report(contexts, cfg, output, options=None):
    """Notebook entry point; all fitted artifacts are deliberately absent."""
    result = analyze_pre_failures(contexts, cfg, options, output, progress=print)
    render_prefailure(result, contexts, output)
    print(
        "Подробные результаты доступны в PRE_FAILURE_ANALYSIS: units, events, changes, repeats, background, matches."
    )
    return result
