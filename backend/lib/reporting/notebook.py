"""Notebook actions and embedded reports; no shell commands or separate processes."""

import json
from html import escape
from io import BytesIO
from pathlib import Path

import pandas as pd

from ..artifacts.catalog import experiment_directories, read_report
from ..config import check_preparation_thresholds


def show_table(title, frame, opened=False):
    from IPython.display import HTML, display

    content = frame.to_html(index=False, na_rep="—", float_format=lambda v: f"{v:.3f}", escape=True)
    display(
        HTML(
            f"<details{(' open' if opened else '')}><summary><b>{escape(title)}</b> ({len(frame)} строк)</summary>{content}</details>"
        )
    )


def show_preparation(contexts, issues, cfg):
    import matplotlib.pyplot as plt
    from IPython.display import Image, display

    from ..preprocessing.history import healthy
    from .plots import plot_preparation

    check_preparation_thresholds(contexts, cfg)
    show_table(
        "Проблемы источников",
        pd.DataFrame(issues, columns=["unit", "problem", "path"]).rename(
            columns={"unit": "котёл", "problem": "проблема", "path": "путь"}
        ),
        bool(issues),
    )
    active = {unit for units in cfg["groups"].values() for unit in units}
    unused = [
        {"котёл в run_thresholds": unit, "порог": value, "причина": "котла нет в groups"}
        for unit, value in cfg["run_thresholds"].items()
        if unit not in active
    ]
    if unused:
        show_table("Неиспользуемые пороги: проверьте имена котлов", pd.DataFrame(unused), True)
    step_h = float(pd.Timedelta(cfg["step"]) / pd.Timedelta("1h"))
    summary, modes, events = ([], [], [])
    for unit, c in contexts.items():
        summary.append(
            {
                "котёл": unit,
                "датчик нагрузки": c["load"],
                "единица": c["declared_units"].get(c["load"], ""),
                "задан в run_thresholds": cfg["run_thresholds"].get(unit)
                if cfg["run_thresholds"].get(unit) is not None
                else "авто",
                "порог работы": c["threshold"],
                "источник порога": c["threshold_source"],
                "начало истории": c["frame"].index[0],
                "конец истории": c["frame"].index[-1],
                "ошибочных дат": c["invalid_timestamps"],
                "дублей времени": c["duplicate_timestamps"],
                "допущено к диагностике, ч": c["eligible"].sum() * step_h,
                "норма для первого обучения, ч": healthy(c, cfg["first_test"], cfg).sum() * step_h,
                "отмечена работа при нулевой нагрузке, ч": (
                    c["frame"]["Состояние"].eq("Работа") & c["regime"]["mode"].eq("стоит")
                ).sum()
                * step_h,
            }
        )
        for mode, count in c["regime"]["mode"].value_counts().items():
            modes.append({"котёл": unit, "режим": mode, "часов": count * step_h})
        e = c["events"].copy()
        e.insert(0, "котёл", unit)
        events.append(e)
    show_table("Источники и настройки определения работы", pd.DataFrame(summary), True)
    show_table("Часы по режимам", pd.DataFrame(modes), True)
    event_table = pd.concat(events, ignore_index=True) if events else pd.DataFrame()
    show_table(
        "Реестр остановов, ремонтов и резерва",
        event_table.rename(
            columns={
                "event_id": "идентификатор",
                "start": "начало отметки",
                "stop": "останов по нагрузке",
                "end": "конец отметки",
                "type": "тип",
                "reason": "причина",
                "source": "источник",
                "label_available_at": "метка доступна с",
                "verified": "подтверждено",
                "open_ended": "наблюдение не завершено",
                "issue": "требует проверки",
            }
        ),
        True,
    )
    for unit, c in contexts.items():
        show_table(unit + " · сопоставление датчиков", c["audit"])
        show_table(
            unit + " · токи приводов: группы и пороги",
            pd.DataFrame(c.get("regime_spec", {}).get("audit", [])),
        )
        numeric = c["frame"][c["targets"]]
        stats = (
            numeric.agg(["count", "nunique", "min", "max"]).T.rename_axis("датчик").reset_index()
        )
        stats["доля пропусков"] = numeric.isna().mean().to_numpy()
        for flag in ("spike", "frozen", "masked"):
            stats[flag + ", ч"] = (
                c["quality"].xs(flag, axis=1, level=1).sum().reindex(numeric.columns).to_numpy()
                * step_h
            )
        show_table(unit + " · доступность и качество измерений", stats)
        figure = plot_preparation(c)
        buffer = BytesIO()
        try:
            figure.savefig(buffer, format="png", dpi=130)
            display(Image(data=buffer.getvalue()))
        finally:
            plt.close(figure)
    return event_table


def show_results(cfg, result):
    show_table("Состояние расчёта", result["status"], True)
    exports = Path(cfg["output"]) / "models.csv"
    if exports.exists():
        show_table("Готовые модели для дашборда: model_dir → MODEL_DIR", read_report(exports), True)
    show_table("Качество моделей и схем тревог", result["summary"], True)
    for file, title in [
        ("comparison_frozen.csv", "Замороженная первая модель: будущий период"),
        (
            "comparison_periods.csv",
            "Дообучение и замороженная модель: 1, 3, 6 месяцев и вся история",
        ),
    ]:
        path = Path(cfg["output"]) / file
        if path.exists():
            show_table(title, read_report(path))
    common = Path(cfg["output"]) / "comparison_common_hours.csv"
    if common.exists() and common.stat().st_size > 1:
        show_table("Сравнение на общих рассчитанных часах", read_report(common))
    for item in experiment_directories(cfg):
        directory = item["directory"]
        name = item["experiment"] + " · " + item["unit"]
        updates = directory.parent / "updates.json"
        importance = directory.parent / "feature_importance_summary.csv"
        if importance.exists():
            show_table(
                name + " · важность входов: средняя по обученным целям, первые 25",
                read_report(importance).head(25),
            )
        if updates.exists():
            table = pd.DataFrame(json.loads(updates.read_text(encoding="utf-8")))
            show_table(
                name + " · месячные обновления",
                table.drop(
                    columns=[
                        "trees",
                        "target_errors",
                        "calibration_by_unit",
                        "calibration_sensor_diagnostics",
                        "admission_by_unit",
                    ],
                    errors="ignore",
                ),
            )
        for filename, title in [
            ("admission_diagnostics.csv", "допуск истории по месяцам: где отсеялись часы"),
            ("calibration_diagnostics.csv", "пороги: история, точность бюджета и неопределённость"),
            (
                "calibration_sensor_diagnostics.csv",
                "ошибки датчиков на отложенной норме и сравнение с константой",
            ),
            ("target_update_diagnostics.csv", "проверка обновления по отдельным датчикам"),
        ]:
            report = directory.parent / filename
            if report.exists():
                show_table(name + " · " + title, read_report(report))
        for filename, title in [
            ("prediction_diagnostics.csv", "качество прогноза"),
            ("episode_labels.csv", "эпизоды и метки смысла"),
            ("reviewed_episode_history.csv", "история подтверждённых смысловых меток"),
        ]:
            path = directory / filename
            if path.exists() and path.stat().st_size > 1:
                show_table(name + " · " + title, read_report(path))
    return pd.DataFrame(experiment_directories(cfg))


def show_detail(cfg, selection, contexts=None):
    import matplotlib.pyplot as plt
    from IPython.display import Image, display

    from .plots import plot_timeline

    candidates = [
        item
        for item in experiment_directories(cfg)
        if (not selection.get("experiment") or item["experiment"] == selection["experiment"])
        and (not selection.get("unit") or item["unit"] == selection["unit"])
    ]
    if not candidates:
        print("Нет рассчитанного эксперимента для выбранных котла и модели.")
        return None
    directory = candidates[0]["directory"]
    view = selection.get("view", "mean::instant")
    budget = float(selection.get("budget") or cfg["alarm_budget"])
    slug = view.replace(":", "_") + "__" + str(budget)
    if not (directory / (slug + ".parquet")).exists():
        raise ValueError(f"Нет вида {view} с бюджетом {budget} в {directory.name}")
    if selection.get("style", "legacy") == "legacy":
        from ..risk.residual_history import read_risk_timeline
        from .training_plot import plot_training_timeline

        if contexts is None:
            from ..preprocessing.catalog import load_sources

            contexts, _ = load_sources(cfg)
        timeline = pd.read_parquet(directory / (slug + ".parquet"))
        status_path = directory / "interpretation_status.json"
        statuses = (
            json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        )
        risk = read_risk_timeline(directory, cfg, contexts[candidates[0]["unit"]])
        figure, alarm_table = plot_training_timeline(
            timeline,
            contexts[candidates[0]["unit"]],
            cfg,
            candidates[0]["method"] + " · " + candidates[0]["unit"],
            risk,
            statuses,
            view,
            selection.get("start"),
            selection.get("end"),
        )
        show_table("Риск на тревогах: оценка при подтверждении и последующее развитие", alarm_table)
    else:
        figure = plot_timeline(
            directory, view, budget, selection.get("start"), selection.get("end")
        )
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=130)
    plt.close(figure)
    display(Image(data=buffer.getvalue()))
    for suffix, title, fields in [
        ("_events.csv", "Обнаружение отдельных аварий", ["stop"]),
        ("_alarms.csv", "Эпизоды тревоги", ["start", "confirmed", "end"]),
    ]:
        path = directory / (slug + suffix)
        frame = read_report(path)
        if len(frame) and (selection.get("start") or selection.get("end")):
            left = pd.Timestamp(selection["start"]) if selection.get("start") else pd.Timestamp.min
            right = pd.Timestamp(selection["end"]) if selection.get("end") else pd.Timestamp.max
            if suffix == "_events.csv":
                times = pd.to_datetime(frame["stop"])
                frame = frame.loc[times.ge(left) & times.le(right)]
            else:
                frame = frame.loc[
                    pd.to_datetime(frame["end"]).gt(left) & pd.to_datetime(frame["start"]).le(right)
                ]
        show_table(title, frame, True)
    versions = sorted(
        (p for p in (directory.parent / "feature_importance").glob("*") if p.is_dir())
    )
    selected_month = selection.get("importance_month")
    choices = (
        [p for p in versions if p.name.startswith(f"{pd.Timestamp(selected_month):%Y-%m}")]
        if selected_month
        else versions
    )
    version = choices[-1] if choices else directory.parent
    if selected_month and (not choices or not (version / "feature_importance.csv").exists()):
        raise ValueError("Нет сохранённой важности признаков для среза " + str(selected_month))
    show_feature_importance(
        version / "feature_importance.csv",
        target=selection.get("importance_sensor"),
        title="Регрессор · модель для среза " + version.name,
    )
    return directory


def show_feature_importance(path, target=None, title="Важность признаков"):
    import matplotlib.pyplot as plt
    from IPython.display import Image, display

    path = Path(path)
    if not path.exists():
        return
    table = read_report(path)
    if table.empty:
        return
    available = table.loc[table.status.eq("available")]
    if available.empty:
        show_table(title + " · значение недоступно для этой модели", table)
        return
    if target is None:
        target = available.target.iloc[0]
    chosen = available.loc[available.target.eq(target)].head(20)
    if chosen.empty:
        raise ValueError(
            "Нет важности для цели "
            + str(target)
            + ". Доступны: "
            + str(sorted(available.target.unique()))
        )
    show_table(title + " · " + str(target) + " · первые 20", chosen, True)
    ranked = chosen.iloc[::-1]
    figure, axis = plt.subplots(figsize=(13, max(4, len(ranked) * 0.3)))
    labels = [str(name) if len(str(name)) < 95 else str(name)[:92] + "…" for name in ranked.feature]
    axis.barh(range(len(ranked)), ranked.importance_percent, color="#357abd")
    axis.set_yticks(range(len(ranked)), labels, fontsize=8)
    axis.set_xlabel("Важность PredictionValuesChange, % (показана часть входов)")
    axis.set_title(title + " · " + str(target))
    figure.tight_layout()
    buffer = BytesIO()
    try:
        figure.savefig(buffer, format="png", dpi=120)
        display(Image(data=buffer.getvalue()))
    finally:
        plt.close(figure)
