"""Inline timing/memory summaries from saved observations; never fits a model."""

from pathlib import Path

import pandas as pd

from .html import show_html, table

TITLES = {
    "preparation": "Подготовка",
    "training": "Обучение",
    "calibration": "Калибровка",
    "export": "Экспорт",
    "prediction": "Прогнозы и проверка",
    "reporting": "Отчёты",
    "other": "Остальные операции",
}


def read_performance(root, *, latest=True):
    frames = []
    for path in sorted(Path(root).rglob("performance.csv")):
        try:
            values = pd.read_csv(path)
        except (OSError, UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
            continue
        required = {
            "run_id",
            "stage",
            "category",
            "elapsed_seconds",
            "exclusive_seconds",
            "peak_rss_mb",
            "status",
        }
        if values.empty or not required.issubset(values):
            continue
        if latest:
            values = values.loc[values.run_id.eq(values.run_id.iloc[-1])].copy()
        values["folder"] = str(path.parent)
        for column in ("elapsed_seconds", "exclusive_seconds", "peak_rss_mb"):
            values[column] = pd.to_numeric(values[column], errors="coerce")
        frames.append(values)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def performance_report(root, *, latest=True, details_limit=30):
    if details_limit is not None and (
        isinstance(details_limit, bool) or not isinstance(details_limit, int) or details_limit < 1
    ):
        raise ValueError("details_limit должен быть положительным целым или None")
    data = read_performance(root, latest=latest)
    if data.empty:
        return pd.DataFrame()
    summary = data.groupby("category", sort=False).agg(
        stages=("stage", "size"),
        seconds=("exclusive_seconds", "sum"),
        peak_rss_mb=("peak_rss_mb", "max"),
    )
    summary = summary.reset_index()
    summary["stage"] = summary.category.map(TITLES).fillna(summary.category)
    summary = summary[["stage", "stages", "seconds", "peak_rss_mb"]]
    details = data if details_limit is None else data.nlargest(details_limit, "elapsed_seconds")
    failures = data.loc[~data.status.eq("complete")].tail(details_limit or len(data))
    show_html(
        table("Время и память по этапам", summary, True)
        + "<p>Время вложенных этапов вычтено из родительских. Память — наблюдаемый RSS всего процесса, "
        "включая данные и нативные модели; пики не складываются. CPU seconds в деталях учитывает все потоки.</p>"
        + table("Самые длительные этапы" if details_limit is not None else "Все этапы", details)
        + table("Последние прерывания и ошибки", failures)
    )
    return summary
