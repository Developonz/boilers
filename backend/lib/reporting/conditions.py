"""Notebook-visible condition coverage and categorical consistency checks."""

import json
from pathlib import Path

import pandas as pd

from .html import details, table


def model_diagnostics(directory):
    """Return sidecar reports for the exact published month or legacy in-package reports."""
    return diagnostics_for_model(Path(directory) / "model")


def diagnostics_for_model(model):
    model = Path(model)
    config = model / "config.json"
    if config.is_file():
        info = json.loads(config.read_text(encoding="utf-8"))
        if info.get("inference_only"):
            root = model.parent.parent if model.parent.name == "model_history" else model.parent
            return root / "diagnostics" / pd.Timestamp(info["available_at"]).strftime("%Y-%m")
    return model


def condition_report(item, cfg, context, start=None, end=None):
    directory = Path(item["directory"])
    metadata = directory / "model" / "condition_monitor.json"
    if not metadata.exists():
        return ""
    description = json.loads(metadata.read_text(encoding="utf-8"))
    heads = []
    for sensor, info in description["heads"].items():
        heads.append(
            dict(
                sensor=sensor,
                method=info["method"],
                status=info["status"],
                inputs=len(info["inputs"]),
                neighbors=len(info["neighbors"]),
                calibrated=info["calibrated"],
                calibration_rows=info["calibration_rows"],
            )
        )
    storage = (
        "Для AAKR используется общая память основного регрессора и маски расстояния; отдельных моделей условий нет. "
        if description.get("storage") == "shared_aakr_dictionary"
        else "Условия проверяются отдельными моделями. "
    )
    body = (
        "<p>"
        + storage
        + "Собственное значение условия и его производные исключены из входов. Отклонения входят в общую оценку один раз; пороги калибруются с учётом этого состава. Категориальные состояния проверяются отдельно по согласованности с токами.</p>"
    )
    body += table("Оцениваемые условия — последняя сохранённая версия", pd.DataFrame(heads))
    body += table(
        "Входы моделей проверки условий",
        pd.DataFrame(
            [
                dict(sensor=s, feature=f)
                for s, h in description["heads"].items()
                for f in h["features"]
                + (
                    ["kernel::" + n for n in h["neighbors"]]
                    if h["neighbor_source"] == "kernel_targets"
                    else []
                )
            ]
        ),
    )
    body += table("Доступность обучения условий", pd.DataFrame(description["diagnostics"]))
    states = description.get("states") or {}
    if states:
        body += table(
            "Пары состояний и токов: качество на калибровке",
            pd.DataFrame(states["rules"]).drop(columns=["mapping"], errors="ignore"),
        )
        body += table("Почему нет проверки состояния", pd.DataFrame(states["diagnostics"]))
    path = directory / "state_checks.parquet"
    checks = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    newer = not path.exists() or any(
        p.stat().st_mtime_ns > path.stat().st_mtime_ns
        for p in (directory.parent / "scored").glob("*/" + item["unit"] + "*.joblib")
    )
    if checks.empty or newer:
        from ..artifacts.detector_results import scored_months

        parts = [
            m["state_checks"]
            for _, m in scored_months(item, cfg, context)
            if not m.get("state_checks", pd.DataFrame()).empty
        ]
        if parts:
            checks = pd.concat(parts, ignore_index=True)
    if not checks.empty:
        if start is not None:
            checks = checks.loc[checks.time.ge(pd.Timestamp(start))]
        if end is not None:
            checks = checks.loc[checks.time.le(pd.Timestamp(end))]
        summary = (
            checks.groupby(["unit", "state_sensor", "current_sensor"])
            .agg(
                rows=("alert", "size"),
                comparable=("comparable", "sum"),
                mismatch_hours=("mismatch", "sum"),
                alert_hours=("alert", "sum"),
            )
            .reset_index()
        )
        for column in ("mismatch_hours", "alert_hours"):
            summary[column] *= pd.Timedelta(cfg["step"]) / pd.Timedelta("1h")
        body += table("Согласованность состояний на проверяемой истории", summary, opened=True)
        alerts = checks.loc[checks.alert]
        body += table(
            f"Несогласованности состояний и токов: {len(alerts)} записей, первые 200",
            alerts.head(200),
        )
        body += table(
            f"Почасовые проверки состояний: {len(checks)} записей, первые 200", checks.head(200)
        )
        body += "<p>Полные почасовые проверки сохранены в результатах запуска. Предпросмотр ограничен, чтобы не перегружать ноутбук.</p>"
    return details("Проверка условий и состояний", body)
