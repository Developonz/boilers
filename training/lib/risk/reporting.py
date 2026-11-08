"""Reporting for sensor-window risk classification."""

import base64
import hashlib
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from .alarms import direct_alarm_evaluate, direct_event_report
from .metrics import direct_metrics
from .thresholds import direct_thresholds


def direct_table_html(title, frame, opened=False):
    if frame is None or frame.empty:
        content = "<p>Нет данных.</p>"
    else:
        content = (
            '<div style="overflow:auto;max-height:520px">'
            + frame.to_html(index=False, escape=True, na_rep="—", float_format=lambda v: f"{v:.5g}")
            + "</div>"
        )
    return f"<details{(' open' if opened else '')}><summary><b>{escape(title)}</b></summary>{content}</details>"


def _direct_figure_html(figure, path):
    """Always embed a real PNG, even with an Agg/non-inline matplotlib backend."""
    import matplotlib.pyplot as plt

    buffer = BytesIO()
    try:
        figure.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
        data = buffer.getvalue()
        Path(path).write_bytes(data)
        return (
            '<img style="max-width:100%;height:auto" src="data:image/png;base64,'
            + base64.b64encode(data).decode("ascii")
            + '" />'
        )
    finally:
        plt.close(figure)


def direct_nonzero_importance(package):
    importance = package["importance"].copy()
    values = pd.to_numeric(importance.importance, errors="coerce")
    return importance.loc[values.notna() & values.ne(0)].sort_values("importance", ascending=False)


def direct_report_summary(package, contexts, model_name="model"):
    rules, _ = direct_thresholds(package)
    rows = []
    predictions = package["predictions"]
    for unit in predictions.index.get_level_values("unit").unique():
        same = predictions.index.get_level_values("unit") == unit
        part = predictions.loc[same]
        known = part.evaluation_eligible
        test = part.loc[known]
        if test.empty:
            rows.append(dict(model=model_name, unit=unit, decision="no_evaluable_test", rows=0))
            continue
        for key, rule in rules.items():
            if rule.get("available", True) is False:
                rows.append(
                    dict(
                        model=model_name,
                        unit=unit,
                        decision=key,
                        rows=0,
                        threshold_status=rule["status"],
                        excluded_threshold_rows=len(test),
                    )
                )
                continue
            threshold = rule["threshold"]
            decision = None
            if rule.get("category") == "alarm_policy":
                event_metrics, stream, _ = direct_alarm_evaluate(
                    part,
                    {unit: contexts[unit]} if unit in contexts else {},
                    package["options"],
                    threshold,
                    package.get("alarm_step", "1h"),
                    start=package["available_at"],
                    end=package["options"].get("test_end"),
                )
                decision = stream.loc[test.index, "alarm_active"].to_numpy()
            else:
                events = direct_event_report(
                    package, {unit: contexts[unit]} if unit in contexts else {}, threshold
                )
                event_metrics = dict(
                    events=len(events),
                    detected_events=int(events.detected.sum()) if len(events) else 0,
                    event_recall=float(events.detected.mean()) if len(events) else None,
                    unscored_events=int(events.scored_points.eq(0).sum()) if len(events) else 0,
                    median_lead_hours=float(events.lead_hours.median())
                    if len(events) and events.lead_hours.notna().any()
                    else None,
                )
            rows.append(
                dict(
                    model=model_name,
                    unit=unit,
                    decision=key,
                    threshold_status=rule["status"],
                    **direct_metrics(test.label, test.score, threshold, decision),
                    **event_metrics,
                )
            )
        unit_seed = int(hashlib.sha256(str(unit).encode()).hexdigest()[:8], 16)
        for label, values in [
            (
                "random_uniform_guess",
                np.random.default_rng(int(package["options"]["seed"]) + unit_seed).random(
                    len(test)
                ),
            ),
            ("constant_train_prevalence", np.full(len(test), package["train_prevalence"])),
            ("always_alarm", np.ones(len(test))),
        ]:
            rows.append(
                dict(
                    model=model_name,
                    unit=unit,
                    decision=label,
                    **direct_metrics(test.label, values, 0.5),
                )
            )
    return pd.DataFrame(rows)


def direct_plot_segments(ax, index, values, step="1h", **kwargs):
    """A missing/stopped interval must never look like an observed score trend."""
    series = pd.Series(np.asarray(values), index=pd.DatetimeIndex(index)).sort_index()
    if series.empty:
        return []
    grid = pd.date_range(series.index[0], series.index[-1], freq=step)
    series = series.reindex(grid)
    return ax.plot(series.index, series.to_numpy(), **kwargs)


def direct_report_html(package, contexts, folder, model_name=None):
    """Folded per-boiler test reports; thresholds are selected on validation only."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        PrecisionRecallDisplay,
        RocCurveDisplay,
        classification_report,
    )

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model_name = model_name or folder.name
    rules, curve = direct_thresholds(package)
    predictions = package["predictions"]
    rows = []
    blocks = []
    event_tables = []
    number = lambda v: "—" if v is None or not np.isfinite(v) else f"{v:.4f}"
    importance = direct_nonzero_importance(package)
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
    for name in ("precision", "recall", "f05", "f1", "f2"):
        axes[0].plot(curve.threshold, curve[name], label=name)
    for rule in list(rules.values())[1:]:
        if np.isfinite(rule["threshold"]):
            axes[0].axvline(rule["threshold"], ls=":", alpha=0.5)
    axes[0].set_title("Подбор порогов: только validation")
    axes[0].legend(fontsize=8)
    for name, values in package.get("learning_curve", {}).items():
        if "Logloss" in values:
            axes[1].plot(values["Logloss"], label=name)
    axes[1].set_title("Logloss по итерациям")
    axes[1].legend()
    fig.tight_layout()
    diagnostics = _direct_figure_html(fig, folder / "validation_threshold.png")
    importance_html = direct_table_html("Важность признаков: только ненулевые", importance)
    if len(importance):
        top = importance.head(25).sort_values("importance")
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.barh(top.feature, top.importance)
        ax.set_title("25 наиболее важных признаков · общая модель " + model_name)
        fig.tight_layout()
        importance_html += (
            "<details><summary>График важности признаков</summary>"
            + _direct_figure_html(fig, folder / "feature_importance.png")
            + "</details>"
        )
    groups = package.get("balance_summary", pd.DataFrame())
    counts = {int(r.label): int(r.rows) for r in groups.itertuples()} if len(groups) else {}
    balanced = package["options"].get("balance_train", True)
    training_note = (
        "Сохранённая модель обучалась с балансировкой. Для обучения без неё повторите пункт 5."
        if balanced
        else "Обучение без балансировки и классовых весов; validation и test также не балансируются."
    )
    training_note += f" В фактическом train группы: класс 0 — {counts.get(0, '—')}, класс 1 — {counts.get(1, '—')}."
    for unit in sorted(predictions.index.get_level_values("unit").unique()):
        part = predictions.xs(unit, level="unit")
        test = part.loc[part.evaluation_eligible]
        if test.empty:
            blocks.append(
                f"<details><summary><b>{escape(unit)} · {escape(model_name)}</b></summary><p>Нет тестовых точек с известным исходом.</p></details>"
            )
            continue
        y = test.label.astype(int)
        score = test.score
        ranking = direct_metrics(y, score, 0.5)
        body = f"<p>{escape(training_note)}</p><p><b>Независимый test:</b> {len(test)} часов; "
        body += f"класс 0: {int(y.eq(0).sum())}; класс 1: {int(y.eq(1).sum())}.</p>"
        body += f"<p>Входов модели: {len(package['columns'])}; деревьев: {getattr(package.get('model'), 'tree_count_', '—')}; "
        body += "доступна с " + escape(str(package["available_at"])) + ".</p>"
        body += f"<p><b>ROC AUC:</b> {number(ranking['roc_auc'])} · случайный ориентир: 0.5000<br>"
        body += f"<b>Average Precision:</b> {number(ranking['average_precision'])} · случайный ориентир: {y.mean():.4f} (доля положительных).</p>"
        body += "<p>Пороги подбираются на validation модели; данные этого теста в подборе не участвовали. Если подбор невозможен, причина и fallback подписаны под вариантом.</p>"
        if y.nunique() < 2:
            body += "<p><b>В тесте один класс: ROC AUC и AP здесь не оцениваются.</b></p>"
        opened_category = None
        for key, rule in rules.items():
            category = rule.get("category", "positive_class")
            extra = category in ("both_classes", "alarm_policy")
            if opened_category and opened_category != category:
                body += "</details>"
                opened_category = None
            if extra and opened_category != category:
                title = (
                    "Дополнительно: F по обоим классам (macro)"
                    if category == "both_classes"
                    else "Дополнительно: устойчивые эпизоды и бюджет ложных тревог"
                )
                body += "<details><summary><b>" + title + "</b></summary>"
                opened_category = category
            if rule.get("available", True) is False:
                body += (
                    "<h4>"
                    + escape(rule["title"])
                    + "</h4><p>Порог не подобран: "
                    + escape(rule["status"])
                    + ". Метрики этого решения не выдаются за проверку рабочего порога.</p>"
                )
                continue
            threshold = rule["threshold"]
            pred = score.ge(threshold)
            policy_events = None
            policy_metrics = None
            if category == "alarm_policy":
                unit_predictions = predictions.loc[
                    predictions.index.get_level_values("unit") == unit
                ]
                policy_metrics, stream, policy_events = direct_alarm_evaluate(
                    unit_predictions,
                    {unit: contexts[unit]} if unit in contexts else {},
                    package["options"],
                    threshold,
                    package.get("alarm_step", "1h"),
                    start=package["available_at"],
                    end=package["options"].get("test_end"),
                )
                pred = stream.xs(unit, level="unit").alarm_active.reindex(test.index)
            report = classification_report(
                y,
                pred,
                labels=[0, 1],
                target_names=["Нет аварии", "Авария"],
                digits=3,
                zero_division=0,
            )
            fig, ax = plt.subplots(figsize=(4.5, 3.7))
            ConfusionMatrixDisplay.from_predictions(
                y,
                pred,
                labels=[0, 1],
                display_labels=["Нет аварии", "Авария"],
                ax=ax,
                colorbar=False,
            )
            ax.set_title(f"{unit} · порог {threshold:.5f}")
            fig.tight_layout()
            matrix = _direct_figure_html(fig, folder / (unit + "__" + key + "_confusion.png"))
            body += f"<h4>{escape(rule['title'])} · порог {threshold:.6f}</h4>"
            if any(
                (
                    word in rule["status"]
                    for word in ("fallback", "not_evaluable", "no_events_detected")
                )
            ):
                body += (
                    "<p><b>Ограничение подбора:</b> "
                    + escape(rule["status"])
                    + ". Смотрите наличие обоих классов/аварий и допустимого фона в validation.</p>"
                )
            body += '<div style="display:flex;gap:20px;align-items:center;flex-wrap:wrap">'
            body += (
                '<pre style="overflow:auto">'
                + escape(report)
                + '</pre><div style="max-width:480px">'
                + matrix
                + "</div></div>"
            )
            if policy_metrics is not None:
                rate = policy_metrics["false_alarms_per_720h"]
                fraction = policy_metrics["background_alarm_fraction"]
                body += "<p><b>Эпизоды на test:</b> ложных уведомлений " + str(
                    policy_metrics["false_notifications"]
                )
                body += (
                    "; на 720 фоновых часов "
                    + number(rate)
                    + "; доля фона в тревоге "
                    + number(fraction)
                    + ". "
                )
                body += (
                    "Ограничения validation: "
                    + number(package["options"]["alarm_budget"])
                    + " / 720 ч и "
                )
                body += (
                    number(package["options"]["alarm_background_fraction"])
                    + " доли фона. На test они проверяются заново, а не гарантируются.</p>"
                )
            events = (
                policy_events
                if policy_events is not None
                else direct_event_report(
                    package, {unit: contexts[unit]} if unit in contexts else {}, threshold
                )
            )
            event_tables.append(events.assign(decision=key, threshold=threshold))
            metric = direct_metrics(y, score, threshold)
            metric.update(
                model=model_name,
                unit=unit,
                decision=key,
                events=len(events),
                detected_events=int(events.detected.sum()) if len(events) else 0,
                event_recall=float(events.detected.mean()) if len(events) else None,
                unscored_events=int(events.scored_points.eq(0).sum()) if len(events) else 0,
                median_lead_hours=float(events.lead_hours.median())
                if len(events) and events.lead_hours.notna().any()
                else None,
            )
            rows.append(metric)
            if len(events):
                body += f"<p>Аварий обнаружено: {metric['detected_events']}/{len(events)}; без пригодных точек: {metric['unscored_events']}.</p>"
                body += direct_table_html("Отдельные аварии · " + rule["title"], events)
        if opened_category:
            body += "</details>"
        unit_seed = int(hashlib.sha256(str(unit).encode()).hexdigest()[:8], 16)
        random_scores = np.random.default_rng(int(package["options"]["seed"]) + unit_seed).random(
            len(test)
        )
        for label, values in [
            ("random_uniform_guess", random_scores),
            ("constant_train_prevalence", np.full(len(test), package["train_prevalence"])),
        ]:
            rows.append(
                dict(model=model_name, unit=unit, decision=label, **direct_metrics(y, values, 0.5))
            )
        body += "<p><b>Baseline:</b> в итоговой таблице есть случайное угадывание "
        body += "(равномерные случайные баллы, порог 0.5, фиксированный seed) и постоянный прогноз по доле аварий в train.</p>"
        if y.nunique() == 2:
            fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
            PrecisionRecallDisplay.from_predictions(y, score, ax=axes[0], name="CatBoost")
            axes[0].axhline(y.mean(), ls="--", color="grey", label="Случайный ориентир")
            axes[0].legend()
            RocCurveDisplay.from_predictions(y, score, ax=axes[1], name="CatBoost")
            axes[1].plot([0, 1], [0, 1], "--", color="grey", label="Случайный ориентир")
            axes[1].legend()
            fig.tight_layout()
            body += _direct_figure_html(fig, folder / (unit + "__test_metrics.png"))
        fig, ax = plt.subplots(figsize=(14, 3.8))
        direct_plot_segments(
            ax, part.index, part.score, package.get("alarm_step", "1h"), lw=0.7, label="Балл риска"
        )
        for key, rule in rules.items():
            if rule.get("category") not in ("both_classes", "alarm_policy") and np.isfinite(
                rule["threshold"]
            ):
                ax.axhline(rule["threshold"], ls="--", lw=1, alpha=0.8, label=rule["title"])
        events = direct_event_report(package, {unit: contexts[unit]} if unit in contexts else {})
        for stop in events.stop:
            ax.axvline(stop, color="darkred", alpha=0.6)
        unknown = part.loc[~part.evaluation_eligible]
        if len(unknown):
            ax.scatter(
                unknown.index, unknown.score, s=3, color="grey", label="Исход неизвестен / исключён"
            )
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(unit + " · test и последующая история · балл риска")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        body += _direct_figure_html(fig, folder / (unit + "_risk.png"))
        blocks.append(
            f"""<details class="direct-boiler"><summary style="cursor:pointer;font-size:17px"><b>{escape(unit)} · {escape(model_name)} · ROC AUC {number(ranking["roc_auc"])} · AP {number(ranking["average_precision"])}</b></summary>{body}</details>"""
        )
    blocks.append(
        "<details><summary><b>Дополнительно · "
        + escape(model_name)
        + "</b></summary>"
        + "<details><summary>Validation: пороги и кривая обучения</summary>"
        + diagnostics
        + "</details>"
        + importance_html
        + "</details>"
    )
    summary = direct_report_summary(package, contexts, model_name)
    if len(summary):
        first = [
            "unit",
            "model",
            "decision",
            "threshold",
            "rows",
            "negative",
            "positive",
            "precision",
            "recall",
            "f05",
            "f1",
            "f2",
            "roc_auc",
            "random_roc_auc",
            "average_precision",
            "random_average_precision",
        ]
        summary = summary[
            [c for c in first if c in summary] + [c for c in summary if c not in first]
        ]
    summary.to_csv(folder / "test_summary_by_boiler.csv", index=False, encoding="utf-8-sig")
    if event_tables:
        pd.concat(event_tables, ignore_index=True).to_csv(
            folder / "test_events.csv", index=False, encoding="utf-8-sig"
        )
    importance.to_csv(folder / "feature_importance_nonzero.csv", index=False, encoding="utf-8-sig")
    html = '<div class="direct-risk-report">' + "".join(blocks) + "</div>"
    (folder / "report.html").write_text('<meta charset="utf-8">' + html, encoding="utf-8")
    return (html, summary)


def direct_standard_report(package, contexts, folder, model_name=None):
    from IPython.display import HTML, display

    html, summary = direct_report_html(package, contexts, folder, model_name)
    display(HTML(html))
    return summary
