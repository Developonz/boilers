"""Suite reporting for sensor-window risk classification."""

import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..artifacts.serialization import load_artifact
from ..risk.alarms import direct_alarm_evaluate
from ..risk.experiments import select_validation_variants
from ..risk.metrics import direct_metrics
from .classifier import (
    _direct_figure_html,
    direct_plot_segments,
    direct_report_html,
    direct_table_html,
)


def aggregate_direct_folds(metrics):
    """Sum disjoint test confusions, but never pool scores of different models for AUC/AP."""
    if metrics.empty:
        return pd.DataFrame()
    keys = ["method", "name", "variant", "horizon_hours", "unit", "decision"]
    rows = []
    good = metrics.loc[pd.to_numeric(metrics.rows, errors="coerce").gt(0)]
    for key, g in good.groupby(keys, dropna=False, sort=False):
        row = dict(zip(keys, key))
        row.update(
            folds=g.fold.nunique(),
            rows=int(g.rows.sum()),
            positive=int(g.positive.sum()),
            negative=int(g.negative.sum()),
        )
        tp, fp, fn, tn = (
            float(g[c].sum())
            for c in ("true_positive", "false_positive", "false_negative", "true_negative")
        )
        row.update(
            precision=tp / (tp + fp) if tp + fp else None,
            recall=tp / (tp + fn) if tp + fn else None,
            specificity=tn / (tn + fp) if tn + fp else None,
            predicted_positive_fraction=(tp + fp) / row["rows"],
        )
        for beta, name in ((0.5, "f05"), (1, "f1"), (2, "f2")):
            pos = (
                (1 + beta**2) * tp / ((1 + beta**2) * tp + beta**2 * fn + fp)
                if tp + fp + fn
                else 0.0
            )
            neg = (
                (1 + beta**2) * tn / ((1 + beta**2) * tn + beta**2 * fp + fn)
                if tn + fp + fn
                else 0.0
            )
            row[name] = pos
            row["macro_" + name] = (pos + neg) / 2
        for column in ("roc_auc", "average_precision", "random_average_precision"):
            values = pd.to_numeric(g[column], errors="coerce")
            row[column + "_mean"] = float(values.mean())
            row[column + "_min"] = float(values.min())
            row[column + "_max"] = float(values.max())
        valid_ap = pd.to_numeric(g.average_precision, errors="coerce").notna()
        row["rankable_folds"] = int(valid_ap.sum())
        row["random_average_precision_mean"] = pd.to_numeric(
            g.loc[valid_ap, "random_average_precision"], errors="coerce"
        ).mean()
        row["ap_lift_mean"] = (
            pd.to_numeric(g.loc[valid_ap, "average_precision"], errors="coerce")
            / pd.to_numeric(g.loc[valid_ap, "random_average_precision"], errors="coerce").replace(
                0, np.nan
            )
        ).mean()
        row["event_recall_fold_mean"] = pd.to_numeric(
            g.get("event_recall", pd.Series(dtype=float)), errors="coerce"
        ).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def direct_rolling_alarm_summary(index, contexts, root):
    """Run the notification state once over all disjoint causal fold predictions.

    Thresholds may change at fold boundaries; the persistence/repeat state does
    not restart there. No optimisation is performed on these test predictions.
    """
    rows = []
    complete = index.loc[index.status.eq("complete")]
    for experiment, group in complete.groupby("experiment", sort=False):
        pieces = []
        options = None
        rules = {}
        step = "1h"
        start = None
        end = None
        for record in group.sort_values("validation_end").itertuples():
            folder = Path(record.folder)
            settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
            options = settings["options"]
            step = settings.get("alarm_step", "1h")
            p = pd.read_parquet(folder / "test_predictions.parquet")
            time = pd.DatetimeIndex(p.index.get_level_values("time"))
            if not pd.to_datetime(p.model_available_at).le(time).all():
                raise ValueError("Попытка использовать модель раньше её доступности.")
            for key, rule in (settings.get("thresholds") or {}).items():
                if rule.get("category") == "alarm_policy":
                    p["threshold::" + key] = rule["threshold"]
                    rules[key] = rule
            pieces.append(p)
            a = pd.Timestamp(record.validation_end)
            b = pd.Timestamp(record.test_end)
            start = a if start is None else min(start, a)
            end = b if end is None else max(end, b)
        if not pieces:
            continue
        predictions = pd.concat(pieces).sort_index()
        if predictions.index.has_duplicates:
            raise ValueError("Тестовые периоды пересеклись: " + experiment)
        for key in rules:
            for unit in predictions.index.get_level_values("unit").unique():
                p = predictions.loc[predictions.index.get_level_values("unit") == unit]
                metric, _, events = direct_alarm_evaluate(
                    p,
                    {unit: contexts[unit]} if unit in contexts else {},
                    options,
                    p["threshold::" + key],
                    step=step,
                    start=start,
                    end=end,
                )
                first = group.iloc[0]
                rows.append(
                    dict(
                        method=first.method,
                        name=first["name"],
                        variant=first.variant,
                        horizon_hours=first.horizon_hours,
                        unit=unit,
                        decision=key,
                        **{"rolling_" + k: v for k, v in metric.items()},
                    )
                )
        del predictions, pieces
        gc.collect()
    result = pd.DataFrame(rows)
    result.to_csv(Path(root) / "rolling_alarm_metrics.csv", index=False, encoding="utf-8-sig")
    return result


def render_direct_suite(index, contexts, root, report_folds="none"):
    from ..performance import PerformanceRecorder
    from .performance import performance_report

    with PerformanceRecorder(Path(root) / "notebook_report").measure(
        "Графики результатов", "reporting"
    ):
        result = _render_direct_suite(index, contexts, root, report_folds)
    performance_report(root)
    return result


def _render_direct_suite(index, contexts, root, report_folds="none"):
    """Read/render one saved model at a time; no training, no PACKAGES collection."""
    from IPython.display import HTML, display

    index = index.copy()
    root = Path(root)
    if "folder" in index:
        for i, row in index.iterrows():
            if Path(str(row.folder)).exists():
                continue
            for sub in ("experiments_v2", "experiments"):
                candidate = root / sub / str(row.experiment) / str(row.fold)
                if candidate.exists():
                    index.loc[i, "folder"] = str(candidate)
                    break
    good = index.loc[index.status.eq("complete")].copy() if "status" in index else pd.DataFrame()
    deployment_path = root / "deployment_models.csv"
    if deployment_path.is_file():
        try:
            deployment = pd.read_csv(deployment_path)
        except pd.errors.EmptyDataError:
            deployment = pd.DataFrame()
        if "status" in deployment and deployment.status.eq("deployment_only").any():
            display(
                HTML(
                    direct_table_html(
                        "Модели для дашборда без независимого теста · порог 0.5",
                        deployment.loc[deployment.status.eq("deployment_only")],
                        opened=True,
                    )
                )
            )
    if good.empty:
        display(
            HTML(
                direct_table_html(
                    "Нет независимых тестовых результатов: причины пропуска проверок",
                    index,
                    opened=True,
                )
            )
        )
        return (pd.DataFrame(), pd.DataFrame())
    choices = select_validation_variants(index, root)
    automatic = pd.DataFrame()
    if len(choices):
        automatic = choices.copy()
        automatic["source_variant"] = automatic.variant
        automatic["variant"] = "AUTO"
        automatic["experiment"] = automatic.apply(
            lambda r: f"{r.method}__{r['name']}__AUTO__{r.horizon_hours}h", axis=1
        )
        display(
            HTML(
                "<p><b>AUTO:</b> набор признаков выбирается до очередного теста по AP на одинаковой прошлой validation. При равенстве предпочтение более простому набору: numeric, numeric_states, full. Тест в выборе не участвует.</p>"
                + direct_table_html(
                    "Какие признаки выбирались по прошлому",
                    choices.drop(columns=["validation_index_hash"], errors="ignore"),
                )
            )
        )
    overall = []
    all_records = pd.concat([automatic, good], ignore_index=True) if len(automatic) else good
    for experiment, group in all_records.groupby("experiment", sort=False):
        html, summary = combined_direct_report(
            group, contexts, root / "overall_reports" / experiment
        )
        display(HTML(html))
        overall.append(summary)
    detail = good
    if report_folds in ("none", None, False):
        detail = good.iloc[:0]
    elif report_folds == "latest":
        detail = good.sort_values("test_end").groupby("experiment", sort=False).tail(1)
    elif report_folds != "all":
        if not isinstance(report_folds, (list, tuple)):
            raise ValueError("REPORT_FOLDS: latest, all или список fold_01...")
        detail = good.loc[good.fold.isin(report_folds)]
    for row in detail.itertuples():
        folder = Path(row.folder)
        package = load_artifact(folder / "classifier.joblib")
        detail = package.get("experiment", {})
        units = detail.get("units", list(contexts))
        title = f"{row.method} · {row.name} · {row.variant} · {row.horizon_hours} ч · {row.fold}"
        from html import escape

        html, _ = direct_report_html(
            package, {u: contexts[u] for u in units if u in contexts}, folder, title
        )
        display(
            HTML(
                "<details><summary><b>Диагностика отдельной версии: "
                + escape(title)
                + "</b></summary>"
                + html
                + "</details>"
            )
        )
        del package, html
        gc.collect()
    target = Path(root) / "fold_metrics.csv"
    metrics = pd.read_csv(target) if target.exists() else pd.DataFrame()
    aggregate = pd.concat(overall, ignore_index=True) if overall else pd.DataFrame()
    aggregate.to_csv(Path(root) / "comparison_rolling.csv", index=False, encoding="utf-8-sig")
    columns = [
        c
        for c in (
            "unit",
            "method",
            "name",
            "variant",
            "horizon_hours",
            "decision",
            "rows",
            "precision",
            "recall",
            "f1",
            "macro_f1",
            "roc_auc_mean",
            "roc_auc_min",
            "roc_auc_max",
            "average_precision_mean",
            "random_average_precision_mean",
            "rolling_events",
            "rolling_detected_events",
            "rolling_false_notifications",
            "rolling_false_alarms_per_720h",
            "rolling_background_alarm_fraction",
            "excluded_threshold_rows",
        )
        if c in aggregate
    ]
    display(
        HTML(
            "<h3>Качество моделей за всю последовательную тестовую историю</h3>"
            + direct_table_html(
                f"Сводные метрики по котлам ({len(aggregate)} строк)",
                aggregate[columns],
                opened=len(aggregate) <= 50,
            )
            + direct_table_html(
                "Все показатели модели, включая поддержку и матрицы ошибок", aggregate
            )
        )
    )
    display(HTML(direct_table_html("Все отдельные периоды (в том числе macro и эпизоды)", metrics)))
    audit_cols = [
        c
        for c in (
            "method",
            "name",
            "variant",
            "horizon_hours",
            "fold",
            "train_end",
            "validation_end",
            "test_end",
            "validation_days_actual",
            "train_rows",
            "train_events",
            "validation_rows",
            "validation_positive",
            "validation_negative",
            "validation_events",
            "test_rows",
            "test_events",
            "test_status",
            "split_status",
            "status",
            "reason",
        )
        if c in index
    ]
    display(
        HTML(
            direct_table_html(
                "Диагностика выборок: часы, аварии и причины пропусков", index[audit_cols]
            )
        )
    )
    display(HTML(direct_table_html("Статусы всех запусков: причины пропусков", index)))
    return (aggregate, metrics)


def combined_direct_report(records, contexts, folder):
    """Standard reports on the continuous held-out history; no averaged confusions."""
    from html import escape

    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, classification_report

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pieces = []
    rules = {}
    version_rows = []
    importance = []
    ranking = []
    for row in records.sort_values("validation_end").itertuples():
        source = Path(row.folder)
        settings = json.loads((source / "settings.json").read_text(encoding="utf-8"))
        p = pd.read_parquet(source / "test_predictions.parquet")
        times = p.index.get_level_values("time")
        if not pd.to_datetime(p.model_available_at).le(times).all():
            raise ValueError("Модель применена до доступности")
        p["version"] = str(row.fold)
        p["baseline_prevalence"] = settings.get("train_prevalence", np.nan)
        for key, rule in (settings.get("thresholds") or {}).items():
            threshold = rule.get("threshold")
            threshold = float(threshold) if threshold is not None else np.inf
            available = rule.get("available", True) and (
                not any(
                    (
                        s in rule.get("status", "")
                        for s in ("fallback", "not_evaluable", "threshold_unavailable")
                    )
                )
            )
            p["threshold::" + key] = threshold if available else np.inf
            rules[key] = rule
        for unit in p.index.get_level_values("unit").unique():
            tested = p.xs(unit, level="unit").loc[lambda d: d.evaluation_eligible & d.label.notna()]
            values = direct_metrics(tested.label, tested.score, 0.5)
            ranking.append(dict(unit=unit, version=row.fold, **values))
        pieces.append(p)
        stats = pd.read_csv(source / "split_summary.csv")
        stats["version"] = row.fold
        stats["selected_variant"] = getattr(row, "source_variant", row.variant)
        version_rows.append(stats)
        imp = source / "feature_importance.csv"
        if imp.exists():
            importance.append(pd.read_csv(imp))
    if not pieces:
        return ("<p>Нет сохранённых тестовых оценок.</p>", pd.DataFrame())
    p = pd.concat(pieces).sort_index()
    if p.index.has_duplicates:
        raise ValueError("Тестовые часы пересекаются: " + str(folder))
    first = records.iloc[0]
    options = settings["options"]
    step = settings.get("alarm_step", "1h")
    start = pd.Timestamp(records.validation_end.min())
    end = pd.Timestamp(records.test_end.max())
    rank = pd.DataFrame(ranking)
    summaries = []
    blocks = []
    title = f"{first.method} · {first['name']} · {first.variant} · {first.horizon_hours} ч"
    num = lambda v: "—" if v is None or pd.isna(v) or (not np.isfinite(v)) else f"{v:.3f}"
    extra = {
        "both_classes": "Дополнительные пороги: оба класса (macro)",
        "alarm_policy": "Подтверждённые тревоги и бюджет фона",
    }
    for unit in p.index.get_level_values("unit").unique():
        local = p.loc[p.index.get_level_values("unit") == unit].copy()
        d = local.xs(unit, level="unit")
        known = d.evaluation_eligible.eq(True) & d.label.notna() & d.score.notna()
        y_all = d.loc[known, "label"].astype(int)
        rr = rank.loc[rank.unit.eq(unit)].copy()
        valid_rank = rr.roc_auc.notna() if "roc_auc" in rr else pd.Series(False, index=rr.index)
        ranks = dict(
            roc_auc_mean=rr.loc[valid_rank, "roc_auc"].mean() if valid_rank.any() else np.nan,
            roc_auc_min=rr.loc[valid_rank, "roc_auc"].min() if valid_rank.any() else np.nan,
            roc_auc_max=rr.loc[valid_rank, "roc_auc"].max() if valid_rank.any() else np.nan,
            average_precision_mean=rr.loc[valid_rank, "average_precision"].mean()
            if valid_rank.any()
            else np.nan,
            random_average_precision_mean=rr.loc[valid_rank, "random_average_precision"].mean()
            if valid_rank.any()
            else np.nan,
            rankable_versions=int(valid_rank.sum()),
            versions=len(rr),
        )
        body = f"<p><b>Вся независимая тестовая история:</b> {start} → {end}; известных часов {len(y_all)}, "
        body += f"положительных {int(y_all.sum())}, фоновых {int(y_all.eq(0).sum())}. Версий модели: {len(rr)}.</p>"
        support = pd.concat(version_rows, ignore_index=True)
        for partition, label in (("train", "Обучение"), ("validation", "Подбор")):
            g = support.loc[support.partition.eq(partition)]
            body += f"<p>{label}: {int(g.rows.min())}–{int(g.rows.max())} строк, "
            body += f"{int(g.positive_events.min())}–{int(g.positive_events.max())} независимых аварий на версию "
            "(для всей модели/группы). Точные даты и состав скрыты в диагностике.</p>"
        body += f"<p><b>ROC AUC:</b> среднее {num(ranks['roc_auc_mean'])}; диапазон {num(ranks['roc_auc_min'])}–{num(ranks['roc_auc_max'])}; случайно 0.5.<br>"
        body += f"<b>Average Precision:</b> среднее {num(ranks['average_precision_mean'])}; случайный AP на тех же периодах {num(ranks['random_average_precision_mean'])}. "
        body += "Баллы разных версий не объединены для AUC/AP; отчёты ниже объединяют реальные ошибки.</p>"
        if not len(y_all):
            body += "<p>Нет часов с известным исходом; обученная модель пока не оценена.</p>"
        category_open = None
        for key, rule in rules.items():
            category = rule.get("category", "positive_class")
            if category_open and category_open != category:
                body += "</details>"
                category_open = None
            if category in extra and category_open != category:
                body += "<details><summary><b>" + extra[category] + "</b></summary>"
                category_open = category
            threshold = d.get("threshold::" + key, pd.Series(np.inf, index=d.index))
            available = np.isfinite(threshold)
            take = known & available
            event_metrics = {}
            events = pd.DataFrame()
            if category == "alarm_policy":
                event_metrics, stream, events = direct_alarm_evaluate(
                    local,
                    {unit: contexts[unit]} if unit in contexts else {},
                    options,
                    local["threshold::" + key],
                    step,
                    start=start,
                    end=end,
                )
                pred = stream.xs(unit, level="unit").alarm_active.reindex(d.index)
            else:
                pred = d.score.ge(threshold)
            y = y_all.reindex(d.index[take])
            selected_pred = pred.loc[take]
            body += "<h4>" + escape(rule["title"]) + "</h4>"
            if not len(y):
                body += "<p>Нет пригодного порога на оцениваемых часах. Подстановка 0.5 не выполнялась.</p>"
                summaries.append(
                    dict(
                        method=first.method,
                        name=first["name"],
                        variant=first.variant,
                        horizon_hours=first.horizon_hours,
                        unit=unit,
                        decision=key,
                        rows=0,
                        excluded_threshold_rows=int(known.sum()),
                        threshold_status="unavailable",
                        **ranks,
                    )
                )
                continue
            metric = direct_metrics(y, d.loc[take, "score"], 0.5, selected_pred)
            metric.pop("roc_auc", None)
            metric.pop("average_precision", None)
            metric.pop("threshold", None)
            metric.update(excluded_threshold_rows=int((known & ~available).sum()))
            report = classification_report(
                y,
                selected_pred,
                labels=[0, 1],
                target_names=["Фон", "Перед аварией"],
                digits=3,
                zero_division=0,
            )
            fig, ax = plt.subplots(figsize=(4.5, 3.7))
            ConfusionMatrixDisplay.from_predictions(
                y,
                selected_pred,
                labels=[0, 1],
                display_labels=["Фон", "Перед аварией"],
                ax=ax,
                colorbar=False,
            )
            ax.set_title("Вся тестовая история")
            fig.tight_layout()
            body += (
                '<div style="display:flex;gap:18px;flex-wrap:wrap;align-items:center"><pre>'
                + escape(report)
                + "</pre>"
            )
            body += (
                _direct_figure_html(fig, folder / (unit + "__" + key + "_confusion.png")) + "</div>"
            )
            body += (
                "<p>У каждой версии свой порог из прошлого; исключено часов без пригодного порога: "
                + str(metric["excluded_threshold_rows"])
                + ".</p>"
            )
            if event_metrics:
                body += f"<p><b>Уведомления за всю историю:</b> обнаружено {event_metrics['detected_events']}/{event_metrics['events']}; "
                body += f"ложных {event_metrics['false_notifications']}; на 720 ч фона {num(event_metrics['false_alarms_per_720h'])}; "
                body += f"доля фона в тревоге {num(event_metrics['background_alarm_fraction'])}; без оценок {event_metrics['unscored_events']} аварий.</p>"
                body += direct_table_html("Все аварии и обнаружение", events)
            summaries.append(
                dict(
                    method=first.method,
                    name=first["name"],
                    variant=first.variant,
                    horizon_hours=first.horizon_hours,
                    unit=unit,
                    decision=key,
                    **metric,
                    **ranks,
                    **{"rolling_" + k: v for k, v in event_metrics.items()},
                )
            )
        if category_open:
            body += "</details>"
        seed = int(hashlib.sha256(str(unit).encode()).hexdigest()[:8], 16)
        baselines = {
            "always_alarm": np.ones(len(y_all)),
            "random_uniform_guess": np.random.default_rng(seed).random(len(y_all)),
            "constant_train_prevalence": d.loc[known, "baseline_prevalence"].to_numpy(),
        }
        for key, values in baselines.items():
            if not np.isfinite(values).all():
                continue
            metric = direct_metrics(y_all, values, 0.5)
            metric.pop("roc_auc", None)
            metric.pop("average_precision", None)
            summaries.append(
                dict(
                    method=first.method,
                    name=first["name"],
                    variant=first.variant,
                    horizon_hours=first.horizon_hours,
                    unit=unit,
                    decision=key,
                    **metric,
                )
            )
        fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
        direct_plot_segments(axes[0], d.index, d.score, step, lw=0.7, label="Балл риска")
        for key in ("default_05", "best_f2"):
            col = "threshold::" + key
            if col in d:
                direct_plot_segments(
                    axes[0],
                    d.index,
                    d[col].where(np.isfinite(d[col])),
                    step,
                    lw=0.9,
                    ls="--",
                    label=key,
                )
        axes[0].set_ylim(-0.02, 1.02)
        axes[0].set_ylabel("Балл")
        axes[0].legend(fontsize=8)
        if "threshold::alarm_budget_recall" in d:
            _, stream, events = direct_alarm_evaluate(
                local,
                {unit: contexts[unit]} if unit in contexts else {},
                options,
                local["threshold::alarm_budget_recall"],
                step,
                start=start,
                end=end,
            )
            state = stream.xs(unit, level="unit").alarm_active.astype(float)
            direct_plot_segments(
                axes[1], state.index, state, step, lw=0.8, label="Подтверждённая тревога"
            )
            for event in events.itertuples():
                for ax in axes:
                    ax.axvline(event.stop, color="red", alpha=0.4)
        axes[1].set_ylabel("Тревога")
        axes[0].set_title(unit + " · " + title + " · вся тестовая история")
        for ax in axes:
            ax.grid(alpha=0.2)
        fig.tight_layout()
        body += _direct_figure_html(fig, folder / (unit + "_whole_history.png"))
        blocks.append(
            '<details class="direct-boiler"><summary><b>'
            + escape(unit + " · " + title)
            + "</b></summary>"
            + body
            + "</details>"
        )
    diagnostics = direct_table_html(
        "Диагностика отдельных версий: состав выборок", pd.concat(version_rows, ignore_index=True)
    )
    if importance:
        imp = pd.concat(importance).groupby("feature", as_index=False).importance.sum()
        imp["importance"] = imp.importance / len(importance)
        imp = imp.loc[imp.importance.ne(0)].sort_values("importance", ascending=False)
        diagnostics += direct_table_html(
            "Ненулевая важность: среднее по версиям, отсутствие признака считается нулём", imp
        )
        if len(imp):
            top = imp.head(25).iloc[::-1]
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.barh(top.feature, top.importance)
            ax.set_title("Важность входов: среднее по версиям")
            fig.tight_layout()
            diagnostics += (
                "<details><summary>График важности входов</summary>"
                + _direct_figure_html(fig, folder / "importance.png")
                + "</details>"
            )
    html = (
        "<details><summary><b>"
        + escape(title + " · общий результат")
        + "</b></summary>"
        + "".join(blocks)
        + diagnostics
        + "</details>"
    )
    result = pd.DataFrame(summaries)
    result.to_csv(folder / "overall_metrics.csv", index=False, encoding="utf-8-sig")
    (folder / "report.html").write_text('<meta charset="utf-8">' + html, encoding="utf-8")
    return (html, result)
