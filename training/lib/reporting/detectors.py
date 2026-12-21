"""Compact detector reports for single datasets and journal comparisons."""

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from ..alarms.evaluation import hourly_examples
from ..artifacts.detector_results import load_timeline, saved_experiments
from ..events.evaluation import evaluation_events
from ..events.intervals import label_intervals as _intervals
from ..events.journal import ANOMALY, STATE, background_mask, options
from ..models.registry import ModelFactory
from ..preprocessing.datasets import align_contexts, transfer_preparation
from . import detector_reports as BASE
from .html import details, figure_html, read_csv, show_html, table
from .timeline import timeline_figure

CONTRACT = 1


def preparation_report(contexts, issues, cfg):
    """A small source summary, examples and load/state figures; no diagnostic dump."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from ..config import check_preparation_thresholds
    from ..preprocessing.history import healthy

    check_preparation_thresholds(contexts, cfg)
    root = Path(cfg["output"]) / "notebook_report"
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    bodies = []
    policy = options(cfg)
    journal = bool(policy and policy["use_journal"])
    for unit, c in contexts.items():
        frame = c["frame"]
        initial = frame.index < pd.Timestamp(cfg["first_test"])
        normal = healthy(c, cfg["first_test"], cfg)
        rows.append(
            dict(
                unit=unit,
                start=frame.index[0],
                end=frame.index[-1],
                rows=len(frame),
                targets=len(c["targets"]),
                condition_features=len(c["features"].columns),
                operating_hours=int(c["eligible"].sum()),
                normal_before_test=int((initial & normal).sum()),
                run_threshold=c["threshold"],
                annotation="журнал" if journal else "заявки",
            )
        )
        from ..preprocessing.condition_inputs import monitored_conditions

        monitored = (
            monitored_conditions({unit: c}, {"sources": [unit]}, cfg["condition_monitor"])
            if cfg.get("condition_monitor", {}).get("enabled")
            else []
        )
        rows[-1]["monitored_conditions"] = len(monitored)
        if any(
            ModelFactory.classical_kernel(m, v) for m in cfg["models"] for v in cfg["feature_sets"]
        ):
            physical = [
                s for s, r in c["roles"].items() if r in ("load", "condition", "state", "target")
            ]
            complete = c["cleaned"][physical].notna().all(axis=1)
            rows[-1]["complete_normal_before_test"] = int((complete & normal & initial).sum())
        ix = frame.index
        load = c["cleaned"][c["load"]]
        fig, axes = plt.subplots(
            2, 1, figsize=(14, 4), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
        )
        axes[0].plot(ix, load, lw=0.6, label=c["load"])
        axes[0].axhline(c["threshold"], color="red", ls="--", label="Порог работы")
        axes[0].set_title(unit + " · нагрузка и разметка")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.2)
        labels = frame[STATE if journal else "Состояние"]
        colors = {
            "Работа": "#8fd19e",
            "Авария": "#b10026",
            "Аварийный ремонт": "#e15759",
            "Плановый ремонт": "#f2c14e",
            "Резерв": "#b8c6db",
            "Останов": "#4393c3",
            "Резерв/прогрев": "#fddbc7",
            "Пуск/растопка": "#ff7f00",
        }
        handles = {}
        for a, b, state in _intervals(labels, pd.Timedelta(cfg["step"])):
            color = colors.get(state, "#eeeeee")
            axes[1].axvspan(a, b, color=color)
            handles.setdefault(state, Patch(color=color, label=state or "Нет разметки"))
        if journal:
            marked = pd.to_numeric(frame[ANOMALY], errors="coerce").eq(1)
            for a, b, _ in _intervals(
                pd.Series("аномалия", index=ix[marked]), pd.Timedelta(cfg["step"])
            ):
                axes[1].axvspan(a, b, color="#762a83", alpha=0.8)
            if marked.any():
                handles["аномалия"] = Patch(color="#762a83", label="Ж_аномалия = 1")
        axes[1].set_yticks([])
        axes[1].legend(handles=list(handles.values()), fontsize=7, ncol=4)
        fig.tight_layout()
        part = figure_html(fig, root / unit / "preparation.png")
        columns = [
            dict(sensor=s, role=r, missing_fraction=float(c["cleaned"][s].isna().mean()))
            for s, r in c["roles"].items()
            if s in c["cleaned"]
        ]
        part += table("Состав датчиков и доля пропусков", pd.DataFrame(columns))
        part += table("Условия с отдельной оценкой", pd.DataFrame({"sensor": monitored}))
        part += table("Пример подготовленных измерений", c["cleaned"].head(5).reset_index())
        part += table(
            "Имена входных признаков conditions",
            pd.DataFrame({"feature": list(c["features"].columns)}),
        )
        excluded = c.get("comparison_exclusions", [])
        if excluded:
            part += (
                "<p>Нет измерений в начальном периоде; исключены: "
                + escape("; ".join(excluded))
                + ".</p>"
            )
        bodies.append(details(unit + " · данные", part))
    summary = pd.DataFrame(rows)
    summary.to_csv(root / "data_summary.csv", index=False, encoding="utf-8-sig")
    body = table("Данные перед обучением", summary, opened=True)
    if issues:
        body += table("Проблемы источников", pd.DataFrame(issues), opened=True)
    body += "".join(bodies)
    (root / "preparation.html").write_text('<meta charset="utf-8">' + body, encoding="utf-8")
    show_html(body)
    return summary


def render_detector_results(cfg, contexts, report=None):
    return DetectorNotebookReport(cfg, contexts).render(report)


def comparison_preparation(comparison):
    from ..research.journal_comparison import TITLES

    summaries = []
    for branch, cfg in comparison.configs.items():
        show_html("<h3>" + escape(TITLES[branch]) + "</h3>")
        summary = preparation_report(comparison.contexts[branch], [], cfg)
        summaries.append(summary.assign(branch=branch))
    return pd.concat(summaries, ignore_index=True)


def comparison_results(comparison, report=None):
    """Own saved periods per branch; do not refit or silently intersect model hours."""
    from ..research.journal_comparison import TITLES

    summaries = []
    for branch, cfg in comparison.configs.items():
        show_html("<h3>" + escape(TITLES[branch]) + "</h3>")
        result = render_detector_results(cfg, comparison.contexts[branch], report)
        if not result.empty:
            summaries.append(result.assign(branch=branch))
    result = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    if not result.empty:
        comparison.output.mkdir(parents=True, exist_ok=True)
        result.to_csv(
            comparison.output / "comparison_metrics.csv", index=False, encoding="utf-8-sig"
        )
    return result


def comparison_models(comparison):
    from ..research.journal_comparison import TITLES

    summaries = []
    for branch, cfg in comparison.configs.items():
        print(TITLES[branch])
        result = models_report(cfg)
        if not result.empty:
            summaries.append(result.assign(branch=branch))
    return pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()


def saved_model_check(
    model_dir,
    data_path,
    unit,
    *,
    sensor_file,
    period_start=None,
    period_end=None,
    warmup_hours=None,
    require_unseen_unit=False,
    view=None,
    output="saved_model_checks",
):
    """Apply an existing detector and display the same report formerly provided by 03."""
    from ..inference import runner

    metadata = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    flavor = (
        "incremental"
        if metadata.get("core") == "incremental"
        else "legacy"
        if "core" in metadata
        else "actual"
    )
    result = runner.run(
        model_dir,
        data_path,
        unit,
        flavor=flavor,
        sensor_file=sensor_file,
        period_start=period_start,
        period_end=period_end,
        warmup_hours=warmup_hours,
        require_unseen_unit=require_unseen_unit,
        output_dir=output,
    )
    show_html(table("Работа выбранного экспорта", result["summary"], True))
    show_html(table("Все тревоги", result["alarms"]))
    show_html(table("Сопоставление и доступность каналов", result["audit"]))
    selected = view or (
        "mean::instant" if "mean::instant" in result["scores"] else next(iter(result["scores"]))
    )
    show_html(
        figure_html(runner.plot(result, view=selected), result["root"] / "notebook_overview.png")
    )
    print("Результаты:", result["root"])
    return result


def models_report(cfg):
    models = read_csv(Path(cfg["output"]) / "models.csv")
    if models.empty:
        print("Экспортов моделей пока нет. Они сохраняются после успешного месячного обучения.")
        return models
    columns = [c for c in ("unit", "experiment", "model_dir", "directory", "model") if c in models]
    for row in models.drop_duplicates(
        subset=[c for c in ("unit", "experiment") if c in models], keep="last"
    ).itertuples(index=False):
        print(" · ".join((str(getattr(row, col)) for col in columns)))
    print("Графики и метрики:", (Path(cfg["output"]) / "notebook_report").resolve())
    return models


class DetectorNotebookReport:
    """Read saved predictions and render the current compact notebook presentation."""

    def __init__(self, config, contexts):
        self.config = config
        self.contexts = contexts

    def render(self, report=None):
        from ..performance import PerformanceRecorder
        from .performance import performance_report

        root = Path(self.config["output"])
        with PerformanceRecorder(root / "notebook_report").measure(
            "Графики регрессоров", "reporting"
        ):
            result = self._render(report)
        performance_report(root)
        return result

    def _render(self, report=None):
        """Only stored forecasts: own hourly reports, full-period labels and one summary."""
        cfg, contexts = (self.config, self.contexts)
        from ..alarms.scoring import evaluate, view_policy

        root = Path(cfg["output"]) / "notebook_report"
        root.mkdir(parents=True, exist_ok=True)
        opt = {
            **dict(units=None, experiments=None, start=None, end=None, budgets=None),
            **(report or {}),
        }
        requested = opt.get("views") or ["mean::instant", "top5::instant"]
        views = [v for v in requested if v in ("mean::instant", "top5::instant")]
        if not views:
            views = ["mean::instant", "top5::instant"]
        budgets = opt["budgets"] if opt["budgets"] is not None else [cfg["alarm_budget"]]
        budgets = [float(b) for b in budgets]
        policy = options(cfg)
        journal = bool(policy and policy["use_journal"])
        grouped = {}
        rows = []
        alignment = {}
        statuses = read_csv(Path(cfg["output"]) / "status.csv")
        for item in saved_experiments(cfg):
            unit = item["unit"]
            name = item["experiment"]
            spec = item["spec"]
            if opt["units"] is not None and unit not in opt["units"]:
                continue
            if opt["experiments"] is not None and name not in opt["experiments"]:
                continue
            if unit not in contexts:
                continue
            if spec["scenario"] == "local":
                c = contexts[unit]
            else:
                key = json.dumps(spec, sort_keys=True)
                if key not in alignment:
                    members = list(dict.fromkeys(spec["sources"] + spec["recipients"]))
                    alignment[key] = transfer_preparation(
                        align_contexts(contexts, members), spec, cfg
                    )
                c = alignment[key][unit]
            truth = {**c, "events": evaluation_events(c, cfg)}
            index = c["frame"].index
            left = pd.Timestamp(opt["start"] or cfg["first_test"])
            right = pd.Timestamp(opt["end"]) if opt["end"] is not None else index[-1]
            index = index[(index >= left) & (index <= right)]
            if not len(index):
                continue
            left, right = (index[0], index[-1])
            end = right + pd.Timedelta(cfg["step"])
            label = f"{item['method']} · {item['variant']}"
            if spec["horizon"]:
                label += f" · {spec['horizon']} ч"
            if item["scenario"] != "local":
                label += " · " + item["scenario"] + " · " + "+".join(spec["sources"])
            parts = []
            if not statuses.empty and {"experiment", "unit"}.issubset(statuses):
                selected = statuses.loc[statuses.experiment.eq(name) & statuses.unit.eq(unit)]
                if not selected.empty and selected.iloc[-1].status != "complete":
                    row = selected.iloc[-1]
                    reason = row.get("reason", "")
                    reason = "" if pd.isna(reason) else str(reason)
                    parts.append(
                        "<p><b>Статус: "
                        + escape(str(row.status))
                        + "</b>. "
                        + escape(reason)
                        + " Показаны доступные сохранённые месяцы.</p>"
                    )
            directory = Path(item["directory"])
            report_dir = root / name / unit
            report_dir.mkdir(parents=True, exist_ok=True)
            truth["events"].to_csv(
                report_dir / "evaluation_registry.csv", index=False, encoding="utf-8-sig"
            )
            found = False
            for view in views:
                for budget in budgets:
                    d, partial = load_timeline(item, view, budget, cfg, c)
                    if d.empty:
                        continue
                    found = True
                    d = d.reindex(index).copy()
                    d["active"] = d.active.fillna(False).astype(bool)
                    d["notification"] = d.notification.fillna(False).astype(bool)
                    d["eligible"] = c["eligible"].reindex(index).fillna(False)
                    d["load_observed"] = c["cleaned"][c["load"]].reindex(index).notna()
                    d["background_eligible"] = background_mask(c, cfg).reindex(index).fillna(False)
                    alarm_cfg = view_policy(cfg, view)
                    metrics, _ = evaluate(d, truth["events"], alarm_cfg, start=left, end=end)
                    y, score, pred = hourly_examples(d, truth["events"], alarm_cfg, left, end)
                    dest = report_dir / (view.replace(":", "_") + "__" + str(budget))
                    dest.mkdir(parents=True, exist_ok=True)
                    classification, hourly = BASE.classification_html(y, score, pred, dest)
                    rows.append(
                        dict(
                            experiment=name,
                            unit=unit,
                            method=item["method"],
                            variant=item["variant"],
                            horizon=spec["horizon"],
                            scenario=item["scenario"],
                            view=view,
                            budget=budget,
                            start=left,
                            end=right,
                            partial=partial,
                            positive_support=int(y.sum()),
                            negative_support=int(len(y) - y.sum()),
                            **metrics,
                            **hourly,
                        )
                    )
                    plotted = d.copy()
                    valid = d.score.notna() & np.isfinite(d.ratio)
                    plotted["smoothed"] = plotted.smoothed.where(valid)
                    plotted["ratio"] = plotted.ratio.where(valid)
                    fig = timeline_figure(
                        plotted,
                        truth,
                        cfg,
                        "journal" if journal else "old",
                        unit + " · " + label + " · " + view,
                        left,
                        right,
                        budget,
                    )
                    body = figure_html(fig, dest / "timeline.png")
                    body += f"<p>Рассчитано часов: {int(valid.sum())}; перед аварией: {int(y.sum())}; фон: {int(len(y) - y.sum())}.</p>"
                    if metrics["working_unscored_hours"]:
                        body += f"<p>Рабочих часов без конечной оценки: {metrics['working_unscored_hours']:g}; аварий без рассчитанных часов в предаварийном окне: {metrics['unobserved_events']}.</p>"
                    if journal:
                        body += "<p>Журнальные аномалии и ±5 часов исключены из ложных тревог; предаварийный класс не меняется.</p>"
                    body += classification
                    if "aakr_context_distance" in d and view == views[0] and budget == budgets[0]:
                        from .plots import aakr_support_figure

                        body += details(
                            "AAKR · поддержка нормой и ширина ядра",
                            figure_html(aakr_support_figure(d), dest / "aakr_support.png"),
                        )
                    if partial:
                        body = (
                            "<p>Промежуточный результат из сохранённых месячных оценок.</p>" + body
                        )
                    parts.append(
                        details(view + (f" · бюджет {budget}" if len(budgets) > 1 else ""), body)
                    )
                    pd.DataFrame({"label": y, "score": score, "predicted_alarm": pred}).to_parquet(
                        dest / "hourly_evaluation.parquet"
                    )
                    d.to_parquet(dest / "timeline.parquet")
            if not found:
                parts.append(
                    "<p>Сохранённых прогнозов пока нет. Модель ожидает нормальную историю либо расчёт этого эксперимента ещё не завершён.</p>"
                )
            model = directory / "model"
            if model.is_dir():
                parts.append(
                    "<p>Модель для дашборда: <code>" + escape(str(model.resolve())) + "</code></p>"
                )
                from .conditions import model_diagnostics

                model = model_diagnostics(directory)
                if (model / "aakr.json").exists():
                    settings = json.loads((model / "aakr.json").read_text(encoding="utf-8"))
                    parts.append(
                        "<p>AAKR: память "
                        + str(settings["memory_rows"])
                        + " строк; отбор: "
                        + escape(settings["policy"].get("memory_selection", "diverse"))
                        + "; разброс: "
                        + escape(settings.get("spread_mode", "statistical"))
                        + "; h="
                        + str(settings["h"])
                        + "; подбор: "
                        + escape(settings["status"])
                        + ".</p>"
                    )
                    for filename, title in [
                        ("aakr_memory.csv", "AAKR · память по котлам, сезонам и режимам"),
                        ("aakr_bandwidth.csv", "AAKR · подбор ширины ядра на независимом прошлом"),
                    ]:
                        parts.append(table(title, read_csv(model / filename)))
            block = details(label, "".join(parts))
            (report_dir / "report.html").write_text(
                '<meta charset="utf-8">' + block, encoding="utf-8"
            )
            grouped.setdefault(unit, []).append(block)
        for unit, parts in grouped.items():
            show_html(details(unit + " · модели и результаты", "".join(parts)))
        result = pd.DataFrame(rows)
        if result.empty:
            show_html(
                "<p>Нет сохранённых результатов выбранных моделей. Проверьте OUTPUT, выбранные модели и статус обучения.</p>"
            )
            return result
        result.to_csv(root / "all_metrics.csv", index=False, encoding="utf-8-sig")
        columns = [
            "unit",
            "method",
            "variant",
            "horizon",
            "scenario",
            "view",
            "budget",
            "positive_support",
            "events",
            "detected",
            "unobserved_events",
            "recall",
            "precision",
            "average_precision",
            "random_precision",
            "hourly_roc_auc",
            "hourly_precision",
            "hourly_recall",
            "hourly_f1",
            "alarms_per_720h",
        ]
        for col in ("horizon", "scenario", "budget"):
            if result[col].nunique() == 1:
                columns.remove(col)
        show_html(
            table(
                "Итоговые метрики по котлам и моделям",
                result.reindex(columns=columns),
                opened=len(result) <= 30,
            )
        )
        return result
