"""Small paired experiment using the existing detector lifecycle, without classifiers."""

import json
from copy import deepcopy
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load
from ..events.evaluation import evaluation_events
from ..events.journal import anomalies, anomaly_window, training_masks
from ..models import RelatedKernelModel
from ..preprocessing.catalog import load_sources
from ..preprocessing.datasets import dataset
from ..preprocessing.history import healthy
from ..reporting.timeline import timeline_figure
from ..training.partitioning import partition_history
from ..training.pipeline import run

TITLES = {"old": "Старая разметка", "journal": "Старая разметка + журнал"}


def prepare_pair(
    base_cfg,
    old_root="opc_wide",
    new_root="opc_wide_new",
    output="runs/aakr_journal_2025",
    variant="related",
    start="2025-07-01",
    first_test="2025-10-01",
    stop=None,
    old_paths=None,
    new_paths=None,
    allow_small_samples=True,
    minimum_history_months=1,
    threshold_methods=("global",),
):
    from ..models.registry import ModelFactory

    if not ModelFactory.supports("AAKR", variant):
        raise ValueError("Unsupported AAKR input variant: " + str(variant))
    if pd.Timestamp(first_test) != pd.Timestamp(first_test).to_period("M").to_timestamp():
        raise ValueError("first_test must be the first day of a month")
    pair = {"configs": {}, "contexts": {}, "output": str(output)}
    audits = []
    for branch, root, paths in [("old", old_root, old_paths), ("journal", new_root, new_paths)]:
        cfg = deepcopy(base_cfg)
        cfg["threshold_policy"] = {**cfg["threshold_policy"], "methods": list(threshold_methods)}
        cfg.update(
            models=["AAKR"],
            feature_sets=[variant],
            scenarios=["local"],
            data_root=str(root),
            data_paths=paths or {},
            output=str(Path(output) / branch),
            first_test=str(first_test),
            journal_comparison=dict(
                start=str(start),
                stop=str(stop) if stop is not None else None,
                use_journal=branch == "journal",
                anomaly_buffer_hours=5.0,
                drop_empty_initial=True,
                allow_small_samples=allow_small_samples,
                minimum_history_months=minimum_history_months,
            ),
        )
        if allow_small_samples:
            cfg.update(min_train_rows=1, calibration_rows=1, min_sensor_rows=1, validate_rows=1)
        cfg["history_policy"] = {**cfg["history_policy"], "bootstrap": False}
        cfg = load(overrides=cfg)
        contexts, issues = load_sources(cfg, strict=False)
        if issues:
            raise ValueError(TITLES[branch] + ": " + json.dumps(issues, ensure_ascii=False))
        pair["configs"][branch], pair["contexts"][branch] = (cfg, contexts)
        for unit, c in contexts.items():
            if not c["targets"]:
                raise ValueError(unit + ": no observed targets in the initial training period")
            cutoff = pd.Timestamp(first_test)
            initial = c["frame"].index < cutoff
            normal = healthy(c, cutoff, cfg)
            f, y = dataset(c, variant, 0, cfg, method="AAKR")
            mask = normal & y.notna().mean(axis=1).ge(cfg["minimum_coverage"])
            complete = (
                RelatedKernelModel.complete_vectors(f, y)
                if variant == "related"
                else pd.Series(True, index=f.index)
            )
            selected = mask & complete
            pooled = f.loc[selected].copy()
            pooled.index = pd.MultiIndex.from_arrays(
                [pooled.index, [unit] * len(pooled)], names=["time", "unit"]
            )
            *_, partition = partition_history(pooled, cfg)
            first_normal = f.index[selected].min() if selected.any() else pd.NaT
            earliest = (
                first_normal + pd.DateOffset(months=minimum_history_months)
                if pd.notna(first_normal)
                else pd.NaT
            )
            work, guarded = training_masks(c["frame"], cfg, cutoff)
            audits.append(
                dict(
                    branch=branch,
                    unit=unit,
                    start=c["frame"].index[0],
                    end=c["frame"].index[-1],
                    first_test=cutoff,
                    features=len(f.columns),
                    targets=len(y.columns),
                    initial_hours=int(initial.sum()),
                    journal_work_hours=int((initial & work).sum()) if branch == "journal" else None,
                    anomaly_buffer_hours=int((initial & guarded).sum())
                    if branch == "journal"
                    else 0,
                    normal_hours=int((initial & normal).sum()),
                    excluded_incomplete_vectors=int((mask & ~complete).sum()),
                    train=partition["train"],
                    calibration=partition["calibration"],
                    first_normal_at=first_normal,
                    earliest_test_at=earliest,
                    ready=partition["train"] >= cfg["min_train_rows"]
                    and partition["calibration"] >= cfg["calibration_rows"]
                    and (not allow_small_samples or (pd.notna(earliest) and cutoff >= earliest)),
                    excluded_empty_sensors="; ".join(c.get("comparison_exclusions", [])),
                )
            )
    assert_comparable(pair["contexts"])
    pair["audit"] = pd.DataFrame(audits)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    pair["audit"].to_csv(folder / "preparation.csv", index=False, encoding="utf-8-sig")
    for branch, cfg in pair["configs"].items():
        path = folder / (branch + "_config.json")
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    return pair


def assert_comparable(contexts):
    """Only journal annotations may differ; inputs and operating history must agree."""
    if set(contexts["old"]) != set(contexts["journal"]):
        raise ValueError("Состав котлов различается между старым датасетом и журналом")
    for unit, old in contexts["old"].items():
        new = contexts["journal"][unit]
        if old["roles"] != new["roles"]:
            raise ValueError(
                unit + ": sensor schemas differ between datasets. Check initial missing channels."
            )
        columns = list(old["roles"]) + ["Состояние"]
        try:
            pd.testing.assert_frame_equal(
                old["frame"][columns],
                new["frame"][columns],
                check_dtype=False,
                check_categorical=False,
                check_exact=True,
            )
        except AssertionError as exc:
            raise ValueError(
                unit
                + ": timestamps, physical measurements or old repair labels differ. This experiment must change journal annotations only. Choose a common stop if source dates differ.\n"
                + str(exc)[:1200]
            ) from exc
        if not old["eligible"].equals(new["eligible"]):
            raise ValueError(
                unit + ": operating masks differ; a fair paired comparison is unavailable"
            )
        if not old["features"].equals(new["features"]):
            raise ValueError(unit + ": predictor features differ between datasets")


def run_pair(pair):
    """Each branch can resume its own monthly checkpoints after interruption."""
    failed = pair["audit"].loc[~pair["audit"].ready]
    if not failed.empty:
        print(
            "Эти модели пока ждут нормальную историю; следующие месяцы будут проверены автоматически:\n"
            + failed[
                ["branch", "unit", "train", "calibration", "first_normal_at", "earliest_test_at"]
            ].to_string(index=False)
        )
    results = pair.setdefault("results", {})
    for branch in TITLES:
        print(TITLES[branch] + " — AAKR; проверка с " + pair["configs"][branch]["first_test"])
        results[branch] = run(
            pair["configs"][branch], contexts=pair["contexts"][branch], train_classifiers=False
        )
        status = results[branch].get("status", pd.DataFrame())
        if not status.empty:
            from IPython.display import display

            display(status)
    return results


def _views(cfg, base_views, methods=("global",)):
    from ..alarms.thresholds import view_name

    return [view_name(base, method) for base in base_views for method in methods]


def common_timelines(old, new, start, stop=None, index=None):
    """Keep the causal notice streams intact; never generate notices at mask edges."""
    index = (
        old.index.intersection(new.index).sort_values() if index is None else index.sort_values()
    )
    index = index[index >= pd.Timestamp(start)]
    if stop is not None:
        index = index[index < pd.Timestamp(stop)]
    old, new = (old.reindex(index).copy(), new.reindex(index).copy())
    valid = old.score.notna() & new.score.notna() & np.isfinite(old.ratio) & np.isfinite(new.ratio)
    old.loc[~valid, "score"] = np.nan
    new.loc[~valid, "score"] = np.nan
    return (old, new, valid)


def pre_event_hours(context, events, cfg, timeline, common_valid, view, branch, physical_cache):
    """Show every exclusion between an annotated window and report support."""
    index = timeline.index
    own = timeline.score.notna() & np.isfinite(timeline.ratio)
    key = id(context)
    if key not in physical_cache:
        f, y = dataset(context, cfg["feature_sets"][0], 0, cfg, method="AAKR")
        physical_cache[key] = (
            RelatedKernelModel.complete_vectors(f, y)
            if cfg["feature_sets"][0] == "related"
            else context["cleaned"][context["targets"]].notna().any(axis=1)
        )
    complete = physical_cache[key].reindex(index).fillna(False)
    work = context["eligible"].reindex(index).fillna(False)
    rows = []
    for e in events.itertuples():
        if e.type != "Авария" or pd.isna(e.stop):
            continue
        left = e.stop - pd.Timedelta(days=cfg["pre_window_days"])
        right = e.stop - pd.Timedelta(hours=cfg["min_lead_hours"])
        window = (index >= left) & (index < right)
        total = int(window.sum())
        available = int((window & own).sum())
        common = int((window & common_valid).sum())
        cause = (
            "Окно вне периода проверки"
            if not total
            else "Нет рабочего режима по нагрузке"
            if not (window & work).any()
            else "Нет полных векторов датчиков"
            if cfg["feature_sets"][0] == "related" and (not (window & work & complete).any())
            else "Нет конечного прогноза/порога; см. помесячную диагностику"
            if not available
            else "В собственном отчёте есть; другая модель исключает из общего сравнения"
            if available and (not common)
            else "Включено в отчёт"
        )
        rows.append(
            dict(
                unit=context["unit"],
                branch=branch,
                view=view,
                event_id=e.event_id,
                event_time=e.stop,
                source=e.source,
                anchor_source=e.anchor_source,
                window_start=left,
                window_end_exclusive=right,
                period_hours=total,
                operating_hours=int((window & work).sum()),
                complete_operating_vectors=int((window & work & complete).sum()),
                own_report_hours=available,
                common_report_hours=common,
                excluded_by_other_model=available - common,
                cause=cause,
            )
        )
    return pd.DataFrame(rows)


def monthly_coverage(context, cfg, original, view, branch, updates, stop=None, physical_cache=None):
    """Explain missing scores without loading or predicting a model."""
    index = context["frame"].index
    index = index[index >= pd.Timestamp(cfg["first_test"])]
    if stop is not None:
        index = index[index < pd.Timestamp(stop)]
    physical_cache = {} if physical_cache is None else physical_cache
    key = id(context)
    if key not in physical_cache:
        if cfg["feature_sets"][0] == "related":
            f, y = dataset(context, "related", 0, cfg, method="AAKR")
            complete = RelatedKernelModel.complete_vectors(f, y)
        else:
            complete = context["cleaned"][context["targets"]].notna().any(axis=1)
        physical_cache[key] = complete
    complete = physical_cache[key]
    data = original.reindex(index)
    scored = data.score.notna() & np.isfinite(data.ratio)
    flags = pd.DataFrame(
        dict(
            source_hours=True,
            operating_hours=context["eligible"].reindex(index),
            complete_operating_vectors=(complete & context["eligible"]).reindex(index),
            scored_hours=scored,
            working_without_score=context["eligible"].reindex(index) & ~scored,
        ),
        index=index,
    )
    result = flags.resample("MS").sum().reset_index(names="month")
    result["branch"] = branch
    result["unit"] = context["unit"]
    result["view"] = view
    result["missing_channels"] = ""
    if cfg["feature_sets"][0] == "related":
        required = [
            c for c, r in context["roles"].items() if r in ("load", "condition", "state", "target")
        ]
        for position, row in result.loc[
            result.complete_operating_vectors.lt(result.operating_hours)
        ].iterrows():
            month = row["month"]
            right = month + pd.offsets.MonthBegin(1)
            missing_key = (key, month, "missing_channels")
            if missing_key not in physical_cache:
                take = (
                    (context["frame"].index >= month)
                    & (context["frame"].index < right)
                    & context["eligible"]
                )
                counts = (
                    context["cleaned"].loc[take, required].isna().sum().sort_values(ascending=False)
                )
                physical_cache[missing_key] = "; ".join(
                    (f"{c}: {int(n)}" for c, n in counts[counts.gt(0)].head(8).items())
                )
            result.loc[position, "missing_channels"] = physical_cache[missing_key]
    if updates:
        audit = pd.DataFrame(updates)
        if "cutoff" in audit:
            audit["month"] = pd.to_datetime(audit.cutoff)
            cols = [
                c
                for c in [
                    "month",
                    "status",
                    "update_unavailable_reason",
                    "retracted_normal_rows",
                    "new_rows",
                    "model_fitted_at",
                    "restored",
                ]
                if c in audit
            ]
            result = result.merge(
                audit[cols].drop_duplicates("month", keep="last"), on="month", how="left"
            )
    return result


def render_results(pair, base_views=("mean::instant", "top5::instant"), budget=None, stop=None):
    """Read saved timelines only; works after interrupting run_pair, without RESULT."""
    from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

    from ..alarms.scoring import evaluate
    from ..reporting import detector_reports as DR

    cfg = pair["configs"]["old"]
    budget = float(cfg["alarm_budget"] if budget is None else budget)
    if budget not in cfg["alarm_budgets"]:
        raise ValueError("Budget not saved in this run: " + str(budget))
    root = Path(pair["output"]) / "comparison"
    root.mkdir(parents=True, exist_ok=True)
    items = {b: {x["unit"]: x for x in DR.saved_experiments(pair["configs"][b])} for b in TITLES}
    rows, own_rows, all_events, coverage, window_audits, registries = ([], [], [], [], [], [])
    physical_cache = {}
    for unit in pair["contexts"]["old"]:
        truth = pair["contexts"]["journal"][unit]
        truth = {**truth, "events": evaluation_events(truth, cfg)}
        registries.append(truth["events"].assign(unit=unit))
        marked = anomalies(truth["frame"])
        neutral = anomaly_window(
            truth["frame"], pair["configs"]["journal"]["journal_comparison"]["anomaly_buffer_hours"]
        )
        update_rows = {}
        for branch in TITLES:
            item = items[branch].get(unit)
            path = Path(item["directory"]).parent / "updates.json" if item else None
            update_rows[branch] = (
                json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else []
            )
        bodies = []
        for view in _views(cfg, base_views):
            data = {}
            provisional = {}
            for branch in TITLES:
                item = items[branch].get(unit)
                if item is not None:
                    d, temporary = DR.load_timeline(
                        item, view, budget, pair["configs"][branch], pair["contexts"][branch][unit]
                    )
                    if not d.empty:
                        data[branch], provisional[branch] = (d, temporary)
                        coverage.append(
                            monthly_coverage(
                                pair["contexts"][branch][unit],
                                pair["configs"][branch],
                                d,
                                view,
                                branch,
                                update_rows[branch],
                                stop,
                                physical_cache,
                            )
                        )
            if len(data) != 2:
                bodies.append(
                    "<p>"
                    + escape(view)
                    + ": для парного сравнения пока нет сохранённых результатов обеих моделей.</p>"
                )
                if not data:
                    continue
                for branch in TITLES:
                    if branch not in data:
                        data[branch] = pd.DataFrame(
                            dict(
                                score=np.nan,
                                smoothed=np.nan,
                                ratio=np.nan,
                                threshold=np.nan,
                                active=False,
                                notification=False,
                            ),
                            index=truth["frame"].index,
                        )
                        provisional[branch] = True
            old, new, valid = common_timelines(
                data["old"], data["journal"], cfg["first_test"], stop, index=truth["frame"].index
            )
            if not len(valid):
                continue
            left, right = valid.index[[0, -1]]
            end = right + pd.Timedelta(cfg["step"])
            plots = []
            for branch, d in [("old", old), ("journal", new)]:
                raw_background = truth["frame"]["Состояние"].reindex(d.index).eq("Работа")
                journal_anomaly = marked.reindex(d.index).fillna(False)
                journal_neutral = (
                    neutral.reindex(d.index).fillna(False)
                    if branch == "journal"
                    else pd.Series(False, index=d.index)
                )
                d["background_eligible"] = raw_background
                raw_metrics, _ = evaluate(d, truth["events"], cfg, start=left, end=end)
                d["background_eligible"] = raw_background & ~journal_neutral
                metrics, events = evaluate(d, truth["events"], cfg, start=left, end=end)
                y, score, pred = DR.hourly_examples(d, truth["events"], cfg, left, end)
                own = data[branch].reindex(d.index).copy()
                own["background_eligible"] = raw_background & ~journal_neutral
                own_y, own_score, own_pred = DR.hourly_examples(
                    own, truth["events"], cfg, left, end
                )
                own_metrics, _ = evaluate(own, truth["events"], cfg, start=left, end=end)
                window_audits.append(
                    pre_event_hours(
                        pair["contexts"][branch][unit],
                        truth["events"],
                        cfg,
                        own,
                        valid,
                        view,
                        branch,
                        physical_cache,
                    )
                )
                precision, recall, f1, _ = (
                    precision_recall_fscore_support(y, pred, labels=[1], zero_division=0)
                    if len(y)
                    else ([np.nan], [np.nan], [np.nan], None)
                )
                rows.append(
                    dict(
                        unit=unit,
                        branch=branch,
                        view=view,
                        budget=budget,
                        start=left,
                        end=right,
                        common_hours=int(valid.sum()),
                        partial=provisional[branch],
                        **metrics,
                        hourly_precision=float(precision[0]),
                        hourly_recall=float(recall[0]),
                        hourly_f1=float(f1[0]),
                        roc_auc=float(roc_auc_score(y, score)) if y.nunique() == 2 else np.nan,
                        own_positive_support=int(own_y.sum()),
                        own_negative_support=int(len(own_y) - own_y.sum()),
                        common_positive_support=int(y.sum()),
                        common_negative_support=int(len(y) - y.sum()),
                        raw_background_notifications=raw_metrics["background_notifications"],
                        raw_alarms_per_720h=raw_metrics["alarms_per_720h"],
                        journal_neutral_hours=int((valid & journal_neutral).sum()),
                        journal_neutral_notifications=int(
                            (valid & journal_neutral & d.notification.fillna(False)).sum()
                        ),
                        journal_anomaly_hours=int((valid & journal_anomaly).sum()),
                        journal_anomaly_active_hours=int(
                            (valid & journal_anomaly & d.active.fillna(False)).sum()
                        ),
                        journal_anomaly_notifications=int(
                            (valid & journal_anomaly & d.notification.fillna(False)).sum()
                        ),
                    )
                )
                if not events.empty:
                    all_events.append(
                        events.assign(unit=unit, branch=branch, view=view, budget=budget)
                    )
                slug = view.replace(":", "_") + "__" + str(budget)
                dest = root / unit / slug / branch
                dest.mkdir(parents=True, exist_ok=True)
                d.to_parquet(dest / "timeline.parquet")
                own_valid = own.score.notna() & np.isfinite(own.ratio)
                plotted = own.copy()
                plotted["smoothed"] = plotted.smoothed.where(own_valid)
                plotted["ratio"] = plotted.ratio.where(own_valid)
                plotted["active"] = plotted.active.fillna(False) & own_valid
                fig = timeline_figure(
                    plotted,
                    truth,
                    cfg,
                    branch,
                    unit + " · " + TITLES[branch] + " · " + view,
                    left,
                    right,
                    budget,
                )
                image = DR.figure_html(fig, dest / "timeline.png")
                report, own_classification = DR.classification_html(
                    own_y, own_score, own_pred, dest / "own_hours"
                )
                own_rows.append(
                    dict(
                        unit=unit,
                        branch=branch,
                        view=view,
                        budget=budget,
                        **own_metrics,
                        **own_classification,
                        positive_support=int(own_y.sum()),
                        negative_support=int(len(own_y) - own_y.sum()),
                    )
                )
                plots.append(
                    "<h4>"
                    + escape(TITLES[branch])
                    + "</h4>"
                    + image
                    + (
                        "<p>Журнальные аномалии и ±5 часов исключены из нормального фона.</p>"
                        if branch == "journal"
                        else "<p>Оценка фона по прежним правилам, без исключения журнальных аномалий.</p>"
                    )
                    + f"<p>Перед аварией: <b>{int(own_y.sum())}</b> часов с прогнозом этой модели; <b>{int(y.sum())}</b> часов в пересечении двух моделей.</p>"
                    + DR.details(
                        "Classification report — все рассчитанные часы этой модели", report
                    )
                )
            bodies.append(DR.details(view + " · графики и отчёты", "".join(plots)))
        body = DR.details(unit + " — графики и отчёты", "".join(bodies))
        (root / (unit + ".html")).write_text('<meta charset="utf-8">' + body, encoding="utf-8")
        DR.show_html(body)
    result = pd.DataFrame(rows)
    own_result = pd.DataFrame(own_rows)
    if not own_result.empty:
        own_result.to_csv(root / "metrics_own_hours.csv", index=False, encoding="utf-8-sig")
        columns = [
            "unit",
            "branch",
            "view",
            "calculated_hours",
            "positive_support",
            "negative_support",
            "events",
            "detected",
            "recall",
            "precision",
            "unobserved_events",
            "average_precision",
            "random_precision",
            "hourly_roc_auc",
            "hourly_precision",
            "hourly_recall",
            "hourly_f1",
        ]
        DR.show_html(
            DR.table(
                "Каждая модель — все её рассчитанные часы, без пересечения с другой",
                own_result.reindex(columns=columns),
                opened=True,
            )
        )
    if coverage:
        pd.concat(coverage, ignore_index=True).to_csv(
            root / "monthly_coverage.csv", index=False, encoding="utf-8-sig"
        )
    if window_audits:
        pd.concat(window_audits, ignore_index=True).to_csv(
            root / "pre_event_hours.csv", index=False, encoding="utf-8-sig"
        )
    if registries:
        pd.concat(registries, ignore_index=True).to_csv(
            root / "evaluation_registry.csv", index=False, encoding="utf-8-sig"
        )
    if all_events:
        pd.concat(all_events, ignore_index=True).to_csv(
            root / "events.csv", index=False, encoding="utf-8-sig"
        )
    if result.empty:
        print(
            "Парных сохранённых результатов пока нет. Посмотрите status.csv в old и journal; обучение здесь не запускалось."
        )
        return result
    result.to_csv(root / "metrics.csv", index=False, encoding="utf-8-sig")
    columns = [
        "unit",
        "branch",
        "view",
        "common_hours",
        "events",
        "detected",
        "recall",
        "precision",
        "alarms_per_720h",
        "background_fraction",
        "average_precision",
        "random_precision",
        "roc_auc",
        "hourly_precision",
        "hourly_recall",
        "hourly_f1",
        "own_positive_support",
        "common_positive_support",
        "journal_anomaly_active_hours",
        "journal_anomaly_notifications",
        "journal_neutral_hours",
        "journal_neutral_notifications",
        "raw_alarms_per_720h",
    ]
    DR.show_html(
        DR.table(
            "Сравнение AAKR — общие часы; журнальный допуск только у второй модели",
            result[columns],
            opened=True,
        )
    )
    return result


class JournalComparison:
    """Own the two independent monthly branches and their paired evaluation."""

    def __init__(self, pair):
        self.pair = pair

    @classmethod
    def prepare(cls, *args, **kwargs):
        return cls(prepare_pair(*args, **kwargs))

    def run(self):
        return run_pair(self.pair)

    def render(self, **options):
        return render_results(self.pair, **options)
