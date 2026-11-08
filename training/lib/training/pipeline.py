"""Chronological family scheduler and dependency checks."""

# Public entry points construct explicit, replaceable training boundaries.
import importlib.metadata
import os
import sys
from pathlib import Path

import pandas as pd

from ..alarms.thresholds import context_features
from ..config import load
from ..decorators import numerical_job
from ..models import balanced_rows
from ..preprocessing.catalog import load_sources, prepared_sources_valid
from ..reporting.progress import Progress
from .experiment import ExperimentRunner, experiment_name
from .scoring import calibration_errors, score_month
from .session import RunSession, TrainingServices
from .specifications import experiments
from .storage import StatusLedger
from .trainer import MonthlyTrainer


class TrainingPipeline:
    """Coordinate detector families without hiding state in nested generators."""

    def __init__(self, config, services=None):
        self.config = config
        self.services = services if services is not None else TrainingServices.defaults()

    @numerical_job
    def run(self, interpretation=None, train_classifiers=True, contexts=None):
        cfg = self.config
        specs = list(experiments(cfg))
        if not specs:
            raise ValueError(
                "Нет поддержанных экспериментов: проверьте модели, варианты входов и состав групп для выбранного сценария"
            )
        load_sources = self.services.load_sources
        root = Path(cfg["output"])
        from ..paths import PACKAGE_ROOT

        if root.resolve().is_relative_to(PACKAGE_ROOT.resolve()):
            raise ValueError("Каталог результатов должен находиться вне папки исходников lib")
        root.mkdir(parents=True, exist_ok=True)
        progress = Progress(root)
        from ..reporting.live import current_report

        report = current_report()
        general_view = progress.view
        with progress.stage("проверка зависимостей текущего Python"):
            missing = []
            for name in (
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "catboost",
                "joblib",
                "threadpoolctl",
                "openpyxl",
                "pyarrow",
                "matplotlib",
            ):
                try:
                    importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    missing.append(name)
            if missing:
                raise RuntimeError(
                    "В текущем ядре "
                    + sys.executable
                    + " отсутствуют пакеты: "
                    + ", ".join(missing)
                    + ". Установите зависимости в этом ядре: %pip install -r requirements.txt"
                )
        with progress.stage("загрузка данных и аудит"):
            if prepared_sources_valid(contexts, cfg):
                progress.set_detail(
                    "Используются уже подготовленные данные; источники и правила проверены"
                )
            else:
                contexts, _ = load_sources(cfg, root / "audit")
            for context in contexts.values():
                context_features(context, cfg)
        progress.say(
            f"Запланировано экспериментов: {len(specs)}. Модели сохраняются после каждого месячного среза."
        )
        summaries, statuses, frozen_summaries, period_summaries = ([], [], [], [])
        ledger = StatusLedger(root, statuses)
        write_status = ledger.write
        session = RunSession(
            cfg,
            contexts,
            root,
            progress,
            report,
            general_view,
            specs,
            summaries,
            frozen_summaries,
            period_summaries,
            train_classifiers,
            ledger,
            self.services,
        )
        for spec in specs:
            statuses.extend(
                (
                    dict(experiment=experiment_name(spec), unit=u, status="planned")
                    for u in spec["recipients"]
                )
            )
        if specs:
            write_status(experiment=experiment_name(specs[0]), status="planned")
        from ..risk.monthly import MonthlyRisk, family_key, interpretation_options

        risk_options = interpretation_options(interpretation)
        families = {}
        risk_rows = []
        for number, spec in enumerate(specs, 1):
            families.setdefault(family_key(spec), []).append((number, spec))
        for members in families.values():
            active = []
            all_items = []
            for number, spec in members:
                generator = ExperimentRunner(session, number, spec).guarded_steps()
                initial = next(generator, None)
                if initial is None:
                    continue
                active.append([generator, initial])
                all_items.extend(initial["items"])
            if not active:
                continue
            groups = (
                [all_items]
                if cfg["risk_policy"]["scope"] == "group"
                else [[item] for item in all_items]
            )
            sessions = (
                [MonthlyRisk(cfg, group, contexts, risk_options) for group in groups]
                if train_classifiers
                else []
            )
            snapshots = {}
            while active:
                cutoff = min((row[1]["next_cutoff"] for row in active))
                batch = []
                for row in active:
                    if row[1]["next_cutoff"] != cutoff:
                        continue
                    step = next(row[0], None)
                    if step is None:
                        row[1] = {**row[1], "next_cutoff": None}
                        continue
                    row[1] = step
                    batch.append(step)
                    for item in step["items"]:
                        f = step["features"].get(item["unit"])
                        if f is not None:
                            snapshots[item["experiment"], item["unit"]] = f
                if report:
                    report.safely("select_items", all_items, progress)
                for session in sessions:
                    frames = {
                        item["unit"]: snapshots[item["experiment"], item["unit"]]
                        for item in session.items
                        if (item["experiment"], item["unit"]) in snapshots
                    }
                    with progress.stage(f"Риск · {cutoff:%Y-%m} · общий месячный шаг"):
                        risk_status, risk_timeline = session.step(
                            cutoff, cutoff + pd.offsets.MonthBegin(1), frames, progress
                        )
                    for item in session.items:
                        risk_rows = [
                            r
                            for r in risk_rows
                            if not (
                                r["experiment"] == item["experiment"] and r["unit"] == item["unit"]
                            )
                        ]
                        risk_rows.extend(
                            (
                                dict(
                                    experiment=item["experiment"],
                                    unit=item["unit"],
                                    head=head,
                                    **status,
                                )
                                for head, status in risk_status.items()
                            )
                        )
                        if report:
                            report.safely(
                                "set_monthly_risk",
                                item,
                                risk_status,
                                risk_timeline.get(item["unit"]),
                            )
                if train_classifiers:
                    pd.DataFrame(risk_rows).to_csv(
                        root / "risk_status.csv", index=False, encoding="utf-8-sig"
                    )
                ready = []
                from ..reporting.risk import readiness_rows

                by_item = {}
                for row in risk_rows:
                    by_item.setdefault((row["experiment"], row["unit"]), {})[row["head"]] = row
                for (experiment, unit), heads in by_item.items():
                    table = readiness_rows(heads, cfg)
                    if len(table):
                        table.insert(0, "котёл", unit)
                        table.insert(0, "эксперимент", experiment)
                        ready.append(table)
                if ready:
                    pd.concat(ready, ignore_index=True).to_csv(
                        root / "classifier_readiness.csv", index=False, encoding="utf-8-sig"
                    )
                for step in batch:
                    if report:
                        with progress.stage(f"{step['name']} · {cutoff:%Y-%m} · график с риском"):
                            report.safely(
                                "month",
                                step["name"],
                                step["spec"],
                                step["number"],
                                step["pieces"],
                                step["selected"],
                                progress,
                            )
                complete = [row for row in active if row[1]["next_cutoff"] is None]
                for row in complete:
                    progress.view = general_view
                    if report:
                        report.safely("select_items", row[1]["items"], progress)
                    assert next(row[0], None) is None
                    active.remove(row)
        pd.DataFrame(statuses).to_csv(root / "status.csv", index=False, encoding="utf-8-sig")
        from ..reporting.comparison import common_comparison

        progress.view = general_view
        with progress.stage("итоговое сравнение на общих часах"):
            common_comparison(root, contexts, cfg)
        failed = sum((r["status"] == "failed" for r in statuses))
        progress.say(
            (
                "Расчёт завершён с ошибками в " + str(failed) + " строках status.csv. "
                if failed
                else "Расчёт завершён. "
            )
            + "Список готовых моделей: "
            + str((root / "models.csv").resolve()),
            status="complete_with_errors" if failed else "complete",
        )
        return dict(
            summary=pd.DataFrame(summaries),
            status=pd.DataFrame(statuses),
            interpretation=pd.DataFrame(risk_rows),
        )


DETECTOR_NOTEBOOK_CONTRACT = 1


def update_at(contexts, spec, cutoff, cfg, previous=None, progress=None, recalibrate_only=False):
    return MonthlyTrainer(cfg, balanced_rows, calibration_errors).update(
        contexts, spec, cutoff, previous, progress, recalibrate_only
    )


def _run(cfg, interpretation=None, train_classifiers=True, contexts=None):
    services = TrainingServices(load_sources, update_at, score_month)
    return TrainingPipeline(cfg, services).run(interpretation, train_classifiers, contexts)


def run(
    cfg,
    live_report=None,
    interpretation=None,
    live_options=None,
    train_classifiers=True,
    contexts=None,
):
    """Run detectors; disable the classifier lifecycle explicitly for notebook 02."""
    if not isinstance(train_classifiers, bool):
        raise ValueError("train_classifiers must be bool")
    cfg = load(overrides=cfg)
    from ..reporting.live import report_scope

    if live_report is None and live_options is not None:
        from ..reporting.live import LiveTrainingReport

        live_report = LiveTrainingReport(cfg, live_options)
    try:
        with report_scope(live_report):
            result = _run(
                cfg, interpretation, train_classifiers=train_classifiers, contexts=contexts
            )
    except BaseException as exc:
        path = Path(cfg["output"]) / "status.csv"
        if path.exists():
            status = pd.read_csv(path)
            waiting = status.status.isin(["running", "planned"])
            status["reason"] = status.get("reason", pd.Series("", index=status.index)).astype(
                "string"
            )
            status.loc[waiting, "status"] = (
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "aborted"
            )
            status.loc[waiting, "reason"] = type(exc).__name__ + ": " + str(exc)
            tmp = path.with_suffix(".csv.tmp")
            status.to_csv(tmp, index=False, encoding="utf-8-sig")
            os.replace(tmp, path)
            for name, rows in status.groupby("experiment"):
                dest = path.parent / "experiments" / name
                if dest.is_dir():
                    tmp = dest / "status.json.tmp"
                    tmp.write_text(
                        rows.to_json(orient="records", force_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    os.replace(tmp, dest / "status.json")
        raise
    if live_report is not None:
        result["live_report"] = live_report
    return result
