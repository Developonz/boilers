"""Chronological family scheduler and dependency checks."""

# Public entry points construct explicit, replaceable training boundaries.
import importlib.metadata
import sys
from pathlib import Path

import pandas as pd

from ..alarms.prediction import score_month
from ..alarms.thresholds import context_features
from ..config import experiments, load
from ..decorators import numerical_job
from ..models.calibration import calibration_errors as calibration_errors
from ..preprocessing.catalog import load_sources, prepared_sources_valid
from ..reporting.progress import Progress
from .experiment import ExperimentRunner, experiment_name
from .session import RunSession, TrainingServices
from .storage import StatusLedger
from .trainer import train_month as update_at


class TrainingPipeline:
    """Prepare a run, execute experiments, then assemble saved comparisons."""

    def __init__(self, config, services=None):
        self.config = config
        self.services = services if services is not None else TrainingServices.defaults()

    @numerical_job
    def run(self, interpretation=None, train_classifiers=True, contexts=None):
        session = self._prepare(contexts, train_classifiers)
        runners = [
            ExperimentRunner(session, number, spec) for number, spec in enumerate(session.specs, 1)
        ]
        if train_classifiers:
            from ..risk.scheduling import ResidualRiskWorkflow

            risk_rows = ResidualRiskWorkflow(session, interpretation).run(runners)
        else:
            risk_rows = []
            for runner in runners:
                runner.run()
        return self._finish(session, risk_rows)

    def _prepare(self, contexts, train_classifiers):
        cfg = self.config
        specs = list(experiments(cfg))
        if not specs:
            raise ValueError(
                "Нет поддержанных экспериментов: проверьте модели, варианты входов и состав групп для выбранного сценария"
            )
        root = Path(cfg["output"])
        from ..paths import PACKAGE_ROOT

        if root.resolve().is_relative_to(PACKAGE_ROOT.resolve()):
            raise ValueError("Каталог результатов должен находиться вне папки исходников lib")
        root.mkdir(parents=True, exist_ok=True)
        progress = Progress(root)
        from ..reporting.live import current_report

        report = current_report()
        general_view = progress.view
        self._check_dependencies(progress)
        contexts = self._load_contexts(contexts, root, progress)
        progress.say(
            f"Запланировано экспериментов: {len(specs)}. Модели сохраняются после каждого месячного среза."
        )
        summaries, statuses, frozen_summaries, period_summaries = ([], [], [], [])
        ledger = StatusLedger(root, statuses)
        write_status = ledger.write
        session = RunSession(
            cfg=cfg,
            contexts=contexts,
            root=root,
            progress=progress,
            report=report,
            general_view=general_view,
            specs=specs,
            summaries=summaries,
            frozen_summaries=frozen_summaries,
            period_summaries=period_summaries,
            train_classifiers=train_classifiers,
            ledger=ledger,
            services=self.services,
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
        return session

    @staticmethod
    def _check_dependencies(progress):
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

    def _load_contexts(self, contexts, root, progress):
        cfg, load_sources = self.config, self.services.load_sources
        with progress.stage("загрузка данных и аудит"):
            if prepared_sources_valid(contexts, cfg):
                progress.set_detail(
                    "Используются уже подготовленные данные; источники и правила проверены"
                )
            else:
                if cfg.get("zone_policy"):
                    raise ValueError("Изменились данные сравнения зон. Повторите подготовку.")
                contexts, _ = load_sources(cfg, root / "audit")
            for context in contexts.values():
                context_features(context, cfg)
        return contexts

    def _finish(self, session, risk_rows):
        root, contexts, cfg = session.root, session.contexts, session.cfg
        progress, general_view = session.progress, session.general_view
        summaries, statuses = session.summaries, session.ledger.rows
        pd.DataFrame(statuses).to_csv(root / "status.csv", index=False, encoding="utf-8-sig")
        from .comparison import common_comparison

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
            services = TrainingServices(load_sources, update_at, score_month)
            result = TrainingPipeline(cfg, services).run(
                interpretation, train_classifiers, contexts
            )
    except BaseException as exc:
        StatusLedger.mark_interrupted(cfg["output"], exc)
        raise
    if live_report is not None:
        result["live_report"] = live_report
    return result
