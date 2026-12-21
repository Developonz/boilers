"""One experiment, from checkpoints through durable reports."""

import json
import traceback

import pandas as pd

from ..alarms.prediction import score_fingerprint
from ..alarms.thresholds import signature as threshold_signature
from ..artifacts.checkpoints import (
    backup_checkpoint,
    checkpoint_compatible,
    semantic_config,
    signatures,
)
from ..artifacts.detectors import DetectorModelPublisher
from ..artifacts.serialization import load_artifact
from ..artifacts.targets import initial_targets
from ..artifacts.training_cache import TrainingCache
from ..config.detectors import experiment_config
from ..preprocessing.datasets import align_contexts, transfer_preparation
from .evaluation import DetectorEvaluator, DetectorHistory
from .policies import reuse_global_thresholds
from .session import MonthResult
from .storage import atomic_dump, write_update_reports


def experiment_name(spec):
    name = "__".join(
        [
            spec["group"],
            spec["scenario"],
            "+".join(spec["sources"]),
            spec["method"],
            spec["variant"],
            str(spec["horizon"]),
        ]
    )
    if spec.get("aakr_policy"):
        policy = spec["aakr_policy"]
        name += "__spread-" + policy["spread_mode"] + "__memory-" + policy["memory_selection"]
    return name


class ExperimentRunner:
    """Explicit lifecycle of one experiment; months never hide behind a generator."""

    def __init__(self, session, number, spec):
        self.session, self.number, self.spec = session, number, spec
        self.cfg = experiment_config(session.cfg, spec)
        self.failed = False
        self.position = 0

    @property
    def next_cutoff(self):
        if self.failed or self.position >= len(self.months):
            return None
        return self.months[self.position]

    def run(self):
        """The detector-only path: prepare, execute each month, finish."""
        try:
            self.start()
            while self.next_cutoff is not None:
                result = self.step()
                self.show_month(result)
            self.finish()
        except Exception as exc:
            self.fail(exc)

    def start(self):
        number = self.number
        spec = self.spec
        cfg = self.cfg
        contexts = self.session.contexts
        root = self.session.root
        progress = self.session.progress
        report = self.session.report
        general_view = self.session.general_view
        specs = self.session.specs
        progress.view = general_view
        self.name = experiment_name(spec)
        progress.say(f"Эксперимент {number}/{len(specs)}: {self.name}", experiment=self.name)
        if any((c in self.name for c in '<>:"/\\|?*')) or ".." in self.name:
            raise ValueError("Experiment names must be safe path components")
        self.dest = root / "experiments" / self.name
        self.dest.mkdir(parents=True, exist_ok=True)
        (self.dest / "experiment.json").write_text(
            json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        members = list(dict.fromkeys(spec["sources"] + spec["recipients"]))
        self.selected = (
            align_contexts(contexts, members)
            if spec["scenario"] != "local"
            else {u: contexts[u] for u in members}
        )
        self.selected = transfer_preparation(self.selected, spec, cfg)
        self.training_contexts = self.selected
        policy = cfg.get("zone_policy")
        if policy and not policy.get("calibration") and policy["branch"] != "baseline":
            from ..preprocessing.zones import training_view

            self.training_contexts = dict(self.selected)
            for unit in spec["sources"]:
                self.training_contexts[unit] = training_view(
                    self.selected[unit], policy, cfg["step"]
                )
        self.first = pd.Timestamp(cfg["first_test"])
        source_end = (max if spec["scenario"] == "pooled" else min)(
            (self.selected[u]["frame"].index[-1] for u in spec["sources"])
        )
        last = min(
            max((self.selected[u]["frame"].index[-1] for u in spec["recipients"])), source_end
        )
        self.beginning = self.first
        if cfg["history_policy"]["bootstrap"]:
            reference = max(
                (self.selected[u]["preparation_reference_end"] for u in spec["sources"])
            )
            self.beginning = reference.to_period("M").to_timestamp()
            if self.beginning < reference:
                self.beginning += pd.offsets.MonthBegin(1)
            self.beginning = min(self.first, self.beginning)
        self.months = [self.beginning] + list(
            pd.date_range(self.beginning + pd.offsets.MonthBegin(1), last, freq="MS")
        )
        if report:
            report.safely("start", self.name, spec, self.selected, self.months, progress)
        progress.say(
            f"Исторические признаки: с {self.beginning:%Y-%m-%d}; основной отчёт: с {self.first:%Y-%m-%d}"
        )
        self.items = [
            dict(
                experiment=self.name,
                unit=u,
                method=spec["method"],
                variant=spec["variant"],
                scenario=spec["scenario"],
                directory=self.dest / u,
            )
            for u in spec["recipients"]
        ]
        self.state = None
        self.history = DetectorHistory(spec["recipients"])
        self.audit_rows = []

    def _restore_or_train(self, cutoff, tag):
        spec = self.spec
        cfg = self.cfg
        progress = self.session.progress
        train_month = self.session.services.train_month
        with progress.stage(tag + " · проверка сохранённого состояния"):
            token, state_token = signatures(self.selected, cutoff, cfg, spec)
        if cfg.get("zone_policy", {}).get("calibration"):
            from .zone_calibration import calibrated_month

            with progress.stage(tag + " · калибровка по зонам без обучения"):
                return calibrated_month(self, cutoff, token, state_token)
        path = self.dest / "checkpoints" / f"{cutoff:%Y-%m-%d}.joblib"
        checkpoint = TrainingCache(path)
        restored = False
        replace_old = False
        if path.exists():
            with progress.stage(tag + " · загрузка checkpoint"):
                restored_cache = checkpoint.read(required=("state",))
                saved = restored_cache.package
                if saved is None:
                    progress.say(
                        "Checkpoint недоступен: "
                        + restored_cache.status
                        + " · "
                        + restored_cache.reason,
                        status="checkpoint_recovery",
                    )
                if saved is not None and checkpoint_compatible(
                    saved, token, state_token, self.selected, cutoff, cfg, spec
                ):
                    loaded = saved["state"]
                    if loaded.get("threshold_policy_signature") != threshold_signature(cfg):
                        restricted = reuse_global_thresholds(loaded, cfg)
                        if restricted is not None:
                            loaded = restricted
                            progress.say(
                                "Оставлен сохранённый единый порог; дополнительные виды порогов отключены"
                            )
                        else:
                            if self.state is not None and self.state.get("frozen") is not None:
                                loaded = {**loaded, "frozen": self.state["frozen"]}
                            with progress.stage(
                                tag + " · новая калибровка порогов без обучения регрессора"
                            ):
                                refreshed, recalibration = train_month(
                                    self.training_contexts,
                                    spec,
                                    cutoff,
                                    cfg,
                                    loaded,
                                    progress,
                                    recalibrate_only=True,
                                )
                            if refreshed is None:
                                raise ValueError(
                                    "Не удалось перекалибровать сохранённую модель: "
                                    + str(recalibration)
                                )
                            loaded = refreshed
                    self.state = loaded
                    audit = dict(self.state["audit"], restored=True)
                    restored = True
                    if (
                        saved.get("fingerprint") != token
                        or saved.get("compatibility") != state_token
                        or saved["state"].get("threshold_policy_signature")
                        != threshold_signature(cfg)
                    ):
                        checkpoint.save(
                            dict(fingerprint=token, compatibility=state_token, state=self.state)
                        )
                        progress.say(
                            "Совместимый checkpoint восстановлен после обновления кода: "
                            + str(path),
                            status="checkpoint_migrated",
                        )
                else:
                    replace_old = True
                    progress.say(
                        "Данные или параметры checkpoint изменились: пересчёт этого среза; старые модели будут сохранены. "
                        + str(path),
                        status="checkpoint_recompute",
                    )
        if not restored:
            recovery = initial_targets(
                self.dest / "partial" / f"{cutoff:%Y-%m-%d}", token, progress=progress
            )
            with recovery:
                new_state, audit = train_month(
                    self.training_contexts, spec, cutoff, cfg, self.state, progress
                )
            if new_state is not None:
                self.state = new_state
                with progress.stage(tag + " · сохранение checkpoint"):
                    if replace_old:
                        backup_checkpoint(path)
                    checkpoint.save(
                        dict(fingerprint=token, compatibility=state_token, state=self.state)
                    )
        return token, state_token, audit

    def _publish(self, cutoff, tag, token):
        spec = self.spec
        cfg = self.cfg
        root = self.session.root
        progress = self.session.progress
        from ..reporting.importance import write_regressor_importance

        importance_dir = self.dest / "feature_importance" / f"{cutoff:%Y-%m-%d}"
        older = sorted(
            (
                p
                for p in importance_dir.parent.glob("*")
                if p.is_dir() and p.name < importance_dir.name
            )
        )
        publisher = DetectorModelPublisher(root, self.dest, self.name, spec, cfg, progress)
        try:
            if hasattr(self.state["model"], "related_diagnostics"):
                pd.DataFrame(self.state["model"].related_diagnostics).to_csv(
                    self.dest / "related_inputs.csv", index=False, encoding="utf-8-sig"
                )
            if hasattr(self.state["model"], "target_availability"):
                pd.DataFrame(self.state["model"].target_availability()).to_csv(
                    self.dest / "target_availability.csv", index=False, encoding="utf-8-sig"
                )
            with progress.stage(tag + " · важность входных признаков"):
                write_regressor_importance(
                    self.state["model"],
                    importance_dir,
                    token,
                    older[-1] if older else None,
                    weights_token=self.state.get("weights_revision"),
                )
                import shutil

                for file in importance_dir.glob("feature_importance*.csv"):
                    shutil.copy2(file, self.dest / file.name)
        except Exception as exc:
            importance_dir.mkdir(parents=True, exist_ok=True)
            (importance_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            progress.say(
                "Дополнительный отчёт недоступен: " + type(exc).__name__ + ": " + str(exc),
                status="importance_failed",
            )
        finally:
            # Even interrupting optional reporting must publish learned state.
            # Complete all recipients before starting any recipient's scores.
            publisher.publish(self.state, self.selected, cutoff, token, importance_dir)

    def _score(self, cutoff, end, tag, state_token):
        spec = self.spec
        cfg = self.cfg
        progress = self.session.progress
        train_classifiers = self.session.train_classifiers
        score_month = self.session.services.score_month
        for u in spec["recipients"]:
            c = self.selected[u]
            if not ((c["frame"].index >= cutoff) & (c["frame"].index < end)).any():
                progress.say(
                    f"{u}: в {cutoff:%Y-%m} нет наблюдений; прогноз пропущен",
                    status="no_month_observations",
                )
                continue
            cached = (
                self.dest
                / "scored"
                / f"{cutoff:%Y-%m-%d}"
                / (u + ("" if train_classifiers else ".detector") + ".joblib")
            )
            with progress.stage(tag + f" · {u} · оценки месяца и признаки"):
                score_token = score_fingerprint(c, end, state_token, threshold_signature(cfg))
                saved = None
                if cached.exists():
                    try:
                        saved = load_artifact(cached)
                        if (
                            not isinstance(saved, dict)
                            or not isinstance(saved.get("month"), dict)
                            or not {"views", "errors", "diagnostics"}.issubset(saved["month"])
                        ):
                            saved = None
                    except Exception as exc:
                        progress.say(
                            f"Кэш оценок повреждён: {cached}; оценки будут восстановлены сохранённой моделью. {type(exc).__name__}: {exc}",
                            status="score_cache_recovery",
                        )
                if saved is not None and saved.get("fingerprint") == score_token:
                    month = saved["month"]
                    if "model_token" not in saved:
                        saved.update(
                            model_token=state_token,
                            report_config=semantic_config(cfg, method=spec["method"]),
                        )
                        atomic_dump(saved, cached)
                    progress.say("Восстановлены сохранённые оценки месяца: " + str(cached))
                else:
                    month = score_month(
                        self.state, c, spec, cfg, cutoff, end, with_features=train_classifiers
                    )
                    atomic_dump(
                        dict(
                            fingerprint=score_token,
                            model_token=state_token,
                            threshold_token=threshold_signature(cfg),
                            report_config=semantic_config(cfg, method=spec["method"]),
                            month=month,
                        ),
                        cached,
                    )
                self.history.append(u, month)

    def step(self):
        """Restore/train, publish every recipient, then score this month."""
        cutoff = self.next_cutoff
        if cutoff is None:
            raise RuntimeError("No pending month")
        cfg, progress, report = self.cfg, self.session.progress, self.session.report
        progress.view = self.session.general_view
        if report:
            report.safely("select_items", self.items, progress)
        number = self.position + 1
        end = cutoff + pd.offsets.MonthBegin(1)
        tag = f"{self.name} · месяц {number}/{len(self.months)} · {cutoff:%Y-%m}"
        token, state_token, audit = self._restore_or_train(cutoff, tag)
        audit = dict(audit)
        self.audit_rows.append(audit)
        self.session.ledger.write(
            experiment=self.name, status="running", cutoff=str(cutoff), model_status=audit["status"]
        )
        progress.say(tag + " · модель: " + audit["status"], status=audit["status"])
        features = {}
        if self.state is None:
            progress.say(
                "Модель пока не получена: " + json.dumps(audit, ensure_ascii=False, default=str)
            )
        else:
            self._publish(cutoff, tag, token)
            self._score(cutoff, end, tag, state_token)
            progress.say(tag + " · расчёт месяца завершён", status="month_complete")
            if self.session.train_classifiers:
                from ..risk.monthly import month_features

                features = month_features(
                    self.history.views,
                    self.history.features,
                    self.selected,
                    self.spec,
                    self.beginning,
                    end,
                    cfg,
                    self.dest,
                )
        write_update_reports(self.dest, self.audit_rows)
        self.position += 1
        return MonthResult(
            self.name,
            self.spec,
            self.items,
            cutoff,
            end,
            features,
            self.history.views,
            self.selected,
            number,
        )

    def show_month(self, result):
        report, progress = self.session.report, self.session.progress
        if report:
            with progress.stage(f"{result.name} · {result.cutoff:%Y-%m} · график"):
                report.safely(
                    "month",
                    result.name,
                    result.spec,
                    result.number,
                    result.pieces,
                    result.selected,
                    progress,
                )

    def finish(self):
        self.training_contexts = None
        session, spec = self.session, self.spec
        write_update_reports(self.dest, self.audit_rows)
        if self.state is None:
            session.ledger.write(experiment=self.name, status="insufficient_history")
            if session.report:
                session.report.safely("finish", self.name, spec, session.progress, available=False)
            return
        evaluation = DetectorEvaluator(self.cfg, spec, self.name, self.dest).write(
            self.history,
            self.selected,
            self.first,
            self.beginning,
            self.months[-1] + pd.offsets.MonthBegin(1),
            session.progress,
            session.train_classifiers,
        )
        session.summaries.extend(evaluation.summary)
        session.frozen_summaries.extend(evaluation.frozen)
        session.period_summaries.extend(evaluation.periods)
        for status in evaluation.statuses:
            session.ledger.write(experiment=self.name, **status)
        for filename, rows in (
            ("comparison.csv", session.summaries),
            ("comparison_frozen.csv", session.frozen_summaries),
            ("comparison_periods.csv", session.period_summaries),
        ):
            pd.DataFrame(rows).to_csv(session.root / filename, index=False, encoding="utf-8-sig")
        if session.report:
            session.report.safely("finish", self.name, spec, session.progress)

    def fail(self, exc):
        self.training_contexts = None
        self.failed = True
        name = experiment_name(self.spec)
        error = type(exc).__name__ + ": " + str(exc)
        dest = self.session.root / "experiments" / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        self.session.ledger.write(experiment=name, status="failed", reason=error)
        self.session.progress.say(
            "Ошибка эксперимента " + name + ": " + error + ". Остальные эксперименты продолжаются.",
            status="experiment_failed",
        )
        if self.session.report:
            self.session.report.safely(
                "finish", name, self.spec, self.session.progress, available=False
            )
