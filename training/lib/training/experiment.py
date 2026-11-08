"""One experiment, from checkpoints through durable reports."""

import json
import traceback

import numpy as np
import pandas as pd

from ..alarms.scoring import alarm_stream, evaluate, view_policy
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
from ..events.journal import background_mask
from .datasets import align_contexts, transfer_preparation
from .policies import period_metrics, reuse_global_thresholds
from .scoring import score_fingerprint
from .storage import atomic_dump, write_update_reports


def experiment_name(spec):
    return "__".join(
        [
            spec["group"],
            spec["scenario"],
            "+".join(spec["sources"]),
            spec["method"],
            spec["variant"],
            str(spec["horizon"]),
        ]
    )


class ExperimentRunner:
    """Keep one experiment's monthly state while the scheduler interleaves families."""

    def __init__(self, session, number, spec):
        self.session, self.number, self.spec = (session, number, spec)

    def steps(self):
        session = self.session
        number, spec = (self.number, self.spec)
        cfg, contexts, root, progress = (
            session.cfg,
            session.contexts,
            session.root,
            session.progress,
        )
        report, general_view, specs = (session.report, session.general_view, session.specs)
        summaries, frozen_summaries, period_summaries = (
            session.summaries,
            session.frozen_summaries,
            session.period_summaries,
        )
        train_classifiers = session.train_classifiers
        write_status = session.ledger.write
        update_at, score_month = (session.services.update_at, session.services.score_month)
        progress.view = general_view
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
        progress.say(f"Эксперимент {number}/{len(specs)}: {name}", experiment=name)
        if any((c in name for c in '<>:"/\\|?*')) or ".." in name:
            raise ValueError("Experiment names must be safe path components")
        dest = root / "experiments" / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "experiment.json").write_text(
            json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        members = list(dict.fromkeys(spec["sources"] + spec["recipients"]))
        selected = (
            align_contexts(contexts, members)
            if spec["scenario"] != "local"
            else {u: contexts[u] for u in members}
        )
        selected = transfer_preparation(selected, spec, cfg)
        first = pd.Timestamp(cfg["first_test"])
        source_end = (max if spec["scenario"] == "pooled" else min)(
            (selected[u]["frame"].index[-1] for u in spec["sources"])
        )
        last = min(max((selected[u]["frame"].index[-1] for u in spec["recipients"])), source_end)
        beginning = first
        if cfg["history_policy"]["bootstrap"]:
            reference = max((selected[u]["preparation_reference_end"] for u in spec["sources"]))
            beginning = reference.to_period("M").to_timestamp()
            if beginning < reference:
                beginning += pd.offsets.MonthBegin(1)
            beginning = min(first, beginning)
        months = [beginning] + list(
            pd.date_range(beginning + pd.offsets.MonthBegin(1), last, freq="MS")
        )
        if report:
            report.safely("start", name, spec, selected, months, progress)
        progress.say(
            f"Исторические признаки: с {beginning:%Y-%m-%d}; основной отчёт: с {first:%Y-%m-%d}"
        )
        items = [
            dict(
                experiment=name,
                unit=u,
                method=spec["method"],
                variant=spec["variant"],
                scenario=spec["scenario"],
                directory=dest / u,
            )
            for u in spec["recipients"]
        ]
        yield dict(kind="init", name=name, spec=spec, items=items, next_cutoff=months[0])
        state = None
        pieces = {u: {} for u in spec["recipients"]}
        frozen_pieces = {u: {} for u in spec["recipients"]}
        error_parts, feature_parts, audit_rows = (
            {u: [] for u in pieces},
            {u: [] for u in pieces},
            [],
        )
        prediction_parts = {u: [] for u in pieces}
        prediction_diagnostics = {u: [] for u in pieces}
        for month_number, cutoff in enumerate(months, 1):
            progress.view = general_view
            if report:
                report.safely("select_items", items, progress)
            following = months[month_number] if month_number < len(months) else None
            tag = f"{name} · месяц {month_number}/{len(months)} · {cutoff:%Y-%m}"
            with progress.stage(tag + " · проверка сохранённого состояния"):
                token, state_token = signatures(selected, cutoff, cfg, spec)
            path = dest / "checkpoints" / f"{cutoff:%Y-%m-%d}.joblib"
            restored = False
            replace_old = False
            if path.exists():
                with progress.stage(tag + " · загрузка checkpoint"):
                    saved = load_artifact(path)
                    if checkpoint_compatible(
                        saved, token, state_token, selected, cutoff, cfg, spec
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
                                if state is not None and state.get("frozen") is not None:
                                    loaded = {**loaded, "frozen": state["frozen"]}
                                with progress.stage(
                                    tag + " · новая калибровка порогов без обучения регрессора"
                                ):
                                    refreshed, recalibration = update_at(
                                        selected,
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
                        state = loaded
                        audit = dict(state["audit"], restored=True)
                        restored = True
                        if (
                            saved.get("fingerprint") != token
                            or saved.get("compatibility") != state_token
                            or saved["state"].get("threshold_policy_signature")
                            != threshold_signature(cfg)
                        ):
                            atomic_dump(
                                dict(fingerprint=token, compatibility=state_token, state=state),
                                path,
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
                    dest / "partial" / f"{cutoff:%Y-%m-%d}", token, progress=progress
                )
                with recovery:
                    new_state, audit = update_at(selected, spec, cutoff, cfg, state, progress)
                if new_state is not None:
                    state = new_state
                    with progress.stage(tag + " · сохранение checkpoint"):
                        if replace_old:
                            backup_checkpoint(path)
                        atomic_dump(
                            dict(fingerprint=token, compatibility=state_token, state=state), path
                        )
            audit = dict(audit)
            audit_rows.append(audit)
            write_status(
                experiment=name, status="running", cutoff=str(cutoff), model_status=audit["status"]
            )
            progress.say(tag + " · модель: " + audit["status"], status=audit["status"])
            if state is None:
                progress.say(
                    "Модель пока не получена: " + json.dumps(audit, ensure_ascii=False, default=str)
                )
                write_update_reports(dest, audit_rows)
                yield dict(
                    kind="month",
                    name=name,
                    spec=spec,
                    items=items,
                    cutoff=cutoff,
                    end=cutoff + pd.offsets.MonthBegin(1),
                    next_cutoff=following,
                    features={},
                    pieces=pieces,
                    selected=selected,
                    number=month_number,
                )
                continue
            end = cutoff + pd.offsets.MonthBegin(1)
            from ..reporting.importance import write_regressor_importance

            importance_dir = dest / "feature_importance" / f"{cutoff:%Y-%m-%d}"
            older = sorted(
                (
                    p
                    for p in importance_dir.parent.glob("*")
                    if p.is_dir() and p.name < importance_dir.name
                )
            )
            publisher = DetectorModelPublisher(root, dest, name, spec, cfg, progress)
            try:
                if hasattr(state["model"], "related_diagnostics"):
                    pd.DataFrame(state["model"].related_diagnostics).to_csv(
                        dest / "related_inputs.csv", index=False, encoding="utf-8-sig"
                    )
                if hasattr(state["model"], "target_availability"):
                    pd.DataFrame(state["model"].target_availability()).to_csv(
                        dest / "target_availability.csv", index=False, encoding="utf-8-sig"
                    )
                with progress.stage(tag + " · важность входных признаков"):
                    write_regressor_importance(
                        state["model"],
                        importance_dir,
                        token,
                        older[-1] if older else None,
                        weights_token=state.get("weights_revision"),
                    )
                    import shutil

                    for file in importance_dir.glob("feature_importance*.csv"):
                        shutil.copy2(file, dest / file.name)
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
                publisher.publish(state, selected, cutoff, token, importance_dir)
            for u in spec["recipients"]:
                c = selected[u]
                if not ((c["frame"].index >= cutoff) & (c["frame"].index < end)).any():
                    progress.say(
                        f"{u}: в {cutoff:%Y-%m} нет наблюдений; прогноз пропущен",
                        status="no_month_observations",
                    )
                    continue
                cached = (
                    dest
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
                            state, c, spec, cfg, cutoff, end, with_features=train_classifiers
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
                prediction_diagnostics[u].extend(month["diagnostics"])
                for view, scores in month["views"].items():
                    pieces[u].setdefault(view, []).append(scores)
                for view, scores in month.get("frozen_views", {}).items():
                    frozen_pieces[u].setdefault(view, []).append(scores)
                error_parts[u].append(month["errors"])
                if "predictions" in month:
                    prediction_parts[u].append(month["predictions"])
                if month["features"] is not None:
                    feature_parts[u].append(month["features"])
            write_update_reports(dest, audit_rows)
            progress.say(tag + " · расчёт месяца завершён", status="month_complete")
            from ..risk.monthly import month_features

            features = (
                month_features(pieces, feature_parts, selected, spec, beginning, end, cfg, dest)
                if train_classifiers
                else {}
            )
            yield dict(
                kind="month",
                name=name,
                spec=spec,
                items=items,
                cutoff=cutoff,
                end=end,
                next_cutoff=following,
                features=features,
                pieces=pieces,
                selected=selected,
                number=month_number,
            )
        write_update_reports(dest, audit_rows)
        if state is None:
            if report:
                report.safely("finish", name, spec, progress, available=False)
            write_status(experiment=name, status="insufficient_history")
            return
        from ..risk.residual_features import write_catalog

        for u in spec["recipients"]:
            ud = dest / u
            ud.mkdir(exist_ok=True)
            full_index = selected[u]["frame"].index
            full_index = full_index[
                (full_index >= beginning) & (full_index < months[-1] + pd.offsets.MonthBegin(1))
            ]
            if not len(full_index):
                write_status(experiment=name, unit=u, status="no_recipient_observations_in_period")
                continue
            if not error_parts[u]:
                write_status(
                    experiment=name,
                    unit=u,
                    status="no_scored_recipient_history",
                    model=str(ud / "model"),
                )
                continue
            timeline_features = (
                pd.concat(feature_parts[u]).sort_index().reindex(full_index)
                if train_classifiers
                else None
            )
            residuals = pd.concat(error_parts[u]).sort_index().reindex(full_index)
            residuals.to_parquet(ud / "prequential_errors.parquet")
            if prediction_parts[u]:
                pd.concat(prediction_parts[u]).sort_index().reindex(full_index).to_parquet(
                    ud / "prequential_predictions.parquet"
                )
            pd.DataFrame(prediction_diagnostics[u]).to_csv(
                ud / "prediction_diagnostics.csv", index=False, encoding="utf-8-sig"
            )
            with progress.stage(name + f" · {u} · тревоги, метрики и отчёты"):
                timelines = {}
                for view, parts in pieces[u].items():
                    data = pd.concat(parts).sort_index().reindex(full_index)
                    data["eligible"] = selected[u]["eligible"].reindex(full_index).fillna(False)
                    data["background_eligible"] = (
                        background_mask(selected[u], cfg).reindex(full_index).fillna(False)
                    )
                    data["load_observed"] = (
                        selected[u]["cleaned"][selected[u]["load"]].reindex(full_index).notna()
                    )
                    for b in cfg["alarm_budgets"]:
                        threshold = data["threshold_budget_" + str(b)]
                        ratio = data.smoothed / threshold.where(np.isfinite(threshold))
                        stream, episodes = alarm_stream(ratio, view_policy(cfg, view))
                        scored = data.assign(
                            threshold=threshold,
                            threshold_status=data.get("threshold_status_budget_" + str(b)),
                            ratio=ratio,
                            active=stream.active,
                            notification=stream.notification,
                        )
                        metrics, events = evaluate(scored, selected[u]["events"], cfg, start=first)
                        summaries.append(
                            dict(experiment=name, unit=u, view=view, budget=b, **metrics)
                        )
                        period_summaries.extend(
                            period_metrics(
                                scored,
                                selected[u]["events"],
                                cfg,
                                first,
                                name,
                                u,
                                view,
                                b,
                                "adaptive",
                            )
                        )
                        slug = view.replace(":", "_") + "__" + str(b)
                        scored.to_parquet(ud / (slug + ".parquet"))
                        episodes.to_csv(
                            ud / (slug + "_alarms.csv"), index=False, encoding="utf-8-sig"
                        )
                        events.to_csv(
                            ud / (slug + "_events.csv"), index=False, encoding="utf-8-sig"
                        )
                        if b == cfg["alarm_budget"]:
                            timelines[view] = scored
                if train_classifiers:
                    from ..risk.residual_dataset import alarm_features

                    timeline_features = alarm_features(
                        timeline_features, timelines["mean::instant"], cfg
                    )
                    timeline_features.to_parquet(ud / "interpretation_features.parquet")
                    write_catalog(timelines, timeline_features, selected[u], cfg, ud)
                frozen_folder = ud / "frozen"
                frozen_folder.mkdir(exist_ok=True)
                for view, parts in frozen_pieces[u].items():
                    data = pd.concat(parts).sort_index().reindex(full_index)
                    data["eligible"] = selected[u]["eligible"].reindex(full_index).fillna(False)
                    data["background_eligible"] = (
                        background_mask(selected[u], cfg).reindex(full_index).fillna(False)
                    )
                    data["load_observed"] = (
                        selected[u]["cleaned"][selected[u]["load"]].reindex(full_index).notna()
                    )
                    for budget in cfg["alarm_budgets"]:
                        threshold = data["threshold_budget_" + str(budget)]
                        ratio = data.smoothed / threshold.where(np.isfinite(threshold))
                        stream, episodes = alarm_stream(ratio, view_policy(cfg, view))
                        scored = data.assign(
                            threshold=threshold,
                            threshold_status=data.get("threshold_status_budget_" + str(budget)),
                            ratio=ratio,
                            active=stream.active,
                            notification=stream.notification,
                        )
                        metrics, _ = evaluate(scored, selected[u]["events"], cfg, start=first)
                        frozen_summaries.append(
                            dict(
                                experiment=name,
                                unit=u,
                                view=view,
                                budget=budget,
                                policy="frozen_initial",
                                **metrics,
                            )
                        )
                        period_summaries.extend(
                            period_metrics(
                                scored,
                                selected[u]["events"],
                                cfg,
                                first,
                                name,
                                u,
                                view,
                                budget,
                                "frozen_initial",
                            )
                        )
                        slug = view.replace(":", "_") + "__" + str(budget)
                        scored.to_parquet(frozen_folder / (slug + ".parquet"))
                        episodes.to_csv(
                            frozen_folder / (slug + "_alarms.csv"),
                            index=False,
                            encoding="utf-8-sig",
                        )
            write_status(experiment=name, unit=u, status="complete", model=str(ud / "model"))
        pd.DataFrame(summaries).to_csv(root / "comparison.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(frozen_summaries).to_csv(
            root / "comparison_frozen.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(period_summaries).to_csv(
            root / "comparison_periods.csv", index=False, encoding="utf-8-sig"
        )
        if report:
            report.safely("finish", name, spec, progress)

    def guarded_steps(self):
        spec = self.spec
        root, progress, report = (self.session.root, self.session.progress, self.session.report)
        write_status = self.session.ledger.write
        name = experiment_name(spec)
        write_status(experiment=name, status="running", reason="")
        try:
            yield from self.steps()
        except Exception as exc:
            error = type(exc).__name__ + ": " + str(exc)
            dest = root / "experiments" / name
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            write_status(experiment=name, status="failed", reason=error)
            progress.say(
                "Ошибка эксперимента "
                + name
                + ": "
                + error
                + ". Остальные эксперименты продолжаются.",
                status="experiment_failed",
            )
            if report:
                report.safely("finish", name, spec, progress, available=False)
