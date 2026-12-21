"""Risk Workflow."""

import json
from pathlib import Path

import pandas as pd

from ..artifacts.catalog import experiment_directories
from ..reporting.notebook import show_feature_importance, show_table


def run_interpretation(
    cfg,
    contexts,
    enabled=True,
    as_of=None,
    attach=False,
    live_report=None,
    risk_history=False,
    reuse_monthly=True,
):
    if reuse_monthly:
        return _monthly_interpretation_report(cfg, contexts, enabled, as_of, attach, live_report)
    from ..reporting.progress import Progress
    from ..risk.residual_experiments import train, train_risk_group

    rows = []
    items = experiment_directories(cfg)
    shared = {}
    histories = {}
    readiness = []
    from ..reporting.risk import readiness_rows
    from ..risk.residual_history import build_risk_history

    progress = Progress(Path(cfg["output"])) if enabled else None
    if enabled and cfg["risk_policy"]["scope"] == "group":
        families = {}
        for item in items:
            spec = json.loads(
                (item["directory"].parent / "experiment.json").read_text(encoding="utf-8")
            )
            key = (
                spec.get("group", ""),
                item["method"],
                item["variant"],
                spec.get("horizon", 0),
                item["scenario"],
                "+".join(spec.get("sources", [])) if item["scenario"] == "transfer" else "",
                tuple(sorted(spec.get("aakr_policy", {}).items())),
            )
            families.setdefault(key, []).append(item)
        for key, members in families.items():
            if live_report:
                live_report.safely("select_items", members, progress)
            date = (
                pd.Timestamp(as_of)
                if as_of
                else max((contexts[i["unit"]]["frame"].index[-1] for i in members))
            )
            with progress.stage(
                "Классификаторы риска · группа " + ", ".join(sorted({i["unit"] for i in members}))
            ):
                result = train_risk_group(cfg, members, contexts, date)
            for item in members:
                shared[str(item["directory"])] = (result, date)
            if risk_history:
                historical = build_risk_history(
                    cfg,
                    members,
                    contexts,
                    date,
                    progress,
                    on_update=lambda done, total: progress.set_detail(
                        "История риска: " + str(done) + "/" + str(total),
                        risk_done=done,
                        risk_total=total,
                    ),
                )
                for item in members:
                    histories[str(item["directory"])] = historical.get(item["unit"])
    for item in items:
        if enabled:
            if live_report:
                live_report.safely("select_items", [item], progress)
            date = pd.Timestamp(as_of) if as_of else contexts[item["unit"]]["frame"].index[-1]
            result = shared.get(str(item["directory"]))
            if result:
                date = result[1]
            with progress.stage("Интерпретация · " + item["experiment"] + " · " + item["unit"]):
                statuses = train(
                    cfg,
                    item["directory"],
                    item["unit"],
                    date,
                    attach=attach,
                    contexts=contexts,
                    risk_statuses=result[0] if result else None,
                )
            if risk_history and (not result):
                historical = build_risk_history(
                    cfg,
                    [item],
                    contexts,
                    date,
                    progress,
                    on_update=lambda done, total: progress.set_detail(
                        "История риска: " + str(done) + "/" + str(total),
                        risk_done=done,
                        risk_total=total,
                    ),
                )
                histories[str(item["directory"])] = historical.get(item["unit"])
        else:
            path = item["directory"] / "interpretation_status.json"
            statuses = (
                json.loads(path.read_text(encoding="utf-8"))
                if path.exists()
                else {"all": {"status": "not_run"}}
            )
        for head, status in statuses.items():
            rows.append(dict(experiment=item["experiment"], unit=item["unit"], head=head, **status))
        ready = readiness_rows(statuses, cfg)
        if len(ready):
            ready.insert(0, "котёл", item["unit"])
            ready.insert(0, "эксперимент", item["experiment"])
            readiness.append(ready)
            ready.to_csv(
                item["directory"] / "classifier_readiness.csv", index=False, encoding="utf-8-sig"
            )
        if live_report:
            live_report.safely(
                "risk",
                item,
                statuses,
                histories.get(str(item["directory"])),
                contexts[item["unit"]],
            )
    result = pd.DataFrame(rows)
    if progress:
        from ..reporting.progress_display import notebook_display

        progress.view = notebook_display()
        progress.say("Интерпретация завершена", status="complete")
    if readiness:
        table = pd.concat(readiness, ignore_index=True)
        table.to_csv(
            Path(cfg["output"]) / "classifier_readiness.csv", index=False, encoding="utf-8-sig"
        )
        show_table("Готовность риска: независимые группы и чего не хватает", table, True)
    show_table("Интерпретация смысла и предаварийного риска", result, True)
    shown = set()
    directories = {(i["experiment"], i["unit"]): i["directory"] for i in items}
    for row in rows:
        if row.get("status") not in ("trained", "trained_uncalibrated"):
            continue
        folder = (
            Path(row["shared_head"]).parent
            if row.get("shared_head")
            else directories[row["experiment"], row["unit"]] / "interpretation" / row["head"]
        )
        path = folder / "feature_importance.csv"
        if path not in shown:
            show_feature_importance(path, title=row["unit"] + " · " + row["head"])
            shown.add(path)
    return result


def _monthly_interpretation_report(cfg, contexts, enabled, as_of, attach, live_report):
    """Section 7 reads the risk trained in section 3; only reviewed causes fit here."""
    from ..reporting.progress import Progress
    from ..reporting.risk import readiness_rows
    from ..risk.monthly import saved_monthly_statuses
    from ..risk.residual_experiments import train
    from ..risk.residual_history import read_risk_timeline

    items = experiment_directories(cfg)
    rows = []
    ready = []
    shown = set()
    progress = Progress(Path(cfg["output"])) if enabled else None
    for item in items:
        if as_of is not None:
            date = pd.Timestamp(as_of)
        elif cfg["risk_policy"]["scope"] == "group":
            spec = json.loads(
                (item["directory"].parent / "experiment.json").read_text(encoding="utf-8")
            )
            units = cfg["groups"].get(spec.get("group"), [item["unit"]])
            date = max((contexts[u]["frame"].index[-1] for u in units))
        else:
            date = contexts[item["unit"]]["frame"].index[-1]
        statuses = saved_monthly_statuses(item["directory"], date)
        if statuses is None:
            statuses = {
                f"risk_{h}h": {
                    "status": "requires_monthly_training",
                    "detail": "Выполните раздел 3: риск обучается вместе с детекторами по месяцам.",
                }
                for h in cfg["risk_horizons"]
            }
        if enabled:
            with progress.stage(
                "Проверенные причины · " + item["experiment"] + " · " + item["unit"]
            ):
                statuses = train(
                    cfg,
                    item["directory"],
                    item["unit"],
                    date,
                    attach=attach,
                    contexts=contexts,
                    risk_statuses=statuses,
                )
        for head, status in statuses.items():
            rows.append(dict(experiment=item["experiment"], unit=item["unit"], head=head, **status))
        for head, status in statuses.items():
            if status.get("status") not in ("trained", "trained_uncalibrated"):
                continue
            folder = (
                Path(status["shared_head"]).parent
                if status.get("shared_head")
                else item["directory"] / "interpretation" / head
            )
            path = folder / "feature_importance.csv"
            if path.exists() and path not in shown:
                show_feature_importance(
                    path, title=head + " · версия на " + str(status.get("available_at", date))
                )
                shown.add(path)
        table = readiness_rows(statuses, cfg)
        if len(table):
            table.insert(0, "котёл", item["unit"])
            table.insert(0, "эксперимент", item["experiment"])
            ready.append(table)
        if live_report:
            history = read_risk_timeline(item["directory"], cfg, contexts[item["unit"]])
            live_report.safely("set_monthly_risk", item, statuses, history)
    if progress:
        progress.say("Риск прочитан из раздела 3; разбор причин завершён", status="complete")
    result = pd.DataFrame(rows)
    if ready:
        show_table(
            "Готовность помесячного риска из раздела 3", pd.concat(ready, ignore_index=True), True
        )
    show_table("Классификаторы: помесячный риск и подтверждённые причины", result, True)
    return result
