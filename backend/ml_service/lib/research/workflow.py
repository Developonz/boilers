"""Research Workflow."""

from pathlib import Path

import pandas as pd

from ..artifacts.catalog import experiment_directories
from ..reporting.notebook import show_table


def run_research(cfg, contexts, options, detail_dir=None):
    from ..research.experiments import ensemble_features, sensitivity, survival_experiment

    rows = []
    for unit, context in contexts.items():
        if not any((i["unit"] == unit for i in experiment_directories(cfg))):
            continue
        features = None
        if options.get("ensemble") or options.get("survival"):
            features = ensemble_features(Path(cfg["output"]), unit)
            directory = Path(cfg["output"]) / "investigations" / unit / "ensemble"
            directory.mkdir(parents=True, exist_ok=True)
            features.to_parquet(directory / "ensemble_features.parquet")
            rows.append(
                dict(
                    unit=unit,
                    task="ensemble",
                    status="ready",
                    rows=len(features),
                    features=len(features.columns),
                )
            )
            show_table(
                unit + " · совместные признаки детекторов, последние 168 строк",
                features.tail(168).rename_axis("time").reset_index(),
            )
        if options.get("survival"):
            f = features.loc[context["eligible"].reindex(features.index).fillna(False)]
            date = (
                pd.Timestamp(options["as_of"])
                if options.get("as_of")
                else context["frame"].index[-1]
            )
            status = survival_experiment(
                f,
                context["events"],
                cfg,
                date,
                context["frame"].index[-1],
                Path(cfg["output"]) / "investigations" / unit / "survival",
                observed=context["cleaned"][context["load"]].notna(),
            )
            rows.append(dict(unit=unit, task="survival", **status))
    if options.get("sensitivity"):
        if not detail_dir:
            raise ValueError("Выберите рассчитанный эксперимент в DETAIL")
        directory = Path(detail_dir)
        unit = next((i["unit"] for i in experiment_directories(cfg) if i["directory"] == directory))
        from ..inference.runner import _runtime

        with _runtime(directory / "model", "incremental") as (model, _):
            sensor = options.get("sensor")
            if sensor not in model.cols:
                raise ValueError(
                    "Выберите sensor из списка проверяемых каналов: " + str(model.cols)
                )
            if not options.get("start"):
                raise ValueError("Укажите start для искусственного нарушения")
            start = pd.Timestamp(options["start"])
            if start < model.state["cutoff"]:
                raise ValueError("Искусственное нарушение должно начинаться после даты модели")
            table = sensitivity(
                model,
                contexts[unit]["frame"],
                sensor,
                start,
                cfg,
                Path(cfg["output"]) / "investigations" / unit / "sensitivity",
            )
            show_table("Чувствительность к искусственным нарушениям", table, True)
            rows.append(
                dict(unit=unit, task="sensitivity", status="synthetic_only", rows=len(table))
            )
    result = pd.DataFrame(rows)
    show_table("Дополнительные исследования", result, True)
    if not rows:
        print(
            "Дополнительные исследования выключены в RESEARCH; основные отчёты уже выведены выше."
        )
    return result
