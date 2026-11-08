"""Inline-only-on-demand plots and readable all-recipient time-to-failure reports."""

import json
from html import escape
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from ..config import lifetime_options
from ..risk.lifetime.regressor import load_regressor, validate_scores
from .html import details, figure_html, read_csv, show_html, table


def data_report(dataset, partitions, bounds):
    show_html(
        "<h3>Данные и общие календарные границы</h3>"
        + "<p>"
        + escape(str({k: str(v) for k, v in bounds.items()}))
        + "</p>"
        + table("Источники и отдельные события по всем котлам", dataset.audit, True)
        + table("Состав train / validation / test по каждому котлу", partitions, True)
        + table(f"Все признаки: {len(dataset.features.columns)}", dataset.schema)
        + table(
            "Пример входной строки", dataset.features.head(5).drop(columns="unit").reset_index()
        )
    )
    print(
        f"Матрица моментов прогноза: {len(dataset.features):,} строк × {len(dataset.features.columns):,} признаков; "
        f"{dataset.features.memory_usage(deep=True).sum() / 1024**2:.1f} МиБ"
    )
    print("Размер группы определяется котлами; число независимых аварий не равно числу строк.")


def _plot(part, unit, target, regressor=None):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True, constrained_layout=True)
    times = part.index.get_level_values("time")
    if regressor is not None:
        title = regressor.get("source", regressor["scores"].attrs.get("regressor_source", {})).get(
            "method", "регрессора"
        )
        score = regressor["scores"].loc[times.min() : times.max()]
        if {"smoothed", "threshold"}.issubset(score):
            axes[0].plot(
                score.index, score.smoothed, label="Сглаженное отклонение " + title, lw=0.8
            )
            axes[0].plot(
                score.index,
                score.threshold,
                color="red",
                linestyle="--",
                label="Выбранный порог " + title,
            )
        else:
            axes[0].plot(score.index, score.ratio, label="Отклонение " + title + " / порог", lw=0.8)
            axes[0].axhline(1.0, color="red", linestyle="--", label="Выбранный порог " + title)
    else:
        axes[0].text(
            0.02,
            0.5,
            "Оценки выбранного регрессора недоступны для графика",
            transform=axes[0].transAxes,
        )
    for _, cycle in part.groupby("cohort", sort=False):
        t = cycle.index.get_level_values("time")
        axes[1].plot(t, cycle.predicted_hours, color="tab:blue", marker=".", markersize=3, lw=0.7)
        axes[1].plot(t, cycle.conditional_hours, color="tab:orange", linestyle=":", lw=0.7)
        known = cycle.outcome.eq(1)
        axes[1].plot(t[known], cycle.loc[known, "duration_hours"], color="black", lw=1.2)
        valid = cycle.lower_hours.notna() & cycle.upper_hours.notna()
        axes[1].fill_between(
            t, cycle.lower_hours, cycle.upper_hours, where=valid, color="tab:blue", alpha=0.13
        )
    for field in (c for c in part if c.startswith("risk_") and c.endswith("h")):
        axes[2].plot(times, part[field], marker=".", markersize=2, lw=0.7, label=field)
    for row in (
        part.loc[part.outcome.gt(0), ["outcome_at", "outcome"]].drop_duplicates().itertuples()
    ):
        for ax in axes:
            ax.axvline(
                row.outcome_at, color="red" if row.outcome == 1 else "grey", alpha=0.5, lw=0.8
            )
    axes[0].set_title(unit + ": только будущая тестовая история")
    axes[0].set_ylabel("Отклонение регрессора")
    axes[1].set_ylabel("Осталось часов")
    axes[1].set_title(
        "Синий — медиана; полоса — 10–90%; чёрный — фактическое время до аварии; "
        "оранжевый — срок при условии аварии внутри горизонта",
        fontsize=9,
    )
    axes[2].set_ylabel("Вероятность аварии")
    axes[2].set_ylim(0, 1)
    for ax in axes:
        ax.grid(alpha=0.2)
    if regressor is not None:
        axes[0].legend(loc="upper right", fontsize=8)
    axes[2].legend(loc="upper right", fontsize=8)
    return figure_html(fig, target)


def render_lifetime(output, regressor=None, **legacy):
    """Can run after kernel restart/interruption: no fitting, no source telemetry."""
    root = Path(output)
    if legacy:
        if set(legacy) != {"aakr"} or regressor is not None:
            raise TypeError("Передайте regressor= с выбранным источником отклонений")
        regressor = legacy["aakr"]
    index = read_csv(root / "experiment_index.csv")
    if index.empty:
        print("Пока нет сохранённых экспериментов.")
        return pd.DataFrame()
    summary, candidates = [], []
    last_source, streams = None, {}
    for item in index.to_dict("records"):
        folder = Path(item["folder"])
        if not folder.is_dir():
            parts = (
                PureWindowsPath(item["folder"]).parts if "\\" in item["folder"] else folder.parts
            )
            if "experiments" in parts:
                folder = root.joinpath(*parts[parts.index("experiments") :])
        try:
            report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
            if report["fingerprint"] != item.get("fingerprint"):
                raise ValueError("Сохранённые отчёты относятся к другой версии весов")
            if any(
                report["bounds"][k] != item.get(k)
                for k in ("train_end", "validation_end", "test_end")
            ):
                raise ValueError("Тестовый период изменён; отчёт ещё не досчитан для новых границ")
            metrics = read_csv(folder / "metrics.csv")
            data = pd.read_parquet(folder / "predictions.parquet")
        except (OSError, ValueError, KeyError) as exc:
            show_html(
                details(
                    f"{item['training_method']} · {item['family']} · {item['model']} · {item['feature_set']}",
                    "<p>"
                    + escape(str(item.get("reason", str(exc))))
                    + "</p>"
                    + table("Сохранённая модель", pd.DataFrame([item])),
                )
            )
            continue
        identity = {key: item[key] for key in ("training_method", "family", "model", "feature_set")}
        identity["source_id"] = (
            item["source_id"] if pd.notna(item.get("source_id")) else "legacy_aakr"
        )
        identity["validation_end"] = item["validation_end"]
        wanted = {
            k: item.get("regressor_" + k)
            for k in ("method", "variant", "scenario", "horizon", "view")
        }
        valid_source = all(pd.notna(v) for v in wanted.values())
        identity.update({"regressor_" + k: v for k, v in wanted.items()})
        if last_source != identity["source_id"]:
            last_source, streams = identity["source_id"], {}
        for unit in json.loads(item["units"]):
            if unit in streams or not valid_source:
                continue
            provided = (regressor or {}).get(unit)
            try:
                if provided:
                    validate_scores(
                        provided["scores"], {**wanted, "unit": unit}, require_source=True
                    )
                    if (
                        provided["scores"].attrs["regressor_source"].get("selection_id")
                        == identity["source_id"]
                    ):
                        streams[unit] = provided
                        continue
            except ValueError:
                pass
            if pd.notna(item.get("regressor_root")):
                try:
                    opts = lifetime_options(
                        {"regressor_" + k: v for k, v in wanted.items()}
                        | {
                            "regressor_root": item["regressor_root"],
                            "regressor_experiments": json.loads(
                                item.get("regressor_experiments", "{}")
                            ),
                        }
                    )
                    loaded, _ = load_regressor({unit: None}, opts)
                    streams.update(loaded)
                except (OSError, ValueError, KeyError):
                    pass
        for key, value in identity.items():
            metrics[key] = value
        summary.append(metrics)
        validation = metrics.loc[
            metrics.partition.eq("validation")
            & metrics.unit.eq("ALL")
            & metrics["sample"].eq("all")
        ]
        if len(validation):
            cols = [c for c in validation if c.startswith("brier_")]
            score = validation[cols].mean(axis=1).iloc[0] if cols else np.nan
            candidates.append(
                dict(**identity, validation_brier=score, model_dir=item.get("model_dir"))
            )
        blocks = [
            "<p>Часы относятся к текущему рабочему циклу. Красные линии — аварийные остановы; "
            "серые — другие известные остановы. Оранжевый срок условный: если авария произойдёт внутри горизонта. "
            "Отсутствие медианы означает, что вероятность аварии до конца горизонта не достигла 50%.</p>"
        ]
        for unit in json.loads(item["units"]):
            selected = metrics.loc[metrics.unit.eq(unit) & metrics.partition.eq("test")]
            part = data.loc[
                (data.index.get_level_values("unit") == unit) & data.partition.eq("test")
            ]
            body = table("Метрики котла: все обновления и первое срабатывание", selected, True)
            if not part.empty:
                body += _plot(part, unit, folder / (unit + "_test.png"), streams.get(unit))
                body += table(
                    "Примеры прогнозов и фактических исходов", part.reset_index().head(30)
                )
            else:
                body += "<p>В тесте нет подходящих моментов прогноза; котёл остаётся в отчёте.</p>"
            blocks.append(details(unit, body))
        blocks.append(table("Ненулевая важность признаков", read_csv(folder / "importance.csv")))
        caption = " · ".join(
            str(item[k]) for k in ("training_method", "family", "model", "feature_set")
        )
        caption += " · источник: " + (
            "без регрессора"
            if identity["source_id"] == "raw"
            else (
                " / ".join(
                    str(wanted[k]) for k in ("method", "variant", "scenario", "horizon", "view")
                )
                if valid_source
                else "AAKR (старый пакет)"
            )
        )
        show_html(details(caption, "".join(blocks)))
    result = pd.concat(summary, ignore_index=True) if summary else pd.DataFrame()
    if len(result):
        result.to_csv(root / "all_metrics.csv", index=False, encoding="utf-8-sig")
        test = result.loc[result.partition.eq("test") & result["sample"].eq("all")]
        fields = [
            c
            for c in (
                "training_method",
                "family",
                "model",
                "feature_set",
                "regressor_method",
                "regressor_variant",
                "regressor_scenario",
                "regressor_horizon",
                "regressor_view",
                "unit",
                "rows",
                "failure_events",
                "registry_failure_events",
                "gate_failure_event_coverage",
                "mae_hours",
                "conditional_mae_hours",
                "failure_time_estimate_fraction",
                "within_24h",
                "overestimate_24h_fraction",
                "brier_168h",
                "ap_168h",
                "random_ap_168h",
                "cause_specific_cindex",
            )
            if c in test
        ]
        show_html(table("Общая тестовая таблица: все котлы и группы", test[fields], True))
        choices = pd.DataFrame(candidates)
        if len(choices):
            choices = (
                choices.dropna(subset=["validation_brier"])
                .sort_values("validation_brier")
                .groupby(["training_method", "family", "source_id", "validation_end"], sort=False)
                .head(1)
            )
            choices.to_csv(root / "validation_choices.csv", index=False, encoding="utf-8-sig")
            show_html(table("Выбор по прошлой validation — test в выборе не участвует", choices))
    show_html(table("Все сохранённые пакеты", read_csv(root / "lifetime_models.csv")))
    return result
