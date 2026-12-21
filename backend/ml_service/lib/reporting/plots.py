"""Plots of current preparation and saved timelines; no fitting or threshold changes."""

from pathlib import Path

import numpy as np
import pandas as pd


def aakr_support_figure(timeline):
    """Saved per-hour support and selected bandwidth, not the latest model's values."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(14, 6), sharex=True)
    axes[0].plot(
        timeline.index,
        timeline.aakr_context_distance,
        lw=0.7,
        label="Расстояние до нормальных условий",
    )
    axes[0].plot(
        timeline.index, timeline.aakr_support_limit, lw=0.8, ls="--", label="Граница поддержки"
    )
    axes[0].set_yscale("symlog", linthresh=0.01)
    axes[1].plot(
        timeline.index,
        timeline.aakr_effective_context_analogs,
        lw=0.7,
        label="Эффективное число аналогов по условиям",
    )
    axes[2].step(
        timeline.index, timeline.aakr_bandwidth, where="post", lw=0.8, label="Ширина ядра h"
    )
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_preparation(context):
    """Draw the actual prepared load and threshold, without reading a cached PNG."""
    import matplotlib.pyplot as plt

    c = context
    units = c.get("declared_units", {}).get(c["load"], "")
    value = f"{c['threshold']:g}"
    threshold_label = f"Порог работы = {value}" + (f" {units}" if units else "")
    source = {"manual": "задан вручную", "initial_past": "рассчитан автоматически"}.get(
        c["threshold_source"], c["threshold_source"]
    )
    has_currents = any(
        (
            d.get("threshold") is not None
            for d in c.get("regime_spec", {}).get("channels", {}).values()
        )
    )
    fig, axes = plt.subplots(
        3 if has_currents else 2, 1, figsize=(15, 8 if has_currents else 6), sharex=True
    )
    axes[0].plot(c["frame"].index, c["frame"][c["load"]], linewidth=0.6, label=c["load"])
    axes[0].axhline(c["threshold"], color="red", label=threshold_label)
    off = c["threshold"] * c.get("regime_policy", {}).get("off_fraction", 0.9)
    if off != c["threshold"]:
        axes[0].axhline(off, color="gray", linestyle="--", label=f"Граница выключения = {off:g}")
    axes[0].set_title(f"{c['unit']} · {threshold_label} · {source}")
    axes[0].set_ylabel("Нагрузка" + (f", {units}" if units else ""))
    axes[0].legend()
    modes = {"стоит": 0, "неизвестно": 1, "пуск": 2, "работа": 3}
    axes[1].step(c["frame"].index, c["regime"]["mode"].map(modes), where="post")
    axes[1].set_yticks(list(modes.values()), list(modes))
    if has_currents:
        for key, label in [
            ("mill", "Пылесистема: ММТ / МВ"),
            ("feeder", "Питатели угля"),
            ("draft", "Тягодутьевые приводы"),
        ]:
            col = "evidence::" + key + "_active"
            if col in c["regime"]:
                axes[2].step(c["regime"].index, c["regime"][col], where="post", label=label)
        conflict = c["regime"].get("evidence_conflict", pd.Series(False, index=c["frame"].index))
        axes[2].scatter(
            c["regime"].index[conflict],
            np.zeros(int(conflict.sum())),
            s=8,
            color="red",
            label="Противоречие нагрузки и токов",
        )
        axes[2].set_ylabel("Число включённых")
        axes[2].legend(fontsize=8)
    for event in c["events"].itertuples():
        axes[0].axvspan(
            event.start, event.end, color="red" if event.type == "Авария" else "gray", alpha=0.15
        )
    fig.tight_layout()
    return fig


def plot_timeline(directory, view="mean::instant", budget=1.0, start=None, end=None):
    import matplotlib.pyplot as plt

    directory = Path(directory)
    slug = view.replace(":", "_") + "__" + str(float(budget))
    d = pd.read_parquet(directory / (slug + ".parquet"))
    d = d.loc[start:end]
    if d.empty:
        raise ValueError("No timeline rows in this interval")
    fig, axes = plt.subplots(
        3, 1, figsize=(15, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1, 2]}
    )
    axes[0].plot(d.index, d.smoothed, linewidth=0.7, label="Сглаженное отклонение")
    threshold = d["threshold"] if "threshold" in d else d["threshold_budget_" + str(float(budget))]
    axes[0].step(
        d.index,
        threshold.where(np.isfinite(threshold)),
        where="post",
        color="red",
        linestyle="--",
        label="Порог тревоги",
    )
    axes[0].fill_between(
        d.index,
        0,
        1,
        where=d.active.fillna(False).to_numpy(bool),
        transform=axes[0].get_xaxis_transform(),
        color="red",
        alpha=0.12,
        label="Подтверждённая тревога",
    )
    notice = d.loc[d.notification.fillna(False)]
    axes[0].scatter(notice.index, notice.smoothed, color="red", s=18, label="Уведомление", zorder=3)
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].set_title(
        f"{directory.name} · {directory.parent.name} · {view} · бюджет {budget}/720 ч"
    )
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].plot(d.index, d.coverage * 100, label="Доля доступных проверяемых датчиков")
    axes[1].set_ylim(-3, 103)
    axes[1].set_ylabel("Покрытие, %")
    axes[1].legend(fontsize=8)
    errors = pd.read_parquet(directory / "prequential_errors.parquet").loc[d.index]
    cols = errors.abs().quantile(0.9).nlargest(min(4, len(errors.columns))).index
    for c in cols:
        axes[2].plot(errors.index, errors[c], linewidth=0.6, label=c)
    axes[2].set_ylabel("Знаковый остаток")
    axes[2].legend(loc="upper left", fontsize=8)
    audit = directory.parents[2] / "audit" / directory.name
    events_path = audit / "events_to_review.csv"
    if events_path.exists():
        events = pd.read_csv(events_path, parse_dates=["start", "end"])
        for event in events.itertuples():
            if event.start > d.index[-1] or event.end < d.index[0]:
                continue
            for ax in axes:
                ax.axvspan(
                    event.start,
                    event.end,
                    color="red" if event.type == "Авария" else "gray",
                    alpha=0.1,
                )
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig
