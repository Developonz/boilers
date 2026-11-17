"""Reporting Timeline."""

import numpy as np
import pandas as pd

from ..events.intervals import label_intervals as _intervals
from ..events.journal import STATE, anomalies


def timeline_figure(timeline, context, cfg, branch, title, start, end, budget):
    """Actual dataset labels on the whole source period, without alarm shading."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    d = timeline.loc[start:end]
    fig, axes = plt.subplots(
        3, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1.5]}
    )
    threshold = d.get(
        "threshold_budget_" + str(float(budget)),
        d.get("threshold", pd.Series(np.nan, index=d.index)),
    )
    axes[0].plot(d.index, d.smoothed, lw=0.7, label="Сглаженное отклонение")
    axes[0].step(
        d.index,
        threshold.where(np.isfinite(threshold)),
        where="post",
        color="red",
        ls="--",
        lw=0.9,
        label="Порог",
    )
    notices = d.loc[d.notification.fillna(False) & d.smoothed.notna()]
    axes[0].scatter(notices.index, notices.smoothed, s=12, color="red", label="Уведомление модели")
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].set_ylabel("Отклонение")
    axes[0].set_title(title)
    axes[1].plot(d.index, d.ratio, lw=0.7, label="Отклонение / порог")
    axes[1].axhline(1, color="red", ls="--")
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_ylabel("Отклонение / порог")
    key = "Состояние" if branch == "old" else STATE
    labels = context["frame"][key].reindex(d.index)
    colors = {
        "Работа": "#8fd19e",
        "Плановый ремонт": "#f2c14e",
        "Аварийный ремонт": "#e15759",
        "Резерв": "#b8c6db",
        "Авария": "#b10026",
        "Останов": "#4393c3",
        "Резерв/прогрев": "#fddbc7",
        "Пуск/растопка": "#ff7f00",
        "Нет данных": "#eeeeee",
        "Нет разметки": "#eeeeee",
        "": "#eeeeee",
    }
    handles = {}
    step = pd.Timedelta(cfg["step"])
    for a, b, state in _intervals(labels, step):
        color = colors.get(state, "#dddddd")
        for ax in axes[:2]:
            ax.axvspan(a, b, color=color, alpha=0.1)
        axes[2].axvspan(a, b, color=color, alpha=0.85)
        handles.setdefault(state, Patch(color=color, label=state or "Нет разметки"))
    if branch == "journal":
        marked = anomalies(context["frame"]).reindex(d.index).fillna(False)
        for a, b, _ in _intervals(pd.Series("Аномалия", index=d.index[marked]), step):
            for ax in axes:
                ax.axvspan(a, b, color="#762a83", alpha=0.25)
        if marked.any():
            handles["Аномалия"] = Patch(color="#762a83", label="Ж_аномалия = 1")
    axes[2].set_yticks([])
    axes[2].set_ylabel("По заявкам" if branch == "old" else "По журналу")
    axes[2].legend(handles=list(handles.values()), fontsize=8, ncol=3, loc="upper left")
    for ax in axes:
        ax.grid(alpha=0.15)
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    axes[2].set_xlim(pd.Timestamp(start), pd.Timestamp(end) + step)
    fig.tight_layout()
    return fig
