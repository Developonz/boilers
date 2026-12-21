"""Shared time and deviation axes for saved and live plots."""

import matplotlib.dates as mdates
import numpy as np
from matplotlib.ticker import FuncFormatter


def date_axis(ax):
    loc = mdates.AutoDateLocator(minticks=5, maxticks=12)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def _score_scale(ax, values):
    """Keep the current scale: linear to 1, compressed above 1; no peak clipping."""
    peak = float(values.max()) if values.notna().any() else 1.0
    ax.set_yscale("symlog", linthresh=1.0, linscale=1.0)
    ax.set_ylim(0, max(1.5, peak * 1.15))
    ticks = [0.0, 0.5, 1.0, 2.0, 5.0] + [
        10.0**p for p in range(1, max(1, int(np.ceil(np.log10(max(peak, 1.0))))) + 1)
    ]
    ticks = sorted(set((t for t in ticks if t <= ax.get_ylim()[1])))
    ax.set_yticks(ticks if len(ticks) < 12 else [0.0, 1.0] + ticks[3 :: max(1, len(ticks) // 8)])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
