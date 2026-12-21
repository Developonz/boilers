"""Hourly alarm evaluation populations, independent of display and model fitting."""

import numpy as np
import pandas as pd


def hourly_examples(timeline, events, cfg, start, end=None):
    """Exactly the hourly ranking population used by alarm_scores.evaluate.

    Positive = an eligible score in the configured pre-failure window; negative
    = eligible observed background. Neutral/unknown intervals are excluded.
    This is not a classifier ground truth for arbitrary types of anomaly.
    """
    ix = timeline.index
    end = pd.Timestamp(end) if end is not None else ix[-1] + pd.Timedelta(cfg["step"])
    valid = (
        timeline.score.notna()
        & np.isfinite(timeline.ratio)
        & (ix >= pd.Timestamp(start))
        & (ix < end)
    )
    positive = pd.Series(False, index=ix)
    background = pd.Series(True, index=ix)
    uncertain = positive.copy()
    for e in events.itertuples():
        if pd.isna(e.stop):
            continue
        if e.type == "Неизвестно":
            uncertain |= (ix >= e.stop - pd.Timedelta(days=cfg["pre_window_days"])) & (ix < e.stop)
        if e.type != "Авария":
            continue
        positive |= (ix >= e.stop - pd.Timedelta(days=cfg["pre_window_days"])) & (
            ix < e.stop - pd.Timedelta(hours=cfg["min_lead_hours"])
        )
        background &= ~(
            (ix >= e.stop - pd.Timedelta(days=cfg["pre_window_days"] + cfg["neutral_days"]))
            & (ix < e.stop)
        )
    background &= (
        valid
        & ~uncertain
        & timeline.get("background_eligible", pd.Series(True, index=ix)).fillna(False)
    )
    take = (positive | background) & valid
    return (
        positive.loc[take].astype(int),
        timeline.loc[take, "ratio"],
        timeline.loc[take, "active"].fillna(False).astype(int),
    )
