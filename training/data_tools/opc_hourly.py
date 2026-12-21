"""Time-weighted aggregation shared by the OPC importers."""

import numpy as np
import pandas as pd

MIN_COVERAGE = 0.5
STATUS_GOOD = 192


def _hour_integrals(ts, ends, w, edges):
    """Интеграл кусочно-постоянной функции (w на [ts, ends)) по часам сетки edges (секунды)."""
    cum = np.r_[0.0, np.cumsum(w * (ends - ts))]
    j = np.searchsorted(ts, edges, "right") - 1
    jj = np.clip(j, 0, None)
    F = np.where(
        j >= 0, cum[jj] + w[jj] * np.clip(np.minimum(edges, ends[jj]) - ts[jj], 0, None), 0.0
    )
    return np.diff(F)


def hourly_values(df, kind, edges, t_base, *, max_age_seconds=None):
    """Значения датчика по часам: число — среднее, взвешенное по времени; текст — державшееся дольше всего."""
    ts = (df["t"] - t_base).dt.total_seconds().to_numpy()
    ends = np.r_[ts[1:], edges[-1]]  # значение действует до следующей записи
    if max_age_seconds is not None:
        ends = np.minimum(ends, ts + max_age_seconds)
    if kind == "num":
        v = df["v"].to_numpy(float)
        ok = ~np.isnan(v)
        ref = np.nanmedian(v) if ok.any() else 0.0  # сдвиг — для точности сумм
        s = _hour_integrals(ts, ends, np.where(ok, v - ref, 0.0), edges)
        c = _hour_integrals(ts, ends, ok.astype(float), edges)
        return np.where(c >= MIN_COVERAGE * 3600, s / np.where(c > 0, c, 1) + ref, np.nan).astype(
            "float32"
        )
    x = (
        df["txt"]
        .where(df["txt"].notna(), df["v"].map(lambda z: None if pd.isna(z) else f"{z:g}"))
        .to_numpy(object)
    )
    states = [s for s in pd.unique(x) if s is not None]
    if not states:
        return np.full(len(edges) - 1, None, object)
    T = np.vstack([_hour_integrals(ts, ends, (x == s).astype(float), edges) for s in states])
    return np.where(T.sum(0) >= MIN_COVERAGE * 3600, np.array(states, object)[T.argmax(0)], None)
