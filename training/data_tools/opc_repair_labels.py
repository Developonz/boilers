"""Shared ticket timestamps and hourly repair labels."""

import re

import numpy as np
import pandas as pd

if __package__:
    from .repair_schema import ST_NODATA, ST_WORK, STATES
else:
    from repair_schema import ST_NODATA, ST_WORK, STATES


def ticket_time(z, text_key, iso_key):
    """«19:01 30.07.25» (24:00 — конец суток), иначе ISO-поле."""
    m = re.match(
        r"\s*(\d{1,2}):(\d{2})\s+(\d{1,2})\.(\d{1,2})\.(\d{2,4})\s*$", str(z.get(text_key) or "")
    )
    if m:
        h, mi, d, mo, y = map(int, m.groups())
        try:
            return pd.Timestamp(year=y + (2000 if y < 100 else 0), month=mo, day=d) + pd.Timedelta(
                hours=h, minutes=mi
            )
        except ValueError:
            pass
    t = (
        pd.to_datetime(z.get(iso_key), errors="coerce")
        if isinstance(z.get(iso_key), str)
        else pd.NaT
    )
    return None if pd.isna(t) else t.round("min")


def label_hours(index, R, cov):
    """Состояние, преобладающее в каждом часе (по минутам), и заявка, которая его дала."""
    ms = lambda x: np.asarray(x, "datetime64[ms]").astype(np.int64)
    pts = (ms(index)[:, None] - 3_600_000 + (np.arange(60) * 60_000 + 30_000)[None]).ravel()
    code = np.where(
        (pts >= ms(cov[0])) & (pts < ms(cov[1])), STATES.index(ST_WORK), STATES.index(ST_NODATA)
    ).astype(np.int8)
    tk = np.full(len(pts), -1)
    r = (
        R[R.учтена].assign(p=lambda d: d.состояние.map(STATES.index)).sort_values(["p", "начало"])
    )  # важные — поверх
    for k, z in enumerate(r.itertuples()):
        a, b = np.searchsorted(pts, [ms(z.начало), ms(z.конец)])
        code[a:b], tk[a:b] = z.p, k
    code, tk = code.reshape(-1, 60), tk.reshape(-1, 60)
    maj = np.stack([(code == c).sum(1) for c in range(len(STATES))], 1).argmax(1)
    k = tk[np.arange(len(maj)), (code == maj[:, None]).argmax(1)]
    pick = lambda col: np.r_[r[col].to_numpy(object), None][k]
    return {
        "Состояние": np.array(STATES, object)[maj],
        "_Заявка": pick("заявка"),
        "_Тип": pick("тип"),
        "_Категория": pick("категория"),
    }
