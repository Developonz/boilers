"""Intervals with at least one yellow or red measurement, independent of models."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..preprocessing.zones import label_unit, read_limits

COLUMNS = [
    "unit",
    "zone",
    "start",
    "last",
    "end_exclusive",
    "hours",
    "peak_count",
    "sensor_count",
    "sensors",
]


def intervals(labels, unit, step, codes):
    """Do not merge across gaps. Simultaneous colors have independent timelines."""
    rows = []
    ix = labels.index
    if ix.empty or labels.empty:
        return pd.DataFrame(columns=COLUMNS)
    if not ix.is_monotonic_increasing or not ix.is_unique:
        raise ValueError("Требуется уникальная возрастающая временная сетка")
    delta = pd.Timedelta(step)
    adjacent = np.diff(ix.as_unit("ns").asi8) == delta.value
    for code, color in ((1, "yellow"), (2, "red")):
        mask = labels.eq(code).to_numpy()
        counts = mask.sum(axis=1)
        active = counts > 0
        starts = np.flatnonzero(active & ~np.r_[False, active[:-1] & adjacent])
        lasts = np.flatnonzero(active & ~np.r_[active[1:] & adjacent, False])
        for a, b in zip(starts, lasts):
            names = labels.columns[mask[a : b + 1].any(axis=0)]
            rows.append(
                {
                    "unit": unit,
                    "zone": color,
                    "start": ix[a],
                    "last": ix[b],
                    "end_exclusive": ix[b] + delta,
                    "hours": float((b - a + 1) * delta / pd.Timedelta("1h")),
                    "peak_count": int(counts[a : b + 1].max()),
                    "sensor_count": len(names),
                    "sensors": " | ".join(codes.get(s, s) for s in names),
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS).sort_values(
        ["start", "zone"], ignore_index=True
    )


def period_report(
    contexts,
    cfg,
    output,
    *,
    workbook="../форма.xlsx",
    working_only=False,
    start=None,
    end=None,
    limit=50,
):
    from IPython.display import display

    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    rules = read_limits(Path(workbook).read_bytes(), contexts)
    frames = []
    summary = []
    for unit, context in contexts.items():
        labels, audit = label_unit(context, rules[unit])
        audit.to_csv(dest / f"{unit}_rules.csv", index=False, encoding="utf-8-sig")
        names = {
            r["sensor"]: f"{r['code']} · {r['original']}"
            for r in audit.to_dict("records")
            if r["status"] == "parsed"
        }
        if start is not None:
            labels = labels[labels.index >= pd.Timestamp(start)]
        if end is not None:
            labels = labels[labels.index < pd.Timestamp(end)]
        if working_only:
            labels = labels.loc[context["eligible"].reindex(labels.index).fillna(False)]
        labels.to_parquet(dest / f"{unit}_zones.parquet")
        data = intervals(labels, unit, cfg["step"], names)
        frames.append(data)
        yellow = labels.eq(1).any(axis=1)
        red = labels.eq(2).any(axis=1)
        hours = pd.Timedelta(cfg["step"]) / pd.Timedelta("1h")
        summary.append(
            {
                "Котёл": unit,
                "Правил разобрано": len(names),
                "Жёлтых часов": yellow.sum() * hours,
                "Красных часов": red.sum() * hours,
                "Оба цвета, ч": (yellow & red).sum() * hours,
                "Хотя бы один цвет, ч": (yellow | red).sum() * hours,
                "Без определённой зоны, ч": (~labels.ge(0).any(axis=1)).sum() * hours,
            }
        )
    result = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=COLUMNS)
    )
    result.to_csv(dest / "zone_periods.csv", index=False, encoding="utf-8-sig")
    display(pd.DataFrame(summary))
    for color, title in (("yellow", "Жёлтая зона"), ("red", "Красная зона")):
        selected = result[result.zone.eq(color)].sort_values("start", ascending=False)
        print(f"{title} · {len(selected)} периодов")
        if len(selected):
            display(
                selected.head(limit)
                .drop(columns=["zone", "end_exclusive"])
                .rename(
                    columns={
                        "unit": "Котёл",
                        "start": "Начало",
                        "last": "Последняя отметка",
                        "hours": "Часов",
                        "peak_count": "Максимум одновременно",
                        "sensor_count": "Всего датчиков",
                        "sensors": "Коды и датчики",
                    }
                )
            )
    print("Все периоды:", dest.resolve() / "zone_periods.csv")
    return result
