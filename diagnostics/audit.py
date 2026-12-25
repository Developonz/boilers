"""Historical analysis with the same hourly engine as the dashboard."""

import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .hourly import Engine


def read_map(path):
    table = pd.read_csv(
        path,
        dtype=str,
        encoding="utf-8-sig",
        keep_default_na=False,
        sep=None,
        engine="python",
    )
    table.columns = [re.sub(r"[ _]", "", c.casefold()) for c in table]
    table = table.rename(
        columns={"koditemopc": "kod", "itemidopc": "itemid", "sourcecolumn": "col"}
    )
    return table.apply(lambda s: s.str.strip())


def read_unit(root, num, rules, mapping):
    path = Path(root) / f"К-{num}" / "hourly.parquet"
    sensors = read_map(path.with_name("sensors.csv"))
    if "itemid" not in sensors:
        if not mapping.exists():
            raise FileNotFoundError(
                "В sensors.csv нет ItemID. Положите рядом с ноутбуком diagnostic_mapping.csv"
            )
        lookup = read_map(mapping)
        sensors = sensors.merge(
            lookup.loc[lookup.boiler == str(num), ["kod", "itemid"]], on="kod"
        )
    schema = pq.read_schema(path).names

    def key(name):
        return " ".join(name.casefold().split())

    columns = {}
    for name in schema:
        columns.setdefault(key(name), []).append(name)
    items = sorted({tag for r in rules for t in r["tests"] for tag in t["items"]})
    pairs = sensors[["itemid", "col"]].drop_duplicates()
    paired = {}
    for tag, col in pairs.itertuples(index=False):
        if tag and col:
            paired.setdefault(tag, set()).update(columns.get(key(col), []))
    unique = {
        tag: next(iter(names)) for tag, names in paired.items() if len(names) == 1
    }
    valid = {
        col: tag
        for tag, col in unique.items()
        if tag in items and list(unique.values()).count(col) == 1
    }
    audit = pd.DataFrame(
        [
            {
                "boiler": num,
                "item_id": tag,
                "column": unique.get(tag) if tag in valid.values() else None,
                "status": "OK" if tag in valid.values() else "нет однозначной привязки",
            }
            for tag in items
        ]
    )
    data = pd.read_parquet(path, columns=["TimeValue", *valid]).set_index("TimeValue")
    data.index = pd.to_datetime(data.index)
    return data.rename(columns=valid), audit


def analyze(frame, rules, out):
    engine = Engine(frame)
    history = pd.DataFrame({r["id"]: engine.history(r) for r in rules})
    rows = []
    episodes = []
    for r in rules:
        name = r["id"]
        x = history[name]
        active = x.fillna(False).astype(bool)
        starts = x.index[active & ~active.shift(fill_value=False)]
        ends = x.index[active & ~active.shift(-1, fill_value=False)]
        durations = ((ends - starts) / pd.Timedelta(hours=1) + 1).astype(int)
        for start, end, h in zip(starts, ends, durations):
            episodes.append({"rule": name, "start": start, "end": end, "hours": h})
        snapshot = engine.snapshot(r)
        reasons = sorted({i for b in snapshot["branches"] for i in b["issues"]})
        rows.append(
            {
                "rule": name,
                "event": r["event"],
                "hours": len(x),
                "checked": int(x.count()),
                "hits": int(active.sum()),
                "pct": round(float(x.mean()) * 100, 2) if x.count() else None,
                "episodes": len(starts),
                "longest": max(durations, default=0),
                "last": snapshot["state"],
                "notes": r["reason"] or " · ".join(reasons),
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    history.to_parquet(out / "hours.parquet")
    pd.DataFrame(episodes, columns=["rule", "start", "end", "hours"]).to_csv(
        out / "episodes.csv", index=False, encoding="utf-8-sig"
    )
    return pd.DataFrame(rows)
