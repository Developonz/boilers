"""Build a station-specific discrete OPC dictionary from raw sensor Parquets."""

import argparse
import json
import logging
import math
import re
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


def state_key(number):
    number = float(number)
    if not math.isfinite(number):
        raise ValueError("Некорректный код состояния")
    return str(int(number)) if number.is_integer() else repr(number)


def read_states(path):
    states = {}
    with pq.ParquetFile(path) as source:
        fields = set(source.schema_arrow.names)
        if not {"v", "txt"} <= fields:
            raise ValueError(f"{path}: нужны исходные поля v и txt")
        cols = ["v", "txt"] + (["s"] if "s" in fields else [])
        for batch in source.iter_batches(columns=cols):
            frame = batch.to_pandas()
            if "s" in frame:
                frame = frame.loc[frame.s == 192]
            pairs = frame[["v", "txt"]].dropna().drop_duplicates()
            for number, text in pairs.itertuples(index=False, name=None):
                label = str(text).strip()
                if not label:
                    continue
                key = state_key(number)
                if states.setdefault(key, label) != label:
                    raise ValueError(
                        f"{path}: код {key} имеет разные подписи {states[key]!r} и {label!r}"
                    )
    return states


def build(root, station):
    if not station.strip():
        raise ValueError("Укажите ID станции")
    units = {}
    for folder in sorted(root.iterdir()):
        match = re.fullmatch(r"[КK][АA]?[- ]?0*(\d+)", folder.name, re.IGNORECASE)
        if not folder.is_dir() or not match:
            continue
        unit = f"К-{int(match[1])}"
        if unit in units:
            raise ValueError(f"Две папки для {unit}")
        channels = units[unit] = {}
        catalog = folder / "sensors_list.csv"
        paths = {
            p.stem: p for p in folder.glob("*.parquet") if p.name != "hourly.parquet"
        }
        if catalog.exists():
            sensors = pd.read_csv(
                catalog, sep=";", encoding="utf-8-sig", dtype={"kod": str}
            )
            codes = set(sensors.loc[sensors["type"] == 2, "kod"].str.strip())
        else:
            codes = set(paths)
        for code in sorted(codes):
            if code in paths and (states := read_states(paths[code])):
                channels[code] = states
        missing = sorted(codes - channels.keys())
        print(
            f"{unit}: с подписями {len(channels)}, без подписей {len(missing)}",
            missing[:10],
        )
    if not any(units.values()):
        raise ValueError("Нет пар v и txt. Укажите opc_raw с папками К-1, К-2 и т. д.")
    return {"version": 1, "station": station.strip(), "units": units}


def load_dictionary(path, station):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not station or data.get("station") != station or data.get("version") != 1:
        raise ValueError("Проверьте версию JSON и KHD_STATION_ID")
    units = data.get("units")
    if not isinstance(units, dict) or not any(units.values()):
        raise ValueError("Нет справочника состояний в JSON")
    for unit, channels in units.items():
        if not re.fullmatch(r"К-\d+", unit) or not isinstance(channels, dict):
            raise ValueError(f"Некорректный котёл {unit}")
        for code, states in channels.items():
            if (
                not isinstance(states, dict)
                or not states
                or any(
                    state_key(key) != key
                    or not isinstance(label, str)
                    or not label.strip()
                    for key, label in states.items()
                )
            ):
                raise ValueError(f"Некорректный справочник {unit}, OPC {code}")
    return units


def fill_labels(frame, units, unit, code):
    mask = (frame["txt"].isna() | frame["txt"].eq("")) & frame["v"].notna()
    if not mask.any():
        return
    states = units.get(unit, {}).get(code, {})
    keys = frame.loc[mask, "v"].map(state_key)
    labels = keys.map(states)
    frame.loc[mask, "txt"] = labels.astype(object)
    unknown = keys[labels.isna()].unique()
    if len(unknown):
        logger.warning(
            "КХД %s OPC %s: нет подписи, оставлен числовой код %s",
            unit,
            code,
            unknown[:10],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Папка opc_raw")
    parser.add_argument("--station", required=True)
    parser.add_argument("--output", type=Path, default=Path("diskret_status.json"))
    args = parser.parse_args()
    data = build(args.root, args.station)
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{uuid4().hex}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        load_dictionary(tmp, args.station.strip())
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    print(out.resolve())


if __name__ == "__main__":
    main()
