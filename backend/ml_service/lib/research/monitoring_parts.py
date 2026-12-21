"""Store completed boilers before producing the combined Excel workbooks."""

import hashlib
import json
from contextlib import contextmanager
from math import isfinite
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd

DETAIL_FILES = {"Датчики": "sensors.jsonl", "Оборудование": "equipment.jsonl"}
CHECKPOINT_REVISION = 1


def _stamp(path):
    path = Path(path).resolve()
    try:
        stat = path.stat()
    except FileNotFoundError:
        return str(path), None, None
    return str(path), stat.st_size, stat.st_mtime_ns


def _package_stamp(history):
    folders = sorted({version.folder for version in history.versions})
    versions = [
        (version.folder, version.available_at, version.effective_from)
        for version in history.versions
    ]
    files = [
        (
            _stamp(path),
            hashlib.sha256(path.read_bytes()).hexdigest()
            if path.name in {"config.json", "manifest.json"}
            else None,
        )
        for folder in folders
        for path in sorted(folder.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    ]
    return versions, files


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Нельзя записать {type(value).__name__} в выгрузку")


def dump_rows(file, rows):
    for row in rows:
        hour, *values = row
        clean = [
            None
            if pd.isna(value) or (isinstance(value, Real) and not isfinite(value))
            else value
            for value in values
        ]
        file.write(
            json.dumps(
                [hour.isoformat(), *clean],
                default=_json_value,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )


class MonitoringParts:
    def __init__(self, output, stem, mode, left, right, sensor_scope, base_paths):
        self.root = Path(output) / (stem + "__parts")
        self.root.mkdir(parents=True, exist_ok=True)
        self.context = (
            CHECKPOINT_REVISION,
            mode,
            left,
            right,
            sensor_scope,
            tuple(_stamp(path) for path in base_paths),
        )

    def target(self, row, histories, inventory, catalog):
        signature = (
            self.context,
            row,
            inventory,
            catalog,
            _stamp(row["data_path"]),
            [_package_stamp(history) for history in histories.values()],
        )
        payload = json.dumps(
            signature, default=_json_value, ensure_ascii=False, sort_keys=True
        )
        key = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
        label = "".join(c if c.isalnum() or c in "-_" else "_" for c in row["unit"])[
            :32
        ]
        return self.root / f"{label}-{key}"

    @contextmanager
    def staging(self):
        with TemporaryDirectory(dir=self.root, prefix=".writing-") as path:
            yield Path(path)

    @staticmethod
    def publish(folder, target, table, metadata):
        table.to_parquet(folder / "boiler.parquet", index=False)
        (folder / "summary.json").write_text(
            json.dumps(metadata, default=_json_value, ensure_ascii=False),
            encoding="utf-8",
        )
        return folder.rename(target)

    @staticmethod
    def restore(path):
        if not path.is_dir():
            return None
        try:
            table = pd.read_parquet(path / "boiler.parquet")
            table["equipment_names"] = table["equipment_names"].map(
                lambda names: list(names) if names is not None else None
            )
            metadata = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            for field in ("issues", "versions", "replaced", "replaced_names", "links"):
                if not isinstance(metadata[field], list):
                    raise ValueError(field)
            if any(
                not (path / filename).is_file() for filename in DETAIL_FILES.values()
            ):
                raise FileNotFoundError(path)
        except (OSError, ValueError, KeyError, TypeError):
            path.rename(path.with_name(path.name + "-unreadable-" + uuid4().hex[:8]))
            return None
        return table, metadata

    @staticmethod
    def rows(path, name):
        with (path / DETAIL_FILES[name]).open(encoding="utf-8") as file:
            for line in file:
                when, *values = json.loads(line)
                yield pd.Timestamp(when), *values
