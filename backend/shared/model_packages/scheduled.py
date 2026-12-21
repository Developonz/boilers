"""One atomic deployment index for the monthly model refresh."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from shared.telemetry.access import read_json

INDEX = ".monthly-releases.json"


def models_root():
    configured = os.getenv("MONTHLY_MODELS_ROOT")
    return Path(configured).resolve() if configured else None


def release_key(root, assigned, kind):
    return f"{kind}:{Path(assigned).resolve().relative_to(root).as_posix()}"


def index_contents(root):
    path = root / INDEX
    return read_json(path) if path.is_file() else {}


def scheduled_versions(assigned, kind):
    root = models_root()
    if root is None:
        return []
    assigned = Path(assigned).resolve()
    if not assigned.is_relative_to(root):
        return []
    records = index_contents(root).get(release_key(root, assigned, kind), [])
    result = []
    for record in records:
        path = (root / record["folder"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Пакет месячной версии расположен вне каталога моделей")
        result.append((pd.Timestamp(record["active_from"]), path))
    return sorted(result)


def write_index(root, index):
    stream = NamedTemporaryFile(dir=root, prefix=".monthly-index-", delete=False, mode="w",
                                encoding="utf-8")
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(index, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(root / INDEX)
    finally:
        temporary.unlink(missing_ok=True)
