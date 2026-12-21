"""Atomic learned-state writes shared by detector and classifier training."""

import logging
import os
import uuid
from pathlib import Path

import joblib

from .publication import _file_operation


def atomic_dump(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        joblib.dump(value, temporary, compress=3)
        _file_operation(lambda: os.replace(temporary, path))
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            logging.getLogger(__name__).warning("Не удалось удалить временный файл %s", temporary)
