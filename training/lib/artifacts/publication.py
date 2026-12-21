"""Publish completed exports and maintain a list usable before the run finishes."""

import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path

import pandas as pd

from .bundles import BundleChangedError, detector_files, read_bundle


def _file_operation(action):
    """Windows scanners/readers can briefly hold a newly written directory."""
    for attempt in range(8):
        try:
            return action()
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(0.05 * 2**attempt, 1.0))


def _detector_metadata(folder):
    bundle = read_bundle(folder, {"config.json"}, capture=True)
    config = json.loads(bundle.resources["config.json"])
    if not isinstance(config, dict) or not detector_files(config, bundle.manifest).issubset(
        bundle.manifest
    ):
        raise ValueError("Incomplete detector export")
    if pd.isna(pd.Timestamp(config.get("available_at"))):
        raise ValueError("Missing model availability date")
    return config


def export_ready(folder, token):
    try:
        return _detector_metadata(folder).get("checkpoint_fingerprint") == token
    except (OSError, ValueError, TypeError, BundleChangedError):
        return False


def newer_export(folder, cutoff):
    """A historical replay must not replace the latest complete dashboard model."""
    folder = Path(folder)
    try:
        meta = _detector_metadata(folder)
        available = pd.Timestamp(meta["available_at"])
        if pd.isna(available) or available <= pd.Timestamp(cutoff):
            return False
        return True
    except (OSError, ValueError, KeyError, TypeError, BundleChangedError):
        return False


def publish_export(source, destination, *, consume_source=False):
    """Keep the previous complete folder until the replacement is fully copied."""
    source, destination = (Path(source).resolve(), Path(destination).absolute())
    parent = destination.parent.resolve()
    if destination.is_symlink() or destination.resolve().parent != parent:
        raise ValueError("Export destination must be a regular child directory")
    if consume_source and (source.parent != parent or source == destination.resolve()):
        raise ValueError("A consumed staging directory must be a sibling of its destination")
    # Keep temporary paths within the space already used by .export-XXXXXXXX
    # on deeply nested Windows deployments. Preserve rollback on the same volume.
    if len(str(parent).encode("utf-16-le")) // 2 > 170:
        token = uuid.uuid4().hex[:12]
        temporary = parent / (".p-" + token)
        backup = parent / (".b-" + token)
    else:
        temporary = parent / ("." + destination.name + ".publishing-" + uuid.uuid4().hex)
        backup = parent / ("." + destination.name + ".previous-" + uuid.uuid4().hex)

    def remove_owned(path):
        if path.parent.resolve() != parent or path.is_symlink():
            raise ValueError("Refusing to remove a path outside the export parent")
        if path.exists():
            try:
                _file_operation(lambda: shutil.rmtree(path) if path.exists() else None)
            except OSError:
                logging.getLogger(__name__).warning(
                    "Не удалось удалить временную папку экспорта %s", path
                )

    try:
        if consume_source:
            _file_operation(lambda: os.replace(source, temporary))
        else:
            shutil.copytree(source, temporary, ignore=shutil.ignore_patterns("__pycache__"))
        if destination.exists():
            _file_operation(lambda: os.replace(destination, backup))
        _file_operation(lambda: os.replace(temporary, destination))
    except BaseException:
        if backup.exists() and (not destination.exists()):
            _file_operation(lambda: os.replace(backup, destination))
        raise
    else:
        remove_owned(backup)
    finally:
        remove_owned(temporary)


def record_export(root, name, unit, spec, state, month, current, history):
    metadata = _detector_metadata(current)
    path = Path(root) / "models.csv"
    frame = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not frame.empty:
        frame = frame.loc[~(frame.experiment.eq(name) & frame.unit.eq(unit))]
    cutoff = state["cutoff"]
    available = pd.Timestamp(metadata["available_at"])
    if pd.isna(available) or available < pd.Timestamp(cutoff):
        raise ValueError("Published model is older than the state being registered")
    if available > pd.Timestamp(cutoff):
        cutoff = str(available)
        month = cutoff
        history = Path(history).parent / pd.Timestamp(cutoff).strftime("%Y-%m")
    row = dict(
        experiment=name,
        unit=unit,
        method=spec["method"],
        scenario=spec["scenario"],
        variant=spec["variant"],
        horizon=spec["horizon"],
        aakr_spread_mode=metadata.get("aakr_spread_mode"),
        aakr_memory_selection=metadata.get("aakr_memory_selection"),
        evaluation_month=str(month),
        model_cutoff=str(cutoff),
        model_dir=str(Path(current).resolve()),
        history_dir=str(Path(history).resolve()),
        status="ready",
    )
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    _file_operation(lambda: os.replace(temporary, path))
