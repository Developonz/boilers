"""Versioned telemetry reads and bounded reuse of loaded data."""

import hashlib
import json
import os
import threading
from collections import OrderedDict
from concurrent.futures import Future

import pandas as pd

from shared.profiling import measure_stage

from .period import first_selectable_hour
from .postgres_source import PostgresTelemetry

_lock = threading.RLock()
_frames = OrderedDict()
_reads = {}
_metadata = OrderedDict()
_bytes = 0


def file_version(path):
    if isinstance(path, PostgresTelemetry):
        return path.version()
    stat = path.stat()
    return str(path.resolve()), stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns


class FileDigests:
    """Coalesce reads of one file version while allowing other files to proceed."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.values = OrderedDict()
        self.pending = {}
        self.lock = threading.Lock()

    def read(self, path):
        version = file_version(path)
        with self.lock:
            if version in self.values:
                self.values.move_to_end(version)
                return self.values[version]
            flight = self.pending.get(version)
            owner = flight is None
            if owner:
                flight = self.pending[version] = Future()
        if not owner:
            return flight.result()
        try:
            with path.open('rb') as file:
                value = hashlib.file_digest(file, 'sha256').hexdigest()
            if file_version(path) != version:
                raise RuntimeError(f"File changed while hashing: {path.name}")
            with self.lock:
                self.values[version] = value
                while len(self.values) > self.capacity:
                    self.values.popitem(last=False)
            flight.set_result(value)
            return value
        except BaseException as error:
            flight.set_exception(error)
            raise
        finally:
            with self.lock:
                del self.pending[version]


def _metadata_value(kind, path, read):
    version = file_version(path)
    key = (kind, *version)
    with _lock:
        if key in _metadata:
            _metadata.move_to_end(key)
            return _metadata[key]
    value = read(path)
    if file_version(path) != version:
        raise RuntimeError(f"File changed while reading metadata: {path.name}")
    with _lock:
        for old in list(_metadata):
            if old[0] == kind and old[1] == version[0] and old != key:
                del _metadata[old]
        _metadata[key] = value
        while len(_metadata) > 512:
            _metadata.popitem(last=False)
    return value


def read_json(path):
    """Shared read-only metadata, re-read immediately when its file changes."""
    return _metadata_value("json", path, lambda p: json.loads(p.read_text(encoding="utf-8")))


def parquet_columns(path):
    if isinstance(path, PostgresTelemetry):
        return path.columns()
    def read(p):
        import pyarrow.parquet as pq

        return tuple(pq.read_schema(p).names)

    return _metadata_value("parquet", path, read)


def telemetry_moment(path, at=None):
    """Resolve an hour from timestamp metadata, without loading sensor channels."""
    def bounds(source):
        if isinstance(source, PostgresTelemetry):
            return source.bounds()
        values = pd.to_datetime(read_telemetry(source, columns=["TimeValue"])["TimeValue"],
                                errors="coerce").dt.round("1h").dropna()
        if values.empty:
            raise ValueError("No valid source timestamps")
        return values.min(), values.max()
    start, end = _metadata_value("time_range", path, bounds)
    lower = first_selectable_hour(start, end)
    moment = end if at is None else max(lower, min(pd.Timestamp(at).floor("h"), end))
    return moment, dict(start=start.isoformat(), end=end.isoformat(), minAsOf=lower.isoformat())


def read_telemetry(path, columns=None):
    """Read-only cached frame, invalidated on replacement/update; never trim history."""
    global _bytes
    path = path.resolve()
    version = file_version(path)
    key = (*version, tuple(columns) if columns is not None else None)
    limit = max(0, int(os.getenv("TELEMETRY_CACHE_MB", "128"))) * 1024**2
    with _lock:
        while _frames and _bytes > limit:
            _, (_, size) = _frames.popitem(last=False)
            _bytes -= size
        for old in list(_frames):
            if old[0] == str(path) and old[:4] != version:
                _, size = _frames.pop(old)
                _bytes -= size
        if limit and key in _frames:
            _frames.move_to_end(key)
            return _frames[key][0]
        # A regressor often already loaded all channels needed by the classifier.
        # Reuse that frame instead of reading a second projection from disk.
        resident = next(
            (
                frame
                for old, (frame, _) in reversed(_frames.items())
                if limit
                and columns is not None
                and old[:4] == version
                and set(columns).issubset(frame.columns)
            ),
            None,
        )
        pending = _reads.get(key)
        if pending is None:
            pending = _reads[key] = Future()
            owner = True
        else:
            owner = False
    if not owner:
        return pending.result()
    try:
        if resident is not None:
            frame = resident.loc[:, list(columns)].copy()
        elif isinstance(path, PostgresTelemetry):
            with measure_stage("telemetry", excluding=("postgres",)):
                frame = path.read(columns)
        else:
            with measure_stage("telemetry"):
                frame = pd.read_parquet(path, columns=columns)
        if file_version(path) != version:
            raise RuntimeError(f"Telemetry changed while reading: {path.name}; retry the request")
        size = int(frame.memory_usage(deep=True).sum())
        with _lock:
            if size <= limit and limit:
                while _frames and _bytes + size > limit:
                    _, (_, removed) = _frames.popitem(last=False)
                    _bytes -= removed
                _frames[key] = frame, size
                _bytes += size
        pending.set_result(frame)
        return frame
    except Exception as exc:
        pending.set_exception(exc)
        raise
    finally:
        with _lock:
            _reads.pop(key, None)
