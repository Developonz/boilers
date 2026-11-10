"""Bounded telemetry reuse and a process-wide BLAS budget for inference workers."""
from collections import OrderedDict
import os
import threading

import pandas as pd


_lock = threading.RLock()
_frames = OrderedDict()
_bytes = 0
_numerical_limit = None
_numerical_libraries = None


def numerical_budget():
    """Keep a persistent limit: nested per-request limits race across worker threads."""
    global _numerical_limit, _numerical_libraries
    with _lock:
        from threadpoolctl import threadpool_info, threadpool_limits
        libraries = tuple(sorted(p['filepath'] for p in threadpool_info() if p['user_api'] == 'blas'))
        if _numerical_limit is None or libraries != _numerical_libraries:
            threads = max(1, int(os.getenv('MODEL_BLAS_THREADS', '1')))
            _numerical_limit = threadpool_limits(limits=threads, user_api='blas')
            _numerical_libraries = libraries


def read_telemetry(path, columns=None):
    """Read-only cached frame, invalidated on replacement/update; never trim history."""
    global _bytes
    path = path.resolve()
    stat = path.stat()
    version = (str(path), stat.st_mtime_ns, stat.st_size)
    key = (*version, tuple(columns) if columns is not None else None)
    limit = max(0, int(os.getenv('TELEMETRY_CACHE_MB', '128'))) * 1024**2
    with _lock:
        for old in list(_frames):
            if old[0] == str(path) and old[:3] != version:
                _, size = _frames.pop(old)
                _bytes -= size
        if key in _frames:
            _frames.move_to_end(key)
            return _frames[key][0]
    frame = pd.read_parquet(path, columns=columns)
    size = int(frame.memory_usage(deep=True).sum())
    with _lock:
        if key in _frames:
            return _frames[key][0]
        if size <= limit and limit:
            while _frames and _bytes + size > limit:
                _, (_, removed) = _frames.popitem(last=False)
                _bytes -= removed
            _frames[key] = frame, size
            _bytes += size
        return frame
