"""Request timing and the process-wide limit for native numerical workers."""

import os
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

_numerical_lock = threading.Lock()
_numerical_limit = None
_numerical_libraries = None
_hour_timings = ContextVar("hour_timings", default=None)


@contextmanager
def measure_hour():
    timings = {}
    token = _hour_timings.set(timings)
    try:
        with measure_stage("total"):
            yield timings
    finally:
        _hour_timings.reset(token)


@contextmanager
def measure_stage(stage, *, excluding=()):
    timings = _hour_timings.get()
    if timings is None:
        yield
        return
    previous = sum(timings.get(name, 0) for name in excluding)
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        elapsed -= sum(timings.get(name, 0) for name in excluding) - previous
        timings[stage] = timings.get(stage, 0) + max(0, elapsed)


def numerical_budget():
    """Keep a persistent limit: nested per-request limits race across worker threads."""
    global _numerical_limit, _numerical_libraries
    with _numerical_lock:
        from threadpoolctl import threadpool_info, threadpool_limits

        libraries = tuple(
            sorted(p["filepath"] for p in threadpool_info() if p["user_api"] == "blas")
        )
        if _numerical_limit is None or libraries != _numerical_libraries:
            threads = max(1, int(os.getenv("MODEL_BLAS_THREADS", "1")))
            _numerical_limit = threadpool_limits(limits=threads, user_api="blas")
            _numerical_libraries = libraries
