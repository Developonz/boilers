"""Graceful handling of Windows DLL enumeration in non-ASCII workspace paths."""

import warnings
from contextlib import contextmanager, nullcontext


@contextmanager
def numerical_threads(count):
    from threadpoolctl import threadpool_limits

    try:
        manager = threadpool_limits(limits=count)
    except (FileNotFoundError, OSError) as exc:
        warnings.warn(
            f"Native numerical thread limit unavailable: {exc}. CatBoost uses its own thread_count.",
            RuntimeWarning,
        )
        manager = nullcontext()
    with manager:
        yield
