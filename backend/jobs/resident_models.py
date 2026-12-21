"""Bound resident detector state between PostgreSQL history blocks."""

import ctypes
import gc
import os
import sys
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from threading import Lock


def resident_mib():
    try:
        pages = int(Path('/proc/self/statm').read_text().split()[1])
        return pages * os.sysconf('SC_PAGE_SIZE') / 1024**2
    except (OSError, ValueError, AttributeError, IndexError):
        return None


_trim = None
if sys.platform.startswith('linux'):
    try:
        _trim = ctypes.CDLL(None).malloc_trim
        _trim.argtypes = [ctypes.c_size_t]
        _trim.restype = ctypes.c_int
    except (AttributeError, OSError):
        _trim = None


class HistoryResidents:
    def __init__(self, limit, on_release=None):
        self.limit = max(1, limit)
        self.on_release = on_release
        self.lock = Lock()
        self.services = OrderedDict()
        self._next_trim = 0.0

    def _evict(self):
        released = False
        for key, (service, active) in list(self.services.items()):
            if len(self.services) <= self.limit:
                break
            if not active and service.release_inference_memory():
                del self.services[key]
                if self.on_release is not None:
                    self.on_release(service)
                released = True
        return released

    @contextmanager
    def using(self, service):
        key = id(service)
        with self.lock:
            _, active = self.services.get(key, (service, 0))
            self.services[key] = (service, active + 1)
            self.services.move_to_end(key)
            evicted = self._evict()
        try:
            if evicted:
                gc.collect()
            yield
        finally:
            with self.lock:
                _, active = self.services[key]
                self.services[key] = (service, active - 1)
                released = self._evict()
                now = time.monotonic()
                # Native allocations can be large, but a process-wide trim on
                # every request also interrupts other active calculations.
                trim = _trim is not None and (
                    released or evicted
                    or (now >= self._next_trim and not any(active for _, active in self.services.values()))
                )
                if trim:
                    self._next_trim = now + 30
            if released:
                gc.collect()
            if trim:
                _trim(0)
