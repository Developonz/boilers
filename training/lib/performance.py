"""Sample process resources and record stages without changing training decisions."""

import csv
import json
import math
import os
import sys
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import Event, Lock, Thread

_stack = ContextVar("resource_stages", default=())
_write_lock = Lock()
_COLUMNS = (
    "run_id",
    "stage",
    "category",
    "parent",
    "depth",
    "started_at",
    "elapsed_seconds",
    "exclusive_seconds",
    "cpu_seconds",
    "rss_start_mb",
    "rss_end_mb",
    "peak_rss_mb",
    "status",
    "error",
    "identity",
)


@lru_cache(maxsize=1)
def _memory_reader():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "peak",
                    "working",
                    "paged_peak",
                    "paged",
                    "nonpaged_peak",
                    "nonpaged",
                    "pagefile",
                    "pagefile_peak",
                    "private",
                )
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        )

        def read():
            values = Counters()
            values.cb = ctypes.sizeof(values)
            if not psapi.GetProcessMemoryInfo(
                kernel.GetCurrentProcess(), ctypes.byref(values), values.cb
            ):
                return math.nan
            return values.working / 1024**2

        return read
    if Path("/proc/self/statm").is_file():
        page = os.sysconf("SC_PAGE_SIZE") / 1024**2
        return lambda: int(Path("/proc/self/statm").read_text().split()[1]) * page
    return lambda: math.nan


def resident_memory_mb():
    try:
        return float(_memory_reader()())
    except (OSError, ValueError, AttributeError):
        return math.nan


def stage_category(label):
    text = label.casefold()
    for category, words in (
        ("export", ("экспорт", "публикац")),
        ("calibration", ("калибр", "порог")),
        ("reporting", ("график", "отчёт", "отчет", "важност", "итоговое сравн")),
        ("prediction", ("прогноз", "оценки месяца", "проверочные прогнозы")),
        ("preparation", ("загрузка", "аудит", "подготовка", "зависимост")),
        ("training", ("обуч", "обновлен", "кандидат", "копирование", "памяти примеров")),
    ):
        if any(word in text for word in words):
            return category
    return "other"


class PerformanceRecorder:
    def __init__(self, folder, run_id=None, interval=0.5):
        if interval <= 0:
            raise ValueError("Resource sampling interval must be positive")
        self.path = Path(folder).resolve() / "performance.csv"
        self.run_id = run_id or uuid.uuid4().hex
        self.interval = interval
        self.error = None

    @contextmanager
    def measure(self, label, category=None, *, background=True, **identity):
        sample = _Measurement(self, label, category or stage_category(label), identity)
        sample.start(background)
        try:
            yield sample
        except BaseException as exc:
            sample.finish(
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                type(exc).__name__ + ": " + str(exc),
            )
            raise
        else:
            sample.finish("complete", "")

    def write(self, row):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with _write_lock:
                header = not self.path.exists() or self.path.stat().st_size == 0
                with self.path.open("a", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=_COLUMNS)
                    if header:
                        writer.writeheader()
                    writer.writerow(row)
        except OSError as exc:
            # Resource diagnostics must never destroy successfully fitted state.
            self.error = str(exc)


class _Measurement:
    def __init__(self, recorder, label, category, identity):
        self.recorder, self.label, self.category, self.identity = (
            recorder,
            label,
            category,
            identity,
        )
        self.stop = Event()
        self.thread = None
        self.child_seconds = 0.0

    def start(self, background):
        self.started = time.perf_counter()
        self.cpu = time.process_time()
        self.date = datetime.now(timezone.utc).isoformat()
        self.memory = resident_memory_mb()
        self.peak = self.memory
        parents = _stack.get()
        self.parent = parents[-1] if parents else None
        self.depth = len(parents)
        self.run_id = self.parent.run_id if self.parent else self.recorder.run_id
        self.token = _stack.set(parents + (self,))
        if background:
            self.thread = Thread(target=self._sample, daemon=True, name="stage-resources")
            try:
                self.thread.start()
            except RuntimeError:
                self.thread = None

    def sample(self):
        memory = resident_memory_mb()
        if math.isfinite(memory):
            self.peak = max(self.peak, memory) if math.isfinite(self.peak) else memory
        return memory

    def _sample(self):
        while not self.stop.wait(self.recorder.interval):
            self.sample()

    def finish(self, status, error):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        memory = self.sample()
        elapsed = time.perf_counter() - self.started
        if self.parent is not None:
            self.parent.child_seconds += elapsed
            if math.isfinite(self.peak):
                self.parent.peak = (
                    max(self.parent.peak, self.peak)
                    if math.isfinite(self.parent.peak)
                    else self.peak
                )
        _stack.reset(self.token)
        self.recorder.write(
            dict(
                run_id=self.run_id,
                stage=self.label,
                category=self.category,
                parent=self.parent.label if self.parent else "",
                depth=self.depth,
                started_at=self.date,
                elapsed_seconds=elapsed,
                exclusive_seconds=max(0, elapsed - self.child_seconds),
                cpu_seconds=time.process_time() - self.cpu,
                rss_start_mb=self.memory,
                rss_end_mb=memory,
                peak_rss_mb=self.peak,
                status=status,
                error=error,
                identity=json.dumps(self.identity, ensure_ascii=False, default=str),
            )
        )
