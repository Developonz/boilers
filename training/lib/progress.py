"""Execution progress context; has no notebook or presentation dependencies."""

import time
from contextlib import contextmanager
from contextvars import ContextVar

_active = ContextVar("training_progress", default=None)
_phase = ContextVar("training_phase", default="")


def current_progress():
    return _active.get()


@contextmanager
def phase(label):
    """A timed substage; keep model code usable without a pipeline logger."""
    progress = current_progress()
    if progress is None:
        yield
    else:
        parent = _phase.get()
        with progress.stage(parent + " · " + label if parent else label):
            yield


class PredictionProgress:
    def __init__(self, count, rows):
        self.progress = current_progress()
        self.count = count
        self.rows = rows

    def start(self, index, target):
        self.index = index
        self.target = target
        self.started = time.perf_counter()
        self.label = f"прогноз · датчик {index}/{self.count} «{target}»"
        if self.progress:
            self.progress.set_detail(self.label)
            self.progress.say(
                self.label + f" · начало, {self.rows} строк",
                status="prediction_started",
                target=target,
                target_index=index,
                target_count=self.count,
                rows=self.rows,
                display=index == 1,
            )

    def done(self, result="predicted"):
        elapsed = time.perf_counter() - self.started
        if self.progress:
            self.progress.say(
                self.label + f" · {result} · {elapsed:.3f} с",
                status="prediction_complete",
                target=self.target,
                target_index=self.index,
                target_count=self.count,
                result=result,
                prediction_seconds=round(elapsed, 6),
                display=self.index % 25 == 0 or self.index == self.count or elapsed >= 1.0,
            )
            self.progress.set_detail(f"Прогноз обработан для {self.index}/{self.count} датчиков")
