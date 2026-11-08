"""Explicit shared state and replaceable execution boundaries."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class TrainingServices:
    load_sources: Callable
    update_at: Callable
    score_month: Callable

    @classmethod
    def defaults(cls):
        from ..preprocessing.catalog import load_sources
        from .pipeline import update_at
        from .scoring import score_month

        return cls(load_sources, update_at, score_month)


@dataclass
class RunSession:
    cfg: dict
    contexts: dict
    root: Path
    progress: Any
    report: Any
    general_view: Any
    specs: list
    summaries: list
    frozen_summaries: list
    period_summaries: list
    train_classifiers: bool
    ledger: Any
    services: TrainingServices
