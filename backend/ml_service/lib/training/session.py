"""Explicit shared state and replaceable execution boundaries."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class TrainingServices:
    load_sources: Callable
    train_month: Callable
    score_month: Callable

    @classmethod
    def defaults(cls):
        from ..alarms.prediction import score_month
        from ..preprocessing.catalog import load_sources
        from .trainer import train_month

        return cls(load_sources, train_month, score_month)


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class MonthResult:
    """A completed causal month, consumed by reporting or the optional risk workflow."""

    name: str
    spec: dict
    items: list
    cutoff: Any
    end: Any
    features: dict
    pieces: dict
    selected: dict
    number: int
