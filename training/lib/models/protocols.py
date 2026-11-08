"""Structural contracts for adding predictors without inheriting a particular algorithm."""

from typing import Any, Protocol

import pandas as pd


class NormalPredictor(Protocol):
    cfg: dict[str, Any]
    targets: list[str]
    updates: int
    memory_f: pd.DataFrame
    memory_y: pd.DataFrame

    def fit_initial(self, features: pd.DataFrame, targets: pd.DataFrame) -> "NormalPredictor": ...

    def update(self, features: pd.DataFrame, targets: pd.DataFrame) -> "NormalPredictor": ...

    def expected(
        self, features: pd.DataFrame, actual: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]: ...

    def errors(self, features: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame: ...

    def candidate(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        validation_f: pd.DataFrame | None,
        validation_y: pd.DataFrame | None,
    ) -> tuple["NormalPredictor", dict[str, Any]]: ...

    def tree_counts(self) -> dict[str, int]: ...
