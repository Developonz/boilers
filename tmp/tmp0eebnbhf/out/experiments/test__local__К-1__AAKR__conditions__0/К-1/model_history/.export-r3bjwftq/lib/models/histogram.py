"""Histogram gradient boosting baseline."""

from ..threads import numerical_threads
from .trees import TreePredictor


class HistogramModel(TreePredictor):
    """Frozen histogram baseline, without monthly incremental fitting."""

    algorithm = "HistGradientBoosting"
    incremental = False

    def _fit_target(self, col, native, good, y, previous, trees, cats, reporter, initial, features):
        from sklearn.ensemble import HistGradientBoostingRegressor

        with numerical_threads(self.cfg["threads"]):
            numeric = self.encoder.numeric(features.loc[good])
            models = [
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=a,
                    max_iter=self.cfg["cb_initial_trees"],
                    max_depth=self.cfg["cb_depth"],
                    early_stopping=False,
                    random_state=self.cfg["seed"],
                ).fit(numeric, y)
                for a in (0.25, 0.5, 0.75)
            ]
        self.predictors[col] = ("hist", models)
        return True

    def _encode_prediction_input(self, features):
        return self.encoder.numeric(features)
