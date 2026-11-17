"""CatBoost estimator construction and native prediction pools."""

from .trees import TreePredictor


class CatBoostModel(TreePredictor):
    """Incremental quantile regressors, one per target."""

    algorithm = "CatBoost"

    def _fit_target(self, col, native, good, y, previous, trees, cats, reporter, initial, features):
        from catboost import CatBoostRegressor

        old = previous[1] if previous and previous[0] == "catboost" else None
        trees = self.cfg["cb_initial_trees"] if initial else self.cfg["cb_update_trees"]
        if old is not None and old.tree_count_ + trees > self.cfg["cb_max_trees"]:
            return False
        model = CatBoostRegressor(
            loss_function="MultiQuantile:alpha=0.25,0.5,0.75",
            iterations=trees,
            depth=self.cfg["cb_depth"],
            learning_rate=self.cfg["learning_rate"],
            random_seed=self.cfg["seed"],
            thread_count=self.cfg["threads"],
            has_time=True,
            allow_writing_files=False,
            verbose=False,
            task_type="CPU",
            allow_const_label=True,
            boost_from_average=False if old is not None else None,
        )
        callbacks = {"callbacks": [reporter]} if reporter.progress else {}
        from .continuation import fit_continued

        model = fit_continued(model, native.loc[good], y, old, cat_features=cats, **callbacks)
        self.predictors[col] = ("catboost", model)
        return True

    def _encode_prediction_input(self, features):
        from catboost import Pool

        return Pool(
            self.encoder.native(features),
            cat_features=list(self.encoder.categories),
            thread_count=self.cfg["threads"],
        )
