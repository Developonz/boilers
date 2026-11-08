"""Fresh native warm start without deepcopy or cached training-pool state."""

from pathlib import Path
from tempfile import TemporaryDirectory


def fit_continued(estimator, features, targets, previous=None, **kwargs):

    def fit(init):
        from catboost import CatBoostError

        try:
            return estimator.fit(features, targets, init_model=init, **kwargs)
        except CatBoostError as exc:
            message = str(exc)
            if "Too few sampling units" not in message or "MVS" not in message:
                raise
            params = estimator.get_params()
            if params.get("bootstrap_type") == "No":
                raise
            for key in ("subsample", "sampling_frequency", "mvs_reg", "bagging_temperature"):
                params.pop(key, None)
            params["bootstrap_type"] = "No"
            replacement = type(estimator)(**params)
            from ..reporting.progress import current_progress

            progress = current_progress()
            if progress:
                progress.say(
                    "CatBoost: повтор цели без случайного отбора строк после ошибки MVS",
                    status="sampling_retry",
                    display=False,
                )
            return replacement.fit(features, targets, init_model=init, **kwargs)

    if previous is None:
        return fit(None)
    with TemporaryDirectory(prefix="boiler-catboost-init-") as folder:
        path = Path(folder) / "previous.cbm"
        previous.save_model(str(path), format="cbm")
        return fit(str(path))
