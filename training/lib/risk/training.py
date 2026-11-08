"""Training for sensor-window risk classification."""

import hashlib
import importlib.metadata
import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from ..artifacts.serialization import load_artifact
from .export import ensure_classifier_export
from .features import direct_native
from .metrics import direct_metrics
from .options import direct_options
from .splitting import direct_balance, direct_split
from .storage import _direct_save_reports, save_classifier_package
from .thresholds import direct_alarm_thresholds, direct_threshold, direct_thresholds


def direct_fit(
    features,
    meta,
    schema,
    options,
    folder,
    verbose=100,
    contexts=None,
    cfg=None,
    readiness=None,
    experiment=None,
):
    return DirectRiskClassifier(options).fit(
        features, meta, schema, folder, verbose, contexts, cfg, readiness, experiment
    )


class DirectRiskClassifier:
    """Train a CatBoost risk head, select past-only thresholds and retain its package."""

    def __init__(self, options):
        self.options = direct_options(options)
        self.package = None

    def _remember(self, package, *diagnostics):
        self.package = package
        return (package, *diagnostics)

    def predict(self, features):
        if self.package is None:
            raise RuntimeError("Fit or load a classifier before prediction")
        from .inference import direct_predict

        return direct_predict(self.package, features)

    @classmethod
    def from_package(cls, package):
        model = cls(package["options"])
        model.package = package
        return model

    def fit(
        self,
        features,
        meta,
        schema,
        folder,
        verbose=100,
        contexts=None,
        cfg=None,
        readiness=None,
        experiment=None,
    ):
        options = self.options
        from catboost import CatBoostClassifier, Pool

        from ..threads import numerical_threads

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        masks, partitions, boundaries = direct_split(meta, options)
        if readiness:
            tr = partitions.loc[partitions.partition.eq("train")].iloc[0]
            va = partitions.loc[partitions.partition.eq("validation")].iloc[0]
            if (
                tr.positive_events < readiness["min_train_events"]
                or va.positive_events < readiness["min_validation_events"]
                or va.negative_groups < readiness["min_validation_negative_groups"]
            ):
                raise ValueError(
                    "После изоляции групп недостаточно независимых событий/фоновых групп. "
                    + partitions.to_string(index=False)
                )
        positions, weights, balance = direct_balance(meta, masks["train"], options)
        train = features.iloc[positions]
        varying = train.nunique(dropna=False).gt(1) & train.notna().any()
        columns = list(train.columns[varying])
        dropped = list(train.columns[~varying])
        if not columns:
            raise ValueError("После подготовки нет изменяющихся входов.")
        categorical = [
            c for c in columns if c in set(schema.loc[schema.kind.eq("category"), "feature"])
        ]
        frozen_preparation = None
        if contexts is not None and cfg is not None:
            from .export import freeze_preparation

            frozen_preparation = freeze_preparation(contexts, cfg)
        signature = hashlib.sha256(
            json.dumps(
                dict(
                    contract=5,
                    options=options,
                    boundaries=boundaries,
                    preparation=frozen_preparation,
                    alarm_step=(cfg or {}).get("step", "1h"),
                    event_registry={
                        u: c["events"].to_json(date_format="iso")
                        for u, c in (contexts or {}).items()
                    }
                    if options["alarm_selection"]
                    else {},
                    versions={
                        p: importlib.metadata.version(p)
                        for p in ("catboost", "pandas", "numpy", "scikit-learn")
                    },
                ),
                sort_keys=True,
            ).encode()
        )
        for frame in (features, meta):
            signature.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
        token = signature.hexdigest()
        cache = folder / "classifier.joblib"
        if options["restore"] and cache.exists():
            try:
                cached = load_artifact(cache)
            except Exception:
                cached = {}
            if not isinstance(cached, dict):
                cached = {}
            compatible_schema = (
                list(cached.get("columns", [])) == columns
                and list(cached.get("categorical", [])) == categorical
                and isinstance(cached.get("schema"), pd.DataFrame)
                and cached["schema"].equals(schema)
            )
            if (
                compatible_schema
                and cached.get("fingerprint") == token
                and all(
                    (
                        k in cached
                        for k in (
                            "model",
                            "columns",
                            "categorical",
                            "thresholds",
                            "validation_scores",
                        )
                    )
                )
            ):
                old_deployment = cached.get("deployment")
                old_experiment = cached.get("experiment")
                if experiment is not None:
                    cached["experiment"] = dict(experiment)
                ensure_classifier_export(cached, folder)
                if old_deployment != cached.get("deployment") or old_experiment != cached.get(
                    "experiment"
                ):
                    save_classifier_package(cached, cache)
                if all((k in cached for k in ("metrics", "predictions", "importance"))):
                    print(
                        "Модель и проверка восстановлены: данные и настройки совпадают.", flush=True
                    )
                    _direct_save_reports(cached, folder)
                    return self._remember(cached, masks, partitions, balance)
                print(
                    "Восстановлены обученная модель и пороги; досчитываются только результаты проверки.",
                    flush=True,
                )
                return self._evaluate(cached, features, meta, masks, partitions, balance, folder)
        validation = features.loc[masks["validation"]]
        model = CatBoostClassifier(
            iterations=int(options["iterations"]),
            depth=int(options["depth"]),
            learning_rate=options["learning_rate"],
            loss_function="Logloss",
            eval_metric="PRAUC"
            if meta.loc[masks["validation"], "label"].nunique() == 2
            else "Logloss",
            random_seed=options["seed"],
            thread_count=int(options["threads"]),
            has_time=True,
            allow_writing_files=False,
        )
        train_pool = Pool(
            direct_native(train, columns, categorical),
            meta.iloc[positions].label.astype(int),
            cat_features=categorical,
            weight=weights,
        )
        validation_pool = Pool(
            direct_native(validation, columns, categorical),
            meta.loc[masks["validation"], "label"].astype(int),
            cat_features=categorical,
        )
        with numerical_threads(options["threads"]):
            model.fit(
                train_pool,
                eval_set=validation_pool,
                use_best_model=True,
                early_stopping_rounds=int(options["early_stopping_rounds"]),
                verbose=verbose,
            )
        validation_scores = model.predict_proba(validation_pool, thread_count=options["threads"])[
            :, 1
        ]
        threshold, threshold_table, threshold_status = direct_threshold(
            meta.loc[masks["validation"], "label"].astype(int), validation_scores, options
        )
        model.save_model(str(folder / "classifier.cbm"))
        package = dict(
            model=model,
            columns=columns,
            categorical=categorical,
            options=options,
            feature_contract="telemetry_only_v1",
            schema=schema,
            boundaries=boundaries,
            threshold=threshold,
            threshold_status=threshold_status,
            dropped_columns=dropped,
            fingerprint=token,
            weights_revision=uuid.uuid4().hex,
            score_status="uncalibrated_after_balanced_training"
            if options["balance_train"]
            else "uncalibrated_natural_training",
            available_at=boundaries["validation_end"],
            training_rows=len(positions),
            train_prevalence=float(meta.loc[masks["train"], "label"].mean()),
            split_summary=partitions,
            balance_summary=balance,
            threshold_table=threshold_table,
            validation_scores=validation_scores,
        )
        if frozen_preparation is not None:
            package["deployment_preparation"] = frozen_preparation
        from sklearn.metrics import average_precision_score

        val_y = meta.loc[masks["validation"], "label"].astype(int)
        selection_hash = hashlib.sha256(
            pd.util.hash_pandas_object(
                meta.loc[masks["validation"], ["label", "label_group"]], index=True
            )
            .to_numpy()
            .tobytes()
        ).hexdigest()
        package["validation_selection"] = dict(
            index_hash=selection_hash,
            rows=len(val_y),
            positive=int(val_y.sum()),
            average_precision=float(average_precision_score(val_y, validation_scores))
            if val_y.nunique() == 2
            else None,
        )
        times = pd.DatetimeIndex(meta.index.get_level_values("time"))
        vquery = (
            meta.eligible
            & (times >= pd.Timestamp(boundaries["train_end"]))
            & (
                times
                < pd.Timestamp(boundaries["validation_end"])
                - pd.Timedelta(hours=options["window_hours"])
            )
        )
        vp = meta.loc[vquery].copy()
        vp["score"] = model.predict_proba(
            Pool(
                direct_native(features.loc[vquery], columns, categorical), cat_features=categorical
            ),
            thread_count=options["threads"],
        )[:, 1]
        package["validation_predictions"] = vp
        package["alarm_step"] = (cfg or {}).get("step", "1h")
        if options["alarm_selection"] and contexts is not None:
            package["alarm_thresholds"], package["alarm_search"] = direct_alarm_thresholds(
                vp,
                contexts,
                options,
                package["alarm_step"],
                boundaries["validation_end"],
                boundaries["train_end"],
                boundaries["validation_end"],
            )
        package["thresholds"], _ = direct_thresholds(package)
        if experiment is not None:
            package["experiment"] = dict(experiment)
        save_classifier_package(package, cache)
        ensure_classifier_export(package, folder)
        return self._evaluate(package, features, meta, masks, partitions, balance, folder)

    def _evaluate(self, package, features, meta, masks, partitions, balance, folder):
        options = self.options
        model = package["model"]
        columns, categorical = (package["columns"], package["categorical"])
        boundaries = package["boundaries"]
        threshold = package["threshold"]
        validation_scores = package["validation_scores"]
        times = pd.DatetimeIndex(meta.index.get_level_values("time"))
        cache = folder / "classifier.joblib"
        from catboost import Pool

        inference = meta.eligible & (times >= pd.Timestamp(boundaries["validation_end"]))
        if options["test_end"]:
            inference &= times < pd.Timestamp(options["test_end"])
        test_scores = (
            model.predict_proba(
                Pool(
                    direct_native(features.loc[inference], columns, categorical),
                    cat_features=categorical,
                ),
                thread_count=options["threads"],
            )[:, 1]
            if inference.any()
            else np.array([])
        )
        predictions = meta.loc[inference].copy()
        predictions["score"] = test_scores
        predictions["prediction_05"] = test_scores >= 0.5
        predictions["prediction_tuned"] = (
            test_scores >= threshold if np.isfinite(threshold) else pd.NA
        )
        predictions["tuned_threshold_available"] = bool(np.isfinite(threshold))
        predictions["evaluation_eligible"] = masks["test"].reindex(predictions.index).fillna(False)
        predictions["model_available_at"] = pd.Timestamp(package["available_at"])
        rows = []
        for name, labels, scores in [
            ("validation", meta.loc[masks["validation"], "label"], validation_scores),
            (
                "test",
                predictions.loc[predictions.evaluation_eligible, "label"],
                predictions.loc[predictions.evaluation_eligible, "score"],
            ),
        ]:
            for label, rule in package["thresholds"].items():
                rows.append(
                    dict(
                        partition=name,
                        decision=label,
                        **direct_metrics(labels, scores, rule["threshold"]),
                    )
                )
        tested = predictions.loc[predictions.evaluation_eligible]
        for name, values in [
            ("constant_train_prevalence", np.full(len(tested), package["train_prevalence"])),
            ("random_uniform_guess", np.random.default_rng(options["seed"]).random(len(tested))),
            ("always_alarm", np.ones(len(tested))),
        ]:
            rows.append(
                dict(partition="test", decision=name, **direct_metrics(tested.label, values, 0.5))
            )
        package.update(
            predictions=predictions,
            metrics=pd.DataFrame(rows),
            importance=pd.DataFrame(
                dict(
                    feature=columns,
                    importance=model.get_feature_importance(thread_count=options["threads"]),
                )
            ).sort_values("importance", ascending=False),
            learning_curve=model.get_evals_result(),
        )
        save_classifier_package(package, cache)
        _direct_save_reports(package, folder)
        return self._remember(package, masks, partitions, balance)
