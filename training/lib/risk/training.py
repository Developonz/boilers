"""Training for sensor-window risk classification."""

import hashlib
import importlib.metadata
import json
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..artifacts.training_cache import CacheIdentity, TrainingCache
from ..performance import PerformanceRecorder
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


@dataclass(frozen=True)
class DirectTrainingBatch:
    masks: dict
    partitions: pd.DataFrame
    boundaries: dict
    positions: np.ndarray
    weights: object
    balance: pd.DataFrame
    train: pd.DataFrame
    columns: list
    dropped: list
    categorical: list
    frozen_preparation: dict | None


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
        """Prepare past-only samples, restore/fit, calibrate, publish, then evaluate."""
        folder = Path(folder)
        cache = TrainingCache(folder / "classifier.joblib").path
        folder.mkdir(parents=True, exist_ok=True)
        self.performance = PerformanceRecorder(folder)
        with self.performance.measure("Подготовка классификатора", "preparation"):
            batch = self.prepare(features, meta, schema, contexts, cfg, readiness)
            token = self._fingerprint(features, meta, batch, contexts, cfg)
        with self.performance.measure("Восстановление классификатора", "preparation"):
            package = self._restore(cache, batch, schema, token)
        if package is None:
            with self.performance.measure("Обучение классификатора", "training"):
                package = self._fit_model(features, meta, schema, batch, folder, token, verbose)
            # Keep fitted state even if threshold selection is interrupted.
            with self.performance.measure("Checkpoint классификатора", "export"):
                save_classifier_package(package, cache)
        if "thresholds" not in package or "validation_predictions" not in package:
            with self.performance.measure("Калибровка классификатора", "calibration"):
                self._calibrate(package, features, meta, batch, cfg, contexts)
            with self.performance.measure("Checkpoint порогов", "export"):
                save_classifier_package(package, cache)
        with self.performance.measure("Публикация классификатора", "export"):
            self._publish(package, folder, experiment)
        if all(k in package for k in ("metrics", "predictions", "importance")):
            print("Модель и проверка восстановлены: данные и настройки совпадают.", flush=True)
            with self.performance.measure("Восстановление отчётов классификатора", "reporting"):
                _direct_save_reports(package, folder)
            return self._remember(package, batch.masks, batch.partitions, batch.balance)
        return self._evaluate(
            package, features, meta, batch.masks, batch.partitions, batch.balance, folder
        )

    def prepare(self, features, meta, schema, contexts=None, cfg=None, readiness=None):
        options = self.options
        masks, partitions, boundaries = direct_split(meta, options)
        if readiness and not options["deployment_only"]:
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
        return DirectTrainingBatch(
            masks,
            partitions,
            boundaries,
            positions,
            weights,
            balance,
            train,
            columns,
            dropped,
            categorical,
            frozen_preparation,
        )

    def _fingerprint(self, features, meta, batch, contexts, cfg):
        options, boundaries = self.options, batch.boundaries
        frozen_preparation = batch.frozen_preparation
        signature = hashlib.sha256(
            json.dumps(
                dict(
                    contract=5,
                    # Preserve identities of existing evaluation checkpoints.
                    options={k: v for k, v in options.items() if k != "deployment_only" or v},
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
        return signature.hexdigest()

    def _restore(self, cache, batch, schema, token):
        options, columns, categorical = self.options, batch.columns, batch.categorical
        restored = TrainingCache(cache).read(
            enabled=options["restore"],
            identity=CacheIdentity(token),
            required=("model", "columns", "categorical", "schema", "validation_scores"),
        )
        if restored.package is not None:
            cached = restored.package
            compatible_schema = (
                list(cached.get("columns", [])) == columns
                and list(cached.get("categorical", [])) == categorical
                and isinstance(cached.get("schema"), pd.DataFrame)
                and cached["schema"].equals(schema)
            )
            if compatible_schema:
                return cached
        return None

    def _fit_model(self, features, meta, schema, batch, folder, token, verbose):
        from catboost import CatBoostClassifier, Pool

        from ..threads import numerical_threads

        options, masks, boundaries = self.options, batch.masks, batch.boundaries
        train, positions, weights = batch.train, batch.positions, batch.weights
        columns, categorical, dropped = batch.columns, batch.categorical, batch.dropped
        partitions, balance = batch.partitions, batch.balance
        frozen_preparation = batch.frozen_preparation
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
        validation_pool = (
            Pool(
                direct_native(validation, columns, categorical),
                meta.loc[masks["validation"], "label"].astype(int),
                cat_features=categorical,
            )
            if not validation.empty
            else None
        )
        with numerical_threads(options["threads"]):
            fit_options = dict(verbose=verbose)
            if validation_pool is not None:
                fit_options.update(
                    eval_set=validation_pool,
                    use_best_model=True,
                    early_stopping_rounds=int(options["early_stopping_rounds"]),
                )
            model.fit(train_pool, **fit_options)
        validation_scores = (
            model.predict_proba(validation_pool, thread_count=options["threads"])[:, 1]
            if validation_pool is not None
            else np.array([])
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
            dropped_columns=dropped,
            fingerprint=token,
            weights_revision=uuid.uuid4().hex,
            score_status="uncalibrated_after_balanced_training"
            if options["balance_train"]
            else "uncalibrated_natural_training",
            available_at=boundaries["validation_end"],
            training_purpose="deployment_only" if options["deployment_only"] else "evaluation",
            training_rows=len(positions),
            train_prevalence=float(meta.loc[masks["train"], "label"].mean()),
            split_summary=partitions,
            balance_summary=balance,
            validation_scores=validation_scores,
        )
        if frozen_preparation is not None:
            package["deployment_preparation"] = frozen_preparation
        return package

    def _calibrate(self, package, features, meta, batch, cfg, contexts):
        from catboost import Pool

        options, masks, boundaries = self.options, batch.masks, batch.boundaries
        model, validation_scores = package["model"], package["validation_scores"]
        columns, categorical = batch.columns, batch.categorical
        threshold, threshold_table, threshold_status = direct_threshold(
            meta.loc[masks["validation"], "label"].astype(int), validation_scores, options
        )
        package.update(
            threshold=threshold, threshold_status=threshold_status, threshold_table=threshold_table
        )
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
        vp["score"] = (
            model.predict_proba(
                Pool(
                    direct_native(features.loc[vquery], columns, categorical),
                    cat_features=categorical,
                ),
                thread_count=options["threads"],
            )[:, 1]
            if vquery.any()
            else np.array([])
        )
        package["validation_predictions"] = vp
        package["alarm_step"] = (cfg or {}).get("step", "1h")
        if options["alarm_selection"] and contexts is not None and not vp.empty:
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
        if options["deployment_only"]:
            package.update(threshold=0.5, threshold_status="fixed_05_no_independent_validation")
        return package

    def _publish(self, package, folder, experiment):
        previous = package.get("deployment"), package.get("experiment")
        if experiment is not None:
            package["experiment"] = dict(experiment)
        ensure_classifier_export(package, folder)
        if previous != (package.get("deployment"), package.get("experiment")):
            save_classifier_package(package, folder / "classifier.joblib")

    def _evaluate(self, package, features, meta, masks, partitions, balance, folder):
        profiler = getattr(self, "performance", None) or PerformanceRecorder(folder)
        options = self.options
        model = package["model"]
        columns, categorical = (package["columns"], package["categorical"])
        boundaries = package["boundaries"]
        threshold = package["threshold"]
        validation_scores = package["validation_scores"]
        times = pd.DatetimeIndex(meta.index.get_level_values("time"))
        cache = folder / "classifier.joblib"
        from catboost import Pool

        with profiler.measure("Прогнозы классификатора", "prediction"):
            inference = meta.eligible & (times >= pd.Timestamp(boundaries["validation_end"]))
            if options["deployment_only"]:
                inference &= False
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
            predictions["evaluation_eligible"] = (
                masks["test"].reindex(predictions.index).fillna(False)
            )
            predictions["model_available_at"] = pd.Timestamp(package["available_at"])
        with profiler.measure("Метрики и отчёты классификатора", "reporting"):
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
                (
                    "random_uniform_guess",
                    np.random.default_rng(options["seed"]).random(len(tested)),
                ),
                ("always_alarm", np.ones(len(tested))),
            ]:
                rows.append(
                    dict(
                        partition="test", decision=name, **direct_metrics(tested.label, values, 0.5)
                    )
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
