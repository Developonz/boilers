"""Shared-calendar unit/group fitting, exports before evaluation, resumable reports."""

import hashlib
import importlib.metadata
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from ...artifacts.serialization import load_artifact
from ...artifacts.training_cache import (
    CacheIdentity,
    TrainingCache,
    legacy_lifetime_sources,
    semantic_code,
)
from ...config import lifetime_options
from ...models.registry import ModelFactory
from ...paths import PACKAGE_ROOT, package_bytes
from ...performance import PerformanceRecorder
from ...threads import numerical_threads
from ..export import freeze_preparation
from .artifacts import ensure_export, register_export
from .dataset import calendar_bounds, cohort_weights, targets, temporal_split
from .metrics import report_metrics
from .models import predictions
from .regressor import source_id, source_spec, uses_regressor, validate_scores


def preparation_table(dataset, options, bounds=None):
    bounds = bounds or calendar_bounds(dataset, options)
    return sample_table(dataset.meta, options, bounds, list(dataset.audit.unit)), bounds


def sample_table(meta, options, bounds, units):
    """Actual model rows, independent cycles and outcomes, not raw hourly counts."""
    masks = temporal_split(meta, bounds, options)
    time = meta.index.get_level_values("time")
    rows = []
    for phase, mask in masks.items():
        as_of = (
            bounds[phase + "_end"]
            if phase == "train"
            else bounds["validation_end"]
            if phase == "validation"
            else bounds.get("evaluation_end", bounds["test_end"])
        )
        m = targets(meta.loc[mask], as_of, options)
        m = m.loc[m.duration_hours.gt(0)]
        candidate = (
            time < bounds["train_end"]
            if phase == "train"
            else (time >= bounds["train_end"]) & (time < bounds["validation_end"])
            if phase == "validation"
            else (time >= bounds["validation_end"]) & (time < bounds["test_end"])
        )
        for unit in [*units, "ALL"]:
            part = m.loc[m.index.get_level_values("unit") == unit] if unit != "ALL" else m
            available = (
                candidate & (meta.index.get_level_values("unit") == unit)
                if unit != "ALL"
                else candidate
            )
            rows.append(
                dict(
                    partition=phase,
                    unit=unit,
                    candidate_rows=int(available.sum()),
                    rows=len(part),
                    excluded_split_or_sampling=int(available.sum()) - len(part),
                    cycles=part.cohort.nunique(),
                    failures=int(
                        part.loc[part.outcome.eq(1), "event_id"]
                        .groupby(level="unit")
                        .nunique()
                        .sum()
                    ),
                    failure_rows=int(part.outcome.eq(1).sum()),
                    competing_stops=int(
                        part.loc[part.outcome.eq(2), "event_id"]
                        .groupby(level="unit")
                        .nunique()
                        .sum()
                    ),
                    competing_rows=int(part.outcome.eq(2).sum()),
                    censored=int(part.outcome.eq(0).sum()),
                    start=str(part.index.get_level_values("time").min()),
                    end=str(part.index.get_level_values("time").max()),
                )
            )
    return pd.DataFrame(rows)


def select_features(features, train, schema, limit):
    varying = features.nunique(dropna=False).gt(1) & features.notna().any()
    allowed = list(features.columns[varying])
    categorical = [
        c for c in allowed if c in set(schema.loc[schema.kind.eq("category"), "feature"])
    ]
    if "unit" in features and "unit" not in allowed:
        allowed.append("unit")
        categorical.append("unit")
    numeric = [c for c in allowed if c not in categorical]
    scores = pd.Series(0.0, index=numeric)
    failures = train.outcome.eq(1)
    if failures.sum() >= 4 and numeric:
        x = features.loc[failures, numeric].astype(float)
        median = x.median().fillna(0.0)
        selector = DecisionTreeRegressor(max_depth=3, min_samples_leaf=2, random_state=42)
        selector.fit(
            x.fillna(median),
            np.log(train.loc[failures, "duration_hours"]),
            sample_weight=cohort_weights(train.loc[failures]),
        )
        scores[:] = selector.feature_importances_
    # Rank on train only. Coverage breaks ties deterministically, not sensor units.
    coverage = features[numeric].notna().mean()
    rank = pd.DataFrame(dict(score=scores, coverage=coverage)).sort_values(
        ["score", "coverage"], ascending=False, kind="stable"
    )
    chosen = categorical + list(rank.index[: max(1, int(limit) - len(categorical))])
    return chosen, categorical, rank.reset_index(names="feature")


def training_identity(x, meta, schema, options, frozen, method, variant, bounds):
    relevant = {
        k: v
        for k, v in options.items()
        if k
        not in {
            "methods",
            "models",
            "feature_sets",
            "restore",
            "test_end",
            "test_days",
            "regressor_root",
            "regressor_experiments",
        }
    }
    if not uses_regressor(options):
        relevant = {k: v for k, v in relevant.items() if not k.startswith("regressor_")}
    description = dict(
        options=relevant,
        preparation=frozen,
        model=method,
        feature_set=variant,
        columns=list(x),
        dtypes=list(map(str, x.dtypes)),
        bounds={k: str(v) for k, v in bounds.items() if k not in {"test_end", "evaluation_end"}},
        schema=schema.to_json(),
        versions={
            n: importlib.metadata.version(n)
            for n in ("catboost", "numpy", "pandas", "scikit-learn")
        },
    )
    digest = hashlib.sha256(json.dumps(description, sort_keys=True, default=str).encode())
    for frame in (x, meta):
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    algorithm = lifetime_algorithm_digest()
    legacy = []
    for sources in legacy_lifetime_sources(algorithm):
        old = digest.copy()
        old.update(sources)
        legacy.append(old.hexdigest())
    digest.update(b"lifetime-fitting-contract-2")
    digest.update(algorithm.encode())
    return CacheIdentity(digest.hexdigest(), tuple(legacy))


def lifetime_algorithm_digest():
    """Fitting/target semantics; presentation and orchestration are excluded."""
    digest = hashlib.sha256(b"lifetime-fitting-contract-2")
    for name in ("models.py", "dataset.py", "regressor.py"):
        digest.update(semantic_code(package_bytes("risk/lifetime/" + name).decode("utf-8")))
    digest.update(
        semantic_code(
            package_bytes("risk/lifetime/training.py").decode("utf-8"),
            names={"select_features", "_fit_model"},
        )
    )
    return digest.hexdigest()


def fingerprint(x, meta, schema, options, frozen, method, variant, bounds):
    return training_identity(x, meta, schema, options, frozen, method, variant, bounds).fingerprint


@dataclass(frozen=True)
class LifetimeTrainingBatch:
    masks: dict
    train: pd.DataFrame
    validation: pd.DataFrame
    columns: list
    categorical: list
    feature_selection: pd.DataFrame
    train_features: pd.DataFrame
    validation_features: pd.DataFrame
    preparation: dict
    sources: dict
    identity: CacheIdentity


@dataclass(frozen=True)
class LifetimeJob:
    training_method: str
    family: str
    units: list
    feature_set: str
    bounds: dict


class TimeToFailureTrainer:
    """Persist a complete usable model before any optional test computation."""

    def __init__(self, options):
        self.options = lifetime_options(options)

    def fit(
        self,
        x,
        meta,
        schema,
        contexts,
        cfg,
        bounds,
        method,
        feature_set,
        folder,
        progress=print,
        experiment=None,
    ):
        """Publish a complete version before any optional evaluation can begin."""
        folder = Path(folder)
        if folder.resolve().is_relative_to(PACKAGE_ROOT.resolve()):
            raise ValueError("Каталог модели должен находиться вне lib")
        folder.mkdir(parents=True, exist_ok=True)
        self.performance = PerformanceRecorder(folder)
        with self.performance.measure("Подготовка времени до аварии", "preparation"):
            batch = self.prepare(x, meta, schema, contexts, cfg, bounds, method, feature_set)
        cache = TrainingCache(folder / "trained.joblib")
        with self.performance.measure("Восстановление времени до аварии", "preparation"):
            restored = cache.read(
                enabled=self.options["restore"],
                identity=batch.identity,
                required=("model", "columns", "categorical", "bounds", "deployment_preparation"),
            )
        package = restored.package
        if package is None:
            with self.performance.measure("Обучение времени до аварии", "training"):
                model, tuning = self._fit_model(batch, method, progress)
            package = self._package(
                model, tuning, batch, schema, contexts, bounds, method, feature_set, experiment
            )
            with self.performance.measure("Checkpoint времени до аварии", "export"):
                cache.save(package)
        else:
            if restored.migrated:
                package["fingerprint"] = batch.identity.fingerprint
                cache.save(package)
            progress(f"{method}: восстановлены веса и подготовка без обучения")
        if package["bounds"] != bounds:
            package["bounds"] = bounds
            cache.save(package)
        sample_table(meta, self.options, bounds, list(contexts)).to_csv(
            folder / "samples.csv", index=False, encoding="utf-8-sig"
        )
        with self.performance.measure("Публикация времени до аварии", "export"):
            package["deployment"] = ensure_export(package, folder)
        return package, batch.masks, batch.train

    def prepare(self, x, meta, schema, contexts, cfg, bounds, method, feature_set):
        o = self.options
        masks = temporal_split(meta, bounds, o)
        tr = targets(meta.loc[masks["train"]], bounds["train_end"], o)
        va = targets(meta.loc[masks["validation"]], bounds["validation_end"], o)
        tr = tr.loc[tr.duration_hours.gt(0)]
        va = va.loc[va.duration_hours.gt(0)]
        if tr.empty or not tr.outcome.eq(1).any():
            raise ValueError(
                "В обучении нет независимой зарегистрированной аварии; проверьте таблицу подготовки и даты"
            )
        missing_units = set(contexts) - set(tr.index.get_level_values("unit"))
        if missing_units:
            raise ValueError(
                "Не все котлы представлены в обучении: "
                + str(sorted(missing_units))
                + ". Проверьте общие даты и оценки регрессора; модель на неполной группе не выдаётся за обучение всей группы"
            )
        columns, categorical, selection = select_features(
            x.loc[tr.index], tr, schema, o["max_features"]
        )
        tx, vx = x.loc[tr.index, columns], x.loc[va.index, columns]
        frozen = freeze_preparation(contexts, cfg)
        sources = (
            {u: c.get("lifetime_regressor_source", source_spec(o)) for u, c in contexts.items()}
            if uses_regressor(o)
            else {}
        )
        frozen["regressor_sources"] = sources
        if any(
            pd.Timestamp(c["reference_end"]) > bounds["train_end"] for c in frozen["units"].values()
        ):
            raise ValueError(
                "Настройки подготовки определены позже начала проверки; задайте более ранний reference_end или ручные пороги"
            )
        key = training_identity(
            x.loc[tr.index.union(va.index)],
            pd.concat([tr, va]),
            schema,
            o,
            frozen,
            method,
            feature_set,
            bounds,
        )
        return LifetimeTrainingBatch(
            masks, tr, va, columns, categorical, selection, tx, vx, frozen, sources, key
        )

    def _fit_model(self, batch, method, progress):
        o = self.options
        tx, vx, tr, va = (
            batch.train_features,
            batch.validation_features,
            batch.train,
            batch.validation,
        )
        columns, categorical = batch.columns, batch.categorical
        best, best_loss, tuning = None, np.inf, []
        scales = (o["aft_scales"] if len(va) else [1.0]) if method == "SurvivalAFT" else [None]
        with numerical_threads(o["threads"]):
            for scale in scales:
                progress(
                    f"{method}: {len(tx)} обучающих строк, {len(va)} validation, {len(columns)} признаков"
                    + (f", scale={scale}" if scale else "")
                )
                model = ModelFactory.create_lifetime(method, o).fit(
                    tx, tr, categorical, validation=(vx, va) if len(va) else None, scale=scale
                )
                loss = model.validation_loss(vx, va) if method == "SurvivalAFT" and len(va) else 0.0
                tuning.append(dict(scale=scale, validation_loss=loss))
                if best is None or loss < best_loss:
                    best, best_loss = model, loss
        return best, tuning

    def _package(
        self, best, tuning, batch, schema, contexts, bounds, method, feature_set, experiment
    ):
        o, key = self.options, batch.identity.fingerprint
        columns, categorical, selection = batch.columns, batch.categorical, batch.feature_selection
        frozen, sources = batch.preparation, batch.sources
        package = dict(
            model=best,
            fingerprint=key,
            columns=columns,
            categorical=categorical,
            schema=schema,
            feature_selection=selection,
            options=o,
            bounds=bounds,
            units=list(contexts),
            deployment_preparation=frozen,
            method=method,
            regressor_history_start={
                u: c.get("lifetime_regressor_start") for u, c in contexts.items()
            },
            regressor_sources=sources,
            regressor_source=source_spec(o) if uses_regressor(o) else {},
            source_id=source_id(o),
            feature_set=feature_set,
            available_at=str(bounds["validation_end"]),
            tuning=tuning,
            experiment=experiment or {},
        )
        return package

    def evaluate(self, package, x, meta, masks, training, folder, contexts=None):
        o, bounds = self.options, package["bounds"]
        folder = Path(folder)
        profiler = getattr(self, "performance", None) or PerformanceRecorder(folder)
        reports, all_predictions = [], []
        with numerical_threads(o["threads"]):
            for phase, end in (
                ("validation", bounds["validation_end"]),
                ("test", bounds["test_end"]),
            ):
                observation_end = bounds.get("evaluation_end", end) if phase == "test" else end
                m = targets(meta.loc[masks[phase]], observation_end, o)
                with profiler.measure("Прогнозы времени до аварии · " + phase, "prediction"):
                    p = predictions(package["model"], x.loc[m.index, package["columns"]], o)
                with profiler.measure("Метрики периода · " + phase, "reporting"):
                    reports.append(
                        report_metrics(p, m, training, package["units"], o["horizons"], phase)
                    )
                    all_predictions.append(p.join(m).assign(partition=phase))
        with profiler.measure("Метрики времени до аварии", "reporting"):
            metrics = pd.concat(reports, ignore_index=True)
            for k, v in package.get("regressor_source", {}).items():
                metrics["regressor_" + k] = v
            metrics["source_id"] = package.get("source_id", "legacy_aakr")
            if contexts:
                from ...events.registry import event_type_at

                for phase, start, end in (
                    ("validation", bounds["train_end"], bounds["validation_end"]),
                    ("test", bounds["validation_end"], bounds["test_end"]),
                ):
                    counts = {}
                    for unit, c in contexts.items():
                        events = c["events"]
                        last_outcome = (
                            min(
                                bounds.get("evaluation_end", end),
                                end + pd.Timedelta(hours=o["horizon_hours"]),
                            )
                            if phase == "test"
                            else end
                        )
                        candidates = events.loc[
                            events.stop.ge(start) & events.stop.le(last_outcome)
                        ]
                        counts[unit] = sum(
                            event_type_at(
                                e, bounds.get("evaluation_end", end) if phase == "test" else end
                            )[0]
                            == "Авария"
                            for _, e in candidates.iterrows()
                        )
                    counts["ALL"] = sum(counts.values())
                    for unit, count in counts.items():
                        take = metrics.partition.eq(phase) & metrics.unit.eq(unit)
                        metrics.loc[take, "registry_failure_events"] = count
                        metrics.loc[take, "gate_failure_event_coverage"] = (
                            metrics.loc[take, "failure_events"] / count if count else np.nan
                        )
            output = pd.concat(all_predictions)
            metrics.to_csv(folder / "metrics.csv", index=False, encoding="utf-8-sig")
            output.to_parquet(folder / "predictions.parquet")
            (folder / "report.json").write_text(
                json.dumps(
                    dict(
                        fingerprint=package["fingerprint"],
                        bounds={k: str(v) for k, v in bounds.items()},
                        landmark_hours=o["landmark_hours"],
                        horizon_hours=o["horizon_hours"],
                    ),
                    indent=2,
                ),
                encoding="utf-8",
            )
            try:
                importance = pd.DataFrame(
                    dict(feature=package["columns"], importance=package["model"].importance())
                )
                importance.loc[
                    np.isfinite(importance.importance) & importance.importance.ne(0)
                ].sort_values("importance", ascending=False).to_csv(
                    folder / "importance.csv", index=False
                )
            except Exception as exc:
                (folder / "importance_error.txt").write_text(str(exc), encoding="utf-8")
        return metrics


class TimeToFailureSuite:
    def __init__(self, cfg, options, output):
        self.cfg, self.options, self.output = cfg, lifetime_options(options), Path(output)

    def restore_reports(self, dataset, contexts, progress=print):
        """Recover exports/counts and missing evaluations from frozen weights; never fit."""
        from .artifacts import register_export, saved_lifetime_exports

        root = self.output
        if root.resolve().is_relative_to(PACKAGE_ROOT.resolve()):
            raise ValueError("Каталог результатов должен находиться вне lib")
        path = root / "experiment_index.csv"
        index = pd.read_csv(path).to_dict("records") if path.exists() else []
        restored = []

        def identity(row):
            return tuple(
                str(row.get(k, ""))
                for k in (
                    "training_method",
                    "family",
                    "model",
                    "feature_set",
                    "source_id",
                    "validation_end",
                )
            )

        for cache in sorted(root.rglob("trained.joblib")):
            folder = cache.parent
            try:
                package = load_artifact(cache)
                if package.get("source_id", "raw") != source_id(self.options):
                    continue
                if (
                    package["method"] not in self.options["models"]
                    or package["feature_set"] not in self.options["feature_sets"]
                ):
                    continue
                units = package["units"]
                if not set(units).issubset(contexts):
                    raise ValueError("Для восстановления нужны все получатели: " + str(units))
                from .evaluation import variant_meta

                o, bounds = package["options"], package["bounds"]
                meta = variant_meta(dataset, units, package["feature_set"], o)
                x = dataset.features.loc[meta.index]
                missing = set(package["columns"]) - set(x)
                if missing:
                    raise ValueError("Нет сохранённых входных признаков: " + str(sorted(missing)))
                if o["trigger"] == "regressor" or package["feature_set"] == "sensors_regressor":
                    for unit in units:
                        stream = dataset.regressor.get(unit)
                        if stream is None:
                            raise ValueError("Нет исходных оценок регрессора для " + unit)
                        scores = validate_scores(
                            stream["scores"], {**source_spec(o), "unit": unit}, require_source=True
                        )
                        if (
                            scores.attrs["regressor_source"].get("selection_id")
                            != package["source_id"]
                        ):
                            raise ValueError("Источник отклонений отличается от сохранённой модели")
                sample_table(meta, o, bounds, units).to_csv(
                    folder / "samples.csv", index=False, encoding="utf-8-sig"
                )
                metadata = ensure_export(package, folder)
                register_export(root, metadata)
                report_path = folder / "report.json"
                try:
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    report = {}
                complete = (
                    report.get("fingerprint") == package["fingerprint"]
                    and report.get("bounds") == {k: str(v) for k, v in bounds.items()}
                    and (folder / "metrics.csv").exists()
                    and (folder / "predictions.parquet").exists()
                )
                if not complete:
                    progress("Досчёт без обучения: " + str(folder))
                    masks = temporal_split(meta, bounds, o)
                    train = targets(meta.loc[masks["train"]], bounds["train_end"], o)
                    train = train.loc[train.duration_hours.gt(0)]
                    TimeToFailureTrainer(o).evaluate(
                        package,
                        x,
                        meta,
                        masks,
                        train,
                        folder,
                        contexts={u: contexts[u] for u in units},
                    )
                row = {
                    **metadata,
                    **package.get("experiment", {}),
                    "model": package["method"],
                    "feature_set": package["feature_set"],
                    "units": json.dumps(units, ensure_ascii=False),
                    "folder": str(folder.resolve()),
                    "status": "complete",
                    "reason": "",
                    **{k: str(v) for k, v in bounds.items()},
                    "regressor_root": o["regressor_root"],
                    "regressor_experiments": json.dumps(
                        o["regressor_experiments"], ensure_ascii=False
                    ),
                }
                index = [r for r in index if identity(r) != identity(row)]
                index.append(row)
                restored.append(row)
            except Exception as exc:
                progress("Не удалось восстановить " + str(folder) + ": " + str(exc))
                restored.append(
                    dict(
                        folder=str(folder),
                        status="restore_failed",
                        reason=type(exc).__name__ + ": " + str(exc),
                    )
                )
        if index:
            temporary = path.with_suffix(".csv.tmp")
            pd.DataFrame(index).to_csv(temporary, index=False, encoding="utf-8-sig")
            temporary.replace(path)
        saved_lifetime_exports(root)
        if self.options["evaluation"] == "rolling_events":
            from .evaluation import save_event_reports

            save_event_reports(root, dataset, contexts, self.options)
        return pd.DataFrame(restored)

    def run(self, dataset, contexts, progress=print):
        from .artifacts import saved_lifetime_exports

        if self.output.resolve().is_relative_to(PACKAGE_ROOT.resolve()):
            raise ValueError("Каталог результатов должен находиться вне lib")
        try:
            return self._run_jobs(dataset, contexts, progress)
        finally:
            if self.output.exists():
                saved_lifetime_exports(self.output)

    def plan(self, dataset, contexts):
        """One shared calendar for every recipient of each group model."""
        from .evaluation import plan_folds, variant_meta

        o = self.options
        plans = []
        for method in o["methods"]:
            families = self.cfg["groups"] if method == "group" else {u: [u] for u in contexts}
            for family, units in families.items():
                if not set(units).issubset(contexts):
                    raise ValueError(
                        "В группе не загружены все котлы: " + str(set(units) - set(contexts))
                    )
                for variant in o["feature_sets"]:
                    meta = variant_meta(dataset, units, variant, o)
                    reference_end = max(
                        pd.Timestamp(contexts[u]["preparation_reference_end"]) for u in units
                    )
                    plan = plan_folds(meta, o, units, train_not_before=reference_end)
                    plan["training_method"], plan["family"], plan["feature_set"] = (
                        method,
                        family,
                        variant,
                    )
                    plans.append(plan)
        return pd.concat(plans, ignore_index=True) if plans else pd.DataFrame()

    def _jobs(self, dataset, contexts):
        """Build one shared temporal plan; group members always travel together."""
        o = self.options
        if o["evaluation"] == "rolling_events":
            plan = self.plan(dataset, contexts)
            plan.to_csv(self.output / "folds.csv", index=False, encoding="utf-8-sig")
            for row in plan.loc[plan.status.eq("ready")].to_dict("records"):
                method, family = row["training_method"], row["family"]
                units = list(self.cfg["groups"][family]) if method == "group" else [family]
                bounds = {
                    k: pd.Timestamp(row[k])
                    for k in ("train_end", "validation_end", "test_end", "evaluation_end")
                }
                yield LifetimeJob(method, family, units, row["feature_set"], bounds)
        else:
            _, bounds = preparation_table(dataset, o)
            for method in o["methods"]:
                families = self.cfg["groups"] if method == "group" else {u: [u] for u in contexts}
                for family, units in families.items():
                    for variant in o["feature_sets"]:
                        yield LifetimeJob(method, family, list(units), variant, bounds)

    def _run_jobs(self, dataset, contexts, progress):
        from .evaluation import save_event_reports

        root = self.output
        root.mkdir(parents=True, exist_ok=True)
        dataset.audit.to_csv(root / "data_summary.csv", index=False, encoding="utf-8-sig")
        path = root / "experiment_index.csv"
        index = pd.read_csv(path).to_dict("records") if path.exists() else []
        prepared = False
        for job in self._jobs(dataset, contexts):
            missing = set(job.units) - set(contexts)
            if missing:
                raise ValueError("В группе не загружены все котлы: " + str(missing))
            if not prepared:
                # Rolling readiness belongs to each group's planned bounds. A
                # speculative global split must never reject otherwise ready jobs.
                preparation, _ = preparation_table(dataset, self.options, job.bounds)
                preparation.to_csv(root / "partitions.csv", index=False, encoding="utf-8-sig")
                prepared = True
            index = self._execute_job(job, dataset, contexts, index, progress)
        if not prepared:
            pd.DataFrame(columns=["unit", "partition", "rows"]).to_csv(
                root / "partitions.csv", index=False, encoding="utf-8-sig"
            )
        # Each job is durable already. An interrupted run must not start a new,
        # potentially expensive report while the caller is trying to stop it.
        if self.options["evaluation"] == "rolling_events":
            save_event_reports(root, dataset, contexts, self.options)
        return pd.DataFrame(index)

    def _execute_job(self, job, dataset, contexts, index, progress):
        from .evaluation import variant_meta

        root, o = self.output, self.options
        training_method, family, units = job.training_method, job.family, job.units
        variant, bounds = job.feature_set, job.bounds
        trainer = TimeToFailureTrainer(o)
        meta = variant_meta(dataset, units, variant, o)
        features = dataset.features.loc[meta.index]
        selected = [
            c for c in features if variant == "sensors_regressor" or not c.startswith("regressor::")
        ]
        x = features[selected]
        for model_name in o["models"]:
            if model_name == "Empirical" and variant != o["feature_sets"][0]:
                continue
            safe = lambda value: "".join(c if c.isalnum() or c in "_-" else "_" for c in value)
            folder = (
                root
                / "experiments"
                / f"{training_method}__{safe(family)}__{model_name}__{variant}"
                / source_id(o)
                / "versions"
                / bounds["validation_end"].strftime("%Y%m%dT%H%M%S")
            )
            row = dict(
                training_method=training_method,
                family=family,
                model=model_name,
                feature_set=variant,
                units=json.dumps(units, ensure_ascii=False),
                folder=str(folder.resolve()),
                status="training",
                source_id=source_id(o),
                regressor_root=o["regressor_root"],
                regressor_experiments=json.dumps(o["regressor_experiments"], ensure_ascii=False),
                **(
                    {"regressor_" + k: v for k, v in source_spec(o).items()}
                    if uses_regressor(o)
                    else {}
                ),
                **{k: str(v) for k, v in bounds.items()},
            )
            index = [r for r in index if r.get("folder") != row["folder"]]
            index.append(row)
            try:
                progress(f"{training_method} · {family} · {model_name} · {variant}")
                selected_contexts = {
                    u: {
                        **contexts[u],
                        "lifetime_regressor_start": str(dataset.regressor[u]["scores"].index.min())
                        if u in dataset.regressor
                        else None,
                        "lifetime_regressor_source": dataset.regressor[u].get(
                            "source",
                            dataset.regressor[u]["scores"].attrs.get("regressor_source"),
                        )
                        if u in dataset.regressor
                        else None,
                    }
                    for u in units
                }
                package, masks, train = trainer.fit(
                    x,
                    meta,
                    dataset.schema,
                    selected_contexts,
                    self.cfg,
                    bounds,
                    model_name,
                    variant,
                    folder,
                    progress,
                    experiment=dict(training_method=training_method, family=family),
                )
                row.update(package["deployment"])
                row["units"] = json.dumps(units, ensure_ascii=False)
                row["fingerprint"] = package["fingerprint"]
                row["status"] = "trained"
                # Every member is registered before even the first test prediction.
                register_export(root, package["deployment"])
                pd.DataFrame(index).to_csv(
                    root / "experiment_index.csv", index=False, encoding="utf-8-sig"
                )
                trainer.evaluate(package, x, meta, masks, train, folder, selected_contexts)
                row["status"] = "complete"
            except Exception as exc:
                row.update(
                    status="failed" if "model_dir" not in row else "report_failed",
                    reason=type(exc).__name__ + ": " + str(exc),
                )
                folder.mkdir(parents=True, exist_ok=True)
                import traceback

                (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                progress(row["reason"])
            finally:
                pd.DataFrame(index).to_csv(
                    root / "experiment_index.csv", index=False, encoding="utf-8-sig"
                )
        return index
