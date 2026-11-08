"""Shared-calendar unit/group fitting, exports before evaluation, resumable reports."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from ...artifacts.serialization import load_artifact
from ...artifacts.storage import atomic_dump
from ...config import lifetime_options
from ...models.registry import ModelFactory
from ...paths import PACKAGE_ROOT
from ...threads import numerical_threads
from ..export import freeze_preparation
from .artifacts import ensure_export, save_registry
from .dataset import calendar_bounds, cohort_weights, targets, temporal_split
from .metrics import report_metrics
from .models import predictions
from .regressor import source_id, source_spec, uses_regressor


def preparation_table(dataset, options, bounds=None):
    bounds = bounds or calendar_bounds(dataset, options)
    masks = temporal_split(dataset.meta, bounds, options)
    rows = []
    for phase, mask in masks.items():
        as_of = (
            bounds[phase + "_end"]
            if phase == "train"
            else bounds["validation_end" if phase == "validation" else "test_end"]
        )
        m = targets(dataset.meta.loc[mask], as_of, options)
        for unit in [*dataset.audit.unit, "ALL"]:
            part = m.loc[m.index.get_level_values("unit") == unit] if unit != "ALL" else m
            rows.append(
                dict(
                    partition=phase,
                    unit=unit,
                    rows=len(part),
                    cycles=part.cohort.nunique(),
                    failures=part.loc[part.outcome.eq(1), "event_id"].nunique(),
                    competing_stops=part.loc[part.outcome.eq(2), "event_id"].nunique(),
                    censored=int(part.outcome.eq(0).sum()),
                    start=str(part.index.get_level_values("time").min()),
                    end=str(part.index.get_level_values("time").max()),
                )
            )
    return pd.DataFrame(rows), bounds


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


def fingerprint(x, meta, schema, options, frozen, method, variant, bounds):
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
        bounds={k: str(v) for k, v in bounds.items() if k != "test_end"},
        schema=schema.to_json(),
        versions={
            n: importlib.metadata.version(n)
            for n in ("catboost", "numpy", "pandas", "scikit-learn")
        },
    )
    digest = hashlib.sha256(json.dumps(description, sort_keys=True, default=str).encode())
    for frame in (x, meta):
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    for directory in (PACKAGE_ROOT / "risk/lifetime",):
        for source in sorted(directory.glob("*.py")):
            digest.update(source.read_bytes())
    return digest.hexdigest()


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
        o = self.options
        folder = Path(folder)
        if folder.resolve().is_relative_to(PACKAGE_ROOT.resolve()):
            raise ValueError("Каталог модели должен находиться вне lib")
        folder.mkdir(parents=True, exist_ok=True)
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
        key = fingerprint(
            x.loc[tr.index.union(va.index)],
            pd.concat([tr, va]),
            schema,
            o,
            frozen,
            method,
            feature_set,
            bounds,
        )
        cache = folder / "trained.joblib"
        try:
            package = load_artifact(cache) if o["restore"] and cache.exists() else None
        except Exception:
            package = None
        if not isinstance(package, dict) or package.get("fingerprint") != key:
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
                    loss = (
                        model.validation_loss(vx, va)
                        if method == "SurvivalAFT" and len(va)
                        else 0.0
                    )
                    tuning.append(dict(scale=scale, validation_loss=loss))
                    if best is None or loss < best_loss:
                        best, best_loss = model, loss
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
            atomic_dump(package, cache)
        else:
            progress(f"{method}: восстановлены веса и подготовка без обучения")
        package["bounds"] = bounds
        package["deployment"] = ensure_export(package, folder)
        return package, masks, tr

    def evaluate(self, package, x, meta, masks, training, folder, contexts=None):
        o, bounds = self.options, package["bounds"]
        folder = Path(folder)
        reports, all_predictions = [], []
        with numerical_threads(o["threads"]):
            for phase, end in (
                ("validation", bounds["validation_end"]),
                ("test", bounds["test_end"]),
            ):
                m = targets(meta.loc[masks[phase]], end, o)
                p = predictions(package["model"], x.loc[m.index, package["columns"]], o)
                reports.append(
                    report_metrics(p, m, training, package["units"], o["horizons"], phase)
                )
                all_predictions.append(p.join(m).assign(partition=phase))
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
                    candidates = events.loc[events.stop.ge(start) & events.stop.lt(end)]
                    counts[unit] = sum(
                        event_type_at(e, end)[0] == "Авария" for _, e in candidates.iterrows()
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

    def run(self, dataset, contexts, progress=print):
        from .artifacts import saved_lifetime_exports

        if self.output.resolve().is_relative_to(PACKAGE_ROOT.resolve()):
            raise ValueError("Каталог результатов должен находиться вне lib")
        try:
            return self._run(dataset, contexts, progress)
        finally:
            if self.output.exists():
                saved_lifetime_exports(self.output)

    def _run(self, dataset, contexts, progress=print):
        root, o = self.output, self.options
        if root.resolve().is_relative_to(PACKAGE_ROOT.resolve()):
            raise ValueError("Каталог результатов должен находиться вне lib")
        root.mkdir(parents=True, exist_ok=True)
        preparation, bounds = preparation_table(dataset, o)
        preparation.to_csv(root / "partitions.csv", index=False, encoding="utf-8-sig")
        dataset.audit.to_csv(root / "data_summary.csv", index=False, encoding="utf-8-sig")
        records = []
        existing = root / "experiment_index.csv"
        index = pd.read_csv(existing).to_dict("records") if existing.exists() else []
        trainer = TimeToFailureTrainer(o)
        families = []
        for method in o["methods"]:
            families.extend(
                (method, group, list(units)) for group, units in self.cfg["groups"].items()
            ) if method == "group" else families.extend((method, unit, [unit]) for unit in contexts)
        for training_method, family, units in families:
            if not set(units).issubset(contexts):
                raise ValueError(
                    "В группе не загружены все котлы: " + str(set(units) - set(contexts))
                )
            take = dataset.meta.index.get_level_values("unit").isin(units)
            meta, features = dataset.meta.loc[take], dataset.features.loc[take]
            for variant in o["feature_sets"]:
                selected = [
                    c
                    for c in features
                    if variant == "sensors_regressor" or not c.startswith("regressor::")
                ]
                x = features[selected]
                for model_name in o["models"]:
                    if model_name == "Empirical" and variant != o["feature_sets"][0]:
                        continue
                    safe = lambda value: "".join(
                        c if c.isalnum() or c in "_-" else "_" for c in value
                    )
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
                        regressor_experiments=json.dumps(
                            o["regressor_experiments"], ensure_ascii=False
                        ),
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
                                "lifetime_regressor_start": str(
                                    dataset.regressor[u]["scores"].index.min()
                                )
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
                        records.extend(
                            dict(
                                **{k: v for k, v in row.items() if k != "status"},
                                unit=u,
                                status="ready",
                            )
                            for u in units
                        )
                        save_registry(root, records)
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
        return pd.DataFrame(index)
