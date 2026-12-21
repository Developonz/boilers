"""Missing operational classifiers are independent of retrospective test readiness."""

import gc
from pathlib import Path

import pandas as pd

from .cache import cached_direct_labels, load_experiment_features
from .experiments import experiment_families
from .export import saved_classifier_exports
from .options import direct_options
from .training import DirectRiskClassifier


def _save_deployment_rows(root, rows):
    if not rows:
        return
    path = root / "deployment_models.csv"
    current = pd.DataFrame(rows)
    try:
        previous = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        previous = pd.DataFrame()
    result = pd.concat([previous, current], ignore_index=True).drop_duplicates(
        ["method", "name", "horizon_hours"], keep="last"
    )
    temporary = path.with_suffix(".tmp.csv")
    result.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def classifier_label_diagnostics(contexts, cfg, options, entries, horizons=(168,)):
    """Counts that distinguish registry entries, usable positives and censoring."""
    rows = []
    for unit, context in contexts.items():
        for horizon in horizons:
            _, audit = cached_direct_labels(
                context, entries[unit], cfg, direct_options({**options, "horizon_hours": horizon})
            )
            rows.append({**audit, "registry_events": len(context["events"])})
    return pd.DataFrame(rows)


def train_missing_classifier_models(
    contexts,
    cfg,
    options,
    entries,
    root,
    *,
    methods=("unit", "group"),
    horizons=(168,),
    variant="numeric",
    units=None,
    max_mb=2048,
    progress=print,
):
    """Fit only absent families/horizons, using all already-known outcomes.

    Both real classes are required, even with one event. There is no test or
    tuned threshold. Existing evaluation packages are reused, never overwritten.
    Group training retains all members even when units restricts the recipients
    of interest. Publication is inside DirectRiskClassifier.fit, before reports.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if units is not None and set(units) - set(contexts):
        raise ValueError("Не загружены котлы: " + str(sorted(set(units) - set(contexts))))
    registry = saved_classifier_exports(root)
    rows = []
    for family in experiment_families(contexts, cfg, methods):
        if units is not None and not set(units).intersection(family["units"]):
            continue
        for horizon in dict.fromkeys(horizons):
            selected = registry.loc[
                registry.status.eq("ready")
                & registry.method.eq(family["method"])
                & registry.family.eq(family["name"])
                & registry.horizon_hours.eq(horizon)
            ]
            selected = selected.loc[
                selected.units.map(
                    lambda value: set(family["units"]).issubset(set(str(value).split(", ")))
                )
            ]
            if not selected.empty:
                selected = selected.sort_values("available_at").iloc[-1]
                deployment = selected.get("fold") == "deployment"
                rows.append(
                    dict(
                        method=family["method"],
                        name=family["name"],
                        horizon_hours=horizon,
                        variant=selected.variant,
                        fold=selected.get("fold"),
                        units=", ".join(family["units"]),
                        status="deployment_only" if deployment else "already_ready",
                        model_dir=selected.model_dir,
                        folder=str(Path(selected.model_dir).parent),
                        validation_end=selected.available_at,
                        available_at=selected.available_at,
                        reason="Пакет сохранён ранее; повторное обучение не требуется.",
                    )
                )
                continue
            folder = (
                root
                / "deployment_models"
                / f"{family['method']}__{family['name']}__{variant}__{horizon}h"
            )
            record = dict(
                method=family["method"],
                name=family["name"],
                units=", ".join(family["units"]),
                variant=variant,
                horizon_hours=horizon,
                fold="deployment",
                folder=str(folder.resolve()),
                status="pending",
            )
            x = meta = schema = package = None
            try:
                end = max(contexts[u]["frame"].index[-1] for u in family["units"])
                opts = direct_options(
                    {
                        **options,
                        "horizon_hours": horizon,
                        "deployment_only": True,
                        "train_end": str(end),
                        "validation_end": str(end),
                        "test_end": None,
                        "allow_single_class_evaluation": True,
                    }
                )
                x, schema, _ = load_experiment_features(entries, family["units"], variant, max_mb)
                parts = {
                    u: cached_direct_labels(contexts[u], entries[u], cfg, opts)[0]
                    for u in family["units"]
                }
                meta = (
                    pd.concat(parts, names=["unit", "time"])
                    .swaplevel()
                    .sort_index(kind="stable")
                    .reindex(x.index)
                )
                del parts
                t = meta.index.get_level_values("time")
                usable = (
                    meta.eligible
                    & meta.label.notna()
                    & pd.to_datetime(meta.label_known_at).le(end)
                    & (t < end)
                )
                known = meta.loc[usable]
                record.update(
                    available_at=str(end),
                    validation_end=str(end),
                    train_positive=int(known.label.eq(1).sum()),
                    train_negative=int(known.label.eq(0).sum()),
                    train_events=int(known.loc[known.label.eq(1), "label_group"].nunique()),
                    unknown_outcomes=int((meta.eligible & meta.label.isna()).sum()),
                    test_rows=0,
                )
                if known.label.nunique() != 2:
                    record.update(
                        status="unavailable_single_class",
                        reason=f"Известных предаварийных часов: {record['train_positive']}; фоновых: {record['train_negative']}. "
                        "Нужны оба класса. Используйте group с авариями других котлов; искусственные положительные метки не создаются.",
                    )
                    rows.append(record)
                    progress(f"{family['name']} · {horizon} ч: " + record["reason"])
                    continue
                progress(
                    f"{family['method']} · {family['name']} · {horizon} ч: обучение для дашборда, "
                    f"{len(known)} известных часов, {record['train_events']} аварий; независимого теста нет"
                )
                package, *_ = DirectRiskClassifier(opts).fit(
                    x,
                    meta,
                    schema,
                    folder,
                    verbose=100,
                    contexts={u: contexts[u] for u in family["units"]},
                    cfg=cfg,
                    experiment={
                        **family,
                        "variant": variant,
                        "horizon_hours": horizon,
                        "fold": "deployment",
                    },
                )
                record.update(
                    status="deployment_only",
                    model_dir=package["deployment"]["model_dir"],
                    train_rows=package["training_rows"],
                    threshold=0.5,
                    reason="Все известные исходы использованы в обучении. Независимые метрики отсутствуют; порог 0.5 без подбора.",
                )
                rows.append(record)
            except Exception as error:
                record.update(status="failed", reason=type(error).__name__ + ": " + str(error))
                rows.append(record)
                progress(f"{family['name']} · {horizon} ч: " + record["reason"])
            finally:
                registry = saved_classifier_exports(root)
                x = meta = schema = package = None
                gc.collect()
                _save_deployment_rows(root, rows)
    result = pd.DataFrame(rows)
    _save_deployment_rows(root, rows)
    return result
