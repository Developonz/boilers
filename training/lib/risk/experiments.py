"""Experiments for sensor-window risk classification."""

import gc
from pathlib import Path

import pandas as pd

from .cache import cached_direct_labels, load_experiment_features
from .folds import adaptive_direct_fold, rolling_direct_folds, rolling_policy
from .options import direct_options
from .reporting import direct_report_summary
from .storage import _experiment_json
from .training import direct_fit


def experiment_families(contexts, cfg, methods):
    if not methods or set(methods) - {"unit", "group"}:
        raise ValueError("TRAINING_METHODS: список unit / group.")
    families = []
    for method in dict.fromkeys(methods):
        if method == "unit":
            families.extend((dict(method="unit", name=u, units=[u]) for u in contexts))
        else:
            for group, units in cfg["groups"].items():
                members = [u for u in units if u in contexts]
                if not members:
                    continue
                if len(members) == 1 and "unit" in methods:
                    continue
                families.append(dict(method="group", name=group, units=members))
    return families


def run_direct_suite(
    contexts,
    cfg,
    options,
    entries,
    methods,
    variants,
    horizons,
    rolling,
    root,
    max_mb=2048,
    progress=print,
):
    return DirectExperimentSuite(cfg, options).run(
        contexts, entries, methods, variants, horizons, rolling, root, max_mb, progress
    )


def select_validation_variants(index, root=None):
    """Choose a feature set per family/horizon/time using only past validation AP."""
    needed = {"status", "validation_average_precision", "validation_index_hash"}
    if not needed.issubset(index):
        return pd.DataFrame()
    good = index.loc[
        index.status.eq("complete") & index.validation_average_precision.notna()
    ].copy()
    rows = []
    for _, group in good.groupby(["method", "name", "horizon_hours", "fold"], sort=False):
        if group.validation_index_hash.nunique() != 1:
            continue
        order = {"numeric": 0, "numeric_states": 1, "full": 2}
        winner = (
            group.assign(_simplicity=group.variant.map(order))
            .sort_values(["validation_average_precision", "_simplicity"], ascending=[False, True])
            .iloc[0]
            .drop(labels="_simplicity")
        )
        rows.append(
            {
                **winner.to_dict(),
                "selected_variant": winner["variant"],
                "selection_status": "selected_on_validation_AP"
                if len(group) > 1
                else "only_available_candidate",
                "candidate_count": len(group),
            }
        )
    result = pd.DataFrame(rows)
    if root is not None:
        result.to_csv(Path(root) / "validation_choices.csv", index=False, encoding="utf-8-sig")
        if len(result):
            latest = (
                result.sort_values("validation_end")
                .groupby(["method", "name", "horizon_hours"], sort=False)
                .tail(1)
            )
            _experiment_json(
                Path(root) / "selected_models.json",
                latest[
                    [
                        c
                        for c in (
                            "method",
                            "name",
                            "horizon_hours",
                            "selected_variant",
                            "folder",
                            "validation_end",
                            "validation_average_precision",
                            "selection_status",
                        )
                        if c in latest
                    ]
                ].to_dict("records"),
            )
        else:
            _experiment_json(Path(root) / "selected_models.json", [])
    return result


class DirectExperimentSuite:
    """Sequence disk-backed unit/group experiments without retaining all feature matrices."""

    def __init__(self, config, options):
        self.config = config
        self.options = direct_options(options)

    def run(
        self,
        contexts,
        entries,
        methods,
        variants,
        horizons,
        rolling,
        root,
        max_mb=2048,
        progress=print,
    ):
        from .export import saved_classifier_exports

        try:
            return self._run(
                contexts, entries, methods, variants, horizons, rolling, root, max_mb, progress
            )
        finally:
            saved_classifier_exports(root)

    def _run(
        self,
        contexts,
        entries,
        methods,
        variants,
        horizons,
        rolling,
        root,
        max_mb=2048,
        progress=print,
    ):
        """Only one active feature matrix, horizon label frame, and fitted model in RAM."""
        cfg, options = (self.config, self.options)
        from .export import ensure_preparation

        ensure_preparation(contexts, cfg)
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        marker = root / "evaluation_v3.json"
        if not marker.exists():
            import shutil

            backup = root / "previous_reports_before_v3"
            for name in (
                "experiment_index.csv",
                "fold_metrics.csv",
                "comparison_rolling.csv",
                "rolling_alarm_metrics.csv",
                "validation_choices.csv",
                "selected_models.json",
            ):
                old = root / name
                if old.exists():
                    backup.mkdir(exist_ok=True)
                    if not (backup / name).exists():
                        shutil.copy2(old, backup / name)
            _experiment_json(
                marker,
                dict(
                    contract=3,
                    models_folder="experiments_v3",
                    selection="past_validation_AP",
                    features="telemetry_only_v1",
                ),
            )
        families = experiment_families(contexts, cfg, methods)
        folds = rolling_direct_folds(contexts, cfg, rolling)
        if not variants or not horizons:
            raise ValueError("Задайте непустые списки FEATURE_VARIANTS и HORIZONS.")
        if len(set(horizons)) != len(horizons) or any(
            (h <= options["min_lead_hours"] for h in horizons)
        ):
            raise ValueError(
                "Проверьте HORIZONS: уникальные положительные горизонты больше min_lead_hours."
            )
        records = []
        metrics = []
        audits = []
        plans = {}

        def save():
            pd.DataFrame(records).to_csv(
                root / "experiment_index.csv", index=False, encoding="utf-8-sig"
            )
            (
                pd.concat(metrics, ignore_index=True)
                if metrics
                else pd.DataFrame(
                    columns=[
                        "method",
                        "name",
                        "variant",
                        "horizon_hours",
                        "fold",
                        "unit",
                        "decision",
                        "rows",
                    ]
                )
            ).to_csv(root / "fold_metrics.csv", index=False, encoding="utf-8-sig")
            if audits:
                pd.DataFrame(audits).drop_duplicates(["unit", "horizon_hours"]).to_csv(
                    root / "label_audit.csv", index=False, encoding="utf-8-sig"
                )

        for family in families:
            for variant in dict.fromkeys(variants):
                progress(
                    f"{family['method']} · {family['name']} · {variant}: загрузка одной матрицы"
                )
                try:
                    x, schema, mb = load_experiment_features(
                        entries, family["units"], variant, max_mb
                    )
                except ValueError as exc:
                    records.append(
                        dict(
                            **{k: v for k, v in family.items() if k != "units"},
                            variant=variant,
                            status="feature_error",
                            reason=str(exc),
                        )
                    )
                    save()
                    continue
                progress(
                    f"Активная матрица: {x.shape}; {mb:.1f} МБ (без суммирования горизонтов/моделей)"
                )
                for horizon in horizons:
                    base = direct_options(
                        {**options, "horizon_hours": horizon, "allow_single_class_evaluation": True}
                    )
                    parts = {}
                    for unit in family["units"]:
                        progress(
                            f"{unit}: метки горизонта {horizon} ч (кешируются отдельно от признаков)"
                        )
                        parts[unit], audit = cached_direct_labels(
                            contexts[unit], entries[unit], cfg, base
                        )
                        audits.append(audit)
                    meta = (
                        pd.concat(parts, names=["unit", "time"])
                        .swaplevel()
                        .sort_index(kind="stable")
                        .reindex(x.index)
                    )
                    meta.index.names = ["time", "unit"]
                    del parts
                    experiment = f"{family['method']}__{family['name']}__{variant}__{horizon}h"
                    for nominal in folds:
                        plan_key = (family["method"], family["name"], horizon, nominal["fold"])
                        if plan_key not in plans:
                            plans[plan_key] = adaptive_direct_fold(meta, base, nominal, rolling)
                        fold = plans[plan_key]
                        folder = root / "experiments_v3" / experiment / fold["fold"]
                        folder.mkdir(parents=True, exist_ok=True)
                        detail = dict(
                            method=family["method"],
                            name=family["name"],
                            units=family["units"],
                            variant=variant,
                            horizon_hours=horizon,
                            fold=fold["fold"],
                            train_end=fold["train_end"],
                            validation_end=fold["validation_end"],
                            test_end=fold["test_end"],
                        )
                        record = dict(
                            **{k: v for k, v in detail.items() if k != "units"},
                            experiment=experiment,
                            folder=str(folder.resolve()),
                            matrix_mb=mb,
                            **{k: v for k, v in fold.items() if k not in detail},
                        )
                        progress(experiment + " · " + fold["fold"])
                        opts = direct_options(
                            {
                                **base,
                                **{k: fold[k] for k in ("train_end", "validation_end", "test_end")},
                            }
                        )
                        t = meta.index.get_level_values("time")
                        if not (
                            meta.eligible
                            & (t >= pd.Timestamp(fold["validation_end"]))
                            & (t < pd.Timestamp(fold["test_end"]))
                        ).any():
                            records.append(
                                dict(
                                    **record,
                                    status="no_test_observations",
                                    reason="Нет рабочих измерений в этом периоде.",
                                )
                            )
                            save()
                            continue
                        if fold["split_status"] == "insufficient_past_events":
                            records.append(
                                dict(
                                    **record,
                                    status="insufficient_past_events",
                                    reason=fold["split_reason"],
                                )
                            )
                            save()
                            continue
                        try:
                            package, _, _, _ = direct_fit(
                                x,
                                meta,
                                schema,
                                opts,
                                folder,
                                verbose=100,
                                contexts={u: contexts[u] for u in family["units"]},
                                cfg=cfg,
                                readiness=rolling_policy(rolling),
                                experiment=detail,
                            )
                            record.update(
                                model_dir=package.get("deployment", {}).get("model_dir"),
                                export_status=package.get("deployment", {}).get("status"),
                            )
                            summary = direct_report_summary(
                                package, {u: contexts[u] for u in family["units"]}, experiment
                            )
                            for key in (
                                "method",
                                "name",
                                "variant",
                                "horizon_hours",
                                "fold",
                                "train_end",
                                "validation_end",
                                "test_end",
                            ):
                                summary[key] = detail[key]
                            summary.to_csv(
                                folder / "test_summary_by_boiler.csv",
                                index=False,
                                encoding="utf-8-sig",
                            )
                            metrics.append(summary)
                            selection = package["validation_selection"]
                            actual = package["split_summary"].set_index("partition")
                            for partition in ("train", "validation"):
                                record[partition + "_rows"] = int(actual.loc[partition, "rows"])
                                record[partition + "_positive"] = int(
                                    actual.loc[partition, "positive"]
                                )
                                record[partition + "_negative"] = int(
                                    actual.loc[partition, "negative"]
                                )
                                record[partition + "_events"] = int(
                                    actual.loc[partition, "positive_events"]
                                )
                            record["validation_negative_groups"] = int(
                                actual.loc["validation", "negative_groups"]
                            )
                            tested = (
                                package["split_summary"]
                                .loc[lambda d: d.partition.eq("test")]
                                .iloc[0]
                            )
                            records.append(
                                dict(
                                    **record,
                                    status="complete",
                                    features=len(package["columns"]),
                                    trees=package["model"].tree_count_,
                                    validation_average_precision=selection["average_precision"],
                                    validation_index_hash=selection["index_hash"],
                                    test_rows=int(tested.rows),
                                    test_positive=int(tested.positive),
                                    test_negative=int(tested.negative),
                                    test_events=int(tested.positive_events),
                                    test_status="evaluated"
                                    if package["predictions"].evaluation_eligible.any()
                                    else "no_known_test_outcomes",
                                    reason="",
                                )
                            )
                            del package, summary
                            gc.collect()
                        except ValueError as exc:
                            records.append(
                                dict(
                                    **record, status="insufficient_or_invalid_data", reason=str(exc)
                                )
                            )
                            progress("Пропуск с явной причиной: " + str(exc))
                        except Exception as exc:
                            import traceback

                            (folder / "error.txt").write_text(
                                traceback.format_exc(), encoding="utf-8"
                            )
                            records.append(
                                dict(
                                    **record,
                                    status="failed",
                                    reason=type(exc).__name__ + ": " + str(exc),
                                )
                            )
                            progress(
                                "Ошибка эксперимента: "
                                + str(exc)
                                + ". Остальные модели продолжаются."
                            )
                        save()
                    del meta
                    gc.collect()
                del x, schema
                gc.collect()
        save()
        select_validation_variants(pd.DataFrame(records), root)
        return (
            pd.DataFrame(records),
            pd.concat(metrics, ignore_index=True) if metrics else pd.DataFrame(),
        )
