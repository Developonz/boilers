"""Construct a complete portable detector package; publication is atomic in the publisher."""

import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..alarms.thresholds import split_view
from ..alarms.thresholds import write_tables as write_threshold_tables
from ..artifacts.checkpoints import STATE_CONTRACT
from ..models import CORRECTION_BASES
from ..paths import PACKAGE_ROOT
from .runtime_sources import finalize_runtime, runtime_sources

EXPORT_VERSION = "monitoring-3.2"


def inference_state(state):
    """Keep prediction and optional risk-head inputs, never the monthly trainer ledger."""
    fields = (
        "model",
        "reference",
        "condition_monitor",
        "reference_condition_monitor",
        "scale",
        "reference_scale",
        "thresholds",
        "adaptive_thresholds",
        "groups",
        "event_sensors",
        "cutoff",
        "unsafe_normal",
        "weights_revision",
        "threshold_policy_signature",
    )
    result = {key: state[key] for key in fields if key in state}
    result["audit"] = {
        key: state["audit"][key]
        for key in (
            "accepted",
            "model_fitted_at",
            "calibration_last_time",
            "mature_end",
            "last_train_time",
            "calibration_start",
            "status",
            "zone_calibration",
        )
        if key in state["audit"]
    }
    return result


def export(
    state,
    context,
    spec,
    cfg,
    folder,
    fingerprint=None,
    importance_dir=None,
    *,
    inference_only=False,
):
    if spec.get("aakr_policy"):
        from ..config.detectors import experiment_config

        cfg = experiment_config(cfg, spec)
    folder = Path(folder)
    if folder.resolve().is_relative_to(PACKAGE_ROOT.resolve()):
        raise ValueError("Каталог экспорта должен находиться вне папки исходников lib")
    folder.mkdir(parents=True, exist_ok=True)
    package = dict(
        state=inference_state(state),
        spec=spec,
        config=cfg,
        roles=context["roles"],
        unit=context["unit"],
        regime_spec=context.get("regime_spec"),
        threshold=context["threshold"],
        rules=json.loads(Path(cfg["sensor_rules"]).read_text(encoding="utf-8")),
        declared_units=context.get("declared_units", {}),
        source_load_name=next(
            (
                r["original"]
                for r in context.get("original_roles", [])
                if r["role"] == "load"
            ),
            context["load"],
        ),
        load_definition=context.get("load_definition"),
    )
    joblib.dump(package, folder / "state.joblib", compress=3)
    if not inference_only:
        write_diagnostics(state, context, cfg, folder, importance_dir)
    model = state["model"]
    monitor = state.get("condition_monitor")
    if monitor is not None:
        (folder / "condition_monitor.json").write_text(
            json.dumps(
                monitor.description(), ensure_ascii=False, indent=2, allow_nan=False
            ),
            encoding="utf-8",
        )
    sources = runtime_sources()
    libraries = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "catboost",
        "joblib",
        "threadpoolctl",
    )
    if not inference_only:
        libraries += ("openpyxl", "pyarrow", "matplotlib")
    versions = {name: importlib.metadata.version(name) for name in libraries}
    (folder / "environment.json").write_text(
        json.dumps(dict(python=sys.version, libraries=versions), indent=2),
        encoding="utf-8",
    )
    (folder / "requirements.txt").write_text(
        "\n".join((name + "==" + version for name, version in versions.items())) + "\n",
        encoding="utf-8",
    )
    thresholds = state["thresholds"].get(context["unit"]) or next(
        iter(state["thresholds"].values())
    )
    views = [
        dict(
            name=v,
            top=1,
            slow_h=cfg["slow_hours"] if v.endswith("slow48") else 0,
            thr=float(t[str(cfg["alarm_budget"])]["threshold"])
            if split_view(v)[0] == "global"
            and np.isfinite(t[str(cfg["alarm_budget"])]["threshold"])
            else None,
            threshold_method=split_view(v)[0],
            dynamic_threshold=split_view(v)[0] != "global",
            kind="observed_change" if v.endswith("::event") else "model_deviation",
        )
        for v, t in thresholds.items()
    ]
    metadata = dict(
        runtime_files=sorted(sources),
        inference_only=inference_only,
        version=EXPORT_VERSION,
        core="incremental",
        input=spec["variant"],
        title=spec["method"],
        run_col=context["load"],
        load_definition=context.get("load_definition"),
        run_thr=context["threshold"],
        causal_cleaning=True,
        trained_until=state["audit"].get(
            "last_train_time", str(state["cutoff"] - pd.Timedelta(cfg["step"]))
        ),
        step=cfg["step"],
        available_at=str(state["cutoff"]),
        last_train_time=state["audit"].get("last_train_time"),
        calibration_start=state["audit"].get("calibration_start"),
        calibration_end=state["audit"].get("mature_end"),
        preparation_history="full_causal_prefix",
        duration_units="hours",
        state_contract=STATE_CONTRACT,
        operating_threshold_source=context.get("threshold_source"),
        transfer_preparation="donor" if spec["scenario"] == "transfer" else "site",
        normal_history_status="unsafe_retracted"
        if state.get("unsafe_normal")
        else "ready",
        startup_steps=cfg["startup_hours"],
        smooth_steps=cfg["smooth_hours"],
        persist_steps=cfg["persist_hours"],
        views=views,
        input_aliases=context.get("aliases", {}),
        declared_units=context.get("declared_units", {}),
        training_units=spec["sources"],
        group=spec["group"],
        cond_spec=dict(mills={}),
        training_update="incremental",
        calibration_strategy=cfg.get("zone_policy", {})
        .get("calibration", {})
        .get("method", "current_version_heldout"),
        label_status="causes require reviewed episodes",
        checked_sensors=list(state["scale"].index),
    )
    if monitor is not None:
        metadata["condition_monitor_contract"] = monitor.contract
    if hasattr(model, "aakr_settings"):
        metadata["aakr_contract"] = 1
        metadata["aakr_bandwidth"] = model.kernel.h
        metadata["aakr_memory_rows"] = len(model.memory_f)
        metadata["aakr_spread_mode"] = model.aakr_settings.get(
            "spread_mode", "statistical"
        )
        metadata["aakr_memory_selection"] = model.aakr_settings.get(
            "memory_selection", "diverse"
        )
        metadata["aakr_sensor_input_mode"] = getattr(
            model, "sensor_input_mode", "conditions_neighbors"
        )
    if spec["method"] in CORRECTION_BASES:
        metadata["correction_base"] = CORRECTION_BASES[spec["method"]]
        metadata["correction_inputs"] = (
            "conditions_and_selected_siblings_without_self"
            if spec["variant"] == "related"
            else "conditions"
        )
        if CORRECTION_BASES[spec["method"]] == "MSET":
            metadata["correction_kernel"] = dict(
                solver="local_regularized", neighbors=20, ridge=1.0, linear=False
            )
    if fingerprint is not None:
        metadata["checkpoint_fingerprint"] = fingerprint
    (folder / "config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    rows = []
    for c, r in context["roles"].items():
        row = {
            "датчик": c,
            "роль": "проверяется"
            if r == "target" or (monitor is not None and c in monitor.heads)
            else "условие"
            if r in ("condition", "load")
            else "состояние механизма",
            "входная роль": r,
        }
        for v in thresholds:
            row["обычная ошибка: " + v] = state["scale"].get(c, np.nan)
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder / "sensors.csv", index=False, encoding="utf-8-sig")
    (folder / "scaler.json").write_text(
        json.dumps(
            dict(
                num=[c for c, r in context["roles"].items() if r != "state"], bools=[]
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    finalize_runtime(folder, sources)
    return folder


def write_diagnostics(state, context, cfg, folder, importance_dir=None):
    write_threshold_tables(state, context["unit"], folder)
    model = state["model"]
    if hasattr(model, "aakr_settings"):
        from ..models.aakr_memory import memory_table

        coverage = getattr(model, "aakr_memory_coverage", None)
        if coverage is None:
            coverage = memory_table(model.memory_f, model.aakr_settings)
        coverage.to_csv(folder / "aakr_memory.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(
            model.aakr_tuning,
            columns=[
                "h",
                "normal_error",
                "tail_error",
                "fault_follow",
                "spillover",
                "coverage",
                "objective",
                "rows",
                "moments",
                "first",
                "last",
            ],
        ).to_csv(folder / "aakr_bandwidth.csv", index=False, encoding="utf-8-sig")
        (folder / "aakr.json").write_text(
            json.dumps(
                dict(
                    policy=model.aakr_settings,
                    h=model.kernel.h,
                    status=model.aakr_tuning_status,
                    memory_rows=len(model.memory_f),
                    support_limit=model.aakr_support_limit,
                    normalization="frozen_initial_training",
                    distance_contract=getattr(model, "aakr_distance_contract", 3),
                    distance_excluded_columns=getattr(
                        model, "aakr_distance_excluded_columns", []
                    ),
                    sensor_input_mode=getattr(
                        model, "sensor_input_mode", "conditions_neighbors"
                    ),
                    spread_mode=getattr(model, "aakr_settings", {}).get(
                        "spread_mode", "statistical"
                    ),
                    spread_definition=(
                        "weighted_std_of_memory_residuals_with_final_reconstruction_weights"
                        if getattr(model, "uses_local_spread", False)
                        else "constant_initial_robust_scale_with_calibrated_floor"
                    ),
                    robust=model.method == "AAKRRobust",
                    categorical_distance=(
                        dict(
                            columns=model.aakr_category_columns,
                            weight=model.aakr_settings["categorical_weight"],
                            metric=(
                                "mechanism_count_and_identity"
                                if model.aakr_settings.get("operating_counts")
                                else "mean_original_feature_mismatch"
                            ),
                            direct_context_columns=(
                                model.aakr_context_columns
                                if getattr(model.kernel, "context_only_distance", False)
                                else []
                            ),
                            numeric_coordinates=model.kernel.distance_columns.tolist(),
                        )
                        if hasattr(model, "aakr_category_columns")
                        else None
                    ),
                ),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    if getattr(model, "sensor_input_mode", None) in ("all_other", "all"):
        mode = model.sensor_input_mode
        (folder / "sensor_inputs.json").write_text(
            json.dumps(
                dict(
                    mode=mode,
                    targets=model.targets,
                    exclude_self=mode == "all_other",
                    linear_baseline=model.kernel.lin is not None,
                    full_memory=bool(getattr(model.kernel, "full_memory", False)),
                    conditions=model.encoder.columns,
                    complete_vectors_only=True,
                    missing_query="no_estimate",
                    solver="pseudoinverse"
                    if model.method == "MSET"
                    else "kernel_average",
                    ridge=0.0 if model.method == "MSET" else None,
                    pinv_rtol=1e-10 if model.method == "MSET" else None,
                ),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        pd.DataFrame(model.related_diagnostics).to_csv(
            folder / "related_inputs.csv", index=False, encoding="utf-8-sig"
        )
    elif getattr(model, "sensor_input_mode", None) in (
        "conditions_only",
        "conditions_neighbors",
    ):
        (folder / "sensor_inputs.json").write_text(
            json.dumps(
                dict(
                    mode=model.sensor_input_mode,
                    conditions=model.encoder.columns,
                    exclude_self=True,
                    linear_baseline=model.kernel.lin is not None,
                    neighbors={
                        c: [model.targets[int(i)] for i in model.kernel.nb[j] if i >= 0]
                        for j, c in enumerate(model.targets)
                    },
                ),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    if hasattr(model, "related"):
        (folder / "related_inputs.json").write_text(
            json.dumps(model.related, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        pd.DataFrame(getattr(model, "related_diagnostics", [])).to_csv(
            folder / "related_inputs.csv", index=False, encoding="utf-8-sig"
        )
    if hasattr(model, "target_availability"):
        pd.DataFrame(model.target_availability()).to_csv(
            folder / "target_availability.csv", index=False, encoding="utf-8-sig"
        )
    if importance_dir and Path(importance_dir) != folder:
        for file in Path(importance_dir).glob("feature_importance*.csv"):
            shutil.copy2(file, folder / file.name)
