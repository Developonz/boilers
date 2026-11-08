"""Portable inference. Its public Result interface also serves the existing dashboard."""

import importlib.metadata
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

from ..alarms.scoring import alarm_stream, view_policy
from ..alarms.thresholds import split_view
from ..alarms.thresholds import write_tables as write_threshold_tables
from ..artifacts.bundles import file_digest
from ..artifacts.checkpoints import STATE_CONTRACT
from ..artifacts.serialization import load_artifact
from ..decorators import numerical_job
from ..models import CORRECTION_BASES
from ..paths import PACKAGE_ROOT
from ..preprocessing.regimes import regimes
from ..preprocessing.unit import prepare_unit
from ..training.scoring import score_context, scoring_context

EXPORT_VERSION = "monitoring-3.2"


def export(state, context, spec, cfg, folder, fingerprint=None, importance_dir=None):
    folder = Path(folder)
    if folder.resolve().is_relative_to(PACKAGE_ROOT.resolve()):
        raise ValueError("Каталог экспорта должен находиться вне папки исходников lib")
    folder.mkdir(parents=True, exist_ok=True)
    package = dict(
        state=state,
        spec=spec,
        config=cfg,
        roles=context["roles"],
        unit=context["unit"],
        regime_spec=context.get("regime_spec"),
        threshold=context["threshold"],
        rules=json.loads(Path(cfg["sensor_rules"]).read_text(encoding="utf-8")),
        declared_units=context.get("declared_units", {}),
        source_load_name=next(
            (r["original"] for r in context.get("original_roles", []) if r["role"] == "load"),
            context["load"],
        ),
    )
    joblib.dump(package, folder / "state.joblib", compress=3)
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
                    robust=model.method == "AAKRRobust",
                    categorical_distance=(
                        dict(
                            columns=model.aakr_category_columns,
                            weight=model.aakr_settings["categorical_weight"],
                            metric="mean_original_feature_mismatch",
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
                    solver="pseudoinverse" if model.method == "MSET" else "kernel_average",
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
    if importance_dir:
        for file in Path(importance_dir).glob("feature_importance*.csv"):
            shutil.copy2(file, folder / file.name)
    code = folder / "lib"
    code.mkdir(exist_ok=True)
    for source in PACKAGE_ROOT.rglob("*.py"):
        relative = source.relative_to(PACKAGE_ROOT)
        target = code / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for source in PACKAGE_ROOT.rglob("*.json"):
        target = code / source.relative_to(PACKAGE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    libraries = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "catboost",
        "joblib",
        "threadpoolctl",
        "openpyxl",
        "pyarrow",
        "matplotlib",
    )
    versions = {name: importlib.metadata.version(name) for name in libraries}
    (folder / "environment.json").write_text(
        json.dumps(dict(python=sys.version, libraries=versions), indent=2), encoding="utf-8"
    )
    (folder / "requirements.txt").write_text(
        "\n".join((name + "==" + version for name, version in versions.items())) + "\n",
        encoding="utf-8",
    )
    loader = '''"""Load verified, immutable sources from this export."""
from pathlib import Path
import importlib.util
import json


def load(folder=None):
    root = Path(folder or Path(__file__).parent).resolve()
    spec = importlib.util.spec_from_file_location(
        "_boiler_export_bundle", root / "lib/artifacts/bundles.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bundle = module.read_bundle(root, {"model.py", "state.joblib", "config.json"}, capture=True)
    config = json.loads(bundle.resources["config.json"])
    required = module.detector_files(config, bundle.manifest)
    if not required.issubset(bundle.manifest):
        raise ValueError("Incomplete detector runtime")
    return module.load_runtime(bundle, "lib", ".inference.runtime")
'''
    (folder / "model.py").write_text(loader, encoding="utf-8")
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
        runtime_files=sorted(
            p.relative_to(folder).as_posix()
            for p in code.rglob("*")
            if p.is_file()
            and p.suffix in {".py", ".json"}
            and "__pycache__" not in p.relative_to(folder).parts
        ),
        version=EXPORT_VERSION,
        core="incremental",
        input=spec["variant"],
        title=spec["method"],
        run_col=context["load"],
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
        normal_history_status="unsafe_retracted" if state.get("unsafe_normal") else "ready",
        startup_steps=cfg["startup_hours"],
        smooth_steps=cfg["smooth_hours"],
        persist_steps=cfg["persist_hours"],
        views=views,
        input_aliases=context.get("aliases", {}),
        training_units=spec["sources"],
        group=spec["group"],
        cond_spec=dict(mills={}),
        training_update="incremental",
        calibration_strategy="current_version_heldout",
        label_status="causes require reviewed episodes",
    )
    if hasattr(model, "aakr_settings"):
        metadata["aakr_contract"] = 1
        metadata["aakr_bandwidth"] = model.kernel.h
        metadata["aakr_memory_rows"] = len(model.memory_f)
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
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    rows = []
    for c, r in context["roles"].items():
        row = {
            "датчик": c,
            "роль": "проверяется"
            if r == "target"
            else "условие"
            if r in ("condition", "load")
            else "состояние механизма",
        }
        for v in thresholds:
            row["обычная ошибка: " + v] = state["scale"].get(c, np.nan)
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder / "sensors.csv", index=False, encoding="utf-8-sig")
    (folder / "scaler.json").write_text(
        json.dumps(
            dict(num=[c for c, r in context["roles"].items() if r != "state"], bools=[]),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    manifest = {
        str(p.relative_to(folder)).replace("\\", "/"): file_digest(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
        and p.name != "manifest.json"
        and "__pycache__" not in p.relative_to(folder).parts
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return folder


class Model:
    def __init__(self, folder):
        self.folder = Path(folder)
        package = load_artifact(self.folder / "state.joblib")
        self.__dict__.update(package)
        self.cfg = json.loads((self.folder / "config.json").read_text(encoding="utf-8"))
        self.cols = self.state["model"].targets
        self.q = {v["name"]: self.state["scale"].to_numpy() for v in self.cfg["views"]}

    def needed(self):
        return list(self.roles)

    def normalize_input(self, frame, roles=None):
        from ..preprocessing.grid import normalize_grid

        inverse = {v: k for k, v in self.cfg.get("input_aliases", {}).items()}
        numeric = (
            [inverse.get(c, c) for c, r in self.roles.items() if r != "state"]
            if roles is None
            else [r["original"] for r in roles if r["role"] in ("load", "condition", "target")]
        )
        states = (
            [inverse.get(c, c) for c, r in self.roles.items() if r == "state"]
            if roles is None
            else [r["original"] for r in roles if r["role"] == "state"]
        )
        return normalize_grid(frame, self.config["step"], numeric, states)[0]

    def operating_mode(self, frame):
        raw = frame.rename(columns=self.cfg.get("input_aliases", {}))
        from ..preprocessing.cleaning import clean
        from ..preprocessing.evidence import evidence_features

        numeric = [c for c, r in self.roles.items() if r in ("condition", "load")]
        raw = raw.reindex(columns=list(dict.fromkeys(list(raw) + list(self.roles))))
        cleaned, _, _ = clean(raw, numeric, self.rules, self.config["step"])
        evidence = evidence_features(cleaned, self.regime_spec) if self.regime_spec else None
        return regimes(cleaned[self.cfg["run_col"]], self.threshold, self.config, evidence)["mode"]

    @numerical_job
    def score(self, frame, prepared=False, period_start=None):
        raw = frame.rename(columns=self.cfg.get("input_aliases", {})).copy()
        if not isinstance(raw.index, pd.DatetimeIndex):
            raw.index = pd.to_datetime(raw.index)
        if raw.index.has_duplicates or not raw.index.is_monotonic_increasing:
            raise ValueError("Inference requires unique, increasing timestamps")
        raw = raw.asfreq(self.config["step"])
        missing = [c for c in self.roles if c not in raw]
        if missing:
            raw = pd.concat([raw, pd.DataFrame(np.nan, index=raw.index, columns=missing)], axis=1)
        raw["Состояние"] = "Нет данных"
        hashes = pd.util.hash_pandas_object(raw, index=True).to_numpy()
        cache = getattr(self, "_prepared_cache", None)
        if (
            cache is not None
            and len(hashes) <= len(cache[0])
            and np.array_equal(hashes, cache[0][: len(hashes)])
        ):
            context = cache[1]
        else:
            context = prepare_unit(
                raw,
                self.roles,
                self.unit,
                self.config,
                self.rules,
                threshold=self.threshold,
                regime_spec=self.regime_spec,
                build_events=False,
            )
            self._prepared_cache = (hashes, context)
        start = pd.Timestamp(period_start) if period_start is not None else raw.index[0]
        context = scoring_context(
            context,
            self.spec,
            self.config,
            start,
            raw.index[-1] + pd.Timedelta(self.config["step"]),
        )
        raw = context["frame"]
        interpreter = self.folder / "interpreter.joblib"
        risk_heads = sorted(self.folder.glob("risk_*h.joblib"))
        need_features = interpreter.exists() or bool(risk_heads)
        views, matrices, errors, features, med, spread = score_context(
            self.state,
            context,
            self.spec,
            self.config,
            return_expected=True,
            with_features=need_features,
        )
        hourly, shares, episodes = ({}, {}, [])
        share_cache = {}
        for name, data in views.items():
            stream, eps = alarm_stream(data.ratio, view_policy(self.config, name))
            hourly[name, "ошибка"] = data.score
            hourly[name, "сглаженная"] = data.smoothed
            hourly[name, "порог"] = data.threshold
            hourly[name, "отношение"] = data.ratio
            hourly[name, "выше порога"] = data.ratio.gt(1)
            hourly[name, "тревога"] = stream.active
            hourly[name, "уведомление"] = stream.notification
            hourly[name, "покрытие"] = data.coverage
            for column in data:
                if column.startswith("aakr_"):
                    hourly[name, column] = data[column]
            _, base_view = split_view(name)
            if base_view not in share_cache:
                a = matrices[name]
                share_cache[base_view] = a.div(a.sum(axis=1).replace(0, np.nan), axis=0) * 100
            shares[name] = share_cache[base_view]
            for e in eps.itertuples():
                episodes.append(
                    {
                        "вид": name,
                        "начало": e.confirmed,
                        "конец": e.end,
                        "часов": float((e.end - e.confirmed) / pd.Timedelta("1h")),
                        "пик": e.peak,
                        "главные датчики": "",
                        "первое превышение": e.start,
                    }
                )
        from ..training.datasets import dataset

        f, y = dataset(
            context,
            self.spec["variant"],
            self.spec["horizon"],
            self.config,
            method=self.spec["method"],
        )
        if need_features:
            from ..risk.residual_dataset import alarm_features

            primary, _ = alarm_stream(views["mean::instant"].ratio, self.config)
            features = alarm_features(features, primary, self.config).drop(
                columns=["episode_group"], errors="ignore"
            )
        expected = (
            pd.concat({"ожидание": med, "разброс": spread, "факт": y}, axis=1)
            .swaplevel(0, 1, axis=1)
            .sort_index(axis=1)
        )
        interpretation = pd.DataFrame(dict(label="unknown", confidence=np.nan), index=raw.index)
        if interpreter.exists():
            from ..risk.residual_features import predict_head

            package = load_artifact(interpreter)
            interpretation = predict_head(package, features)
            if package.get("available_at"):
                interpretation.loc[
                    interpretation.index < pd.Timestamp(package["available_at"]),
                    ["label", "confidence"],
                ] = ["unknown", np.nan]
        for risk_head in risk_heads:
            hours = risk_head.stem[len("risk_") : -1]
            if risk_head.exists():
                from ..risk.residual_features import predict_head

                package = load_artifact(risk_head)
                from ..risk.residual_training import probabilities as head_probabilities

                probability, classes = head_probabilities(
                    package, features, require_calibration=True
                )
                raw_score, raw_classes = head_probabilities(
                    dict(package, calibrator=None), features
                )
                interpretation[f"risk_{hours}h"] = (
                    probability[:, classes.index("1.0")] if "1.0" in classes else np.nan
                )
                interpretation[f"risk_{hours}h_score"] = (
                    raw_score[:, raw_classes.index("1.0")] if "1.0" in raw_classes else np.nan
                )
                interpretation[f"risk_{hours}h_status"] = package.get("report", {}).get(
                    "probability_status", "unknown"
                )
                usable = context["eligible"] & features.features_valid.fillna(False)
                if package.get("risk_policy", self.config["risk_policy"])["samples"] == "episodes":
                    usable &= features.episode_active.eq(1)
                interpretation.loc[~usable, [f"risk_{hours}h", f"risk_{hours}h_score"]] = np.nan
                if package.get("available_at"):
                    interpretation.loc[
                        interpretation.index < pd.Timestamp(package["available_at"]),
                        f"risk_{hours}h",
                    ] = np.nan
                    interpretation.loc[
                        interpretation.index < pd.Timestamp(package["available_at"]),
                        f"risk_{hours}h_score",
                    ] = np.nan
        interpretation.loc[~context["eligible"], "label"] = "unknown"
        unusable = ~context["eligible"]
        if need_features:
            unusable = unusable | ~features.features_valid.fillna(False)
        interpretation.loc[unusable, "confidence"] = np.nan
        interpretation.loc[unusable, "label"] = "unknown"
        return SimpleNamespace(
            hourly=pd.DataFrame(hourly, index=raw.index),
            mode=context["regime"]["mode"],
            sensor_errors=matrices,
            contrib_share=shares,
            expected=expected,
            alarms=pd.DataFrame(
                episodes,
                columns=[
                    "вид",
                    "начало",
                    "конец",
                    "часов",
                    "пик",
                    "главные датчики",
                    "первое превышение",
                ],
            ),
            missing=missing,
            interpretation=interpretation,
            quality=context["quality"],
        )
