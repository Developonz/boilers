"""Export trained 05 classifiers with frozen preparation and native weights."""

import ast
import hashlib
import importlib.metadata
import json
import os
import shutil
import uuid
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from ..artifacts.bundles import BundleChangedError, file_digest, read_bundle
from ..artifacts.serialization import load_artifact
from ..paths import PACKAGE_ROOT

ROOT = PACKAGE_ROOT


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    return value


def _json(path, value):
    Path(path).write_text(
        json.dumps(_plain(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def ensure_preparation(contexts, cfg):
    """Recover legacy notebook provenance only after reproducing its actual inputs."""
    missing = {
        u: c
        for u, c in contexts.items()
        if "preparation_rules" not in c or "preparation_config" not in c
    }
    if not missing:
        return
    from ..preprocessing.cleaning import clean
    from ..preprocessing.evidence import evidence_features
    from ..preprocessing.regimes import regimes
    from ..preprocessing.rules import read_rules

    rules = read_rules(cfg["sensor_rules"])
    preparation = {
        k: deepcopy(cfg[k]) for k in ("step", "startup_hours", "load_hold_hours", "regime_policy")
    }
    for unit, c in missing.items():
        checked = [s for s, r in c["roles"].items() if r in ("target", "load", "condition")]
        cleaned, flags, changes = clean(c["frame"], checked, rules, cfg["step"])
        mode = regimes(
            cleaned[c["load"]], c["threshold"], cfg, evidence_features(cleaned, c["regime_spec"])
        )
        matches = cleaned.equals(c["cleaned"]) and mode.equals(c["regime"])
        del cleaned, flags, changes, mode
        if not matches:
            raise ValueError(
                f"{unit}: текущие настройки дают другую подготовку. Повторите раздел 2 (подготовка источников), затем разделы 3–6. Ранее сохранённые модели не удалены."
            )
    for c in missing.values():
        c["preparation_rules"] = deepcopy(rules)
        c["preparation_config"] = deepcopy(preparation)
    print(
        "Настройки подготовки восстановлены; совпадение данных проверено: " + ", ".join(missing),
        flush=True,
    )


def freeze_preparation(contexts, cfg):
    ensure_preparation(contexts, cfg)
    units = {}
    for unit, c in contexts.items():
        units[unit] = dict(
            roles=c["roles"],
            aliases=c.get("aliases", {}),
            declared_units=c.get("declared_units", {}),
            threshold=c["threshold"],
            threshold_source=c["threshold_source"],
            load=c["load"],
            load_definition=c.get("load_definition"),
            regime_spec=c["regime_spec"],
            reference_end=str(c["preparation_reference_end"]),
            history_start=str(c["frame"].index[0]),
        )
    first = next(iter(contexts.values()))
    if not all(("preparation_rules" in c and "preparation_config" in c for c in contexts.values())):
        raise ValueError(
            "Повторите подготовку данных: отсутствуют зафиксированные правила подготовки"
        )
    rules = first["preparation_rules"]
    preparation = first["preparation_config"]
    if any(
        (
            c["preparation_rules"] != rules or c["preparation_config"] != preparation
            for c in contexts.values()
        )
    ):
        raise ValueError("В группе различаются настройки подготовки")
    return _plain(dict(units=units, sensor_rules=rules, preparation=preparation))


def _copy_inference_source(source, target, runtime):
    """Translate imports into the self-contained classifier runtime layout."""
    source, target, runtime = Path(source), Path(target), Path(runtime)
    original = "lib." + ".".join(source.relative_to(ROOT).with_suffix("").parts)
    original_package = original.rsplit(".", 1)[0]
    sources = _runtime_sources()
    destination_by_module = {
        "lib." + ".".join(p.relative_to(ROOT).with_suffix("").parts): ".".join(
            Path(name).with_suffix("").parts
        )
        for name, p in sources.items()
    }
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        module = node.module or ""
        if node.level:
            prefix = original_package.split(".")
            module = ".".join(prefix[: len(prefix) - node.level + 1] + ([module] if module else []))
        if module.startswith("lib."):
            if module not in destination_by_module:
                raise ValueError("Missing classifier runtime dependency: " + module)
            node.module = destination_by_module[module]
            node.level = len(target.parent.relative_to(runtime).parts) + 1
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(ast.unparse(tree) + "\n", encoding="utf-8")


def _runtime_sources():
    sources = {"inference.py": ROOT / "risk/portable.py"}
    for name in ("cleaning", "regimes", "evidence", "grid", "load"):
        sources[f"preprocessing/{name}.py"] = ROOT / f"preprocessing/{name}.py"
    for name in ("features", "options"):
        sources[f"risk/{name}.py"] = ROOT / f"risk/{name}.py"
    return sources


def _export_token(package):
    fields = (
        "fingerprint",
        "weights_revision",
        "deployment_preparation",
        "columns",
        "categorical",
        "options",
        "available_at",
        "threshold",
        "threshold_status",
        "thresholds",
        "score_status",
        "training_purpose",
        "experiment",
        "validation_selection",
        "feature_contract",
    )
    digest = hashlib.sha256(
        json.dumps(
            _plain({k: package.get(k) for k in fields}),
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    )
    digest.update(package["schema"].to_json().encode())
    for source in [Path(__file__), *_runtime_sources().values()]:
        digest.update(source.read_bytes())
    for name in ("catboost", "numpy", "pandas"):
        digest.update((name + importlib.metadata.version(name)).encode())
    return digest.hexdigest()


def classifier_export_ready(folder, token):
    folder = Path(folder).resolve()
    try:
        bundle = read_bundle(folder, {"config.json"}, capture=True)
        config = json.loads(bundle.resources["config.json"])
        manifest = bundle.manifest
        if not isinstance(config, dict) or not isinstance(manifest, dict):
            return False
        required = {
            "config.json",
            "classifier.cbm",
            "feature_schema.csv",
            "requirements.txt",
            "runtime/__init__.py",
            "runtime/feature_functions.py",
            "runtime/preparation.py",
            "runtime/regime_evidence.py",
            "runtime/input_grid.py",
            "runtime/preprocessing/__init__.py",
            "runtime/risk/__init__.py",
            *("runtime/" + name for name in _runtime_sources()),
        }
        runtime_files = config.get("runtime_files", [])
        if not isinstance(runtime_files, list) or any(
            not isinstance(p, str) for p in runtime_files
        ):
            return False
        if config.get("version") != "direct-risk-1" or config.get("export_fingerprint") != token:
            return False
        return (required | set(runtime_files)).issubset(manifest)
    except (OSError, ValueError, TypeError, BundleChangedError):
        return False


def ensure_classifier_export(package, folder):
    """Publish a complete inference bundle before test reports, including on restore."""
    import tempfile

    from ..artifacts.publication import _file_operation, publish_export

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    prepared = package.get("deployment_preparation")
    if not prepared:
        status = dict(status="unavailable", reason="missing_deployment_preparation", model_dir=None)
    elif "threshold" not in package:
        status = dict(status="unavailable", reason="threshold_calibration_pending", model_dir=None)
    else:
        target = folder / "model"
        token = _export_token(package)
        if not classifier_export_ready(target, token):
            with tempfile.TemporaryDirectory(prefix=".classifier-", dir=folder) as temporary:
                staged = Path(temporary) / "model"
                export_classifier(package, None, None, staged, fingerprint=token)
                if not classifier_export_ready(staged, token):
                    raise ValueError("Не удалось проверить полный экспорт классификатора")
                publish_export(staged, target)
        detail = package.get("experiment", {})
        units = list(prepared["units"])
        status = dict(
            status="ready",
            model_dir=str(target.resolve()),
            available_at=package["available_at"],
            export_fingerprint=token,
            method=detail.get("method", "unit" if len(units) == 1 else "group"),
            family=detail.get("name", "+".join(units)),
            variant=detail.get("variant", "custom"),
            fold=detail.get("fold"),
            horizon_hours=package["options"]["horizon_hours"],
            units=units,
        )
    package["deployment"] = status
    temporary = folder / (".deployment-" + uuid.uuid4().hex + ".json")
    try:
        _json(temporary, status)
        _file_operation(lambda: os.replace(temporary, folder / "deployment.json"))
    finally:
        if temporary.exists():
            temporary.unlink()
    return status


def saved_classifier_exports(root):
    """List every trained variant, independent of report/validation selection success."""
    root = Path(root)
    # Upgrade already trained packages too. Only missing deployment records need
    # loading; feature matrices and source telemetry are never required here.

    failures = {}
    for checkpoint in sorted(root.rglob("classifier.joblib")):
        marker = checkpoint.parent / "deployment.json"
        try:
            metadata = json.loads(marker.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise ValueError("Invalid deployment metadata")
            recover = metadata.get("status") != "unavailable" and (
                metadata.get("status") != "ready"
                or not classifier_export_ready(
                    checkpoint.parent / "model", metadata.get("export_fingerprint")
                )
            )
        except (OSError, ValueError):
            recover = True
        if not recover:
            continue
        try:
            package = load_artifact(checkpoint)
            ensure_classifier_export(package, checkpoint.parent)
        except Exception as exc:
            failures[checkpoint.parent.resolve()] = dict(
                status="export_failed",
                model_dir=None,
                training_dir=str(checkpoint.parent.resolve()),
                reason=type(exc).__name__ + ": " + str(exc),
            )
    rows = []
    for path in sorted(root.rglob("deployment.json")):
        if path.parent.resolve() in failures:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Invalid deployment metadata")
        except (OSError, ValueError) as exc:
            rows.append(
                dict(
                    status="export_failed",
                    model_dir=None,
                    training_dir=str(path.parent.resolve()),
                    reason=str(exc),
                )
            )
            continue
        if data.get("status") == "ready":
            # The whole training directory may have been moved to another PC.
            data["model_dir"] = str((path.parent / "model").resolve())
            if not classifier_export_ready(data["model_dir"], data.get("export_fingerprint")):
                data["status"] = "missing_or_damaged_export"
        rows.append(
            {
                **data,
                "units": ", ".join(data.get("units", [])),
                "training_dir": str(path.parent.resolve()),
            }
        )
    rows.extend(failures.values())
    columns = [
        "method",
        "family",
        "variant",
        "fold",
        "horizon_hours",
        "units",
        "available_at",
        "model_dir",
        "status",
        "reason",
        "training_dir",
        "export_fingerprint",
    ]
    result = pd.DataFrame(rows, columns=columns)
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / (".models-" + uuid.uuid4().hex + ".csv")
    from ..artifacts.publication import _file_operation

    try:
        result.to_csv(temporary, index=False, encoding="utf-8-sig")
        _file_operation(lambda: os.replace(temporary, root / "classifier_models.csv"))
    finally:
        if temporary.exists():
            temporary.unlink()
    return result


def export_classifier(package, contexts, cfg, folder, fingerprint=None):
    if (
        package.get("feature_contract") != "telemetry_only_v1"
        or "deployment_preparation" not in package
    ):
        raise ValueError(
            "Модель из прежнего контракта. Выполните обучение в обновлённом 05 перед экспортом."
        )
    if list(package["model"].feature_names_) != list(package["columns"]):
        raise ValueError("Порядок признаков не совпадает с обученными весами классификатора")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    frozen = package["deployment_preparation"]
    units = frozen["units"]
    rules = frozen["sensor_rules"]
    if any(
        (
            pd.Timestamp(c["reference_end"]) > pd.Timestamp(package["available_at"])
            for c in units.values()
        )
    ):
        raise ValueError("Подготовка использовала сведения позже даты доступности модели")
    effective = [
        {**rules.get("defaults", {}), **rules.get("sensors", {}).get(c, {})}
        for spec in units.values()
        for c, r in spec["roles"].items()
        if r in ("target", "load", "condition")
    ]
    if any(
        (
            rule.get("mask_spikes", False) and rule.get("kind", "unreviewed") == "continuous"
            for rule in effective
        )
    ):
        raise ValueError(
            "Для дашборда скачки должны учитываться: отключите mask_spikes и повторите 05."
        )
    runtime = folder / "runtime"
    runtime.mkdir(exist_ok=True)
    (runtime / "__init__.py").write_text("from .inference import Model\n", encoding="utf-8")
    for package_name in ("preprocessing", "risk"):
        target = runtime / package_name
        target.mkdir(exist_ok=True)
        (target / "__init__.py").write_text("", encoding="utf-8")
    for name, source in _runtime_sources().items():
        _copy_inference_source(source, runtime / name, runtime)
    (runtime / "feature_functions.py").write_text(
        "from .risk.features import direct_features,direct_native\n", encoding="utf-8"
    )
    for name, content in {
        "preparation.py": "from .preprocessing.cleaning import clean\nfrom .preprocessing.regimes import regimes\n",
        "regime_evidence.py": "from .preprocessing.evidence import evidence_features\n",
        "input_grid.py": "from .preprocessing.grid import normalize_grid\n",
    }.items():
        (runtime / name).write_text(content, encoding="utf-8")
    package["model"].save_model(str(folder / "classifier.cbm"))
    package["schema"].to_csv(folder / "feature_schema.csv", index=False, encoding="utf-8-sig")
    config = dict(
        runtime_files=sorted(p.relative_to(folder).as_posix() for p in runtime.rglob("*.py")),
        version="direct-risk-1",
        feature_contract=package["feature_contract"],
        columns=package["columns"],
        categorical=package["categorical"],
        options=package["options"],
        units=units,
        sensor_rules=rules,
        preparation=frozen["preparation"],
        available_at=package["available_at"],
        threshold=package.get("threshold"),
        threshold_status=package.get("threshold_status"),
        thresholds=package.get("thresholds", {}),
        score_status=package["score_status"],
        training_purpose=package.get("training_purpose", "evaluation"),
        experiment=package.get("experiment", {}),
        model_fingerprint=package.get("fingerprint"),
        weights_revision=package.get("weights_revision"),
        validation_selection=package.get("validation_selection", {}),
    )
    if fingerprint is not None:
        config["export_fingerprint"] = fingerprint
    _json(folder / "config.json", config)
    versions = {p: importlib.metadata.version(p) for p in ("catboost", "numpy", "pandas")}
    _json(folder / "environment.json", versions)
    (folder / "requirements.txt").write_text(
        "\n".join((k + "==" + v for k, v in versions.items())) + "\n", encoding="utf-8"
    )
    manifest = {
        str(p.relative_to(folder)).replace("\\", "/"): file_digest(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "manifest.json" and ("__pycache__" not in p.parts)
    }
    _json(folder / "manifest.json", manifest)
    from ..artifacts.shared_runtime import compact_export

    compact_export(folder)
    return folder


def export_direct_suite(
    root, contexts=None, cfg=None, output=None, method="unit", variant="AUTO", horizons=(168,)
):

    if method not in ("unit", "group"):
        raise ValueError("EXPORT_METHOD: unit или group")
    if variant not in ("AUTO", "numeric", "numeric_states", "full"):
        raise ValueError("Неверный EXPORT_VARIANT")
    root = Path(root)
    output = Path(output or root / "dashboard_export")
    rows = []
    name = "validation_choices.csv" if variant == "AUTO" else "experiment_index.csv"
    try:
        index = pd.read_csv(root / name)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        index = pd.DataFrame(
            columns=["status", "method", "horizon_hours", "variant", "folder", "validation_end"]
        )
    if "status" in index:
        index = index.loc[index.status.eq("complete")]
    index = index.loc[index.method.eq(method) & index.horizon_hours.isin(horizons)]
    if variant != "AUTO":
        index = index.loc[index.variant.eq(variant)]
    fallback_path = root / "deployment_models.csv"
    if fallback_path.is_file():
        try:
            fallback = pd.read_csv(fallback_path)
        except pd.errors.EmptyDataError:
            fallback = pd.DataFrame()
        if "status" in fallback:
            fallback = fallback.loc[
                fallback.status.eq("deployment_only")
                & fallback.method.eq(method)
                & fallback.horizon_hours.isin(horizons)
            ]
            if variant != "AUTO":
                fallback = fallback.loc[fallback.variant.eq(variant)]
            if not index.empty:
                covered = set(zip(index["name"], index.horizon_hours))
                fallback = fallback.loc[
                    [pair not in covered for pair in zip(fallback["name"], fallback.horizon_hours)]
                ]
            index = pd.concat([index, fallback], ignore_index=True)
    if index.empty:
        raise ValueError("Нет выбранных обученных моделей для экспорта: " + name)
    for item in index.sort_values("validation_end").itertuples():
        package = load_artifact(Path(item.folder) / "classifier.joblib")
        family = str(item.name)
        if any((c in family for c in '<>:"/\\|?*')) or ".." in family:
            raise ValueError("Unsafe model family")
        dest = output / method / family / (str(int(item.horizon_hours)) + "h")
        dest.mkdir(parents=True, exist_ok=True)
        identity = str(package.get("fingerprint", "")) + str(item.variant)
        version = (
            pd.Timestamp(package["available_at"]).strftime("%Y%m%dT%H%M%S")
            + "_"
            + hashlib.sha256(identity.encode()).hexdigest()[:10]
        )
        final = dest / version
        temporary = dest / (version + "." + uuid.uuid4().hex + ".tmp")
        try:
            selected = package.get("deployment_preparation", {}).get("units", {})
            if not selected:
                raise ValueError("Нужно обучение в обновлённом 05: нет сохранённой подготовки")
            export_classifier(package, selected, cfg, temporary)
            if final.exists():
                if (final / "manifest.json").read_bytes() != (
                    temporary / "manifest.json"
                ).read_bytes():
                    version += (
                        "_"
                        + hashlib.sha256((temporary / "manifest.json").read_bytes()).hexdigest()[:8]
                    )
                    final = dest / version
            if not final.exists():
                os.replace(temporary, final)
            old = (
                json.loads((dest / "index.json").read_text(encoding="utf-8"))
                if (dest / "index.json").exists()
                else []
            )
            records = [v for v in old if v["folder"] != version] + [
                dict(
                    folder=version,
                    available_at=package["available_at"],
                    units=list(selected),
                    variant=item.variant,
                )
            ]
            _json(dest / "index.json.tmp", sorted(records, key=lambda v: v["available_at"]))
            os.replace(dest / "index.json.tmp", dest / "index.json")
            rows.append(
                dict(
                    method=method,
                    family=family,
                    horizon_hours=int(item.horizon_hours),
                    version=version,
                    available_at=package["available_at"],
                    model_dir=str(dest.resolve()),
                    units=", ".join(selected),
                    status="exported",
                )
            )
        finally:
            if temporary.exists():
                if temporary.resolve().parent != dest.resolve():
                    raise ValueError("Export cleanup outside target directory")
                shutil.rmtree(temporary)
    return pd.DataFrame(rows)
