"""Mandatory, recoverable portable exports before time-to-failure test reports."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ...artifacts.bundles import file_digest, read_bundle
from ...artifacts.publication import _file_operation, publish_export
from ...config import lifetime_options
from ...paths import PACKAGE_ROOT
from .regressor import source_id, source_spec, uses_regressor

VERSION = "time-to-failure-1"


def export_ready(folder, token):
    try:
        bundle = read_bundle(
            folder,
            {
                "state.joblib",
                "model.py",
                "config.json",
                "feature_schema.csv",
                "requirements.txt",
                "lib/__init__.py",
                "lib/risk/lifetime/portable.py",
                "lib/artifacts/bundles.py",
                "lib/artifacts/serialization.py",
                "lib/artifacts/legacy_names.json",
            },
            capture=True,
        )
        config = json.loads(bundle.resources["config.json"])
        if pd.isna(pd.Timestamp(config.get("available_at"))):
            return False
        return (
            config.get("version") == VERSION
            and config.get("fingerprint") == token
            and (set(config["runtime_files"]).issubset(bundle.manifest))
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def ensure_export(package, directory):
    """All group recipients use one frozen package with their own preparation."""
    from ...artifacts.storage import atomic_dump

    directory = Path(directory)
    options = lifetime_options(package["options"], validate_regressor=False)
    source_metadata = package.get(
        "regressor_source", source_spec(options) if uses_regressor(options) else {}
    )
    if directory.resolve().is_relative_to(PACKAGE_ROOT.resolve()):
        raise ValueError("Каталог модели должен находиться вне lib")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "model"
    digest = hashlib.sha256(package["fingerprint"].encode())
    for source in sorted(PACKAGE_ROOT.rglob("*.py")):
        digest.update(source.read_bytes())
    token = digest.hexdigest()
    if not export_ready(target, token):
        with TemporaryDirectory(prefix=".lifetime-", dir=directory) as temp:
            # A sibling staging folder can be renamed atomically. Copying it to
            # another UUID folder lengthened the user's Windows path to 261 chars.
            folder = Path(temp)
            atomic_dump(package, folder / "state.joblib")
            for suffix in ("*.py", "*.json"):
                for source in PACKAGE_ROOT.rglob(suffix):
                    destination = folder / "lib" / source.relative_to(PACKAGE_ROOT)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(source.read_bytes())
            config = dict(
                version=VERSION,
                fingerprint=token,
                available_at=package["available_at"],
                method=package["method"],
                units=package["units"],
                feature_set=package["feature_set"],
                columns=package["columns"],
                categorical=package["categorical"],
                horizon_hours=package["options"]["horizon_hours"],
                required_regressor=options["trigger"] == "regressor"
                or package["feature_set"] in {"sensors_regressor", "sensors_aakr"},
                estimand=package["model"].estimand,
                quantiles=[0.1, 0.5, 0.9],
                regressor_source=source_metadata,
                regressor_sources=package.get("regressor_sources", {}),
                source_id=package.get("source_id", source_id(options)),
                runtime_files=sorted(
                    p.relative_to(folder).as_posix()
                    for p in (folder / "lib").rglob("*")
                    if p.suffix in {".py", ".json"}
                ),
            )
            (folder / "config.json").write_text(
                json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            package["schema"].to_csv(
                folder / "feature_schema.csv", index=False, encoding="utf-8-sig"
            )
            libraries = (
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "catboost",
                "joblib",
                "threadpoolctl",
            )
            (folder / "requirements.txt").write_text(
                "\n".join(name + "==" + importlib.metadata.version(name) for name in libraries)
                + "\n",
                encoding="utf-8",
            )
            (folder / "model.py").write_text(
                """from pathlib import Path
import importlib.util

def load(folder=None):
    root = Path(folder or Path(__file__).parent).resolve()
    spec = importlib.util.spec_from_file_location("_lifetime_bundle", root/"lib/artifacts/bundles.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bundle = module.read_bundle(root, {"config.json", "state.joblib"}, capture=True)
    import json
    config = json.loads(bundle.resources["config.json"])
    if not set(config["runtime_files"]).issubset(bundle.manifest):
        raise ValueError("Incomplete time-to-failure runtime")
    return module.load_runtime(bundle, "lib", ".risk.lifetime.portable")
""",
                encoding="utf-8",
            )
            manifest = {
                p.relative_to(folder).as_posix(): file_digest(p)
                for p in folder.rglob("*")
                if p.is_file()
            }
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            from ...artifacts.shared_runtime import compact_export

            compact_export(folder)
            if not export_ready(folder, token):
                raise ValueError("Не удалось проверить полный пакет времени до аварии")
            publish_export(folder, target, consume_source=True)
    status = dict(
        status="ready",
        model_dir=str(target.resolve()),
        available_at=package["available_at"],
        export_fingerprint=token,
        model=package["method"],
        feature_set=package["feature_set"],
        units=package["units"],
        fingerprint=package["fingerprint"],
        folder=str(directory.resolve()),
        task="time_to_failure",
        source_id=package.get("source_id", source_id(options)),
        **{"regressor_" + k: v for k, v in source_metadata.items()},
        **package.get("experiment", {}),
    )
    marker = directory / "deployment.json"
    tmp = marker.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    _file_operation(lambda: tmp.replace(marker))
    return status


def saved_lifetime_exports(root):
    """Repair packages from learned state alone; no telemetry or fitting needed."""
    from ...artifacts.serialization import load_artifact

    root = Path(root)
    rows = []
    for checkpoint in sorted(root.rglob("trained.joblib")):
        try:
            marker = checkpoint.parent / "deployment.json"
            info = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
            target = checkpoint.parent / "model"
            if not info or not export_ready(target, info.get("export_fingerprint")):
                info = ensure_export(load_artifact(checkpoint), checkpoint.parent)
            info.update(model_dir=str(target.resolve()), folder=str(checkpoint.parent.resolve()))
            units = info.pop("units")
            info["units"] = json.dumps(units, ensure_ascii=False)
            rows.extend(dict(**info, unit=unit) for unit in units)
        except Exception as exc:
            rows.append(
                dict(
                    folder=str(checkpoint.parent.resolve()),
                    model="unknown",
                    unit="unknown",
                    status="export_failed",
                    reason=type(exc).__name__ + ": " + str(exc),
                )
            )
    if rows:
        save_registry(root, rows)
    return pd.DataFrame(rows)


def save_registry(root, rows):
    root = Path(root)
    frame = pd.DataFrame(rows)
    for filename, part in (
        ("lifetime_models.csv", frame),
        ("models.csv", frame.loc[~frame.model.eq("CompetingRisk")] if len(frame) else frame),
        (
            "classifier_models.csv",
            frame.loc[frame.model.eq("CompetingRisk")] if len(frame) else frame,
        ),
    ):
        tmp = root / (filename + ".tmp")
        part.to_csv(tmp, index=False, encoding="utf-8-sig")
        _file_operation(lambda: tmp.replace(root / filename))


def register_export(root, metadata):
    """Register every recipient before recovered test predictions can begin."""
    path = Path(root) / "lifetime_models.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    records = [r for r in records if r.get("model_dir") != metadata["model_dir"]]
    row = {**metadata, "units": json.dumps(metadata["units"], ensure_ascii=False)}
    records.extend(dict(**row, unit=unit) for unit in metadata["units"])
    save_registry(root, records)
