"""Content-addressed code archives and lossless conversion of learned packages.

Weights are copied as bytes, never deserialized, retrained or reserialized.
Logical manifests keep historical runtime member checksums unchanged.
"""

import hashlib
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid
import zipfile

from .bundles import detector_files, file_digest, read_bundle, runtime_reference


def default_runtime_store(folder):
    folder = Path(folder).resolve()
    for parent in (folder, *folder.parents):
        if (parent / "runtimes").is_dir():
            return parent / "runtimes"
        if parent.name in {"experiments", "experiments_v3"}:
            return parent.parent / "runtimes"
    parent = folder.parent
    while parent.name.startswith("."):
        parent = parent.parent
    return parent / "runtimes"


def _publish_archive(content, store):
    identity = hashlib.sha256(content).hexdigest()
    directory = Path(store).resolve() / identity
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "runtime.zip"
    if archive.exists():
        if file_digest(archive) != identity:
            raise ValueError("Повреждён существующий runtime: " + str(archive))
        return identity
    temporary = directory / (".runtime-" + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_bytes(content)
        # Atomic publication; concurrent writers publish identical bytes.
        os.replace(temporary, archive)
    finally:
        temporary.unlink(missing_ok=True)
    return identity


def _loader(config):
    version = str(config.get("version", ""))
    if version == "direct-risk-1":
        source, module = "runtime", ""
        required = {"config.json", "classifier.cbm", "runtime/__init__.py"}
    elif version == "time-to-failure-1":
        source, module = "lib", ".risk.lifetime.portable"
        required = {"config.json", "state.joblib", "lib/risk/lifetime/portable.py"}
    elif version.startswith("monitoring-"):
        source, module = "lib", ".inference.runtime"
        required = {"config.json", "state.joblib", "lib/inference/runtime.py"}
    else:
        raise ValueError("Неподдержанный формат экспорта: " + version)
    return f'''"""Load the exact frozen runtime referenced by this package."""
from pathlib import Path
import importlib.util
import json

def load(folder=None):
    root = Path(folder or Path(__file__).parent).resolve()
    spec = importlib.util.spec_from_file_location("_boiler_bundle_bootstrap", root / "bundle_loader.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bundle = module.read_bundle(root, set({sorted(required)!r}), capture=True)
    config = json.loads(bundle.resources["config.json"])
    required = module.detector_files(config, bundle.manifest) if {source == "lib" and module == ".inference.runtime"!r} else set(config.get("runtime_files", []))
    if not required.issubset(bundle.manifest):
        raise ValueError("Incomplete portable runtime")
    return module.load_runtime(bundle, {source!r}, {module!r})
'''


@lru_cache(maxsize=3)
def _runtime_archive(items):
    """Compress identical verified code once across all monthly versions."""
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, content in items:
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, content)
    return stream.getvalue()


def compact_export(folder, runtime_dir=None, *, bundle=None, virtual=False):
    """Compact a private staging folder; caller atomically publishes it later."""
    folder = Path(folder).resolve()
    bundle = bundle or read_bundle(folder, {"config.json"}, capture=True)
    config = json.loads(bundle.resources["config.json"])
    loader = _loader(config)  # Refuse unknown formats before modifying anything.
    required = {"config.json", "requirements.txt"} | set(config.get("runtime_files", []))
    if config.get("version") == "direct-risk-1":
        required |= {"classifier.cbm", "feature_schema.csv", "runtime/__init__.py", "runtime/inference.py"}
    elif config.get("version") == "time-to-failure-1":
        required |= {"state.joblib", "model.py", "feature_schema.csv", "lib/risk/lifetime/portable.py"}
    else:
        required |= detector_files(config, bundle.manifest)
    if virtual:
        # The shared loader is generated below, not part of the source snapshot.
        required.discard("model.py")
    missing = required - bundle.manifest.keys()
    if missing:
        raise ValueError("Неполный пакет модели: " + ", ".join(sorted(missing)))
    names = sorted(name for name in bundle.manifest
                   if name.split("/")[0] in {"lib", "runtime"}
                   and Path(name).suffix in {".py", ".json"})
    if not names:
        raise ValueError("В пакете нет переносимого runtime: " + str(folder))
    content = _runtime_archive(tuple((name, bundle.resources[name]) for name in names))
    identity = _publish_archive(content, runtime_dir or default_runtime_store(folder))
    manifest = dict(bundle.manifest)
    reference = dict(format="boiler-shared-runtime-1", sha256=identity, files=names)
    (folder / "runtime_ref.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
    (folder / "bundle_loader.py").write_bytes(Path(__file__).with_name("bundles.py").read_bytes())
    (folder / "model.py").write_text(loader, encoding="utf-8")
    for name in ("runtime_ref.json", "bundle_loader.py", "model.py"):
        manifest[name] = file_digest(folder / name)
    if not virtual:
        for name in names:
            (folder / name).unlink(missing_ok=True)
    for name in ("lib", "runtime"):
        directory = folder / name
        if directory.is_dir():
            # Only empty directories/bytecode may remain; do not drop unknown data.
            for path in sorted(directory.rglob("*"), key=lambda p: len(p.parts), reverse=True):
                if path.is_dir() and not any(path.iterdir()):
                    path.rmdir()
            if not any(directory.iterdir()):
                directory.rmdir()
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    read_bundle(folder)  # Shared runtime must be resolvable before publication.
    return identity


def convert_package(source, destination, runtime_dir, *, standalone=False):
    """Publish converted copy (or explicit in-place replacement) atomically."""
    from .publication import publish_export

    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source != destination and destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    ):
        if not destination.is_dir() or not (destination / "manifest.json").is_file():
            raise FileExistsError("Папка назначения не пуста и не является пакетом модели: " + str(destination))
        # Idempotence is allowed only for the same complete converted model.
        before, after = read_bundle(source), read_bundle(destination)
        ignored = {"model.py", "bundle_loader.py", "runtime_ref.json"}
        if {k: v for k, v in before.manifest.items() if k not in ignored} != {
            k: v for k, v in after.manifest.items() if k not in ignored
        }:
            raise FileExistsError("В назначении уже другая модель: " + str(destination))
        archive, _ = runtime_reference(destination)
        if archive is None:
            raise FileExistsError("Назначение ещё не преобразовано: " + str(destination))
        if standalone:
            _publish_archive(archive.read_bytes(), destination / "runtimes")
        return dict(status="already_converted", folder=str(destination))
    bundle = read_bundle(source, {"config.json"}, capture=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".compact-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "package"
        staged.mkdir()
        # Copy only verified payloads, not training leftovers or hundreds of
        # source files under a longer Windows staging path. Code is archived
        # directly from the immutable source snapshot captured above.
        for name in bundle.manifest:
            if name.split("/")[0] in {"lib", "runtime"} and Path(name).suffix in {".py", ".json"}:
                continue
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, target)
        identity = compact_export(staged, runtime_dir, bundle=bundle)
        if standalone:
            archive = Path(runtime_dir) / identity / "runtime.zip"
            _publish_archive(archive.read_bytes(), staged / "runtimes")
        publish_export(staged, destination)
    return dict(status="converted", folder=str(destination), runtime=identity)
