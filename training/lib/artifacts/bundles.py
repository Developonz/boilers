"""Verified bundles and frozen Python imports; standard-library-only bootstrap."""

import _imp
import hashlib
import importlib
import importlib.abc
import importlib.util
import json
import os
import re
import sys
import zipfile
from pathlib import Path
from threading import RLock
from types import MappingProxyType

_PROTOCOL = "boiler-source-snapshot-1"


def runtime_reference(root, manifest=None):
    """Resolve an immutable shared runtime without extracting or importing it."""
    root = Path(root).resolve()
    reference = root / "runtime_ref.json"
    if not reference.exists():
        return None, {}
    manifest = manifest or json.loads((root / "manifest.json").read_bytes())
    content = reference.read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest.get("runtime_ref.json"):
        raise ValueError("Export file changed: runtime_ref.json")
    ref = json.loads(content)
    identity, files = ref.get("sha256"), ref.get("files")
    if ref.get("format") != "boiler-shared-runtime-1" or not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity):
        raise ValueError("Invalid shared runtime reference")
    if not isinstance(files, list) or not files or len(set(files)) != len(files):
        raise ValueError("Invalid shared runtime file list")
    for name in files:
        if (not isinstance(name, str) or name not in manifest
                or name.split("/")[0] not in {"lib", "runtime"}
                or ".." in name.split("/") or "\\" in name
                or Path(name).suffix not in {".py", ".json"}):
            raise ValueError("Invalid shared runtime member: " + str(name))
    stores = []
    configured = os.getenv("BOILER_RUNTIME_DIR", "").strip()
    if configured:
        stores.append(Path(configured).resolve())
    stores.extend(parent / "runtimes" for parent in (root, *root.parents))
    for store in stores:
        archive = store / identity / "runtime.zip"
        if archive.is_file():
            return archive, dict.fromkeys(files)
    raise FileNotFoundError("Не найден общий runtime " + identity + "; перенесите папку runtimes рядом с моделями или задайте BOILER_RUNTIME_DIR")


def physical_files(folder):
    """Actual package dependencies for cache invalidation, including its archive."""
    root = Path(folder).resolve()
    manifest = json.loads((root / "manifest.json").read_bytes())
    archive, shared = runtime_reference(root, manifest)
    files = [root / "manifest.json"]
    for name in manifest:
        if name in shared:
            continue
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Invalid export path: " + name)
        files.append(path)
    if archive:
        files.append(archive)
    return files


class BundleChangedError(RuntimeError):
    pass


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class VerifiedBundle:
    def __init__(self, root, manifest, resources, marker):
        self.root, self.manifest = root, manifest
        self.resources, self.marker = resources, marker
        identity = _PROTOCOL + str(root) + json.dumps(manifest, sort_keys=True)
        self.namespace = "_boiler_runtime_" + hashlib.sha256(identity.encode()).hexdigest()

    def assert_current(self):
        if (self.root / "manifest.json").read_bytes() != self.marker:
            raise BundleChangedError("Модель заменена во время загрузки; повторите загрузку")


def read_bundle(folder, required=(), *, capture=False):
    root = Path(folder).resolve()
    marker = (root / "manifest.json").read_bytes()
    manifest = json.loads(marker)
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("Export manifest must list its files")
    if not set(required).issubset(manifest):
        raise ValueError("Incomplete export: " + ", ".join(sorted(set(required) - set(manifest))))
    archive, shared = runtime_reference(root, manifest)
    archived = {}
    if archive:
        if file_digest(archive) != archive.parent.name:
            raise ValueError("Shared runtime checksum mismatch: " + str(archive))
        with zipfile.ZipFile(archive) as source:
            if len(source.namelist()) != len(shared) or set(source.namelist()) != set(shared):
                raise ValueError("Shared runtime members do not match the package")
            archived = {name: source.read(name) for name in shared}
    resources = {}
    for name, checksum in manifest.items():
        if not isinstance(name, str) or not isinstance(checksum, str):
            raise ValueError("Invalid export manifest entry")
        # Shared names have already passed runtime_reference validation.
        # They are ZIP members only, never filesystem paths.
        if name not in shared:
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("Invalid export path: " + name)
        if name in shared or (capture and path.suffix in (".py", ".json")):
            content = archived[name] if name in shared else path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if capture:
                resources[name.replace("\\", "/")] = content
        else:
            digest = file_digest(path)
        if digest != checksum:
            raise ValueError("Export file changed: " + name)
    bundle = VerifiedBundle(root, manifest, resources, marker)
    bundle.assert_current()
    return bundle


def verify_manifest(folder, required=()):
    bundle = read_bundle(folder, required)
    return bundle.root, bundle.manifest


def detector_files(config, manifest):
    required = {
        "model.py",
        "state.joblib",
        "config.json",
        "requirements.txt",
        "sensors.csv",
        "scaler.json",
    }
    if not config.get("inference_only") and config.get("aakr_contract") == 1:
        required.update({"aakr.json", "aakr_memory.csv", "aakr_bandwidth.csv"})
    if config.get("condition_monitor_contract") in (1, 2):
        required.add("condition_monitor.json")
    if "lib/inference/runtime.py" in manifest:
        required.update(
            {
                "lib/__init__.py",
                "lib/inference/runtime.py",
                "lib/artifacts/serialization.py",
                "lib/artifacts/legacy_names.json",
            }
        )
    elif "monitoring_v3/runtime.py" in manifest:
        required.update(
            {"monitoring_v3/__init__.py", "monitoring_v3/runtime.py", "kernel_models.py"}
        )
    else:
        raise ValueError("Missing detector runtime")
    runtime_files = config.get("runtime_files", [])
    if not isinstance(runtime_files, list) or any(not isinstance(p, str) for p in runtime_files):
        raise ValueError("Invalid runtime file list")
    return required | set(runtime_files)


class _SourceLoader(importlib.abc.Loader):
    def __init__(self, namespace, root, sources, fullname, key):
        self.namespace, self.root, self.sources = namespace, root, sources
        self.fullname, self.key = fullname, key

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if self.fullname == self.namespace:
            module.__bundle_resources__ = MappingProxyType(self.sources)
        exec(compile(self.sources[self.key], str(self.root / self.key), "exec"), module.__dict__)

    def get_source(self, fullname):
        return importlib.util.decode_source(self.sources[self.key])


class _SourceFinder(importlib.abc.MetaPathFinder):
    protocol = _PROTOCOL

    def __init__(self):
        self.roots = {}
        self.lock = RLock()

    def find_spec(self, fullname, path=None, target=None):
        namespace = fullname.partition(".")[0]
        data = self.roots.get(namespace)
        if data is None:
            return None
        root, sources = data
        relative = fullname[len(namespace) :].lstrip(".").replace(".", "/")
        package = (relative + "/" if relative else "") + "__init__.py"
        key = package if package in sources else relative + ".py"
        if key not in sources:
            raise ModuleNotFoundError("Module is absent from frozen export: " + fullname)
        loader = _SourceLoader(namespace, root, sources, fullname, key)
        return importlib.util.spec_from_file_location(
            fullname,
            root / key,
            loader=loader,
            submodule_search_locations=[str((root / key).parent)] if key == package else None,
        )


def load_runtime(bundle, source, module):
    """Instantiate Model from immutable sources, not a subsequently replaced folder."""
    prefix = source.rstrip("/") + "/"
    sources = {k[len(prefix) :]: v for k, v in bundle.resources.items() if k.startswith(prefix)}
    if "__init__.py" not in sources:
        raise ValueError("Missing portable package: " + source)
    name = bundle.namespace
    # Standalone model.py files bootstrap separate copies of this module.
    # Share the import guard through the finder, rather than each copy's lock.
    _imp.acquire_lock()
    try:
        finder = next((f for f in sys.meta_path if getattr(f, "protocol", None) == _PROTOCOL), None)
        if finder is None:
            finder = _SourceFinder()
            sys.meta_path.insert(0, finder)
        if not hasattr(finder, "lock"):
            finder.lock = RLock()
    finally:
        _imp.release_lock()
    with finder.lock:
        created = name not in sys.modules
        finder.roots.setdefault(name, (bundle.root / source, sources))
        try:
            runtime = importlib.import_module(name + module)
            model = runtime.Model(bundle.root)
            bundle.assert_current()
            return model
        except BaseException:
            if created:
                for key in list(sys.modules):
                    if key == name or key.startswith(name + "."):
                        sys.modules.pop(key, None)
                finder.roots.pop(name, None)
            raise
