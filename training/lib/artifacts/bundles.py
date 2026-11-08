"""Verified bundles and frozen Python imports; standard-library-only bootstrap."""

import _imp
import hashlib
import importlib
import importlib.abc
import importlib.util
import json
import sys
from pathlib import Path
from threading import RLock
from types import MappingProxyType

_PROTOCOL = "boiler-source-snapshot-1"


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
    resources = {}
    for name, checksum in manifest.items():
        if not isinstance(name, str) or not isinstance(checksum, str):
            raise ValueError("Invalid export manifest entry")
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Invalid export path: " + name)
        if capture and path.suffix in (".py", ".json"):
            content = path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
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
    if config.get("aakr_contract") == 1:
        required.update({"aakr.json", "aakr_memory.csv", "aakr_bandwidth.csv"})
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
