"""Small bridge to the stdlib bootstrap shipped with shared-runtime packages."""

import hashlib
from types import ModuleType
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import RLock

_import_lock = RLock()


@contextmanager
def without_bytecode_writes():
    """Legacy exports can import siblings while loading their weights."""
    with _import_lock:
        previous = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            yield
        finally:
            sys.dont_write_bytecode = previous


@lru_cache(maxsize=128)
def _bootstrap(path, source):
    # Execute the exact immutable bytes used as the cache key, never stale pyc.
    checksum = hashlib.sha256(source).hexdigest()
    module = ModuleType("_dashboard_bundle_" + checksum[:16])
    module.__file__ = path
    exec(compile(source, path, "exec"), module.__dict__)
    return module


def bootstrap(folder):
    path = Path(folder) / "bundle_loader.py"
    return _bootstrap(str(path.resolve()), path.read_bytes())


def package_path(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Export path leaves model directory")
    return path


def package_files(folder):
    """Include actual shared archives, not the now-virtual lib/runtime files."""
    folder = Path(folder)
    if (folder / "runtime_ref.json").exists():
        return bootstrap(folder).physical_files(folder)
    import json

    manifest = json.loads((folder / "manifest.json").read_bytes())
    return [folder / "manifest.json", *(package_path(folder, name) for name in manifest)]


def load_shared(folder):
    loader = bootstrap(folder)
    bundle = loader.read_bundle(folder, {"config.json"}, capture=True)
    import json

    config = json.loads(bundle.resources["config.json"])
    if config.get("version") == "direct-risk-1":
        required = {"classifier.cbm", "runtime/__init__.py", "runtime/inference.py"}
        if not (required | set(config.get("runtime_files", []))).issubset(bundle.manifest):
            raise ValueError("Incomplete classifier runtime")
        return loader.load_runtime(bundle, "runtime", "")
    raise ValueError("Unsupported shared export")
