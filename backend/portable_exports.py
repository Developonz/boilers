"""Small bridge to the stdlib bootstrap shipped with shared-runtime packages."""

import hashlib
import importlib.util
from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=16)
def _bootstrap(path, checksum):
    spec = importlib.util.spec_from_file_location("_dashboard_bundle_" + checksum[:16], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bootstrap(folder):
    path = Path(folder) / "bundle_loader.py"
    return _bootstrap(str(path.resolve()), hashlib.sha256(path.read_bytes()).hexdigest())


def package_files(folder):
    """Include actual shared archives, not the now-virtual lib/runtime files."""
    folder = Path(folder)
    if (folder / "runtime_ref.json").exists():
        return bootstrap(folder).physical_files(folder)
    import json

    manifest = json.loads((folder / "manifest.json").read_bytes())
    paths = [folder / "manifest.json"]
    for name in manifest:
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Export path leaves model directory")
        paths.append(path)
    return paths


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
