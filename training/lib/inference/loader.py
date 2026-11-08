"""Verified portable runtimes with independent Python module namespaces."""

import json
from collections import OrderedDict
from threading import RLock

from ..artifacts.bundles import detector_files, load_runtime, read_bundle, verify_manifest

__all__ = ["load_detector", "load_classifier", "load_lifetime", "verify_manifest"]


def load_lifetime(folder):
    bundle = read_bundle(
        folder,
        {
            "config.json",
            "state.joblib",
            "model.py",
            "feature_schema.csv",
            "requirements.txt",
            "lib/risk/lifetime/portable.py",
        },
        capture=True,
    )
    config = json.loads(bundle.resources["config.json"])
    if not isinstance(config, dict) or config.get("version") != "time-to-failure-1":
        raise ValueError("Unsupported time-to-failure format")
    runtime_files = config.get("runtime_files")
    if not isinstance(runtime_files, list) or not set(runtime_files).issubset(bundle.manifest):
        raise ValueError("Incomplete time-to-failure runtime")
    return load_runtime(bundle, "lib", ".risk.lifetime.portable")


_LOAD_LOCK = RLock()
_CLASSIFIERS = OrderedDict()
CLASSIFIER_CACHE_SIZE = 32


def load_detector(folder):
    bundle = read_bundle(folder, {"model.py", "state.joblib", "config.json"}, capture=True)
    config = json.loads(bundle.resources["config.json"])
    if not isinstance(config, dict):
        raise ValueError("Invalid detector configuration")
    missing = detector_files(config, bundle.manifest) - bundle.manifest.keys()
    if missing:
        raise ValueError("Incomplete detector export: " + ", ".join(sorted(missing)))
    return load_runtime(bundle, "lib", ".inference.runtime")


def load_classifier(folder):
    bundle = read_bundle(
        folder,
        {
            "config.json",
            "classifier.cbm",
            "runtime/__init__.py",
            "runtime/inference.py",
            "feature_schema.csv",
            "requirements.txt",
        },
        capture=True,
    )
    config = json.loads(bundle.resources["config.json"])
    if not isinstance(config, dict) or config.get("version") != "direct-risk-1":
        raise ValueError("Unsupported classifier format")
    runtime_files = config.get("runtime_files", [])
    if (
        not isinstance(runtime_files, list)
        or any(not isinstance(p, str) for p in runtime_files)
        or not set(runtime_files).issubset(bundle.manifest)
    ):
        raise ValueError("Incomplete classifier runtime")
    key = bundle.namespace
    with _LOAD_LOCK:
        if key in _CLASSIFIERS:
            _CLASSIFIERS.move_to_end(key)
            return _CLASSIFIERS[key]
        model = load_runtime(bundle, "runtime", "")
        _CLASSIFIERS[key] = model
        while len(_CLASSIFIERS) > CLASSIFIER_CACHE_SIZE:
            _CLASSIFIERS.popitem(last=False)
        return model
