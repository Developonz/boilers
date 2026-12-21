"""Validate classifier exports and retain a bounded cache of native models."""

import hashlib
import importlib.util
import os
import sys
import threading
from collections import OrderedDict
from pathlib import Path

from shared.model_packages.runtime import (
    load_shared,
    package_files,
    package_path,
    without_bytecode_writes,
)
from shared.telemetry.access import file_version, read_json
from shared.telemetry.causal_cleaning import install_window_acceleration

from .preparation import install_classifier_preparation

_models = OrderedDict()
_model_lock = threading.RLock()
_model_loading = threading.Lock()


def package_stamp(folder):
    return tuple(file_version(path) for path in package_files(folder))


def load_classifier(folder):
    folder = Path(folder).resolve()
    stamp = package_stamp(folder)
    digest = hashlib.sha256(repr(stamp).encode()).hexdigest()
    key = (str(folder), digest)
    with _model_lock:
        if key in _models:
            _models.move_to_end(key)
            return _models[key]
    # Only one cold load can allocate new native weights. Cached models stay accessible.
    with _model_loading:
        with _model_lock:
            if key in _models:
                _models.move_to_end(key)
                return _models[key]
        model = _load_export(folder, stamp, key)
        with _model_lock:
            _models[key] = model
            limit = max(0, int(os.getenv("CLASSIFIER_MODEL_CACHE_MB", "128"))) * 1024**2
            max_models = max(1, int(os.getenv("CLASSIFIER_MODEL_CACHE_SIZE", "16")))
            while len(_models) > 1 and (len(_models) > max_models
                    or sum(m._dashboard_cache_bytes for m in _models.values()) > limit):
                old_key, _ = _models.popitem(last=False)
                _drop_namespace(_namespace(old_key))
        return model


def _namespace(key):
    return "_dashboard_risk_" + hashlib.sha256("".join(key).encode()).hexdigest()[:20]


def _drop_namespace(namespace):
    for name in tuple(sys.modules):
        if name == namespace or name.startswith(namespace + "."):
            sys.modules.pop(name, None)


def _load_export(folder, stamp, key):
    manifest = read_json(folder / "manifest.json")
    shared = (folder / "runtime_ref.json").exists()
    if not shared:
        for name, checksum in manifest.items():
            file = package_path(folder, name)
            with file.open('rb') as source:
                actual = hashlib.file_digest(source, 'sha256').hexdigest()
            if actual != checksum:
                raise ValueError("Изменён файл экспорта классификатора: " + name)
    required = {
        "config.json", "classifier.cbm", "runtime/__init__.py", "runtime/inference.py",
        "runtime/feature_functions.py", "runtime/preparation.py", "runtime/regime_evidence.py",
        "runtime/input_grid.py",
    }
    if not required.issubset(manifest):
        raise ValueError("Неполный экспорт классификатора")
    namespace = _namespace(key)
    try:
        if shared:
            model = load_shared(folder)
        else:
            spec = importlib.util.spec_from_file_location(namespace, folder / "runtime/__init__.py",
                submodule_search_locations=[str(folder / "runtime")])
            module = importlib.util.module_from_spec(spec)
            with without_bytecode_writes():
                sys.modules[namespace] = module
                spec.loader.exec_module(module)
                model = module.Model(folder)
        model._dashboard_fast_inputs = install_window_acceleration(model)
        install_classifier_preparation(model)
        model._dashboard_inference_lock = threading.RLock()
        model.config["options"] = {**model.config["options"],
                                  "threads": max(1, int(os.getenv("MODEL_INFERENCE_THREADS", "1")))}
        if package_stamp(folder) != stamp:
            raise ValueError("Экспорт классификатора изменился во время загрузки; повторите запрос")
    except BaseException:
        if not shared:
            _drop_namespace(namespace)
        raise
    model._dashboard_cache_bytes = 2 * sum(row[2] for row in stamp) + 1024**2
    return model
