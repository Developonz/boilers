"""Load learned state across source reorganizations without global import aliases.

Joblib stores Python class paths in addition to array data. Only this boundary
knows historical paths; the rest of the library uses its current package layout.
"""

import inspect
import json
import os
from contextlib import contextmanager

from joblib import numpy_pickle
from joblib.numpy_pickle import NumpyUnpickler

from ..paths import package_bytes

_PACKAGE = __package__.split(".")[0]
_NAMES = json.loads(package_bytes("artifacts/legacy_names.json"))
_NATIVE_ORDER = "ensure_native_byte_order" in inspect.signature(NumpyUnpickler).parameters


def resolve_class_module(module, name):
    """Resolve old class locations into this runtime, including private exports."""
    special = {
        ("monitoring_v3.preparation", "FrozenEncoder"): "lib.preprocessing.encoding",
        ("monitoring_v3.preparation", "OperatingRegimeDetector"): "lib.preprocessing.regimes",
        ("monitoring_v3.preparation", "SensorCleaner"): "lib.preprocessing.cleaning",
        ("monitoring_v3.preparation", "ConditionFeatureBuilder"): "lib.preprocessing.features",
    }
    module = special.get((module, name), _NAMES.get(module, module))
    if module == "lib" or module.startswith("lib."):
        module = _PACKAGE + module[3:]
    elif module.startswith("_boiler_runtime_"):
        suffix = module.partition(".")[2]
        module = _PACKAGE + ("." + suffix if suffix else "")
    return module


class _StateUnpickler(NumpyUnpickler):
    def find_class(self, module, name):
        return super().find_class(resolve_class_module(module, name), name)


@contextmanager
def _opened(source):
    if hasattr(source, "read"):
        yield source, getattr(source, "name", "")
    else:
        filename = os.fspath(source)
        with open(filename, "rb") as stream:
            yield stream, filename


@contextmanager
def _array_stream(stream, filename, mmap_mode):
    modern_reader = getattr(numpy_pickle, "_validate_fileobject_and_memmap", None)
    if modern_reader is not None:
        with modern_reader(stream, filename, mmap_mode) as result:
            yield result
    else:
        # Joblib 1.3/1.4 use the earlier reader and constructor. Keep that
        # adaptation here, instead of forcing a dependency upgrade for a rename.
        from joblib.numpy_pickle_utils import _detect_compressor, _is_raw_file, _read_fileobject

        mode = (
            mmap_mode
            if _detect_compressor(stream) == "not-compressed" and _is_raw_file(stream)
            else None
        )
        with _read_fileobject(stream, filename, mmap_mode) as handle:
            yield handle, mode


def load_artifact(source, mmap_mode=None):
    """Read trusted joblib state, compressed arrays and optional memory mapping.

    The joblib adapter is intentionally isolated here: its array reader is not
    ordinary pickle, and a global monkey-patch would break concurrent exports.
    Supported joblib versions use two reader/constructor interfaces. Detect
    capabilities rather than assuming that every environment has the newest one.
    """
    with _opened(source) as (stream, filename):
        with _array_stream(stream, filename, mmap_mode) as (handle, mode):
            if isinstance(handle, str):
                raise ValueError("Joblib < 0.10 state requires conversion before loading")
            args = (filename, handle, mode is None) if _NATIVE_ORDER else (filename, handle)
            return _StateUnpickler(*args, mmap_mode=mode).load()
