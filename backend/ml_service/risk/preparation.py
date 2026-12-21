"""Reuse causal preparation from supported, already-exported classifier packages."""

import logging
import os
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

import numpy as np
import pandas as pd

from shared.telemetry.causal_cleaning import _FEATURES, digest

logger = logging.getLogger(__name__)
_source = ContextVar("classifier_source", default=None)
_capture = ContextVar("classifier_preparation_capture", default=None)
_cache = OrderedDict()
_lock = Lock()
_bytes = 0

# Prefix reuse is valid only for these causal implementations in the package.
_PREPARATION = {
    "normalize_grid": "5f495cedbebb84c5529a8d2a35b80896795d94ae1b76b6855b211763ba61dfc3",
    "regimes": "ad9edbb2cebedd13e4a7418547318d4b1c269cb49fa0bb494dbf7dd2b7fca2bd",
    "evidence_features": "4d906373f57071de6d7b0847d44c0b94497a198f10e073b040cff8a74449b11c",
    "load_from_components": "6d509567eac254b82f11d07243d70f59a01b3687d004775fdc9242155d777a49",
}
_REGIME = "12a5d72174d71abc628de2a3b139bf2806243db1a1a77b6f1f3c4f2bbee7a6e4"
_TABLES = ("frame", "cleaned", "regime")


@contextmanager
def classifier_source(version):
    token = _source.set(version)
    try:
        yield
    finally:
        _source.reset(token)


def _get(key):
    with _lock:
        item = _cache.get(key)
        if item is not None:
            _cache.move_to_end(key)
            return item[0]


def _put(key, prepared, limit):
    global _bytes
    size = sum(int(prepared[0][name].memory_usage(deep=True).sum()) for name in _TABLES)
    if size > limit:
        return
    with _lock:
        old = _cache.pop(key, None)
        if old is not None:
            _bytes -= old[1]
        while _cache and _bytes + size > limit:
            _, (_, removed) = _cache.popitem(last=False)
            _bytes -= removed
        _cache[key] = (prepared, size)
        _bytes += size


def _source_times(raw, spec, aliases, step):
    if "TimeValue" not in raw or not pd.api.types.is_datetime64_any_dtype(raw["TimeValue"]):
        return None
    times = pd.DatetimeIndex(raw["TimeValue"])
    if (times.empty or times.tz is not None or times.hasnans or not times.is_unique
            or not times.is_monotonic_increasing or not times.equals(times.floor(step))):
        return None
    roles = dict(spec["roles"])
    for name in (spec.get("load_definition") or {}).get("sources", ()):
        roles.setdefault(name, "condition")
    # For other dtypes pandas can infer a different type after adding later rows.
    for name, dtype in raw.dtypes.items():
        alias = aliases.get(str(name).strip(), str(name).strip())
        role = roles.get(spec["aliases"].get(alias, alias))
        if role is not None and role != "state" and dtype != np.dtype("float64"):
            return None
    return times


def install_classifier_preparation(model):
    original = getattr(model, "features", None)
    if not getattr(model, "_dashboard_fast_inputs", False) or original is None:
        return False
    try:
        if digest(original.__func__) not in _FEATURES:
            return False
        namespace = original.__func__.__globals__
        for name, expected in _PREPARATION.items():
            if name == "load_from_components" and name not in namespace:
                continue  # Older package without a synthetic load column.
            if digest(namespace[name]) != expected:
                return False
        detector = namespace["regimes"].__globals__["OperatingRegimeDetector"]
        if digest(detector.transform) != _REGIME:
            return False
    except (OSError, AttributeError, KeyError, SyntaxError, TypeError):
        return False

    direct = namespace["direct_features"]
    if not hasattr(direct, "_dashboard_original"):
        def capture(context, *args, **kwargs):
            active = _capture.get()
            if active is not None:
                active.append(context)
            return direct(context, *args, **kwargs)

        capture._dashboard_original = direct
        namespace["direct_features"] = capture
    else:
        direct = direct._dashboard_original

    identity = object()

    def features(raw, unit, at, start=None, aliases=None):
        version = _source.get()
        limit = max(0, int(os.getenv("CLASSIFIER_PREPARATION_CACHE_MB", "96"))) * 1024**2
        config = model.config
        spec = config["units"].get(unit)
        fallback = lambda: original(raw, unit, at, start, aliases)
        if (not limit or version is None or spec is None
                or pd.Timestamp(at) < pd.Timestamp(config["available_at"])):
            return fallback()
        aliases_key = tuple(sorted((aliases or {}).items()))
        key = (identity, version, unit, aliases_key)
        prepared = _get(key)
        if prepared is None:
            if len(raw) * max(1, len(spec["roles"])) * 16 > limit:
                return fallback()
            times = _source_times(raw, spec, aliases or {}, config["preparation"]["step"])
            if times is None or pd.Timestamp(at) not in times:
                return fallback()
            context = []
            token = _capture.set(context)
            try:
                _, _, missing = original(raw, unit, times[-1], times[-1], aliases)
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                logger.debug("Classifier preparation not reused for %s: %s", unit, exc)
                return fallback()
            finally:
                _capture.reset(token)
            if len(context) != 1:
                return fallback()
            prepared = (context[0], times, missing)
            _put(key, prepared, limit)
        else:
            model._dashboard_preparation_hits += 1
        context, times, missing = prepared
        at = pd.Timestamp(at)
        if at not in times or at not in context["frame"].index:
            return fallback()
        prefix = {**context, **{name: context[name].loc[:at] for name in _TABLES}}
        values, meta, _ = direct(prefix, config["preparation"], config["options"], start=start or at)
        absent = set(config["columns"]) - set(values)
        if absent:
            raise ValueError("Не сформированы признаки: " + str(sorted(absent)))
        return values, meta, list(missing)

    model._dashboard_preparation_hits = 0
    model.features = features
    return True
