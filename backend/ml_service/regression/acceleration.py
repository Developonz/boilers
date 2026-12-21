"""Bounded reuse of deterministic, row-wise legacy inference.

Temporal preparation and alarm construction still run on each requested history.
Only identical *prepared* numeric vectors from the same loaded model are reused.
"""
import hashlib
import importlib
import inspect
import logging
import os
import pickle
import sys
import threading
import time
from collections import OrderedDict

import numpy as np
import pandas as pd

from shared.telemetry.causal_cleaning import digest as function_digest

logger = logging.getLogger(__name__)


class RowCache:
    def __init__(self, max_bytes):
        self.max_bytes = max(0, int(max_bytes))
        self.size_bytes = 0
        self.items = OrderedDict()
        self.lock = threading.Lock()
        self.next_token = 0

    def token(self):
        with self.lock:
            self.next_token += 1
            return self.next_token

    def get(self, key):
        with self.lock:
            item = self.items.get(key)
            if item is not None:
                self.items.move_to_end(key)
                return item[0]
        return None

    def put(self, key, values):
        # Count owned array storage, Python containers and LRU overhead.
        size = (sys.getsizeof(key) + sys.getsizeof(key[-1]) + 128 + sys.getsizeof(values)
                + sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in values.items()))
        if size > self.max_bytes:
            return
        with self.lock:
            old = self.items.pop(key, None)
            if old is not None:
                self.size_bytes -= old[1]
            self.items[key] = (values, size)
            self.size_bytes += size
            while self.size_bytes > self.max_bytes:
                _, (_, removed) = self.items.popitem(last=False)
                self.size_bytes -= removed


_shared_cache = None
_shared_lock = threading.Lock()


def shared_cache():
    global _shared_cache
    with _shared_lock:
        if _shared_cache is None:
            mb = max(0, int(os.getenv('MODEL_ROW_CACHE_MB', '128')))
            _shared_cache = RowCache(mb * 1024 * 1024)
        return _shared_cache


class CachedPointwiseCore:
    def __init__(self, core, cache):
        self.wrapped = core
        self.cache = cache
        self.token = cache.token()
        self.rows_computed = self.rows_reused = 0
        self.compute_seconds = 0.0

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def errors(self, features):
        if features.ndim != 2 or not len(features) or not self.cache.max_bytes:
            return self.wrapped.errors(features)
        features = np.asarray(features)
        keys = [(self.token, features.dtype.str, features.shape[1], row.tobytes())
                for row in features]
        rows, missing = [], OrderedDict()
        for i, key in enumerate(keys):
            found = self.cache.get(key)
            rows.append(found)
            if found is None:
                missing.setdefault(key, i)
        if missing:
            positions = list(missing.values())
            # Preserve the export's C/F layout convention for the predictor.
            order = 'F' if features.flags.f_contiguous and not features.flags.c_contiguous else 'C'
            query = np.array(features[positions], order=order, copy=True)
            start = time.perf_counter()
            result = self.wrapped.errors(query)
            self.compute_seconds += time.perf_counter() - start
            self.rows_computed += len(positions)
            if any(not isinstance(v, np.ndarray) or v.ndim == 0 or len(v) != len(positions)
                   for v in result.values()):
                # Only row-shaped results are eligible for this optimization.
                return self.wrapped.errors(features)
            computed = {}
            for offset, key in enumerate(missing):
                values = {name: np.array(value[offset], copy=True) for name, value in result.items()}
                computed[key] = values
                self.cache.put(key, values)
            for i, key in enumerate(keys):
                if rows[i] is None:
                    rows[i] = computed[key]
        self.rows_reused += len(features) - len(missing)
        return {name: np.stack([row[name] for row in rows]) for name in rows[0]}


_MAX_CLEAN_CELLS = 100_000


def fast_causal_clean_numeric(frame, running, columns, *, per_h=1, window_h=168,
                              min_history_h=24, spike_factor=8., frozen_h=24,
                              min_change_rate=.9,mask_spikes=None):
    """Causal cleaner; spikes remain observable under the dashboard policy."""
    if mask_spikes is None:
        mask_spikes=os.getenv('MODEL_MASK_SPIKES','false').strip().lower() in {'1','true','on','yes'}
    per_h = max(1, int(per_h))
    window = max(2, int(round(window_h * per_h)))
    minimum = max(2, int(round(min_history_h * per_h)))
    if minimum > window:
        raise ValueError('CLEAN_MIN_HISTORY_H must not exceed CLEAN_WINDOW_H.')
    columns = list(columns)
    result = frame.copy()
    if not columns:
        empty = pd.DataFrame(index=frame.index)
        return result, dict(spikes=empty, frozen=empty.copy())
    # Long histories must not allocate a full-history matrix for every
    # intermediate mask/rate. Work in bounded column blocks instead.
    if len(columns) > 1 and len(frame) * len(columns) > _MAX_CLEAN_CELLS:
        width = max(1, _MAX_CLEAN_CELLS // max(1, len(frame)))
        parts = dict(spikes=[], frozen=[])
        for start in range(0, len(columns), width):
            block = columns[start:start + width]
            clean, masks = fast_causal_clean_numeric(frame[block], running, block,
                per_h=per_h, window_h=window_h, min_history_h=min_history_h,
                spike_factor=spike_factor, frozen_h=frozen_h, min_change_rate=min_change_rate,mask_spikes=mask_spikes)
            result[block] = clean[block]
            for name in parts:
                parts[name].append(masks[name])
        return result, {name: pd.concat(values, axis=1) for name, values in parts.items()}
    running = pd.Series(np.asarray(running, bool), index=frame.index)
    value = frame[columns].apply(pd.to_numeric, errors='coerce').where(running, axis=0)
    delta = value.diff()
    history = delta.shift(1).rolling(window, min_periods=minimum)
    scale = (history.quantile(.75) - history.quantile(.25)) / 1.349
    center = history.median()
    spike = (((delta - center).abs() > spike_factor * scale) & scale.gt(1e-9)).fillna(False)
    previous_hour = value.shift(per_h)
    pairs = value.notna() & previous_hour.notna()
    changes = value.ne(previous_hour) & pairs
    counts = pairs.astype(int).cumsum().shift(1).fillna(0)
    rate = changes.astype(int).cumsum().shift(1).div(counts.where(counts > 0))
    eligible = (counts.ge(48 * per_h) & rate.ge(min_change_rate)).fillna(False)
    segment_start = value.isna() | value.shift().isna() | value.ne(value.shift())
    positions = np.arange(len(value))[:, None]
    starts = np.maximum.accumulate(np.where(segment_start.to_numpy(), positions, 0), axis=0)
    age = pd.DataFrame(positions - starts + 1, index=value.index, columns=value.columns)
    latched = eligible.where(segment_start).ffill().fillna(False).astype(bool)
    freeze = value.notna() & latched & age.ge(max(1, int(round(frozen_h * per_h))))
    result[columns] = result[columns].mask((spike if mask_spikes else False) | freeze)
    return result, dict(spikes=spike, frozen=freeze)


_CLEANER_HASH = '7161efb83ed88faee3b0fe96dbe053909fe701923c90cfa463e0e0c97679be0f'

_AAKR_CONTEXT = {
    "query_context": "e161e8c879011302c87effb456479a686e22b62252205815a6a0baece41e4559",
    "context_distance": "6cf15dc720960acdab2efcaa729e2c300f5969370cfb619b2fcd905874157b0d",
    "categorical_distance": "5458047d0b87239a60814c8fb999adc42f2161f12d8cc101858b5740a726c5bf",
    "neighborhood_distance": "7a4a2cf75a6a6756a731609b2dd026f2fe4482590f596bd0bb8b4e2491056fec",
    "times": "a20a4c626e699b92e1264074f1c61bc5a1cb380dada7cd340ec8a08593e9bcb7",
    "categorical_values": "aad6d090e80a279d18d829bebefaeb9efc1fd25acdb987b5b713a0bc4584dd8e",
}
_RELATED_ENCODER = "af5a2a5424e4dc59053fca787fc3942d40b4bea1630bd42b04e7c40fa38cd778"
_FROZEN_ENCODER = {
    "numeric": "f8f47677b9ba70162f3eef46a565053539518fcdffd2184a8a393b0b16ebcce5",
    "native": "bb2a4013d6ae2a8bc95857ec580fd029c5b8566c9548eaa5294d4a6fc84e4cfa",
}
_aakr_install_lock = threading.Lock()


class AAKRContextCache:
    """Keep encoding, distances and bandwidth for identical input rows."""

    def __init__(self, cache):
        self.cache = cache
        self.token = cache.token()
        self.encoder_token = cache.token()
        self.computed = self.reused = 0
        self.encoding_reused = 0

    @staticmethod
    def _keys(token, values):
        schema = (str(values.index.dtype), tuple((str(c), str(t)) for c, t in values.dtypes.items()))
        if not len(values.columns):
            return [(token, schema, moment, b"") for moment in values.index.asi8]
        # Pickle is a byte key only. No unpickling or reliance on a truncated hash.
        return [(token, schema, moment, pickle.dumps(row, protocol=5))
                for moment, row in zip(values.index.asi8, values.itertuples(index=False, name=None))]

    def _rows(self, keys):
        rows = [self.cache.get(key) for key in keys]
        return rows, [i for i, row in enumerate(rows) if row is None]

    def query(self, original, model, features):
        if not len(features) or not self.cache.max_bytes or not isinstance(features.index, pd.DatetimeIndex):
            return original(model, features)
        columns = list(dict.fromkeys([
            *model.aakr_context_columns, *getattr(model, "aakr_category_columns", ()),
            *(model.aakr_regimes if model.aakr_settings["regime_gate"] else ()),
        ]))
        selected = features.loc[:, columns]
        if any(not pd.api.types.is_numeric_dtype(selected[c].dtype) for c in model.aakr_context_columns):
            return original(model, features)
        keys = self._keys(self.token, selected)
        rows, positions = self._rows(keys)
        if positions:
            distances, width, diagnostics = original(model, features.iloc[positions])
            for offset, (i, record) in enumerate(zip(positions, diagnostics.to_dict("records"))):
                row = dict(distance=distances[offset].copy(), width=width[offset], diagnostics=record)
                self.cache.put(keys[i], row)
                rows[i] = row
        self.computed += len(positions)
        self.reused += len(rows) - len(positions)
        return (np.stack([row["distance"] for row in rows]), np.array([row["width"] for row in rows]),
                pd.DataFrame.from_records([row["diagnostics"] for row in rows], index=features.index))

    def encode(self, original, encoder, features):
        if (not len(features) or not self.cache.max_bytes or not isinstance(features.index, pd.DatetimeIndex)
                or not set(encoder.columns).issubset(features)):
            return original(features)
        selected = features.loc[:, encoder.columns]
        if any(not pd.api.types.is_numeric_dtype(dtype)
               for col, dtype in selected.dtypes.items() if col not in encoder.categories):
            return original(features)
        keys = self._keys(self.encoder_token, selected)
        rows, positions = self._rows(keys)
        if positions:
            encoded = original(features.iloc[positions])
            for i, value in zip(positions, encoded):
                row = {"encoding": np.array(value, copy=True)}
                self.cache.put(keys[i], row)
                rows[i] = row
        self.encoding_reused += len(rows) - len(positions)
        return np.stack([row["encoding"] for row in rows])


def _install_aakr_encoding(model, cache):
    encode = model._numeric_features
    try:
        version = function_digest(encode.__func__)
        if version != _RELATED_ENCODER and (
            version != "a9d7f1eef57fafa286dbf79904353d347f25ebc616b8427290cd676169f05d9a"
            or any(function_digest(getattr(type(model.encoder), name)) != checksum
                   for name, checksum in _FROZEN_ENCODER.items())
        ):
            return
    except (OSError, AttributeError, SyntaxError, TypeError):
        return

    def encoded(features):
        try:
            return cache.encode(encode, model.encoder, features)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError, pickle.PickleError) as error:
            logger.warning("AAKR input reuse disabled for this package: %s", error)
            model._numeric_features = encode
            return encode(features)

    model._numeric_features = encoded


def install_aakr_context_cache(model):
    if not hasattr(model, "aakr_settings") or hasattr(model, "_dashboard_aakr_context_cache"):
        return
    try:
        module = importlib.import_module(model._predict_core.__module__.rsplit(".", 1)[0] + ".aakr_runtime")
        with _aakr_install_lock:
            original = module.query_context
            if not getattr(original, "_dashboard_cached", False):
                if any(function_digest(getattr(module, name)) != checksum
                       for name, checksum in _AAKR_CONTEXT.items()):
                    return

                def query(predictor, features):
                    cache = getattr(predictor, "_dashboard_aakr_context_cache", None)
                    if cache is not None:
                        try:
                            return cache.query(original, predictor, features)
                        except (AttributeError, IndexError, KeyError, TypeError, ValueError, pickle.PickleError) as error:
                            logger.warning("AAKR context reuse disabled for this package: %s", error)
                            predictor._dashboard_aakr_context_cache = None
                    return original(predictor, features)

                query._dashboard_cached = True
                module.query_context = query
            cache = AAKRContextCache(shared_cache())
            model._dashboard_aakr_context_cache = cache
            _install_aakr_encoding(model, cache)
    except (OSError, ImportError, AttributeError, SyntaxError, TypeError):
        return


def _prediction_members(model):
    for name in ('stage1', 'base', 'correction'):
        member = getattr(model, name, None)
        if member is not None:
            yield member
    members = getattr(model, 'members', ())
    if isinstance(members, dict):
        members = members.values()
    for child in members:
        yield child[0] if isinstance(child, tuple) else child
    state = getattr(model, 'state', None)
    if isinstance(state, dict) and state.get('model') is not None:
        yield state['model']
        for head in getattr(state.get('condition_monitor'), 'heads', {}).values():
            predictor = getattr(head, 'model', None)
            if predictor is not None:
                yield predictor


def install_acceleration(model, module):
    """Support only known row-independent exports and the exact known cleaner."""
    if os.getenv('MODEL_ACCELERATION', '1').strip().lower() in {'0', 'false', 'off'}:
        return
    cleaner = getattr(module, 'causal_clean_numeric', None)
    if cleaner is not None and cleaner is not fast_causal_clean_numeric:
        try:
            source = inspect.getsource(cleaner).replace('\r\n', '\n').strip().encode()
            if hashlib.sha256(source).hexdigest() == _CLEANER_HASH:
                module.causal_clean_numeric = fast_causal_clean_numeric
        except (OSError, TypeError):
            pass
    seen = set()

    def visit(member):
        if id(member) in seen:
            return
        seen.add(id(member))
        install_aakr_context_cache(member)
        cfg = getattr(member, 'cfg', {})
        core = getattr(member, 'core', None)
        if cfg.get('core') in {'kernel', 'analogs'} and core is not None:
            if not isinstance(core, CachedPointwiseCore):
                member.core = CachedPointwiseCore(core, shared_cache())
        for child in _prediction_members(member):
            visit(child)
    visit(model)


def cache_counters(model):
    seen, result = set(), dict(rows_computed=0, rows_reused=0, compute_seconds=0.0,
                              context_rows_computed=0, context_rows_reused=0, encoding_rows_reused=0)

    def visit(member):
        if id(member) in seen:
            return
        seen.add(id(member))
        core = getattr(member, 'core', None)
        if isinstance(core, CachedPointwiseCore):
            for key in ('rows_computed', 'rows_reused', 'compute_seconds'):
                result[key] += getattr(core, key)
        context_cache = getattr(member, '_dashboard_aakr_context_cache', None)
        if context_cache is not None:
            result['context_rows_computed'] += context_cache.computed
            result['context_rows_reused'] += context_cache.reused
            result['encoding_rows_reused'] += context_cache.encoding_reused
        for child in _prediction_members(member):
            visit(child)
    visit(getattr(model, 'core', model) if hasattr(model, 'display') else model)
    return result
