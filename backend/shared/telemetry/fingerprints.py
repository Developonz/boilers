"""Identify exactly the telemetry rows admitted to a historical calculation."""

import hashlib
from collections import OrderedDict

import pandas as pd

from shared.storage.keys import digest


def frame_identity(frame, at, time_column=None):
    """An append after at is not a change to a historical prediction's inputs."""
    times = pd.to_datetime(frame[time_column], errors="raise") if time_column else frame.index
    part = frame.loc[times <= pd.Timestamp(at)]
    hashed = pd.util.hash_pandas_object(part, index=True).to_numpy().tobytes()
    return hashlib.sha256(
        digest([(str(c), str(t)) for c, t in part.dtypes.items()]).encode() + hashed
    ).hexdigest()


class FrameFingerprints:
    """Reuse row hashes of one immutable telemetry version across requested hours.

    Only timestamps and uint64 hashes are retained, never another sensor frame.
    Preserve the original row order, including an unsorted source or duplicates.
    """

    def __init__(self, round_step=None, time_errors="raise", max_entries=4):
        self.items = OrderedDict()
        self.round_step, self.time_errors = round_step, time_errors
        self.max_entries = max_entries

    def identity(self, frame, at, version, time_column=None, *, start=None):
        schema = [(str(c), str(t)) for c, t in frame.dtypes.items()]
        key = (version, tuple(schema), time_column)
        if key not in self.items:
            time_values = frame.index if time_column is None else frame[time_column]
            times = pd.DatetimeIndex(pd.to_datetime(time_values, errors=self.time_errors))
            if self.round_step:
                times = times.round(self.round_step)
            rows = pd.util.hash_pandas_object(frame, index=True).to_numpy()
            self.items[key] = (times, rows, digest(schema).encode())
        self.items.move_to_end(key)
        while len(self.items) > self.max_entries:
            self.items.popitem(last=False)
        return self._digest(self.items[key], at, start)

    def cached_identity(self, at, version, time_column):
        keys = [key for key in self.items if key[0] == version and key[2] == time_column]
        if len(keys) != 1:
            return None
        self.items.move_to_end(keys[0])
        return self._digest(self.items[keys[0]], at)

    @staticmethod
    def _digest(item, at, start=None):
        times, rows, schema_hash = item
        cutoff = pd.Timestamp(at)
        if times.is_monotonic_increasing and not times.hasnans:
            lower = 0 if start is None else times.searchsorted(pd.Timestamp(start), side="left")
            rows = rows[lower : times.searchsorted(cutoff, side="right")]
        else:
            mask = times <= cutoff
            if start is not None:
                mask &= times >= pd.Timestamp(start)
            rows = rows[mask]
        return hashlib.sha256(schema_hash + rows.tobytes()).hexdigest()
