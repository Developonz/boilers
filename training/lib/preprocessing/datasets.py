"""Physical schemas and supervised views used by every model."""

import numpy as np
import pandas as pd

from ..models.registry import ModelFactory
from .rules import read_rules


def dataset(context, variant, horizon, cfg, method=None):
    f = context["features"].copy()
    y = context["cleaned"][context["targets"]].copy()
    eligible = context["eligible"].copy()
    if ModelFactory.classical_kernel(method, variant):
        columns = [c for c, r in context["roles"].items() if r in ("load", "condition", "state")]
        f = context["cleaned"][columns].copy()
        if ModelFactory.kernel_family(method) == "AAKR" and cfg.get("aakr_policy", {}).get(
            "enabled"
        ):
            for name in ("evidence::fuel_mode", "regime_status"):
                if name in context["regime"]:
                    f["context::" + name] = context["regime"][name]
    elif variant == "related":
        f = pd.concat([f, y.add_prefix("sensor::")], axis=1)
    elif variant == "forecast":
        shift = max(1, int(round(pd.Timedelta(hours=horizon) / pd.Timedelta(cfg["step"]))))
        f = f.shift(shift)
        lagged = {}
        for c in context["targets"]:
            lagged[c + "::past_value"] = y[c].shift(shift)
            lagged[c + "::past_delta"] = y[c].diff().shift(shift)
            lagged[c + "::past_held_hours"] = context["changes"][c + "::held_hours"].shift(shift)
        f = pd.concat([f, pd.DataFrame(lagged, index=f.index)], axis=1)
        eligible &= context["eligible"].shift(shift, fill_value=False)
        eligible &= (
            context["eligible"].rolling(shift + 1, min_periods=shift + 1).sum().eq(shift + 1)
        )
    y = y.where(eligible, np.nan)
    f.attrs["load_column"] = context["load"]
    f.attrs["state_columns"] = [c for c, r in context["roles"].items() if r == "state" and c in f]
    return (f, y)


def align_contexts(contexts, units):
    """A pooled/transfer experiment has a fixed physical schema and declared units."""
    common = set.intersection(*(set(contexts[u]["roles"]) for u in units))
    for col in common:
        roles = {contexts[u]["roles"][col] for u in units}
        declared = {contexts[u]["declared_units"].get(col) for u in units} - {"", None}
        if len(roles) != 1 or len(declared) > 1:
            raise ValueError(
                f"Incompatible physical schema: {col}, roles={roles}, units={declared}"
            )
    out = {}
    for u in units:
        c = dict(contexts[u])
        c["roles"] = {k: v for k, v in c["roles"].items() if k in common}
        c["targets"] = [k for k in c["targets"] if k in common]
        if not c["targets"]:
            raise ValueError("No shared target sensors")
        base = [
            k
            for k, v in contexts[u]["roles"].items()
            if v in ("load", "condition", "state") and k not in common
        ]
        drop = [k for k in c["features"] if any((k == b or k.startswith(b + "::") for b in base))]
        c["features"] = c["features"].drop(columns=drop)
        c["features"] = c["features"].reindex(sorted(c["features"]), axis=1)
        c["targets"] = sorted(c["targets"])
        out[u] = c
    return out


def transfer_preparation(contexts, spec, cfg):
    if spec["scenario"] != "transfer":
        return contexts
    from .unit import prepare_unit

    source = contexts[spec["sources"][0]]
    rules = read_rules(cfg["sensor_rules"])
    result = dict(contexts)
    for unit in spec["recipients"]:
        original = contexts[unit]
        prepared = prepare_unit(
            original["frame"],
            original["roles"],
            unit,
            cfg,
            rules,
            threshold=source["threshold"],
            regime_spec=source["regime_spec"],
            build_events=False,
        )
        prepared["events"] = original["events"]
        if original.get("load_definition"):
            prepared["load_definition"] = original["load_definition"]
        prepared["threshold_source"] = "donor:" + source["unit"]
        prepared["features"] = prepared["features"].reindex(sorted(prepared["features"]), axis=1)
        result[unit] = {**original, **prepared}
    return result


def _pooled(tables):
    f = pd.concat(tables, names=["unit", "time"]).swaplevel().sort_index(kind="stable")
    f.index.names = ["time", "unit"]
    loads = {d.attrs.get("load_column") for d in tables.values()} - {None}
    if len(loads) == 1:
        f.attrs["load_column"] = next(iter(loads))
    f.attrs["condition_columns"] = sorted(
        {c for d in tables.values() for c in d.attrs.get("condition_columns", []) if c in f}
    )
    f.attrs["state_columns"] = sorted(
        {c for d in tables.values() for c in d.attrs.get("state_columns", []) if c in f}
    )
    return f
