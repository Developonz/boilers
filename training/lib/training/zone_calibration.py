"""Re-use completed monthly detector weights for alternative plant alarm policies."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from ..alarms.scoring import score_views
from ..alarms.zone_thresholds import green_scale, thresholds
from ..artifacts.checkpoints import signatures
from ..artifacts.training_cache import CacheIdentity, TrainingCache
from ..models.conditions import expected_with_conditions
from ..preprocessing.datasets import dataset
from ..preprocessing.history import healthy


def held_out(context, state, cfg):
    """Restore excluded observations only within calendar calibration blocks."""
    index = context["frame"].index
    reserved = {t for t, _ in state["reserved_calibration"]}
    forbidden = {
        t
        for key in ("ingested", "reserved_validation", "reserved_kernel")
        for t, _ in state.get(key, ())
    }
    hp = cfg["history_policy"]
    block = index.as_unit("ns").asi8 // pd.Timedelta(hours=hp["block_hours"]).value
    scheduled = block % hp["calibration_every"] == hp["calibration_every"] - 1
    valid = healthy(context, state["cutoff"], cfg)
    if cfg["zone_policy"].get("rule_screen"):
        valid &= ~context["rule_rejected"]
    allowed = index.isin(reserved)
    if cfg["zone_policy"]["branch"] == "hour":
        excluded = (
            context["zones"]
            .ge(1 if cfg["zone_policy"]["exclude_yellow"] else 2)
            .any(axis=1)
        )
        allowed |= scheduled & excluded.to_numpy()
    return index[valid & allowed & ~index.isin(forbidden) & (index < state["cutoff"])][
        -cfg["calibration_limit"] :
    ]


def residuals(context, state, spec, cfg):
    ix = held_out(context, state, cfg)
    if ix.empty:
        return pd.DataFrame(index=ix, columns=state["scale"].index, dtype=float)
    f, y = dataset(
        context, spec["variant"], spec["horizon"], cfg, method=spec["method"]
    )
    # Construct causal lags on the original grid before selecting disjoint blocks.
    sample = {
        k: v.loc[ix]
        if isinstance(v, (pd.DataFrame, pd.Series))
        and v.index.equals(context["frame"].index)
        else v
        for k, v in context.items()
    }
    med, spread, actual = expected_with_conditions(state, sample, f.loc[ix], y.loc[ix])
    e = (
        actual.reindex(columns=med.columns)
        .sub(med)
        .div(spread)
        .replace([np.inf, -np.inf], np.nan)
    )
    e.attrs = {}
    return e


def calibrate(state, contexts, cfg, errors):
    policy = cfg["zone_policy"]["calibration"]
    method = policy["method"]
    labels = {u: contexts[u]["zones"].reindex(e.index) for u, e in errors.items()}
    scale, diagnostics = green_scale(
        pd.concat(errors), pd.concat(labels), state["scale"], policy
    )
    # A single scale is shared by every alarm view. If a sparse view needs
    # its original thresholds, keep the original scale and retry the others.
    for attempt in range(2):
        limits = _limits(
            state, contexts, cfg, errors, labels, scale, policy, method, attempt
        )
        if limits is not None:
            return {"thresholds": limits, "scale": scale, "diagnostics": diagnostics}
        scale = state["scale"]
        for row in diagnostics:
            row.update(
                scale_source="baseline_sparse_view", scale=float(scale[row["sensor"]])
            )
    raise AssertionError("Missing baseline threshold fallback")


def _limits(state, contexts, cfg, errors, labels, scale, policy, method, attempt):
    limits = deepcopy(state["thresholds"])
    for unit, e in errors.items():
        context = contexts[unit]
        level = labels[unit].max(axis=1)
        changes = pd.DataFrame(
            {s: context["changes"][s + "::changed"] for s in state["event_sensors"]}
        )
        views = (
            score_views(
                e, scale, cfg, state["groups"], state["event_sensors"], changes
            )[0]
            if len(e)
            else {}
        )
        for name, base in limits[unit].items():
            if name.endswith("::event"):
                continue
            chosen, info = (
                thresholds(views[name].smoothed, level, cfg, policy, method)
                if name in views
                else (None, {"green_rows": 0})
            )
            if chosen is None:
                if not attempt:
                    return None
                for row in base.values():
                    row.update(
                        green_rows=info["green_rows"],
                        requested=method,
                        fallback="few_green_rows",
                    )
                continue
            limits[unit][name] = chosen
    return limits


def calibrated_month(runner, cutoff, token, state_token):
    cfg = runner.cfg
    policy = dict(cfg["zone_policy"])
    options = policy.pop("calibration")
    base_root = Path(cfg["output"]).parent / policy.get("base_branch",policy["branch"])
    source_cfg = {**cfg, "zone_policy": policy, "output": str(base_root)}
    base_token, _ = signatures(runner.selected, cutoff, source_cfg, runner.spec)
    folder = base_root / "experiments" / runner.name
    filename = f"{cutoff:%Y-%m-%d}.joblib"
    source = TrainingCache(folder / "checkpoints" / filename)
    target = TrainingCache(runner.dest / "checkpoints" / filename)
    loaded = source.read(required=("state",), identity=CacheIdentity(base_token))
    if loaded.status == "missing" and runner.state is None:
        return (
            token,
            state_token,
            {"status": "waiting_for_baseline", "cutoff": str(cutoff)},
        )
    if loaded.package is None:
        raise ValueError(f"Базовая модель {source.path}: {loaded.status}")
    state = loaded.package["state"]
    cache = TrainingCache(folder / "zone_errors" / filename)
    identity = base_token + state["weights_revision"]
    saved = target.read(required=("state",), identity=CacheIdentity(token)).package
    if saved is not None and saved.get("source_identity") == identity:
        runner.state = saved["state"]
        return token, state_token, {**runner.state["audit"], "restored": True}
    stored = cache.read(required=("errors",), identity=CacheIdentity(identity)).package
    if stored is None:
        errors = {
            u: residuals(runner.selected[u], state, runner.spec, cfg)
            for u in runner.spec["sources"]
        }
        cache.save({"fingerprint": identity, "errors": errors})
    else:
        errors = stored["errors"]
    updates = calibrate(state, runner.selected, cfg, errors)
    audit = {
        **state["audit"],
        "calibration_by_unit": updates["thresholds"],
        "zone_calibration": options["method"],
        "calibration_sensor_diagnostics": updates.pop("diagnostics"),
    }
    frozen = (
        runner.state["frozen"]
        if runner.state is not None
        else {**state["frozen"], **updates, "audit": audit}
    )
    runner.state = {**state, **updates, "audit": audit, "frozen": frozen}
    target.save(
        {
            "fingerprint": token,
            "compatibility": state_token,
            "state": runner.state,
            "source_identity": identity,
        }
    )
    return token, state_token, audit
