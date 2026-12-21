"""Select masks and calibrate AAKR conditions without fitting another estimator."""

import numpy as np
import pandas as pd

from ..models.conditions import snapshot_monitor
from ..models.kernels.conditional import ConditionalQueries
from ..models.shared_conditions import ConditionView, SharedConditionMonitor
from ..models.state_consistency import StateConsistencyMonitor
from ..preprocessing.condition_inputs import monitored_conditions, safe_columns
from ..preprocessing.datasets import _pooled, dataset
from ..preprocessing.rules import read_rules
from .conditions import condition_targets


def _selected_neighbors(contexts, spec, names, train_index, cfg):
    result = {s: [] for s in names}
    if not names or spec["variant"] not in ("conditions_neighbors", "related"):
        return result
    outputs = sorted(set.intersection(*(set(contexts[u]["targets"]) for u in spec["sources"])))
    table = condition_targets(contexts, spec["sources"], names + outputs, train_index)
    limit = cfg["related_policy"]["sample_rows"]
    if len(table) > limit:
        table = table.iloc[np.linspace(0, len(table) - 1, limit).astype(int)]
    # Rank/correlate once, rather than reranking every output for every condition.
    corr = table.corr(method="spearman", min_periods=cfg["min_sensor_rows"]).loc[names, outputs]
    for sensor in names:
        values = corr.loc[sensor].dropna()
        values = values[values.abs() >= cfg["related_policy"]["min_abs_correlation"]]
        result[sensor] = sorted(values.index, key=lambda s: (-abs(values[s]), s))[
            : min(10, cfg["related_policy"]["max_inputs"])
        ]
    return result


def _view(model, contexts, spec, names, neighbors, previous=None):
    monitor = SharedConditionMonitor(
        method=model.method,
        memory_rows=len(model.memory_f),
        input_order=list(model.encoder.columns),
    )
    rules = read_rules(model.cfg["sensor_rules"])
    old = getattr(previous, "heads", {})
    for sensor in names:
        columns = sorted(
            set(model.encoder.columns).intersection(
                *(set(safe_columns(contexts[u], sensor)) for u in spec["sources"])
            )
        )
        prior = old.get(sensor)
        scale = float(
            prior.normal_scale
            if isinstance(prior, ConditionView)
            else model.encoder.scales.get(sensor, 1.0)
        )
        rule = {**rules.get("defaults", {}), **rules.get("sensors", {}).get(sensor, {})}
        fraction = (
            model.cfg["aakr_policy"]["spread_floor_fraction"]
            if model.cfg["aakr_policy"]["spread_mode"] == "local"
            else 0.1
        )
        floor = max(
            float(rule.get("scale_floor", 0)),
            float(rule.get("resolution", 0)),
            scale * fraction,
            1e-6,
        )
        types = {c: str(model.memory_f[c].dtype) for c in columns}
        types.update(
            {"neighbor::" + c: str(model.memory_y[c].dtype) for c in neighbors.get(sensor, [])}
        )
        monitor.heads[sensor] = ConditionView(
            sensor,
            columns,
            neighbors.get(sensor, []),
            normal_scale=scale,
            engineering_floor=floor,
            floor=floor,
            feature_types=types,
        )
    if monitor.heads:
        ConditionalQueries(model, monitor.heads).fit_support()
    return monitor


def fit_shared_monitor(
    batch, contexts, spec, cfg, model, reference_model, phase, recalibrate_only=False
):
    previous = batch.previous or {}
    old = previous.get("condition_monitor")
    old_ref = previous.get("reference_condition_monitor")
    if recalibrate_only and getattr(old, "shared_memory", False):
        return snapshot_monitor(old), snapshot_monitor(old_ref)
    names = monitored_conditions(contexts, spec, cfg["condition_monitor"])
    ix = batch.history.features.index
    train, cal = ix[batch.split.train], ix[batch.split.calibration]
    with phase(f"AAKR · оценка условий: общая память, {len(names)} масок, без отдельных моделей"):
        if old is not None and set(old.heads) == set(names):
            neighbors = {s: list(old.heads[s].neighbors) for s in names}
        else:
            neighbors = _selected_neighbors(contexts, spec, names, train, cfg)
        monitor = _view(model, contexts, spec, names, neighbors, old)
        counts = condition_targets(contexts, spec["sources"], names, train).count()
        for sensor, view in monitor.heads.items():
            monitor.diagnostics.append(
                dict(
                    sensor=sensor,
                    status="shared_primary_dictionary",
                    train_rows=int(counts[sensor]),
                    memory_rows=len(model.memory_f),
                    inputs=len(view.columns),
                    neighbors=view.neighbors,
                    separate_model=False,
                )
            )
        if getattr(old_ref, "shared_memory", False):
            reference = snapshot_monitor(old_ref)
        elif previous:
            ref_neighbors = {
                s: list(old_ref.heads[s].neighbors) if old_ref and s in old_ref.heads else []
                for s in names
            }
            reference = _view(reference_model, contexts, spec, names, ref_neighbors)
        else:
            reference = snapshot_monitor(monitor)
    if cfg["condition_monitor"]["state_checks"]:
        monitor.states = StateConsistencyMonitor.fit(
            contexts, spec["sources"], train, cal, cfg, getattr(old, "states", None)
        )
    return monitor, reference


def calibrate_shared_monitor(monitor, model, contexts, spec, index, fit_index, features=None):
    if features is None:
        tables = {
            u: dataset(
                contexts[u], spec["variant"], spec["horizon"], model.cfg, method=spec["method"]
            )[0]
            for u in spec["sources"]
        }
        features = _pooled(tables).reindex(index)
    columns = list(
        dict.fromkeys(monitor.targets + [c for h in monitor.heads.values() for c in h.neighbors])
    )
    actual = condition_targets(contexts, spec["sources"], columns, index)
    for head in monitor.heads.values():
        head.floor = head.engineering_floor
    mean, spread = ConditionalQueries(model, monitor.heads).predict(features, actual)
    mean = pd.DataFrame(mean, index=index, columns=monitor.targets)
    spread = pd.DataFrame(spread, index=index, columns=monitor.targets)
    residual = actual[monitor.targets] - mean
    if model.cfg["aakr_policy"]["spread_mode"] == "statistical":
        measured = residual.loc[fit_index].abs().median().div(0.67448975).fillna(0)
        for sensor, head in monitor.heads.items():
            head.floor = max(head.engineering_floor, float(measured[sensor]))
        spread = spread.clip(
            lower=pd.Series({s: h.floor for s, h in monitor.heads.items()}), axis=1
        )
    errors = residual.div(spread).replace([np.inf, -np.inf], np.nan)
    diagnostics = []
    units = index.get_level_values("unit").unique()
    for sensor, head in monitor.heads.items():
        head.calibration_rows = int(np.isfinite(errors.loc[fit_index, sensor]).sum())
        head.calibrated = head.calibration_rows >= model.cfg["min_sensor_rows"]
        if not head.calibrated:
            errors[sensor] = np.nan
        for unit in units:
            mask = index.get_level_values("unit") == unit
            error = float(residual.loc[mask, sensor].abs().median())
            baseline = float(
                actual.loc[mask, sensor].sub(model.encoder.medians.get(sensor, 0)).abs().median()
            )
            diagnostics.append(
                dict(
                    unit=unit,
                    sensor=sensor,
                    observed=int(actual.loc[mask, sensor].notna().sum()),
                    median_absolute_error=error,
                    median_spread=float(spread.loc[mask, sensor].median()),
                    constant_baseline_error=baseline,
                    skill_vs_constant=1 - error / baseline if baseline > 1e-9 else None,
                    status="shared_dictionary"
                    if head.calibrated
                    else "insufficient_valid_calibration",
                )
            )
        for row in monitor.diagnostics:
            if row["sensor"] == sensor:
                row.update(
                    calibration_rows=head.calibration_rows,
                    calibration_status="ready"
                    if head.calibrated
                    else "insufficient_valid_calibration",
                )
    errors.attrs["calibration_sensor_diagnostics"] = diagnostics
    return errors
