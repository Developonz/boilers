"""Within-boiler, past-only regime-matched sensor comparisons; no model fitting."""

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config.prefailure import prefailure_options
from ..events.evaluation import evaluation_events
from ..events.journal import ANOMALY, STATE, anomaly_window


@dataclass
class EventTrace:
    unit: str
    event_id: str
    anchor: pd.Timestamp
    observed: pd.DataFrame
    expected: pd.DataFrame
    scale: pd.DataFrame
    controls: pd.Series
    baseline: pd.Series


@dataclass
class PrefailureAnalysis:
    options: dict
    units: pd.DataFrame
    events: pd.DataFrame
    changes: pd.DataFrame
    background: pd.DataFrame
    repeats: pd.DataFrame
    matching: pd.DataFrame
    matches: pd.DataFrame
    traces: dict = field(default_factory=dict)

    def save(self, output):
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        import json

        (folder / "settings.json").write_text(
            json.dumps(self.options, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for name in ("units", "events", "changes", "background", "repeats", "matching", "matches"):
            getattr(self, name).to_csv(folder / (name + ".csv"), index=False, encoding="utf-8-sig")


def _median(values, axis=0):
    # A completely missing sensor is a coverage result, not a numpy warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def _ratio(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.full(np.shape(numerator), np.nan),
        where=np.isfinite(denominator) & (denominator != 0),
    )


def _slopes(values, index):
    """Columnwise least-squares trends on actual hours, with separate missing masks."""
    if not len(index):
        return np.full(values.shape[1], np.nan)
    hours = ((index - index[0]).total_seconds().to_numpy() / 3600)[:, None]
    valid = np.isfinite(values)
    count = valid.sum(axis=0)
    times = np.where(valid, hours, 0.0)
    sum_time, sum_value = times.sum(axis=0), np.nansum(values, axis=0)
    covariance = np.nansum(values * hours, axis=0) - _ratio(sum_time * sum_value, count)
    variance = (times**2).sum(axis=0) - _ratio(sum_time**2, count)
    return np.where(count >= 3, _ratio(covariance, variance), np.nan)


class RegimeMatchedComparison:
    """One reusable source view; matching never uses the sensor being assessed."""

    def __init__(self, context, cfg, options):
        self.context, self.cfg, self.options = context, cfg, options
        self.unit = context["unit"]
        self.frame, self.regime = context["frame"], context["regime"]
        self.index = self.frame.index
        if not self.index.is_unique or not self.index.is_monotonic_increasing:
            raise ValueError(f"{self.unit}: время должно быть упорядоченным и без дубликатов")
        self.step = pd.Timedelta(cfg["step"])
        self.step_hours = self.step / pd.Timedelta("1h")
        self.maximum = max(options["windows_hours"])
        self.events = evaluation_events(context, cfg)
        self.load = pd.to_numeric(context["cleaned"][context["load"]], errors="coerce").astype(
            float
        )
        # Restricted operation can itself precede a failure. Keep it in cases;
        # only references must satisfy the stricter training eligibility policy.
        tests = self.frame.get("_Тип", pd.Series("", index=self.index)).eq("ИСП")
        self.running = self.regime["mode"].eq("работа") & ~tests
        contiguous = self.index.to_series().diff().eq(self.step)
        self.runs = (~self.running | ~self.running.shift(fill_value=False) | ~contiguous).cumsum()
        self.categories = self._categories()
        # Unknown/missing equipment states do not become a fictitious comparable regime.
        self.keys = pd.Series(
            list(self.categories.itertuples(index=False, name=None)), index=self.index
        )
        known = self.categories.notna().all(axis=1)
        stable = self.running & known & contiguous & self.load.notna()
        stable &= (
            self.load.diff()
            .abs()
            .le(
                options["load_change_fraction"]
                * self.load.shift().abs().clip(lower=1e-6)
                * self.step_hours
            )
        )
        if len(self.categories.columns):
            stable &= self.categories.eq(self.categories.shift()).fillna(False).all(axis=1)
        rows = max(1, int(np.ceil(options["stable_hours"] / self.step_hours)))
        self.stable = stable.rolling(rows, min_periods=rows).sum().eq(rows)
        self.safe_background = self._background_mask()
        self.normal = self.safe_background & self.stable
        self.values = self._values()
        self.days = self.index.normalize()
        self.day_of_year = self.index.dayofyear.to_numpy()

    def _categories(self):
        states = self.options["state_sensors"]
        if states is None:
            states = [c for c, role in self.context["roles"].items() if role == "state"]
        missing = set(states) - set(self.context["cleaned"])
        if missing:
            raise ValueError(f"{self.unit}: нет состояний {sorted(missing)}")
        result = self.context["cleaned"][states].astype("string")
        fuel = "evidence::fuel_mode"
        if (
            self.options["match_fuel"]
            and fuel in self.regime
            and self.regime[fuel].where(self.running).dropna().ne("unknown").any()
        ):
            result = result.copy()
            result[fuel] = self.regime[fuel].astype("string").replace("unknown", pd.NA)
        return result

    def _background_mask(self):
        normal = self.running & self.context["eligible"].fillna(False)
        for name in ("Состояние", STATE):
            if name in self.frame:
                # Missing journal annotations do not erase older source history.
                normal &= self.frame[name].isna() | self.frame[name].eq("Работа")
        if ANOMALY in self.frame:
            normal &= ~anomaly_window(self.frame, self.options["anomaly_buffer_hours"])
        for event in self.events.itertuples():
            start = event.stop if pd.notna(event.stop) else event.start
            if pd.isna(start):
                continue
            end = event.end if pd.notna(event.end) else self.index[-1] + self.step
            normal &= ~(
                (self.index >= start - pd.Timedelta(hours=self.maximum))
                & (self.index < end + pd.Timedelta(hours=self.cfg.get("post_repair_hours", 48)))
            )
        return normal

    def _values(self):
        sensors = self.options["sensors"]
        if sensors is None:
            sensors = [
                c
                for c, role in self.context["roles"].items()
                if role in ("target", "condition", "load")
            ]
        missing = set(sensors) - set(self.frame)
        if missing:
            raise ValueError(f"{self.unit}: нет датчиков {sorted(missing)}")
        if any(
            self.context["roles"].get(c) not in ("target", "condition", "load") for c in sensors
        ):
            raise ValueError(
                "sensors: укажите числовые датчики, состояния используются для сопоставления"
            )
        values = (
            self.frame[sensors]
            .apply(pd.to_numeric, errors="coerce")
            .astype(float)
            .replace([np.inf, -np.inf], np.nan)
        )
        rules = self.context.get("preparation_rules", {})
        for sensor in sensors:
            rule = {**rules.get("defaults", {}), **rules.get("sensors", {}).get(sensor, {})}
            for bound, operation in (("min", "lt"), ("max", "gt")):
                if bound in rule:
                    values[sensor] = values[sensor].mask(
                        getattr(values[sensor], operation)(rule[bound])
                    )
        return values

    def _floors(self, reference):
        baseline = reference.median().abs().fillna(0).to_numpy()
        floors = np.maximum(baseline * self.options["scale_floor_fraction"], 1e-6)
        rules = self.context.get("preparation_rules", {})
        for j, sensor in enumerate(self.values):
            rule = {**rules.get("defaults", {}), **rules.get("sensors", {}).get(sensor, {})}
            configured = self.options["scale_floors"].get(sensor)
            if configured is not None:
                floors[j] = configured
            else:
                floors[j] = max(floors[j], rule.get("scale_floor", 0), rule.get("resolution", 0))
        return floors

    def _neighbors(self, case, pools):
        candidates = pools.get(self.keys.iloc[case], np.array([], dtype=int))
        distances = np.abs(self.load.iloc[candidates].to_numpy() - self.load.iloc[case])
        keep = distances <= self.options["load_tolerance_fraction"] * max(
            abs(self.load.iloc[case]), 1e-6
        )
        if self.options["season_days"] is not None:
            distance_days = np.abs(self.day_of_year[candidates] - self.day_of_year[case])
            keep &= np.minimum(distance_days, 366 - distance_days) <= self.options["season_days"]
        candidates, distances = candidates[keep], distances[keep]
        # Closest load first; ties prefer recent history. Limit repeated adjacent hours.
        order = np.lexsort((-self.index[candidates].asi8, distances))
        selected, counts = [], {}
        for position in candidates[order]:
            day = self.days[position]
            if counts.get(day, 0) >= self.options["max_controls_per_day"]:
                continue
            selected.append(position)
            counts[day] = counts.get(day, 0) + 1
            if len(selected) >= self.options["max_controls"]:
                break
        if (
            len(selected) < self.options["min_controls"]
            or len(counts) < self.options["min_control_days"]
        ):
            return np.array([], dtype=int)
        return np.array(selected, dtype=int)

    def compare(self, anchor, event_id, background=False):
        """The reference ends before the *largest* case window, for every window."""
        o, ix = self.options, self.index
        boundary = anchor - pd.Timedelta(hours=self.maximum)
        reference_mask = (
            self.normal
            & (ix < boundary)
            & (ix >= boundary - pd.Timedelta(days=o["reference_days"]))
        )
        ref_positions = np.flatnonzero(reference_mask)
        pools = {}
        for position in ref_positions:
            pools.setdefault(self.keys.iloc[position], []).append(position)
        pools = {key: np.asarray(positions) for key, positions in pools.items()}
        recent = np.flatnonzero(self.running & (ix < anchor))
        case_positions = np.array([], dtype=int)
        status = "no_recent_running_hours"
        if len(recent) and anchor - ix[recent[-1]] <= pd.Timedelta(hours=o["max_anchor_gap_hours"]):
            run = self.runs.iloc[recent[-1]]
            case_positions = np.flatnonzero(
                (ix >= boundary) & (ix < anchor) & self.running & self.runs.eq(run)
            )
            status = "insufficient_comparable_history"
        case_index = ix[case_positions]
        observed = self.values.iloc[case_positions]
        shape = observed.shape
        expected = np.full(shape, np.nan)
        scales = np.full(shape, np.nan)
        counts = np.zeros(len(observed), dtype=int)
        pairs = []
        floors = self._floors(self.values.iloc[ref_positions])
        for row, position in enumerate(case_positions):
            if not self.stable.iloc[position] or (background and not self.normal.iloc[position]):
                continue
            neighbors = self._neighbors(position, pools)
            if not len(neighbors):
                continue
            counts[row] = len(neighbors)
            sample = self.values.iloc[neighbors].to_numpy()
            center = _median(sample)
            spread = 1.4826 * _median(np.abs(sample - center))
            enough = np.isfinite(sample).sum(axis=0) >= o["min_controls"]
            days = self.days[neighbors]
            observed_days = np.stack(
                [np.isfinite(sample[days == day]).any(axis=0) for day in days.unique()]
            ).sum(axis=0)
            enough &= observed_days >= o["min_control_days"]
            expected[row] = np.where(enough, center, np.nan)
            scales[row] = np.where(enough, np.maximum(spread, floors), np.nan)
            if not background:
                pairs.extend(
                    dict(
                        unit=self.unit,
                        event_id=event_id,
                        time=ix[position],
                        reference_time=ix[n],
                        load_difference=float(self.load.iloc[position] - self.load.iloc[n]),
                    )
                    for n in neighbors
                )
        trace = EventTrace(
            self.unit,
            event_id,
            anchor,
            observed,
            pd.DataFrame(expected, index=case_index, columns=observed.columns),
            pd.DataFrame(scales, index=case_index, columns=observed.columns),
            pd.Series(counts, index=case_index),
            self.values.iloc[ref_positions].median(),
        )
        summary, changes = [], []
        for hours in o["windows_hours"]:
            mask = case_index >= anchor - pd.Timedelta(hours=hours)
            possible = max(1, int(np.ceil(hours / self.step_hours)))
            matched = int((counts[mask] > 0).sum())
            ready = matched >= o["min_window_rows"] and matched / possible >= o["minimum_coverage"]
            sensor_rows = self._changes(trace, mask, hours, possible, floors)
            ready_sensors = sum(row["status"] == "ready" for row in sensor_rows)
            summary.append(
                dict(
                    unit=self.unit,
                    event_id=event_id,
                    anchor=anchor,
                    window_hours=hours,
                    case_rows=int(mask.sum()),
                    stable_rows=int(self.stable.reindex(case_index[mask]).sum()),
                    matched_rows=matched,
                    expected_rows=possible,
                    coverage=min(1.0, matched / possible),
                    reference_rows=len(ref_positions),
                    ready_sensors=ready_sensors,
                    status=("ready" if ready_sensors else "insufficient_sensor_coverage")
                    if ready
                    else status,
                )
            )
            changes.extend(sensor_rows)
        return trace, summary, changes, pairs

    def _changes(self, trace, mask, hours, possible, floors):
        observed, expected, scale = (
            trace.observed.loc[mask],
            trace.expected.loc[mask],
            trace.scale.loc[mask],
        )
        raw, expected_values, scale_values = (
            frame.to_numpy() for frame in (observed, expected, scale)
        )
        valid = np.isfinite(raw) & np.isfinite(expected_values) & np.isfinite(scale_values)
        counts = valid.sum(axis=0)
        delta = np.where(valid, raw - expected_values, np.nan)
        scales = np.where(valid, scale_values, np.nan)
        z = delta / scales
        raw_median = _median(raw)
        delta_median, scale_median, effect = _median(delta), _median(scales), _median(z)
        dispersion = _ratio(1.4826 * _median(np.abs(delta - delta_median)), scale_median)
        slope = _slopes(delta, observed.index)
        trend_effect = _ratio(np.abs(slope) * min(24.0, hours), scale_median)
        enough = (counts >= self.options["min_window_rows"]) & (
            counts / possible >= self.options["minimum_coverage"]
        )
        data = dict(
            unit=self.unit,
            event_id=trace.event_id,
            anchor=trace.anchor,
            sensor=observed.columns,
            window_hours=hours,
            observed_rows=np.isfinite(raw).sum(axis=0),
            matched_rows=counts,
            coverage=np.minimum(1.0, counts / possible),
            status=np.where(enough, "ready", "insufficient_sensor_coverage"),
            observed_median=raw_median,
            raw_reference_median=trace.baseline.to_numpy(),
            raw_difference=raw_median - trace.baseline.to_numpy(),
            matched_reference_median=_median(np.where(valid, expected_values, np.nan)),
            matched_difference=delta_median,
            effect=effect,
            absolute_effect=np.abs(effect),
            fraction_outside=_ratio(
                (valid & (np.abs(z) >= self.options["effect_threshold"])).sum(axis=0), counts
            ),
            reference_scale=scale_median,
            scale_floor=floors,
            trend_per_day=slope * 24,
            dispersion_ratio=dispersion,
            floor_used_fraction=_ratio(
                (valid & (scale_values <= floors * (1 + 1e-9))).sum(axis=0), counts
            ),
            trend_effect=trend_effect,
            change_score=np.fmax(np.fmax(np.abs(effect), dispersion), trend_effect),
        )
        flags = self.context.get("input_quality")
        quality_means = flags.reindex(observed.index).mean() if flags is not None else {}
        for flag in ("missing", "masked", "spike", "frozen"):
            data[flag + "_fraction"] = [
                quality_means.get((sensor, flag), np.nan) for sensor in observed
            ]
        return pd.DataFrame(data).to_dict("records")

    def background_anchors(self):
        """Non-overlapping normal calendar windows, not independent hourly pseudo-trials."""
        if not self.options["background_windows"] or self.index.empty:
            return []
        start = (
            self.index[0]
            + pd.Timedelta(hours=self.maximum)
            + pd.Timedelta(days=self.options["min_control_days"])
        )
        anchors = pd.date_range(
            start, self.index[-1] + self.step, freq=pd.Timedelta(hours=self.maximum)
        )
        candidates = []
        for anchor in anchors:
            mask = (self.index >= anchor - pd.Timedelta(hours=self.maximum)) & (self.index < anchor)
            if (
                mask.any()
                and self.safe_background.loc[mask].all()
                and mask.sum() * self.step_hours >= self.maximum
            ):
                candidates.append(anchor)
        if len(candidates) > self.options["background_windows"]:
            positions = np.linspace(
                0, len(candidates) - 1, self.options["background_windows"]
            ).astype(int)
            candidates = [candidates[p] for p in positions]
        return candidates


def _background_comparison(changes, background):
    if changes.empty:
        return changes
    changes = changes.copy()
    groups = (
        {}
        if background.empty
        else {
            key: group.loc[group.status.eq("ready"), "change_score"].dropna().to_numpy()
            for key, group in background.groupby(["unit", "sensor", "window_hours"])
        }
    )
    counts, frequencies = [], []
    for row in changes.itertuples():
        base = groups.get((row.unit, row.sensor, row.window_hours), np.array([]))
        counts.append(len(base))
        frequencies.append(
            float(np.mean(base >= row.change_score))
            if len(base) and row.status == "ready"
            else np.nan
        )
    changes["background_windows"] = counts
    changes["background_exceedance"] = frequencies
    return changes


def _findings(changes, threshold):
    if changes.empty:
        return changes
    changes = changes.copy()
    ready = changes.status.eq("ready")
    high = changes.change_score.ge(threshold)
    raw = changes.raw_difference.abs().div(changes.reference_scale).ge(threshold)
    common = changes.background_windows.ge(3) & changes.background_exceedance.ge(0.25)
    changes["finding"] = np.select(
        [~ready, high & common, high, raw],
        [
            "insufficient_history",
            "also_seen_in_background",
            "persists_after_matching",
            "raw_shift_reduced",
        ],
        default="no_large_change",
    )
    return changes


def _repeats(changes, threshold):
    if changes.empty:
        return pd.DataFrame()
    valid = changes.loc[changes.status.eq("ready")].copy()
    valid["changed"] = valid.change_score.ge(threshold)
    valid["positive"] = valid.effect.ge(threshold)
    valid["negative"] = valid.effect.le(-threshold)
    return (
        valid.groupby(["unit", "sensor", "window_hours"], as_index=False)
        .agg(
            comparable_events=("event_id", "nunique"),
            changed_events=("changed", "sum"),
            increase_events=("positive", "sum"),
            decrease_events=("negative", "sum"),
            median_absolute_effect=("absolute_effect", "median"),
            median_change_score=("change_score", "median"),
            median_background_exceedance=("background_exceedance", "median"),
        )
        .sort_values(["changed_events", "median_change_score"], ascending=False)
    )


def analyze_pre_failures(contexts, cfg, options=None, output=None, progress=None):
    """Analyze every labeled failure; unknown stops only exclude contaminated references."""
    options = prefailure_options(options)
    units, events, changes, background, matching, pairs, traces = [], [], [], [], [], [], {}
    for unit, context in contexts.items():
        if progress:
            progress(f"{unit}: сравнение датчиков перед авариями")
        engine = RegimeMatchedComparison(context, cfg, options)
        failures = engine.events.loc[
            engine.events["type"].eq("Авария") & engine.events.stop.notna()
        ]
        failures = failures.drop_duplicates("stop").sort_values("stop")
        for event in failures.itertuples():
            key = (unit, str(event.event_id))
            trace, rows, sensor_rows, match_rows = engine.compare(event.stop, str(event.event_id))
            for row in rows:
                row.update(anchor_source=event.anchor_source, source=getattr(event, "source", ""))
            traces[key] = trace
            events.extend(rows)
            changes.extend(sensor_rows)
            pairs.extend(match_rows)
        for i, anchor in enumerate(engine.background_anchors()):
            _, _, rows, _ = engine.compare(anchor, f"background::{i}", background=True)
            background.extend(rows)
        units.append(
            dict(
                unit=unit,
                failure_events=len(failures),
                sensors=len(engine.values.columns),
                normal_reference_hours=int(engine.normal.sum()) * engine.step_hours,
                stable_hours=int(engine.stable.sum()) * engine.step_hours,
                status="analyzed" if len(failures) else "no_labeled_failures",
            )
        )
        matching.append(
            dict(
                unit=unit,
                load=context["load"],
                load_tolerance_fraction=options["load_tolerance_fraction"],
                max_load_change_fraction_per_hour=options["load_change_fraction"],
                state_sensors=", ".join(engine.categories.columns),
                matching_scope="load_and_states" if len(engine.categories.columns) else "load_only",
                known_state_rows=int(engine.categories.notna().all(axis=1).sum()),
                fuel_matching="enabled"
                if "evidence::fuel_mode" in engine.categories
                else ("not_available" if options["match_fuel"] else "disabled"),
            )
        )
    changes, background = pd.DataFrame(changes), pd.DataFrame(background)
    changes = _findings(_background_comparison(changes, background), options["effect_threshold"])
    for row in units:
        comparable = (
            changes.loc[changes.unit.eq(row["unit"]) & changes.status.eq("ready")]
            if not changes.empty
            else pd.DataFrame()
        )
        row["comparable_events"] = comparable.event_id.nunique() if not comparable.empty else 0
        row["events_without_comparison"] = row["failure_events"] - row["comparable_events"]
        row["events_with_changes"] = (
            comparable.loc[
                comparable.change_score.ge(options["effect_threshold"]), "event_id"
            ].nunique()
            if not comparable.empty
            else 0
        )
    requested = dict.fromkeys(unit for group in cfg.get("groups", {}).values() for unit in group)
    for unit in requested:
        if unit not in contexts:
            units.append(
                dict(
                    unit=unit,
                    status="source_not_loaded",
                    failure_events=np.nan,
                    sensors=np.nan,
                    normal_reference_hours=np.nan,
                    stable_hours=np.nan,
                    comparable_events=np.nan,
                    events_without_comparison=np.nan,
                    events_with_changes=np.nan,
                )
            )
    result = PrefailureAnalysis(
        options,
        pd.DataFrame(units),
        pd.DataFrame(events),
        changes,
        background,
        _repeats(changes, options["effect_threshold"]),
        pd.DataFrame(matching),
        pd.DataFrame(pairs),
        traces,
    )
    if output is not None:
        result.save(output)
    return result
