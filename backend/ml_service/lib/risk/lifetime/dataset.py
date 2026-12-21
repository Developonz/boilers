"""Causal landmarks, operating cycles and common calendar partitions."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ...config import lifetime_options
from ...events.registry import event_type_at
from ..features import direct_features
from ..options import direct_options
from .regressor import regressor_features, source_spec, uses_regressor, validate_scores


def feature_options(options):
    return direct_options(
        dict(
            include_since_start=options["include_since_start"],
            include_startup=False,
            minimum_numeric_coverage=options["minimum_numeric_coverage"],
        )
    )


def outcomes(context, times):
    """Stop at the first competing stop, telemetry gap or end of observation."""
    index = context["frame"].index
    step = pd.Timedelta(context["preparation_config"]["step"])
    working = context["regime"]["mode"]
    working = working.isin(["работа", "пуск"]) & context["cleaned"][context["load"]].notna()
    new = working.ne(working.shift(fill_value=False)) | ~index.to_series().diff().eq(step)
    segments = new.cumsum()
    bounds = {}
    for _, part in working.loc[working].groupby(segments[working]):
        bounds[part.index[0]] = part.index[-1] + step
    starts = np.array(list(bounds), dtype="datetime64[ns]")
    events = context["events"].copy()
    events["endpoint"] = events.stop.fillna(events.start)
    events = events.loc[events.endpoint.notna()].sort_values("endpoint")
    rows = []
    for t in times:
        pos = starts.searchsorted(t.to_datetime64(), side="right") - 1
        if pos < 0:
            continue
        start = pd.Timestamp(starts[pos])
        end = bounds[start]
        future = events.loc[events.endpoint.gt(t) & events.endpoint.le(end)]
        event = future.iloc[0] if len(future) else None
        if event is not None:
            end = event.endpoint
            kind, known = event_type_at(event)
            # An unpaired repair document is a boundary, not a confirmed failure.
            physical = pd.notna(event.stop)
            code = (
                1
                if physical and kind == "Авария"
                else (2 if physical and kind in {"План", "Резерв"} else 0)
            )
            detected = event.get("stop_detected_at", pd.NaT)
            known = max(end, pd.Timestamp(known)) if pd.notna(known) else end
            if pd.notna(detected):
                known = max(known, pd.Timestamp(detected))
            event_id = str(event.event_id)
            history = json.dumps(
                {
                    k: event.get(k)
                    for k in (
                        "type",
                        "label_available_at",
                        "stop_detected_at",
                        "review_type",
                        "review_available_at",
                        "reviews",
                        "documents",
                    )
                },
                default=str,
            )
        else:
            code, known, event_id = 0, end, ""
            history, physical = "{}", False
        if end <= t:
            continue
        rows.append(
            dict(
                time=t,
                unit=context["unit"],
                cohort=f"{context['unit']}::run::{start}",
                duration_hours=(end - t) / pd.Timedelta("1h"),
                outcome=code,
                outcome_at=end,
                label_known_at=known,
                event_id=event_id,
                event_record=history,
                physical_stop=physical,
            )
        )
    return (
        pd.DataFrame(rows).set_index("time")
        if rows
        else pd.DataFrame(
            columns=[
                "unit",
                "cohort",
                "duration_hours",
                "outcome",
                "outcome_at",
                "label_known_at",
                "event_id",
                "event_record",
                "physical_stop",
            ],
            index=pd.DatetimeIndex([], name="time"),
        )
    )


@dataclass
class LifetimeDataset:
    features: pd.DataFrame
    meta: pd.DataFrame
    schema: pd.DataFrame
    audit: pd.DataFrame
    regressor: dict

    @classmethod
    def prepare(cls, contexts, cfg, options, regressor=None, progress=print):
        options = lifetime_options(options)
        for key in ("landmark_hours", "train_step_hours", "bin_hours"):
            if pd.Timedelta(hours=options[key]) % pd.Timedelta(cfg["step"]):
                raise ValueError(key + " должен делиться на шаг телеметрии")
        regressor = regressor or {}
        xs, ms, schemas, audits = {}, {}, [], []
        needs_regressor = uses_regressor(options)
        if not needs_regressor:
            regressor = {}
        for unit, context in contexts.items():
            progress(f"{unit}: признаки 24 часа и моменты прогноза")
            # Sensor-only evaluation must retain history before the detector exists.
            start = (
                regressor[unit]["scores"].index.min()
                if options["trigger"] == "regressor" and unit in regressor
                else None
            )
            x, info, schema = direct_features(context, cfg, feature_options(options), start=start)
            index = x.index
            selected = info.eligible.fillna(False)
            testing = (
                context["frame"]
                .get("_Тип", pd.Series("", index=index))
                .reindex(index)
                .isin(["ИСП", "ЗРР"])
            )
            selected &= ~testing
            first_alarm = pd.Series(False, index=index)
            if not len(index):
                raise ValueError(f"{unit}: нет истории в доступном периоде регрессора")
            if unit in regressor:
                validate_scores(
                    regressor[unit]["scores"],
                    {**source_spec(options), "unit": unit},
                    require_source=True,
                )
                af, active, age = regressor_features(
                    regressor[unit]["scores"], regressor[unit].get("errors"), index, cfg["step"]
                )
                x = pd.concat([x, af], axis=1)
                first_alarm = active & age.eq(0)
                if options["trigger"] == "regressor":
                    selected &= active & (age % options["landmark_hours"]).eq(0)
                else:
                    selected &= (
                        (index - index[0]) / pd.Timedelta("1h") % options["landmark_hours"]
                    ) == 0
                schemas.append(
                    pd.DataFrame(
                        [
                            dict(
                                feature=c,
                                sensor=options["regressor_method"],
                                kind="numeric",
                                description="Причинный выход регрессора: " + c,
                            )
                            for c in af
                        ]
                    )
                )
            elif options["trigger"] == "regressor":
                selected[:] = False
            else:
                selected &= (
                    (index - index[0]) / pd.Timedelta("1h") % options["landmark_hours"]
                ) == 0
            meta = outcomes(context, index[selected])
            meta["first_alarm"] = first_alarm.reindex(meta.index).fillna(False)
            meta["regressor_available"] = (
                regressor[unit]["scores"].ratio.reindex(meta.index).notna()
                if unit in regressor
                else False
            )
            xs[unit], ms[unit] = x.reindex(meta.index), meta.drop(columns="unit")
            schemas.append(schema)
            events = context["events"]
            failures = events.loc[events.type.eq("Авария") & events.stop.notna()]
            audits.append(
                dict(
                    unit=unit,
                    source_rows=len(index),
                    working_rows=int(info.eligible.sum()),
                    landmarks=len(meta),
                    failure_events=failures.event_id.nunique(),
                    failure_events_in_source_period=failures.loc[
                        failures.stop.ge(index.min())
                        & failures.stop.lt(index.max() + pd.Timedelta(cfg["step"]))
                    ].event_id.nunique(),
                    failures_with_landmarks=meta.loc[meta.outcome.eq(1), "event_id"].nunique(),
                    stop_events=meta.loc[meta.outcome.eq(2), "event_id"].nunique(),
                    censored_rows=int(meta.outcome.eq(0).sum()),
                    features=len(x.columns),
                    status="ready"
                    if len(meta)
                    else (
                        "missing_regressor"
                        if needs_regressor and unit not in regressor
                        else "no_landmarks"
                    ),
                )
            )

        def combine(parts):
            frame = pd.concat(parts, names=["unit", "time"]).swaplevel().sort_index(kind="stable")
            frame.index.names = ["time", "unit"]
            return frame

        features, meta = combine(xs), combine(ms)
        schema = pd.concat(schemas, ignore_index=True).drop_duplicates("feature")
        for c in schema.loc[schema.kind.eq("category"), "feature"]:
            features[c] = features[c].fillna("__MISSING__").astype(str)
        return cls(features, meta, schema, pd.DataFrame(audits), regressor)


def calendar_bounds(dataset, options):
    if dataset.meta.empty:
        raise ValueError(
            "Нет моментов прогноза. Проверьте наличие помесячных оценок регрессора и выбранную схему тревоги"
        )
    last = (
        pd.Timestamp(options["test_end"]) if options["test_end"] else dataset.meta.outcome_at.max()
    )
    validation_end = (
        pd.Timestamp(options["validation_end"])
        if options["validation_end"]
        else last - pd.Timedelta(days=options["test_days"])
    )
    train_end = (
        pd.Timestamp(options["train_end"])
        if options["train_end"]
        else validation_end - pd.Timedelta(days=options["validation_days"])
    )
    if not dataset.meta.index.get_level_values("time").min() < train_end < validation_end < last:
        raise ValueError(
            "Недостаточен календарный период: задайте train_end, validation_end, test_end или уменьшите validation_days/test_days"
        )
    return dict(train_end=train_end, validation_end=validation_end, test_end=last)


def temporal_split(meta, bounds, options):
    time = meta.index.get_level_values("time")
    gap = pd.Timedelta(hours=options["embargo_hours"])
    masks = dict(
        train=pd.Series(time < bounds["train_end"] - gap, index=meta.index),
        validation=pd.Series(
            (time >= bounds["train_end"]) & (time < bounds["validation_end"] - gap),
            index=meta.index,
        ),
        test=pd.Series(
            (time >= bounds["validation_end"]) & (time < bounds["test_end"]), index=meta.index
        ),
    )
    # Test retains every candidate. Its cycles cannot contribute labels to tuning/training.
    test_cycles = set(meta.loc[masks["test"], "cohort"])
    masks["validation"] &= ~meta.cohort.isin(test_cycles)
    validation_cycles = set(meta.loc[masks["validation"], "cohort"])
    masks["train"] &= ~meta.cohort.isin(test_cycles | validation_cycles)
    # Deterministic reduction of training rows only; all boilers share these calendar ticks.
    bucket = pd.Timedelta(hours=options["train_step_hours"])
    tick = time.floor(bucket) != (time - pd.Timedelta(hours=options["landmark_hours"])).floor(
        bucket
    )
    keep = pd.Series(tick, index=meta.index)
    # Preserve at least one training landmark of every available cycle/unit.
    eligible = meta.loc[masks["train"]]
    firsts = eligible.groupby("cohort", sort=False).head(1).index
    keep.loc[firsts] = True
    masks["train"] &= keep
    return masks


def targets(meta, as_of, options):
    t = meta.index.get_level_values("time")
    elapsed = np.maximum(0.0, (pd.Timestamp(as_of) - t) / pd.Timedelta("1h"))
    out = meta.copy()
    out["duration_hours"] = np.minimum.reduce(
        [
            meta.duration_hours.to_numpy(float),
            np.asarray(elapsed),
            np.full(len(meta), options["horizon_hours"], dtype=float),
        ]
    )
    known = meta.outcome_at.le(as_of) & meta.label_known_at.le(as_of)
    kind = meta.outcome.copy()
    if "event_record" in meta:
        lookup = {}
        for record in meta.event_record.unique():
            event = json.loads(record)
            if not event:
                lookup[record] = (0, pd.NaT)
                continue
            name, available = event_type_at(event, as_of)
            available = pd.Timestamp(available)
            detected = pd.Timestamp(event.get("stop_detected_at"))
            if pd.notna(detected) and (pd.isna(available) or detected > available):
                available = detected
            lookup[record] = (
                1 if name == "Авария" else (2 if name in {"План", "Резерв"} else 0),
                available,
            )
        kind = meta.event_record.map(lambda r: lookup[r][0]).where(meta.physical_stop, 0)
        available = pd.to_datetime(meta.event_record.map(lambda r: lookup[r][1]))
        known = meta.outcome_at.le(as_of) & available.notna() & available.le(as_of)
    observed_event = known & meta.duration_hours.le(options["horizon_hours"])
    out["outcome"] = kind.where(observed_event, 0).astype(int)
    return out


def cohort_weights(meta):
    counts = meta.cohort.map(meta.cohort.value_counts())
    weight = 1 / counts.to_numpy(float)
    return weight * len(weight) / weight.sum() if len(weight) else weight
