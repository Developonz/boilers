"""Sensor inspection and on-demand recovery of historical forecasts."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
from fastapi import HTTPException

from ml_service.regression.operating_policy import assessment_paused
from ml_service.regression.telemetry import read_hourly
from ml_service.regression.types import DataUnavailable
from shared.telemetry.access import read_json
from shared.telemetry.fingerprints import frame_identity
from shared.telemetry.mechanism_states import state_value

from .health_history import local_time
from .http import json_response, service_call
from .parameters import parameter_timeline
from .settings import TIME_COLUMN
from .signals import TREND_ARROW, TREND_LABEL, calculate_statistics, fnum
from .snapshot_cache import DashboardSnapshotCache


def sensor_detail_row(row, column, point):
    return dict(
        observation_id=row["observation_id"],
        channel_name=column,
        expected=point.get("expected"),
        norm_low=point.get("low"),
        norm_high=point.get("high"),
        display={},
    )


def display_window(boiler, payload):
    at = pd.Timestamp(payload["overview"]["asOf"])
    width = boiler.service.window_h
    start = at - pd.Timedelta(hours=width - 1)
    earliest = (payload["overview"].get("dataRange") or {}).get("start")
    if earliest:
        start = max(start, pd.Timestamp(earliest))
    return pd.date_range(start, at, freq="h", name=TIME_COLUMN)


def telemetry_window(boiler, payload, columns, *, hours=None):
    """Read only the requested fields and hours from the source."""
    if hours is None:
        hours = display_window(boiler, payload)
    if hours.empty:
        return pd.DataFrame(index=hours, columns=columns)
    start, at = hours[0], hours[-1]
    numeric = [
        p["column"]
        for p in payload["parameters"].values()
        if p["type"] == "numeric" and p["column"] in columns
    ]
    frame, _, _ = read_hourly(boiler.service.hourly_path, numeric, columns, start, at)
    if set(columns) - set(frame.columns):
        # A composed load can be available only after applying the boiler's load recipe.
        try:
            _, folder = DashboardSnapshotCache.selected_model(boiler.service, at)
            config = read_json(folder / "config.json")
        except (OSError, ValueError, RuntimeError):
            config = {}
        definition = config.get("load_definition") or {}
        display = {common: raw for raw, common in config.get("input_aliases", {}).items()}
        run_col = display.get(config.get("run_col"), config.get("run_col"))
        if run_col in set(columns) - set(frame.columns) and definition.get("raw_sources"):
            from types import SimpleNamespace

            from shared.telemetry.steam_load import add_model_load

            source_columns = [*columns, *definition["raw_sources"]]
            frame, _, _ = read_hourly(boiler.service.hourly_path, numeric, source_columns, start, at)
            frame = add_model_load(frame, SimpleNamespace(cfg=config, run_col=run_col))
    return frame.reindex(index=hours, columns=columns)


def window_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records = df.reset_index().to_dict(orient="records")
    for record in records:
        for key, value in record.items():
            if value is None or (not isinstance(value, str) and pd.isna(value)):
                record[key] = None
            elif isinstance(value, pd.Timestamp):
                record[key] = value.isoformat()
    return records


def render_data(boiler, payload, columns, limit, offset):
    available = [p["column"] for p in payload["parameters"].values()]
    if columns:
        selected = list(dict.fromkeys(c.strip() for c in columns.split(",") if c.strip()))
        unknown = set(selected) - set(available)
        if unknown:
            raise HTTPException(422, "Неизвестные параметры: " + ", ".join(sorted(unknown)))
        available = selected
    hours = display_window(boiler, payload)
    page = hours[offset : offset + limit]
    df = telemetry_window(boiler, payload, available, hours=page)
    return json_response(
        {
            "data": window_records(df),
            "total": len(hours),
            "limit": limit,
            "offset": offset,
        }
    )


class ParameterDetails:
    def __init__(self, runtime):
        self.runtime = runtime

    def render_parameter(self, boiler, payload, param_name, *, defer_inference=False):
        param = payload["parameters"].get(param_name) or next(
            (p for p in payload["parameters"].values() if p["column"] == param_name), None
        )
        if param is None:
            raise HTTPException(404, "Параметр не найден")
        moment = pd.Timestamp(payload["overview"]["asOf"])
        col = param["column"]
        frame = telemetry_window(boiler, payload, [col])
        values = frame[col]

        def finish(detail, timeline):
            return dict(
                {k: v for k, v in param.items() if not k.startswith("_")},
                **detail,
                timeline=timeline,
                windowHours=len(values),
                asOf=moment.isoformat(),
            )

        categorical = param["type"] == "categorical"
        if categorical:
            states = [state_value(v) for v in values]
            distribution = pd.Series([v if v is not None else "нет данных" for v in states])
            current = states[-1] if states else None
            detail = dict(
                current=current, currentLabel=current, distribution=distribution.value_counts().to_dict()
            )
            usual = param.get("usualState")
            detail["unusual"] = bool(current is not None and usual is not None and current != usual)
            timeline = [dict(time=t.isoformat(), value=v) for t, v in zip(values.index, states)]
            return finish(detail, timeline)

        detail = calculate_statistics(values)
        direction = detail.pop("trend")
        detail.update(
            trend=TREND_ARROW[direction], trendDirection=direction, trendLabel=TREND_LABEL[direction]
        )

        def finish_numeric(timeline):
            latest = next((p for p in reversed(timeline) if p["time"] == moment.isoformat()), {})
            if param.get("model"):
                fact, expected = latest.get("value"), latest.get("expected")
                detail["model"] = dict(
                    param["model"],
                    fact=fact,
                    expected=expected,
                    low=latest.get("low"),
                    high=latest.get("high"),
                    deviation=fnum(fact - expected) if fact is not None and expected is not None else None,
                )
            return finish(detail, timeline)

        timeline = self.sensor_graph(boiler, payload, param, values, moment, deferred=defer_inference)
        if not callable(timeline):
            return finish_numeric(timeline)

        def calculate():
            with self.runtime.inference_resident(boiler):
                return finish_numeric(timeline())

        identity = payload.get("storage", {}).get("calculationId")
        return self.runtime.calculations.queue.request(
            ("sensor-history", *boiler.key, moment.isoformat(), col, identity),
            boiler.key,
            calculate,
            foreground=False,
            keep=False,
            priority=True,
            visible=True,
        )

    def sensor_graph(self, boiler, payload, parameter, values, at, *, deferred=False):
        """Read one sensor's points. Reuse or recover missing legacy forecasts on demand."""
        col = parameter["column"]
        calculation = payload.get("_hourly_calculation")
        existing = payload.get("_timelines", {}).get(col)
        if existing:
            return existing

        def with_values(model_points):
            return [
                {
                    **{
                        k: v
                        for k, v in model_points.get(moment.isoformat(), {}).items()
                        if k in ("expected", "low", "high", "error")
                    },
                    "time": moment.isoformat(),
                    "value": fnum(value),
                }
                for moment, value in values.items()
            ]

        if calculation is None or parameter.get("_sensor_ref") is None:
            repair = self.runtime.presenter.repairs.lookup(boiler.tpp, boiler.unit, at)
            if assessment_paused(repair) or not (parameter.get("model") or {}).get("evaluated"):
                return with_values({})

            def recover_unstored():
                ev = service_call(boiler.service.evaluate, at)
                model_points = {p["time"]: p for p in parameter_timeline(ev, col)} if col in ev.window else {}
                return with_values(model_points)

            return recover_unstored if deferred else recover_unstored()

        rows = self.runtime.presenter.store.sensor_hourly_history(
            calculation, parameter["_sensor_ref"], at, boiler.service.window_h
        )
        model_points = {}
        recover = []
        for row in rows:
            moment = local_time(self.runtime.presenter.store, row["timestamp"])
            model_points[moment.isoformat()] = dict(
                expected=fnum(row["expected"]),
                low=fnum(row["norm_low"]),
                high=fnum(row["norm_high"]),
                error=fnum(row["sensor_deviation"], 3),
            )
            if row["channel_name"] is None and row["sensor_deviation"] is not None:
                recover.append((moment, row))
        details = []
        remaining = {}
        if recover:
            archived = self.runtime.presenter.store.archived_sensor_hours(
                [(row["calculation_id"], moment) for moment, row in recover], col
            )
            for moment, row in recover:
                old = archived.get(row["calculation_id"])
                if old and old.get("expected") is not None:
                    details.append(sensor_detail_row(row, col, old))
                    model_points[moment.isoformat()].update(
                        {k: old[k] for k in ("expected", "low", "high") if k in old}
                    )
                else:
                    remaining.setdefault(row["artifact_hash"], []).append((moment, row))

        def recover_forecasts():
            for artifact, candidates in remaining.items():
                last = max(moment for moment, _ in candidates)
                if assessment_paused(self.runtime.presenter.repairs.lookup(boiler.tpp, boiler.unit, last)):
                    continue
                try:
                    ev = boiler.service.evaluate(last)
                except DataUnavailable:
                    continue
                if getattr(ev.lm, "artifact_key", None) == artifact and col in ev.window:
                    points = {p["time"]: p for p in parameter_timeline(ev, col)}
                    for moment, row in candidates:
                        point = points.get(moment.isoformat(), {})
                        history_start = (
                            moment - pd.Timedelta(hours=boiler.service.history_h - 1)
                            if boiler.service.history_h is not None
                            else None
                        )
                        inputs = ev.hist.loc[history_start:moment]
                        if (
                            point.get("expected") is not None
                            and frame_identity(inputs, moment) == row["input_hash"]
                            and point.get("error") == fnum(row["sensor_deviation"], 3)
                        ):
                            details.append(sensor_detail_row(row, col, point))
                            model_points[moment.isoformat()].update(
                                {k: point[k] for k in ("expected", "low", "high") if k in point}
                            )
            if details:
                self.runtime.presenter.store.save_sensor_history(details)
            return with_values(model_points)

        return recover_forecasts if deferred and remaining else recover_forecasts()
