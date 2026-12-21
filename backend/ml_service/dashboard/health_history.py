"""Write an hourly projection of model output and restore it from PostgreSQL."""

import pandas as pd

from ml_service.regression.operating_policy import assessment_paused
from shared.telemetry.postgres_source import PostgresTelemetry


def _fields(data, names):
    return {name: data[name] for name in names if name in data}


def save_hour(store, snapshot, model_key, input_key, source):
    calculation = snapshot.get("storage", {}).get("calculationId")
    if calculation is None:
        return False
    details = {}
    for parameter in snapshot.get("parameters", {}).values():
        observations = parameter.get("observations") or []
        if not observations:
            continue
        model = parameter.get("model") or {}
        observation_id = observations[0]["observation_id"]
        details.setdefault(observation_id, dict(
            observation_id=observation_id,
            channel_name=parameter["column"],
            expected=model.get("expected"),
            norm_low=model.get("low"),
            norm_high=model.get("high"),
            contribution=model.get("contributionPct"),
            display={
                **_fields(parameter, ("riskLevel", "trendDirection", "frozenHours",
                                      "currentLabel", "usualState", "usualStateSource",
                                      "stateCheck", "unusual", "count")),
                **_fields(model, ("role", "notEvaluatedReason", "mainInAlarm")),
            },
        ))
    risk = snapshot.get("classifier") or {}
    overview = snapshot["overview"]
    meta = {
        "state": snapshot.get("_telemetry_state", {}),
        "prefix": snapshot["summary"].get("equipment"),
        "overview": _fields(overview, ("firstUpdate", "observationHours", "columns", "model",
                                       "steamOutputTph", "steamLoadSources")),
        "unit": _fields(snapshot["unit"], ("outputMw", "loadPct", "efficiencyPct",
                                          "boilerGrossEfficiencyPct")),
        "missing": snapshot["summary"].get("missing", []),
        "alerts": [alert for alert in snapshot["alerts"] if alert.get("kind") == "model"],
        "risk_revision": snapshot.get("_risk_revision"),
        "risk_status": _fields(risk, ("status", "kind", "reason", "message", "asOf", "horizonHours")),
    }
    series = snapshot["summary"].get("healthSeries", ())
    if series:
        end = pd.Timestamp(overview["asOf"])
        start = max(pd.Timestamp(series[0]["time"]), end - pd.Timedelta(hours=167))
        values = {pd.Timestamp(point["time"]): point["value"] for point in series}
        meta["health_preview"] = [values.get(t) for t in pd.date_range(start, end, freq="h")]
    if "model" in meta["overview"]:
        meta["overview"]["model"] = _fields(meta["overview"]["model"], (
            "title", "view", "trainedUntil", "smoothHours", "persistHours", "levelThresholds"
        ))
    store.save_dashboard_hour(calculation, model_key, input_key, source, meta,
                              risk.get("_calculation_id"), list(details.values()))
    return True


def local_time(store, value):
    """DB timestamps are UTC-aware. Existing API dates are local source hours."""
    return pd.Timestamp(value).tz_convert(store.settings.timezone).tz_localize(None)


def saved_health(store, scope, at, settings, source=None):
    options = {"source": source.version()} if isinstance(source, PostgresTelemetry) else {}
    return {
        local_time(store, row["timestamp"]): row["health_coefficient"]
        for row in store.hourly_health(scope, at, 168, settings, **options)
    }


def paused_health_hours(repairs, boiler, hours):
    return {
        hour for hour, state in repairs.lookup_many(boiler.tpp, boiler.unit, hours).items()
        if assessment_paused(state)
    }


def chart_points(hours, scores, paused):
    return [
        {"time": at.isoformat(), "value": scores.get(at) if at not in paused else None}
        for at in hours
    ]


def health_points(store, scope, at, data_range, settings, value, *, preview=(), paused=None,
                  source=None, with_pending=False):
    from datetime import timedelta

    start = max(pd.Timestamp(data_range["start"]), at - timedelta(hours=167))
    hours = pd.date_range(start, at, freq="h")
    paused = paused or set()
    scores = saved_health(store, scope, at, settings, source)
    scores[at] = value
    if preview:
        preview_start = at - timedelta(hours=len(preview)-1)
        for t, score in zip(pd.date_range(preview_start, at, freq="h"), preview):
            if t >= start and t not in scores and score is not None and t not in paused:
                scores[t] = score
    points = chart_points(hours, scores, paused)
    if not with_pending:
        return points
    selectable = pd.Timestamp(data_range.get("minAsOf", start))
    pending = missing_health_hours(hours[hours >= selectable], scores, paused, source)
    return points, bool(pending)


def missing_health_hours(hours, saved, paused, source=None):
    missing = set(hours) - saved.keys() - paused
    if missing and source is not None:
        missing.intersection_update(source.hours(min(missing), max(missing)))
    return sorted(missing)


def calculate_health_series(service, hours, saved, paused, pending):
    """Rebuild chart gaps in model windows, without an inference for each hour."""
    from ml_service.regression.types import HistoricalModelUnavailable

    scores = saved.copy()
    allowed = set(pending)
    while pending:
        end = pending[-1]
        try:
            evaluation = service.evaluate(end)
        except HistoricalModelUnavailable:
            lower = end.to_period("M").start_time
        else:
            if evaluation.health.empty:
                pending.pop()
                continue
            lower = max(hours[0], evaluation.health.index[0])
            if evaluation.health_window_start is not None:
                lower = max(lower, evaluation.health_window_start)
            for hour, value in evaluation.health.loc[lower:end].items():
                if hour in allowed and hour not in scores and pd.notna(value):
                    scores[hour] = int(round(value))
        pending = [hour for hour in pending if hour < min(lower, end)]
    return chart_points(hours, scores, paused)
