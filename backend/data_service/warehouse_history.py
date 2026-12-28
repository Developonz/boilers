"""Compact historical transfers. Keep OPC step durations and the last raw sample."""

import logging
import math
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import UTC
from time import monotonic

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql

from data_service.opc_hourly import MIN_COVERAGE, STATUS_GOOD

log = logging.getLogger("uvicorn.error.warehouse")
HOUR = pd.Timedelta(hours=1)


def compact_query(measurements):
    # No joins, generated time grids or casts on remote WHERE columns. For
    # categorical signals retain the original transitions for local decoding.
    return sql.SQL("""
        SELECT code, bucket, min(t), max(t),
               sum(CASE WHEN valid THEN seconds * v ELSE 0 END),
               sum(CASE WHEN valid THEN seconds ELSE 0 END),
               max(CASE WHEN discrete OR following IS NULL THEN v END),
               max(CASE WHEN discrete OR following IS NULL THEN label END),
               bool_or(t=prior_time AND changed),
               sum(CASE WHEN following IS NULL THEN ordinal ELSE 0 END)::bigint
        FROM (
            SELECT w.*, CASE WHEN discrete THEN t ELSE h END AS bucket,
                   v > '-Infinity'::float8 AND v < 'Infinity'::float8 AS valid,
                   extract(epoch FROM (coalesce(following, h + interval '1 hour') - t))::float8 AS seconds
            FROM (
                SELECT b.*, lead(t) OVER seq AS following, lag(t) OVER seq AS prior_time,
                       row_number() OVER seq AS ordinal,
                       (v IS DISTINCT FROM lag(v) OVER seq OR
                        label IS DISTINCT FROM lag(label) OVER seq) AS changed
                FROM (
                    SELECT code, t, value::float8 AS v, label,
                           code::text = ANY(%s::text[]) AS discrete, date_trunc('hour',t) AS h
                    FROM ({}) AS src(code,t,value,label)
                ) b
                WINDOW seq AS (PARTITION BY code,h ORDER BY t)
            ) w
            WHERE NOT discrete OR prior_time IS NULL OR changed OR following IS NULL
        ) intervals GROUP BY code,bucket
    """).format(measurements)


def _utc(value, timezone):
    if value.tzinfo is None:
        return (
            pd.Timestamp(value).tz_localize(timezone).tz_convert("UTC").to_pydatetime()
        )
    return value.astimezone(UTC)


def _numeric(sensor_id, blocks, hours, seed):
    prior = None if seed is None or seed[1] is None else float(seed[1])
    for end in hours:
        start = end - HOUR
        block = blocks.get(start)
        if block is None:
            integral, coverage, prefix = 0.0, 0.0, 3600.0
        else:
            first, integral, coverage, last = block
            prefix = (first - start).total_seconds()
        if prior is not None and math.isfinite(prior):
            integral += prior * prefix
            coverage += prefix
        if block is not None:
            prior = last
        if coverage >= MIN_COVERAGE * 3600:
            yield sensor_id, end, float(np.float32(integral / coverage)), None


def compact_history(source, scope, tasks, settings, stop):
    """One scan per compatible set of boiler gaps. Never borrow another boiler's evidence."""
    _, begin, end, _ = tasks[0].window
    sensors = {k: s for task in tasks for k, s in task.missing.items()}
    if len(sensors) != sum(len(t.missing) for t in tasks):
        raise ValueError("Повторяющийся OPC в пакете пропусков")
    if not sensors:
        return {t.boiler: [] for t in tasks}
    cache = {
        key: value
        for t in tasks
        for key, value in settings.gap_seeds.get(t.boiler, {}).items()
    }
    before = begin - min(3, settings.carry_hours) * HOUR
    if all((scope, k) in cache and cache[scope, k][0] == begin for k in sensors):
        before = begin
    discrete = [
        code for code, sensor in sensors.items() if sensor["signal_type"] != "numeric"
    ]
    labels = source.channel_labels(discrete, scope) if discrete else {}
    params = (
        discrete,
        *source.code_params(list(sensors), scope if source.scoped else None),
        STATUS_GOOD,
        before.to_pydatetime(),
        end.to_pydatetime(),
    )
    started = monotonic()
    previous, latest = {}, {}
    conflicts = {}
    observed = defaultdict(set)
    blocks = defaultdict(dict)
    transitions = defaultdict(list)
    raw = received = 0
    log.info(
        "КХД: пропуски, источник %s, котлы %s, %s — %s, %d каналов, компактное чтение",
        scope,
        [t.boiler for t in tasks],
        begin + HOUR,
        end,
        len(sensors),
    )
    with (
        source.connection.transaction(),
        source.connection.cursor(name="khd_history") as cursor,
    ):
        cursor.itersize = 10000
        cursor.execute(compact_query(source.measurements), params)
        for (
            code,
            bucket,
            first,
            last,
            area,
            duration,
            value,
            label,
            conflict,
            total,
        ) in cursor:
            if stop.is_set():
                return {}
            code = str(code)
            raw += total
            received += 1
            if conflict:
                conflicts.setdefault(code, bucket)
                continue
            sensor = sensors[code]
            stamp = _utc(last, settings.timezone)
            sample = (stamp, value, source.decode(labels.get(code), value, label))
            if stamp < begin:
                if code not in previous or stamp > previous[code][0]:
                    previous[code] = sample
                continue
            if code not in latest or stamp > latest[code][0]:
                latest[code] = sample
            hour = stamp.replace(minute=0, second=0, microsecond=0)
            observed[code].add(hour + HOUR)
            if sensor["signal_type"] == "numeric":
                blocks[code][hour] = (
                    _utc(first, settings.timezone),
                    area,
                    duration,
                    value,
                )
            else:
                transitions[code].append(sample)

    fetched = monotonic()
    log.info(
        "КХД: пропуски, источник %s, исходных строк %d, передано %d за %.1f с",
        scope,
        raw,
        received,
        fetched - started,
    )
    if conflicts:
        log.warning(
            "КХД: пропуски, источник %s, конфликт значений за один момент, "
            "пропущено каналов %d, первые OPC и время %s",
            scope,
            len(conflicts),
            list(conflicts.items())[:5],
        )
    active = {t.boiler: set(t.active) for t in tasks}
    for code, times in observed.items():
        if code not in conflicts:
            active[sensors[code]["boiler_id"]].update(times)
    eligible = {
        code
        for code, sensor in sensors.items()
        if code not in conflicts and active[sensor["boiler_id"]]
    }
    # Missing samples exactly at the boundary require the last good historical
    # reading. A full first-hour sample needs no expensive backward query.
    needs = []
    for code in eligible:
        if code in previous:
            continue
        if code in blocks and begin in blocks[code] and blocks[code][begin][0] == begin:
            continue
        if code in transitions and min(s[0] for s in transitions[code]) == begin:
            continue
        needs.append(code)
    source.seed_cache = cache
    try:
        source.complete_seeds(needs, scope, before, begin, previous)
    except psycopg.errors.QueryCanceled as exc:
        # Shrinking the forward interval cannot speed up the backward lookup.
        raise ValueError(f"КХД: таймаут поиска начальных значений до {before}") from exc
    seeded = monotonic()
    hours = pd.date_range(begin + HOUR, end, freq="h")
    edges = np.arange(len(hours) + 1) * 3600
    stamps = hours.to_pydatetime()
    output = {}
    for task in tasks:
        evidence = active[task.boiler]
        rows = []
        for code, sensor in task.missing.items():
            if stop.is_set():
                return {}
            if code not in eligible:
                continue
            seed = previous.get(code)
            if sensor["signal_type"] == "numeric":
                values = _numeric(sensor["id"], blocks[code], stamps, seed)
            else:
                samples = sorted(transitions[code], key=lambda r: r[0])
                if seed:
                    samples.insert(0, (_utc(seed[0], settings.timezone), *seed[1:]))
                if not samples:
                    continue
                values = source._hourly(
                    code, sensor, samples, hours, edges, begin, settings
                )
            rows.extend(
                r for r in values if r[1] in evidence and r[:2] not in task.existing
            )
        output[task.boiler] = rows
        settings.gap_seeds[task.boiler] = {
            (scope, k): (end, latest.get(k, previous.get(k)))
            for k in task.missing
            if k in eligible
        }
    log.info(
        "КХД: пропуски, источник %s, начальные значения %.1f с, расчёт %.1f с",
        scope,
        seeded - fetched,
        monotonic() - seeded,
    )
    return output


def read_history(source, scope, tasks, settings, stop):
    """Back off on a cancelled scan without replaying an entire week per boiler."""
    first, begin, end, limit = tasks[0].window
    present = Counter(at for task in tasks for _, at in task.existing)
    channels = sum(len(t.missing) for t in tasks)
    gaps = [
        at
        for at in pd.date_range(begin + HOUR, end, freq="h")
        if present[at] < channels
    ]
    if not gaps or stop.is_set():
        return {t.boiler: [] for t in tasks}
    begin, end = gaps[0] - HOUR, gaps[-1]
    tasks = [replace(t, window=(first, begin, end, limit)) for t in tasks]
    try:
        return compact_history(source, scope, tasks, settings, stop)
    except psycopg.errors.QueryCanceled:
        if end - begin <= HOUR or stop.is_set():
            raise
        middle = begin + ((end - begin) // (2 * HOUR)) * HOUR
        log.warning(
            "КХД: таймаут пропусков %s — %s, делю интервал в %s", begin, end, middle
        )
        results = {t.boiler: [] for t in tasks}
        for left, right in ((begin, middle), (middle, end)):
            section = [replace(t, window=(first, left, right, limit)) for t in tasks]
            for boiler, rows in read_history(
                source, scope, section, settings, stop
            ).items():
                results[boiler].extend(rows)
            if stop.is_set():
                return {}
        return results
