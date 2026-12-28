"""Synchronize closed OPC hours from the PostgreSQL warehouse."""

import argparse
import logging
import os
import sqlite3
import threading
from bisect import bisect_right
from contextlib import closing, contextmanager
from copy import copy
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from itertools import chain, groupby, islice
from operator import itemgetter
from time import monotonic
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql
from shared.storage.database import PostgresStore
from shared.storage.keys import lock_number
from shared.telemetry.importer import publish_telemetry_revision
from shared.telemetry.repair_states import _unit

from data_service.opc_hourly import STATUS_GOOD, hourly_values
from data_service.warehouse_history import read_history

logger = logging.getLogger("uvicorn.error.warehouse")
HOUR = pd.Timedelta(hours=1)


def _enabled(key, default="false") -> bool:
    flag = os.getenv(key, default).strip().lower()
    if flag in {"true", "1"}:
        return True
    if flag in {"false", "0", ""}:
        return False
    raise ValueError(f"{key}: true или false")


def warehouse_enabled() -> bool:
    return _enabled("KHD_ENABLED")


def utc_hour(value, timezone):
    at = pd.Timestamp(value)
    if at.tz is None:
        at = at.tz_localize(timezone)
    return at.tz_convert("UTC").floor("h")


def column_names(connection, relation):
    cursor = connection.execute(sql.SQL("SELECT * FROM {} LIMIT 0").format(relation))
    return {col.name.replace("_", "").casefold(): col.name for col in cursor.description}


def column(names, *aliases, optional=False):
    for alias in aliases:
        if name := names.get(alias.replace("_", "").casefold()):
            return sql.Identifier(name)
    if optional:
        return None
    raise ValueError(f"В таблице КХД отсутствует колонка {aliases[0]}")


@dataclass(frozen=True)
class WarehouseSettings:
    connection: dict = field(repr=False)
    schema: str
    timezone: str
    station: str | None
    start: pd.Timestamp | None
    lag: int
    overlap: int
    batch_hours: int
    batches: int
    carry_hours: int
    discrete_table: str
    bulk_hours: int = 168
    repair_gaps: bool = False
    group_read: bool = False
    gap_from: pd.Timestamp | None = None
    gap_seeds: dict = field(default_factory=dict, repr=False, compare=False)
    seed_cache: dict = field(default_factory=dict, repr=False, compare=False)
    group_pause: dict = field(default_factory=dict, repr=False, compare=False)

    compact_gaps: bool = False
    gap_hours: int | None = None

    @property
    def repair_hours(self):
        if self.compact_gaps:
            return min(self.gap_hours or self.batch_hours, self.bulk_hours)
        return self.batch_hours

    @classmethod
    def from_env(cls, dashboard_timezone):
        def bounded(key, default, minimum, maximum):
            value = int(os.getenv("KHD_" + key, str(default)))
            if not minimum <= value <= maximum:
                raise ValueError(f"KHD_{key}: допустимый диапазон {minimum}–{maximum}")
            return value

        timezone = os.getenv("KHD_TIMEZONE", dashboard_timezone)
        ZoneInfo(timezone)
        start = os.getenv("KHD_START_AT", "").strip()
        gap_from = os.getenv("KHD_GAP_REPAIR_FROM", "").strip()
        if gap_from:
            gap_from = pd.Timestamp(gap_from)
            if pd.isna(gap_from) or gap_from != gap_from.floor("h"):
                raise ValueError("KHD_GAP_REPAIR_FROM должен задавать целый час")
            gap_from = utc_hour(gap_from, dashboard_timezone)
        host, user = os.getenv("KHD_HOST"), os.getenv("KHD_USER")
        if not host or not user:
            raise ValueError("При KHD_ENABLED=true укажите KHD_HOST и KHD_USER")
        overlap = bounded("LOOKBACK_HOURS", 2, 0, 168)
        batch_hours = bounded("BATCH_HOURS", 24, 1, 168)
        batches = bounded("BATCHES_PER_RUN", 7, 1, 100)
        if overlap >= batch_hours * batches:
            raise ValueError("KHD_LOOKBACK_HOURS должен быть меньше KHD_BATCH_HOURS × KHD_BATCHES_PER_RUN")
        return cls(
            connection={
                "host": host, "port": bounded("PORT", 5432, 1, 65535),
                "user": user, "password": os.getenv("KHD_PASSWORD", ""),
                "dbname": os.getenv("KHD_DB", "dw"), "sslmode": os.getenv("KHD_SSLMODE", "prefer"),
                "connect_timeout": 10, "application_name": "data-prepare-toir",
                "options": ("-c default_transaction_read_only=on "
                            f"-c statement_timeout={bounded('STATEMENT_TIMEOUT_SECONDS', 300, 10, 3600) * 1000}"),
            },
            schema=os.getenv("KHD_SCHEMA", "dw_gen"), timezone=timezone,
            station=os.getenv("KHD_STATION_ID") or None,
            start=utc_hour(start, dashboard_timezone) if start else None,
            lag=bounded("LAG_MINUTES", 10, 0, 59),
            overlap=overlap, batch_hours=batch_hours, batches=batches,
            carry_hours=bounded("MAX_CARRY_HOURS", 24, 1, 720),
            bulk_hours=bounded("BULK_HOURS", 168, 1, 168),
            group_read=_enabled("KHD_GROUP_READ_ENABLED", "true"),
            repair_gaps=_enabled("KHD_GAP_REPAIR_ENABLED"),
            compact_gaps=_enabled("KHD_GAP_COMPACT", "true"),
            gap_hours=bounded("GAP_BATCH_HOURS", batch_hours, 1, 168),
            gap_from=gap_from or None,
            discrete_table=os.getenv("KHD_DISCRETE_TABLE", "").strip(),
        )

    def through(self, now):
        return utc_hour(now - pd.Timedelta(minutes=self.lag), self.timezone)


def source_system_id(boiler):
    if boiler not in range(1, 9):
        raise ValueError("Для КХД нужен номер котла от 1 до 8")
    first = 1 + 2 * ((boiler - 1) // 2)
    key = f"KHD_SOURCE_SYSTEM_ID_{first}_{first + 1}"
    source_id = os.getenv(key, "").strip()
    if not source_id:
        raise ValueError(f"Для КА-{boiler} заполните {key} в .env")
    return source_id


def sensor_source(sensors):
    units = {_unit(sensor["boiler_name"]) for sensor in sensors}
    if len(units) != 1 or None in units:
        raise ValueError("Для запроса к КХД нужен один известный котёл")
    return source_system_id(int(units.pop().split("-")[1]))


def local_order(readings, limit=100_000):
    """Sort small windows in memory and spool larger ones to a private temporary DB."""
    readings = iter(readings)
    chunk = list(islice(readings, limit))
    if len(chunk) < limit:
        chunk.sort(key=itemgetter(0, 1))
        yield from chunk
        return
    with closing(sqlite3.connect("")) as db:
        db.execute("PRAGMA temp_store=FILE")
        db.execute("CREATE TABLE samples(code TEXT, at TEXT, value TEXT, label TEXT)")
        db.executemany("INSERT INTO samples VALUES (?,?,?,?)", (
            (code, (at.astimezone(UTC) if at.tzinfo else at).isoformat(),
             None if value is None else str(value), label)
            for code, at, value, label in chain(chunk, readings)
        ))
        chunk.clear()
        for code, at, value, label in db.execute("SELECT * FROM samples ORDER BY code, at"):
            yield code, datetime.fromisoformat(at), value, label


def state_key(value):
    """Normalize integer codes from PostgreSQL numbers and text such as '1.0'."""
    if isinstance(value, str):
        value = value.strip()
        try:
            number = Decimal(value)
        except InvalidOperation:
            return value
        if number.is_finite():
            return number
    return value


class OpcWarehouse:
    def __init__(self, connection, settings):
        self.connection = connection
        connection.execute("SELECT set_config('TimeZone', %s, false)", (settings.timezone,))
        items = sql.Identifier(settings.schema, "item_opc")
        values = sql.Identifier(settings.schema, "value_opc")
        item_columns, value_columns = column_names(connection, items), column_names(connection, values)
        item_code = column(item_columns, "kod_itemopc")
        item_name = column(item_columns, "name", "item_name", optional=True)
        value_code = column(value_columns, "kod_itemopc")
        at = column(value_columns, "time_value", "timestamp")
        status = column(value_columns, "curr_status")
        value = column(value_columns, "curr_value")
        text_column = column(value_columns, "curr_text", "value_text", "txt", optional=True)
        text = sql.SQL("v.{}::text").format(text_column) if text_column else sql.SQL("NULL::text")
        item_source = column(item_columns, "source_system_id", optional=True)
        value_source = column(value_columns, "source_system_id", optional=True)
        if bool(item_source) != bool(value_source):
            missing = "value_opc" if item_source else "item_opc"
            raise ValueError(f"КХД: в {missing} нет source_system_id, нельзя безопасно связать OPC-коды")
        self.scoped = item_source is not None
        item_filter = value_filter = sql.SQL("")
        if self.scoped:
            item_filter = sql.SQL("{}=%s AND ").format(item_source)
            value_filter = sql.SQL("v.{}=%s AND ").format(value_source)
        self.use_dictionary = bool(settings.discrete_table)
        if not self.use_dictionary:
            logger.warning("КХД: KHD_DISCRETE_TABLE не задан, используются только подписи value_opc")
        self.discrete_codes = {}
        self.labels = {}
        self.unmapped = set()
        self.carry = {}
        discrete = sql.SQL("NULL")
        if self.use_dictionary:
            dictionary = sql.Identifier(settings.schema, settings.discrete_table)
            names = column_names(connection, dictionary)
            discrete = column(item_columns, "kod_diskret")
            self.dictionary = sql.SQL("SELECT {}, {}, {}::text FROM {} WHERE {}=%s").format(
                column(names, "kod_diskret"), column(names, "status_val"), column(names, "description"),
                dictionary, column(names, "source_system_id"))
        name = sql.SQL("{}::text").format(item_name) if item_name else sql.SQL("NULL::text")
        self.codes = sql.SQL("SELECT {}::text,{},{} FROM {} WHERE {}{}::text=ANY(%s)").format(
            item_code, name, discrete, items, item_filter, item_code)
        # String arrays use PostgreSQL's inferred element type, keeping the indexed column bare.
        where = sql.SQL("""
            FROM {} v WHERE {}v.{}=ANY(%s) AND v.{}=%s AND v.{} >= %s AND v.{} < %s
        """).format(values, value_filter, value_code, status, at, at)
        self.probe = sql.SQL("SELECT v.{} ").format(at) + where + sql.SQL(" LIMIT 1")
        self.last_available = sql.SQL("SELECT max(v.{}) ").format(at) + where
        self.measurements = sql.SQL("SELECT v.{}, v.{}, v.{}, {} ").format(value_code, at, value, text) + where
        self.audit = sql.SQL("""
            SELECT v.{}, v.{}, v.{}, {}, v.{} FROM {} v
            WHERE {}v.{}=ANY(%s) AND v.{} >= %s AND v.{} < %s
        """).format(value_code, at, value, text, status, values, value_filter, value_code, at, at)
        self.seed_cache = getattr(settings, "seed_cache", {})
        self.last_before = sql.SQL("""
            SELECT DISTINCT ON (v.{0}) v.{0}, v.{1}, v.{2}, {3}
            FROM {4} v WHERE {5}v.{0}=ANY(%s) AND v.{6}=%s AND v.{1}<%s
            ORDER BY v.{0}, v.{1} DESC
        """).format(value_code, at, value, text, values, value_filter, status)
        self.read_window = 3 * HOUR

    def _labels(self, source_id):
        if not self.use_dictionary:
            return {}
        if source_id not in self.labels:
            labels = {}
            for code, state, label in self.connection.execute(self.dictionary, (source_id,)):
                if code is None or state is None or not label or not label.strip():
                    continue
                key = (state_key(code), state_key(state))
                label = label.strip()
                if key in labels and labels[key] != label:
                    raise ValueError(f"КХД: источник {source_id}, конфликт подписей для {key}")
                labels[key] = label
            if not labels:
                raise ValueError(f"КХД: для source_system_id={source_id} нет подписей дискретных состояний")
            logger.info("КХД: источник %s, загружено подписей состояний %s", source_id, len(labels))
            self.labels[source_id] = labels
        return self.labels[source_id]

    def code_params(self, codes, source_id):
        if self.scoped:
            if not source_id:
                raise ValueError("КХД: не указан source_system_id")
            return source_id, codes
        return (codes,)

    def inventory(self, codes, source_id=None):
        rows = self.connection.execute(self.codes, self.code_params(codes, source_id)).fetchall()
        matched = {}
        duplicates = set()
        for code, name, discrete in rows:
            self.discrete_codes[source_id, code] = state_key(discrete)
            if code in matched:
                duplicates.add(code)
            matched[code] = name
        if duplicates:
            scope = f"source_system_id={source_id}" if self.scoped else "без source_system_id"
            raise ValueError(
                f"КХД: item_opc ({scope}), повторяются {len(duplicates)} OPC-кодов. "
                f"Первые коды: {sorted(duplicates)[:10]}"
            )
        return matched

    def latest_hour(self, codes, through, source_id=None, *, since=None):
        params = (*self.code_params(codes, source_id), STATUS_GOOD)
        row = self.connection.execute(
            self.probe, (*params, through.to_pydatetime(), (through + HOUR).to_pydatetime()),
        ).fetchone()
        if row:
            return row[0]
        if since is None or since >= through:
            return None
        # Late feed. Never search older than the earliest outstanding checkpoint.
        recent = max(since, through - 24 * HOUR)
        for left, right in ((recent, through), (since, recent)):
            if left < right:
                row = self.connection.execute(
                    self.last_available, (*params, left.to_pydatetime(), right.to_pydatetime()),
                ).fetchone()
                if row and row[0] is not None:
                    return row[0]
        return None

    def channel_labels(self, codes, source_id):
        if not self.use_dictionary:
            return {}
        scope = source_id if self.scoped else None
        by_type = {}
        for (kind, state), label in self._labels(source_id).items():
            by_type.setdefault(kind, {})[state] = label
        return {code: by_type[kind] for code in codes
                if (kind := self.discrete_codes.get((scope, code))) in by_type}

    def _read(self, query, codes, source_id, start, end):
        labels = self.channel_labels(codes, source_id)
        scope = source_id if self.scoped else None
        params = (*self.code_params(list(codes), scope), STATUS_GOOD, start.to_pydatetime(), end.to_pydatetime())
        started = monotonic()
        count = 0
        with self.connection.transaction(), self.connection.cursor(name="khd_opc_values") as cursor:
            cursor.itersize = 10000
            cursor.execute(query, params)
            for count, (code, at, value, text) in enumerate(cursor, 1):
                if count == 1:
                    logger.info("КХД: первая порция получена через %.1f с", monotonic() - started)
                elif count % 1_000_000 == 0:
                    logger.info("КХД: прочитано %d строк за %.1f с", count, monotonic() - started)
                code = str(code)
                text = self.decode(labels.get(code), value, text)
                yield code, at, value, text
        logger.info("КХД: источник %s, получено строк %d за %.1f с", source_id, count, monotonic() - started)

    @staticmethod
    def decode(states, value, text):
        if text is not None:
            text = text.strip() or None
        if states:
            state = value if value is not None else text
            return states.get(state_key(state), text)
        return text

    def _previous(self, start, end, codes, source_id):
        newest = {}
        for code, at, value, text in self._read(self.measurements, codes, source_id, start, end):
            if code not in newest or at > newest[code][0]:
                newest[code] = (at, value, text)
        return newest

    def complete_seeds(self, codes, scope, before, start, previous):
        """Extend a recent scan [before, start) with the last raw sample, never an hourly average."""
        codes = set(codes)
        missing = []
        for code in codes - previous.keys():
            cached = self.seed_cache.get((scope, code))
            # Reuse only if the recent scan covers the entire interval since the cached boundary.
            if cached is None or not before <= cached[0] <= start:
                missing.append(code)
            elif cached[1] is not None:
                previous[code] = cached[1]
        if missing:
            logger.info("КХД: поиск последних показаний до %s, источник %s, кодов %d",
                        before, scope, len(missing))
            params = (*self.code_params(missing, scope), STATUS_GOOD, before.to_pydatetime())
            labels = self.channel_labels(missing, scope)
            for code, stamp, value, text in self.connection.execute(self.last_before, params):
                code = str(code)
                previous[code] = (stamp, value, self.decode(labels.get(code), value, text))
        for code in codes:
            self.seed_cache[scope, code] = (start, previous.get(code))

    def _reduce_window(self, start, end, operation, *args):
        try:
            return operation(start, end, *args)
        except psycopg.errors.QueryCanceled:
            if end - start <= HOUR:
                logger.error("КХД: отменён запрос даже за один час %s – %s", start, end)
                raise
            self.read_window = HOUR
            logger.warning("КХД: запрос %s – %s отменён, повторяю по одному часу", start, end)
            return None

    def aggregate(self, sensors, start, end, settings, *, require_samples=False, active_hours=()):
        source_id = sensor_source(sensors.values()) if self.scoped or self.use_dictionary else None
        before = start - settings.carry_hours * HOUR
        cache_key = (source_id, frozenset(sensors))
        cached_end, previous = self.carry.get(cache_key, (None, {}))
        if cached_end == start and not require_samples:
            right = before
        else:
            previous = {}
            right = start
        while right > before and (missing := sensors.keys() - previous.keys()):
            span = self.read_window if right == start or self.read_window == HOUR else 24 * HOUR
            left = max(before, right - span)
            logger.info("КХД: предыдущие значения %s – %s, осталось кодов %s", left, right, len(missing))
            found = self._reduce_window(left, right, self._previous, missing, source_id)
            if found is not None:
                previous.update(found)
                right = left

        if cached_end != start or require_samples:
            self.complete_seeds(sensors, source_id, before, start, previous)
        while start < end:
            finish = min(end, start + self.read_window)
            logger.info("КХД: чтение показаний %s – %s", start, finish)
            result = self._reduce_window(start, finish, self._window, sensors, source_id, previous, settings, require_samples)
            if result is not None:
                previous, rows, observed = result
                yield from (r for r in rows if not require_samples or r[1] in observed or r[1] in active_hours)
                start = finish
        if not require_samples:
            self.carry[cache_key] = (end, previous)

    def _stage(self, db, sensors, scope, boundaries, settings, stop, *, confirmed=None, gap_pair=False):
        # Order on local disk by three-hour calculation window, channel and time.
        # One cursor covers all batches, including the initial carry-in period.
        start, end = boundaries[0], boundaries[-1]
        aware = [t.to_pydatetime() for t in boundaries]
        naive = [t.tz_convert(settings.timezone).replace(tzinfo=None).to_pydatetime() for t in boundaries]
        previous = {}
        db.execute("PRAGMA temp_store=FILE")
        db.execute("CREATE TABLE raw_data(block INTEGER, code TEXT, at TEXT, value TEXT, label TEXT)")

        history = settings.carry_hours * HOUR
        if confirmed is not None and end - start <= (settings.overlap + 3) * HOUR:
            history = min(history, 3 * HOUR)
        before = start - history
        # Contiguous history batches can reuse raw boundary samples too.
        if confirmed is not None or gap_pair:
            cached = [self.seed_cache.get((scope, k)) for k in sensors]
            if cached and all(entry and before <= entry[0] <= start for entry in cached):
                before = min(entry[0] for entry in cached)

        if confirmed is not None:
            logger.info("КХД: источник %s, пакет показаний [%s, %s), подтверждение до %s",
                        scope, before, end, end + HOUR)

        latest = {}

        def samples():
            # The extra hour supplies per-boiler evidence only. It must never enter the averages.
            until = end if confirmed is None else end + HOUR
            for code, at, value, label in self._read(self.measurements, sensors, scope, before, until):
                if stop.is_set():
                    return
                block = bisect_right(aware if at.tzinfo else naive, at) - 1
                if confirmed is not None:
                    boiler = sensors[code]["boiler_id"]
                    if boiler not in latest or at > latest[boiler]:
                        latest[boiler] = at
                    if block == len(boundaries) - 1:
                        confirmed.add(boiler)
                        continue
                stamp = at.astimezone(UTC) if at.tzinfo else at
                if block < 0:
                    if code not in previous or stamp > previous[code][0]:
                        previous[code] = (stamp, value, label)
                    continue
                yield block, code, stamp.isoformat(), None if value is None else str(value), label

        db.executemany("INSERT INTO raw_data VALUES (?,?,?,?,?)", samples())
        if not stop.is_set():
            if confirmed is not None:
                for boiler in sorted({s["boiler_id"] for s in sensors.values()} - confirmed):
                    stamp = latest.get(boiler)
                    if stamp is not None:
                        stamp = pd.Timestamp(stamp)
                        if stamp.tz is None:
                            stamp = stamp.tz_localize(settings.timezone)
                        stamp = stamp.tz_convert("UTC")
                    logger.info("КХД: котёл %s, нет качества 192 в [%s, %s), последнее показание "
                                "качества 192 в пакете: %s", boiler, end, end + HOUR, stamp or "нет")
            active = [k for k, sensor in sensors.items()
                      if confirmed is None or sensor["boiler_id"] in confirmed]
            self.complete_seeds(active, scope, before, start, previous)
        return previous

    def batches(self, sensors, start, through, settings, stop, *, active_hours=None):
        end = min(through, start + settings.batches * settings.batch_hours * HOUR)
        span = settings.bulk_hours * HOUR
        scope = sensor_source(sensors.values()) if self.scoped or self.use_dictionary else None
        while start < end and not stop.is_set():
            finish = min(end, start + span)
            if finish - start <= self.read_window:
                finish = min(finish, start + settings.batch_hours * HOUR)
                yield finish, list(self.aggregate(
                    sensors, start, finish, settings, require_samples=active_hours is not None,
                    active_hours=active_hours or (),
                ))
                start = finish
                continue
            boundaries, commits = self._boundaries(start, finish, settings)
            logger.info("КХД: массовая загрузка %s – %s, кодов %d", start, finish, len(sensors))
            with closing(sqlite3.connect("")) as db:
                try:
                    previous = self._stage(db, sensors, scope, boundaries, settings, stop)
                except psycopg.errors.QueryCanceled:
                    span = max(self.read_window, (finish - start) // (2 * HOUR) * HOUR)
                    logger.warning("КХД: таймаут массовой загрузки, повтор с интервалом %s", span)
                    continue
                if stop.is_set():
                    return
                yield from self.staged_batches(
                    db, sensors, scope, boundaries, commits, previous, settings, stop, active_hours=active_hours
                )
            start = finish

    def _boundaries(self, start, finish, settings):
        boundaries = [start]
        commits = set()
        while boundaries[-1] < finish:
            batch_end = min(finish, boundaries[-1] + settings.batch_hours * HOUR)
            commits.add(batch_end)
            while boundaries[-1] < batch_end:
                boundaries.append(min(batch_end, boundaries[-1] + self.read_window))
        return boundaries, commits

    def staged_batches(self, db, sensors, scope, boundaries, commits, previous, settings, stop,
                       *, active_hours=None, cache_at=None):
        ordered = db.execute("SELECT * FROM raw_data ORDER BY block, code, at")
        groups = groupby(ordered, key=itemgetter(0))
        block, group = next(groups, (None, ()))
        output = []
        for index, right in enumerate(boundaries[1:]):
            if stop.is_set():
                return
            readings = ((c, datetime.fromisoformat(t), v, label)
                        for _, c, t, v, label in group if c in sensors) if block == index else ()
            previous, rows, observed = self._window(
                boundaries[index], right, sensors, scope, previous, settings, active_hours is not None, readings
            )
            if right == cache_at:
                for code in sensors:
                    self.seed_cache[scope, code] = (right, previous.get(code))
            if block == index:
                block, group = next(groups, (None, ()))
            if active_hours is None:
                output.extend(rows)
            else:
                output.extend(r for r in rows if r[1] in active_hours or r[1] in observed)
            if right in commits:
                yield right, output
                output = []

    def _window(self, start, end, sensors, source_id, previous, settings, require_samples, ordered=None):
        # Discard partial output and carry state together if FETCH times out.
        hours = pd.date_range(start, end, freq="h")[1:]
        edges = np.arange(len(hours) + 1) * 3600
        pending = previous.copy()
        latest, output, observed = {}, [], set()
        if ordered is None:
            ordered = local_order(self._read(self.measurements, sensors, source_id, start, end))
        for code, rows in groupby(ordered, key=itemgetter(0)):
            seed = [pending.pop(code)] if code in pending else []
            samples = list(chain(seed, (row[1:] for row in rows)))
            latest[code] = samples[-1]
            if require_samples and len(observed) < len(hours):
                times = pd.DatetimeIndex([sample[0] for sample in samples[len(seed):]])
                if times.tz is None:
                    times = times.tz_localize(settings.timezone)
                observed.update(times.tz_convert("UTC").floor("h").unique() + HOUR)
            output.extend(self._hourly(code, sensors[code], samples, hours, edges, start, settings))
        for code, sample in pending.items():
            output.extend(self._hourly(code, sensors[code], [sample], hours, edges, start, settings))
        latest.update(pending)
        return latest, output, observed

    @staticmethod
    def _hourly(code, sensor, samples, hours, edges, start, settings):
        raw = pd.DataFrame(samples, columns=["t", "v", "txt"])
        raw["t"] = pd.to_datetime(raw["t"])
        if raw["t"].dt.tz is None:
            raw["t"] = raw["t"].dt.tz_localize(settings.timezone)
        raw["t"] = raw["t"].dt.tz_convert("UTC")
        raw["v"] = pd.to_numeric(raw["v"], errors="coerce").astype(float)
        raw.loc[~np.isfinite(raw["v"]), "v"] = np.nan
        numeric = sensor["signal_type"] == "numeric"
        raw = raw.drop_duplicates()
        if raw["t"].duplicated().any():
            raise ValueError(f"КХД: конфликтующие значения OPC {code} на одной отметке времени")
        values = hourly_values(raw, "num" if numeric else "txt", edges, start)
        for hour, value in zip(hours, values):
            if pd.notna(value):
                yield (sensor["id"], hour.to_pydatetime(), float(value) if numeric else None,
                       None if numeric else str(value))


def warehouse_sensors(store, station):
    with store.connection() as conn:
        rows = conn.execute("""
            SELECT s.id,s.boiler_id,s.kod_itemopc,s.signal_type,b.name AS boiler_name FROM sensors s
            JOIN boilers b ON b.id=s.boiler_id JOIN stations st ON st.id=b.station_id
            WHERE s.source_column IS NOT NULL AND s.kod_itemopc IS NOT NULL
              AND (%s::text IS NULL OR st.external_id=%s)
            ORDER BY s.boiler_id,s.id
        """, (station, station)).fetchall()
    if not rows:
        raise ValueError("КХД: в выбранном справочнике пока нет OPC-датчиков")
    return {key: list(group) for key, group in groupby(rows, key=lambda row: row["boiler_id"])}


def sync_position(conn, boiler_id, store, settings):
    checkpoint = conn.execute("""
        SELECT start_at,through_at FROM warehouse_sync_checkpoints WHERE boiler_id=%s
    """, (boiler_id,)).fetchone()
    if checkpoint:
        start, previous = map(pd.Timestamp, (checkpoint["start_at"], checkpoint["through_at"]))
    else:
        latest = conn.execute("SELECT max(timestamp) AS at FROM telemetry_hours WHERE boiler_id=%s",
                              (boiler_id,)).fetchone()["at"]
        start = previous = settings.start if settings.start is not None else (
            utc_hour(latest, store.settings.timezone) if latest else None
        )
        if start is None:
            raise ValueError(f"КХД: для котла {boiler_id} без истории задайте KHD_START_AT")
    return start, previous, bool(checkpoint)


def sync_boiler(conn, source, sensors, boiler_id, through, store, settings, stop, *, refresh=True, position=None):
    start, previous, checkpoint = position or sync_position(conn, boiler_id, store, settings)
    # When the upstream feed stalls, poll its watermark without reloading
    # the same overlap for every boiler each minute.
    if through < previous or (through == previous and not refresh):
        return None
    begin = max(start, previous - (settings.overlap if checkpoint else 0) * HOUR)
    conn.commit()
    first = begin
    rows_added = 0
    logger.info("КХД: котёл %s, начало загрузки с %s", boiler_id, begin)
    for end, rows in source.batches(sensors, begin, through, settings, stop):
        if stop.is_set():
            break
        count = commit_batch(conn, source, boiler_id, sensors, start, begin, end, rows)
        rows_added += count
        logger.info("КХД: котёл %s, транзакция зафиксирована до %s, обработано значений %s", boiler_id, end, count)
        begin = end
    return (first, begin, rows_added) if begin > first else None


def commit_batch(conn, source, boiler_id, sensors, start, begin, end, rows):
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_number("monitoring/import"),))
        count = write_hours(conn, rows, boiler_id, begin, end)
        conn.execute("""
            INSERT INTO warehouse_sync_checkpoints(boiler_id,start_at,through_at)
            VALUES (%s,%s,%s) ON CONFLICT(boiler_id) DO UPDATE SET
            through_at=GREATEST(warehouse_sync_checkpoints.through_at,EXCLUDED.through_at),
            updated_at=now()
        """, (boiler_id, start, end))
    present = {row[0] for row in rows if row[1] == end}
    if len(present) < len(sensors):
        absent = [code for code, sensor in sensors.items() if sensor["id"] not in present]
        logger.info("КХД: котёл %s, час %s, каналов со значениями %s/%s, первые пропуски OPC %s",
                    boiler_id, end, len(present), len(sensors), absent[:10])
    if source.use_dictionary:
        examples = set()
        for sensor_id, _, _, text in rows:
            if text and sensor_id not in source.unmapped and isinstance(state_key(text), Decimal):
                examples.add((sensor_id, text))
                source.unmapped.add(sensor_id)
        if examples:
            logger.warning("КХД: котёл %s, без подписи %s датчиков (id, код): %s",
                           boiler_id, len(examples), sorted(examples)[:5])
    return count


def write_hours(conn, rows, boiler_id, begin, end):
    conn.execute("""
        CREATE TEMP TABLE khd_values (sensor_id bigint, timestamp timestamptz,
            value_numeric double precision, value_text text, PRIMARY KEY (sensor_id,timestamp))
        ON COMMIT DROP
    """)
    with conn.cursor().copy("COPY khd_values FROM STDIN") as copy:
        count = 0
        for row in rows:
            copy.write_row(row)
            count += 1
    # A partial KHD response does not revoke existing readings. Only values
    # actually present in the reread can correct the overlap.
    changed = conn.execute("""
        WITH new_hours AS (
            INSERT INTO telemetry_hours(boiler_id,timestamp)
            SELECT %s, hour FROM generate_series(%s::timestamptz + interval '1 hour',
                %s::timestamptz, interval '1 hour') AS h(hour)
            ON CONFLICT DO NOTHING RETURNING timestamp
        ), changed AS (
            INSERT INTO sensor_measurements SELECT * FROM khd_values
            ON CONFLICT(sensor_id,timestamp) DO UPDATE SET
            value_numeric=EXCLUDED.value_numeric,value_text=EXCLUDED.value_text
            WHERE (sensor_measurements.value_numeric,sensor_measurements.value_text)
                IS DISTINCT FROM (EXCLUDED.value_numeric,EXCLUDED.value_text)
            RETURNING timestamp
        )
        SELECT LEAST((SELECT min(timestamp) FROM new_hours),
                     (SELECT min(timestamp) FROM changed)) AS first_changed
    """, (boiler_id, begin, end)).fetchone()["first_changed"]
    publish_telemetry_revision(conn, boiler_id, changed)
    return count


def gap_window(conn, boiler, through, settings):
    """Scan hour labels inclusively from the configured local date, one batch per cycle."""
    first = settings.gap_from
    if first is None:
        first = conn.execute("SELECT min(timestamp) AS at FROM telemetry_hours WHERE boiler_id=%s",
                             (boiler,)).fetchone()["at"]
        if first is None:
            return None
        first = pd.Timestamp(first)
    last = through - settings.overlap * HOUR
    if first > last:
        return None
    cursor = conn.execute("""
        SELECT next_hour, pass_end FROM warehouse_gap_progress
        WHERE boiler_id=%s AND first_hour=%s
    """, (boiler, first)).fetchone()
    left, limit = first, last
    if cursor and first <= cursor["next_hour"] <= min(cursor["pass_end"], last):
        left = pd.Timestamp(cursor["next_hour"])
        limit = min(last, pd.Timestamp(cursor["pass_end"]))
    end = min(limit, left + (settings.repair_hours - 1) * HOUR)
    return first, left - HOUR, end, limit


@dataclass
class GapTask:
    boiler: int
    window: tuple
    existing: set
    active: set
    missing: dict


def plan_gap(conn, boiler, sensors, through, settings, *, window=None):
    if window is None:
        window = gap_window(conn, boiler, through, settings)
    if not window:
        conn.commit()
        logger.info("КХД: котёл %s, проверка пропусков отложена, нет интервала от %s до %s",
                    boiler, settings.gap_from or "первого локального часа", through - settings.overlap * HOUR)
        return
    first, begin, end, _limit = window
    # A new pass must see late readings even before the first requested hour.
    # Isolate historical seeds from the live import and from other boilers.
    if begin + HOUR == first:
        settings.gap_seeds.pop(boiler, None)
    # Fetch keys only for incomplete channels. A complete week needs no remote read.
    hours = pd.date_range(begin + HOUR, end, freq="h")
    ids = [s["id"] for s in sensors.values()]
    counts = conn.execute("""
        SELECT m.sensor_id, count(*) AS n FROM sensor_measurements m
        JOIN telemetry_hours h ON h.boiler_id=%s AND h.timestamp=m.timestamp
        WHERE m.sensor_id=ANY(%s::bigint[]) AND m.timestamp>%s AND m.timestamp<=%s
        GROUP BY m.sensor_id
    """, (boiler, ids, begin, end)).fetchall()
    complete = {r["sensor_id"] for r in counts if r["n"] == len(hours)}
    missing = {code: s for code, s in sensors.items() if s["id"] not in complete}
    if not missing:
        conn.commit()
        return GapTask(boiler, window, set(), set(hours), {})
    partial = [r["sensor_id"] for r in counts if r["sensor_id"] not in complete]
    present = conn.execute("""
        SELECT m.sensor_id, m.timestamp FROM sensor_measurements m
        JOIN telemetry_hours h ON h.boiler_id=%s AND h.timestamp=m.timestamp
        WHERE m.sensor_id=ANY(%s::bigint[]) AND m.timestamp>%s AND m.timestamp<=%s
    """, (boiler, partial, begin, end)).fetchall() if partial else []
    conn.commit()
    existing = {(r["sensor_id"], r["timestamp"]) for r in present}
    active = set(hours) if complete else {at for _, at in existing}
    return GapTask(boiler, window, existing, active, missing)


def gap_report(conn, task, count, *, refresh=False):
    _, begin, end, limit = task.window
    ids = [s["id"] for s in task.missing.values()]
    remaining = empty = 0
    if ids:
        result = conn.execute("""
            SELECT count(*) AS total, count(DISTINCT m.timestamp) AS hours
            FROM sensor_measurements m
            JOIN telemetry_hours h ON h.boiler_id=%s AND h.timestamp=m.timestamp
            WHERE m.sensor_id=ANY(%s::bigint[]) AND m.timestamp>%s AND m.timestamp<=%s
        """, (task.boiler, ids, begin, end)).fetchone()
        size = (end - begin) // HOUR
        remaining = size * len(ids) - result["total"]
        if len(task.active) < size:
            empty = size - result["hours"]
        conn.commit()
    logger.info("КХД: котёл %s, проверка пропусков до %s, %s %d, осталось %d значений, "
                "полностью пустых часов %d, проход до %s", task.boiler, end,
                "изменено" if refresh else "добавлено", count, remaining, empty, limit)


def finish_gap(conn, task, rows):
    boiler = task.boiler
    first, _, end, limit = task.window
    with conn.transaction():
        count = insert_missing(conn, boiler, rows) if rows else 0
        conn.execute("""
            INSERT INTO warehouse_gap_progress(boiler_id,first_hour,next_hour,pass_end)
            VALUES (%s,%s,%s,%s) ON CONFLICT (boiler_id) DO UPDATE SET
            first_hour=EXCLUDED.first_hour, next_hour=EXCLUDED.next_hour, pass_end=EXCLUDED.pass_end
        """, (boiler, first, end + HOUR, limit))
    gap_report(conn, task, count)


def read_gap(source, task, settings, stop):
    _, begin, end, _ = task.window
    source = copy(source)
    source.seed_cache = settings.gap_seeds.setdefault(task.boiler, {})
    source.carry = {}
    rows = []
    if task.missing:
        evidence = None if len(task.active) == (end - begin) // HOUR else task.active
        for _, batch in source.batches(task.missing, begin, end, settings, stop, active_hours=evidence):
            rows.extend(r for r in batch if r[:2] not in task.existing)
    return rows


def read_gap_pair(source, scope, tasks, settings, stop):
    """One remote scan, with independent local quality checks for each boiler."""
    _, begin, end, _ = tasks[0].window
    sensors = {k: v for task in tasks for k, v in task.missing.items()}
    if len(sensors) != sum(len(t.missing) for t in tasks):
        raise ValueError("КХД: неоднозначный OPC при проверке пропусков")
    logger.info("КХД: проверка пропусков одним пакетом, источник %s, котлы %s, %s – %s, кодов %d",
                scope, [t.boiler for t in tasks], begin, end, len(sensors))
    source = copy(source)
    source.seed_cache = {k: v for t in tasks for k, v in settings.gap_seeds.get(t.boiler, {}).items()}
    boundaries, commits = source._boundaries(begin, end, settings)
    results = {}
    with closing(sqlite3.connect("")) as db:
        previous = source._stage(db, sensors, scope, boundaries, settings, stop, gap_pair=True)
        if stop.is_set():
            return {}
        db.execute("CREATE INDEX raw_order ON raw_data(block, code, at)")
        for task in tasks:
            seeds = {k: previous[k] for k in task.missing if k in previous}
            rows = []
            for _, batch in source.staged_batches(
                db, task.missing, scope, boundaries, commits, seeds, settings, stop,
                active_hours=task.active, cache_at=end,
            ):
                rows.extend(r for r in batch if r[:2] not in task.existing)
            if stop.is_set():
                return {}
            results[task.boiler] = rows
            settings.gap_seeds[task.boiler] = {
                (scope, k): source.seed_cache[scope, k] for k in task.missing
            }
    return results


@contextmanager
def gap_lock(conn, *, wait=False):
    """Serialise historical scans without blocking the live warehouse reader."""
    key = lock_number("monitoring/warehouse-gaps")
    if wait:
        conn.execute("SELECT pg_advisory_lock(%s)", (key,))
        acquired = True
    else:
        acquired = conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (key,)).fetchone()["ok"]
    conn.commit()
    try:
        yield acquired
    finally:
        if acquired:
            conn.rollback()
            conn.execute("SELECT pg_advisory_unlock(%s)", (key,))
            conn.commit()


def repair_history(conn, source, scope, assigned, through, store, settings, stop, checked,
                   *, window=None, completed=None, refresh=False):
    if refresh and window is None:
        raise ValueError("Обновлять записанные часы можно только за явный период")
    groups = {}
    added = 0
    for boiler, matching in assigned.items():
        if stop.is_set():
            return
        if boiler in checked:
            continue
        try:
            limit = through
            if window is None:
                _, watermark, _ = sync_position(conn, boiler, store, settings)
                limit = min(through, watermark)
                logger.info("КХД: котёл %s, проверка пропусков, местная граница %s, цель %s",
                            boiler, watermark, through)
            if refresh:
                # Require a raw sample on this boiler before replacing any hour.
                task = GapTask(boiler, window, set(), set(), matching)
            else:
                task = plan_gap(conn, boiler, matching, limit, settings, window=window)
            if task is None:
                checked.add(boiler)
                if completed is not None:
                    completed.add(boiler)
                continue
            _, begin, end, _ = task.window
            if refresh:
                logger.info("КХД: котёл %s, обновление истории %s — %s", boiler, begin + HOUR, end)
            else:
                logger.info("КХД: котёл %s, проверка пропусков %s — %s, пустых часов %d, каналов с пропусками %d",
                            boiler, begin + HOUR, end, (end - begin) // HOUR - len(task.active), len(task.missing))
            if settings.group_read and task.missing and end - begin <= settings.bulk_hours * HOUR:
                key = pair_key(scope, source, matching)
            else:
                key = (pair_key(scope, source, matching)[0], ("single", boiler))
            groups.setdefault((key, begin, end), []).append(task)
        except Exception:
            conn.rollback()
            if window is not None:
                raise
            logger.exception("КХД: ошибка планирования пропусков котла %s", boiler)
    for ((key, _), begin, end), tasks in groups.items():
        if stop.is_set():
            return
        results = {}
        if settings.compact_gaps is True and tasks[0].missing:
            try:
                results = read_history(copy(source), key, tasks, settings, stop)
            except (psycopg.Error, ValueError, OSError):
                if window is not None:
                    raise
                logger.exception("КХД: ошибка чтения пропусков, курсор проверки сохранён")
                continue
        elif len(tasks) > 1:
            try:
                results = read_gap_pair(source, key, tasks, settings, stop)
            except (psycopg.Error, sqlite3.Error, ValueError, OSError):
                logger.exception("КХД: ошибка пакета пропусков, повтор по котлам")
        for task in tasks:
            if stop.is_set():
                return
            try:
                rows = results.get(task.boiler)
                if rows is None:
                    rows = read_gap(source, task, settings, stop)
                if stop.is_set():
                    return
                if window is None:
                    finish_gap(conn, task, rows)
                    if completed is not None and end >= task.window[3]:
                        completed.add(task.boiler)
                else:
                    count = insert_missing(conn, task.boiler, rows, refresh=refresh) if rows else 0
                    added += count
                    gap_report(conn, task, count, refresh=refresh)
                checked.add(task.boiler)
            except Exception:
                conn.rollback()
                if window is not None:
                    raise
                logger.exception("КХД: ошибка догрузки пропуска котла %s", task.boiler)
    return added


def insert_missing(conn, boiler, rows, *, refresh=False):
    """Keep existing readings unless an explicit manual refresh was requested."""
    conflict = sql.SQL("DO NOTHING")
    if refresh:
        conflict = sql.SQL("""
            DO UPDATE SET value_numeric=excluded.value_numeric, value_text=excluded.value_text
            WHERE (sensor_measurements.value_numeric,sensor_measurements.value_text)
                IS DISTINCT FROM (excluded.value_numeric,excluded.value_text)
        """)
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_number("monitoring/import"),))
        conn.execute("""CREATE TEMP TABLE gap_values (LIKE sensor_measurements) ON COMMIT DROP""")
        with conn.cursor().copy("COPY gap_values FROM STDIN") as copy:
            for row in rows:
                copy.write_row(row)
        result = conn.execute(sql.SQL("""
            WITH hours AS (
                INSERT INTO telemetry_hours(boiler_id,timestamp)
                SELECT DISTINCT %s, timestamp FROM gap_values
                ON CONFLICT DO NOTHING RETURNING timestamp
            ), added AS (
                INSERT INTO sensor_measurements SELECT * FROM gap_values
                ON CONFLICT(sensor_id,timestamp) {} RETURNING timestamp
            )
            SELECT LEAST((SELECT min(timestamp) FROM hours), min(timestamp)) AS first_changed,
                   count(*) AS inserted FROM added
        """).format(conflict), (boiler,)).fetchone()
        if result["first_changed"] is not None:
            publish_telemetry_revision(conn, boiler, result["first_changed"], restored=True)
    return result["inserted"]


def source_groups(source, boilers):
    groups = {}
    for boiler, sensors in boilers.items():
        scope = sensor_source(sensors) if source.scoped else None
        groups.setdefault(scope, {})[boiler] = sensors
    return groups


def match_channels(source, group, scope):
    by_code = {}
    for sensors in group.values():
        for sensor in sensors:
            by_code.setdefault(sensor["kod_itemopc"], []).append(sensor)
    inventory = source.inventory(list(by_code), scope)
    if not inventory:
        raise ValueError(f"КХД: источник {scope}, нет совпадающих Kod_ItemOPC")
    assigned = {}
    for code, name in inventory.items():
        entries = by_code[code]
        if len(entries) > 1:
            unit = _unit(name)
            entries = [s for s in entries if unit and _unit(s["boiler_name"]) == unit]
            if len(entries) != 1:
                raise ValueError(f"КХД: источник {scope}, неоднозначный Kod_ItemOPC {code}")
        sensor = entries[0]
        assigned.setdefault(sensor["boiler_id"], {})[code] = sensor
    for boiler, channels in assigned.items():
        unmatched = {s["kod_itemopc"] for s in group[boiler]} - channels.keys()
        if unmatched:
            logger.warning("КХД: котёл %s, вне сопоставления %d OPC, первые %s",
                           boiler, len(unmatched), sorted(unmatched)[:5])
    for boiler in group.keys() - assigned.keys():
        logger.warning("КХД: источник %s, котёл %s без совпавших OPC-кодов", scope, boiler)
    return assigned


def pair_key(scope, source, sensors):
    # Even with a shared value_opc table, keep each boiler pair in its own batch.
    sensor = next(iter(sensors.values()))
    unit = _unit(sensor["boiler_name"])
    pair = (int(unit.split("-")[1]) - 1) // 2 if unit else ("single", sensor["boiler_id"])
    if scope is None and source.use_dictionary:
        scope = sensor_source(sensors.values())
    return scope, pair


def read_group(conn, source, scope, assigned, positions, starts, end, settings, stop):
    """Read one source once. Only boilers with their own end-hour sample can commit."""
    sensors = {code: sensor for channels in assigned.values() for code, sensor in channels.items()}
    if len(sensors) != sum(map(len, assigned.values())):
        raise ValueError("КХД: неоднозначный OPC в группе")
    confirmed = set()
    begin = min(starts.values())
    boundaries, commits = source._boundaries(begin, end, settings)
    cache_at = end - settings.overlap * HOUR
    if begin < cache_at < end and cache_at not in boundaries:
        boundaries.insert(bisect_right(boundaries, cache_at), cache_at)
    logger.info("КХД: групповое чтение, источник %s, котлы %s, %s – %s, кодов %d",
                scope, list(assigned), begin, end, len(sensors))
    with closing(sqlite3.connect("")) as db:
        previous = source._stage(db, sensors, scope, boundaries, settings, stop, confirmed=confirmed)
        if stop.is_set() or not confirmed:
            return set()
        active = {k: sensor for k, sensor in sensors.items() if sensor["boiler_id"] in confirmed}
        owners = {sensor["id"]: sensor["boiler_id"] for sensor in active.values()}
        previous = {k: v for k, v in previous.items() if k in active}
        for right, rows in source.staged_batches(
            db, active, scope, boundaries, commits, previous, settings, stop, cache_at=cache_at
        ):
            if stop.is_set():
                return set()
            parts = {boiler: [] for boiler in confirmed}
            for row in rows:
                owner = owners[row[0]]
                if row[1] > starts[owner]:
                    parts[owner].append(row)
            for boiler, values in parts.items():
                if right <= starts[boiler]:
                    continue
                count = commit_batch(conn, source, boiler, assigned[boiler], positions[boiler][0],
                                     max(begin, starts[boiler]), right, values)
                logger.info("КХД: котёл %s, транзакция зафиксирована до %s, обработано значений %s",
                            boiler, right, count)
            begin = right
    return confirmed if begin == end else set()


def sync_aligned(conn, store, source, scope, assigned, through, settings, stop, finished, schedule):
    """Read a common bounded interval, but commit each boiler only from its own start."""
    positions, windows, handled = {}, {}, {}
    for boiler, sensors in assigned.items():
        position = sync_position(conn, boiler, store, settings)
        positions[boiler] = position
        start, previous, checkpoint = position
        if previous >= through and finished is not None and finished.get(boiler) == through:
            continue
        begin = max(start, previous - (settings.overlap if checkpoint else 0) * HOUR)
        end = min(through, begin + min(settings.bulk_hours, settings.batch_hours * settings.batches) * HOUR)
        if previous > end or begin >= end or (end == previous and previous < through):
            continue
        key, pair_id = pair_key(scope, source, sensors)
        windows.setdefault((key, pair_id, end), {})[boiler] = begin
    conn.commit()
    for (key, _, end), starts in windows.items():
        group = {boiler: assigned[boiler] for boiler in starts}
        begin = min(starts.values())
        pair = (key, tuple(sorted(group)))
        if len(group) < 2 or stop.is_set():
            continue
        started = monotonic()
        try:
            if schedule is not None and pair in schedule.waiting_pairs:
                # One LIMIT 1 for the whole delayed pair. Never infer readiness of
                # either boiler from the probe: the full read confirms each separately.
                codes = [code for channels in group.values() for code in channels]
                if source.latest_hour(codes, end, key if source.scoped else None) is None:
                    logger.info("КХД: группа %s, с %s показаний пока нет, пакет не перечитываем",
                                list(group), end)
                    for boiler in group:
                        handled[boiler] = positions[boiler][1]
                        schedule.defer(boiler, handled[boiler])
                    continue
                schedule.waiting_pairs.discard(pair)
                settings.group_pause.pop(pair, None)
            elif settings.group_pause.get(pair) == through:
                continue
            confirmed = read_group(conn, source, key, group, positions, starts, end, settings, stop)
        except (psycopg.Error, sqlite3.Error, ValueError, OSError):
            conn.rollback()
            if schedule is not None:
                schedule.waiting_pairs.discard(pair)
            settings.group_pause[pair] = through
            logger.exception("КХД: групповое чтение не удалось, повтор по котлам %s", list(group))
            continue
        logger.info("КХД: группа %s, источник %s, подтверждено %s из %s за %.1f с",
                    list(group), key, len(confirmed), len(group), monotonic() - started)
        if len(confirmed) != len(group):
            # A stalled feed should not cause a full reread of this group every minute.
            settings.group_pause[pair] = through
        if (schedule is not None and not confirmed and end == through
                and all(positions[b][1] == end - HOUR for b in group)):
            schedule.waiting_pairs.add(pair)
        for boiler in group.keys() - confirmed:
            previous = positions[boiler][1]
            # With only one outstanding hour the batch already answered the freshness probe.
            if end == through and previous == end - HOUR:
                handled[boiler] = previous
                if schedule is not None:
                    schedule.defer(boiler, previous)
        for boiler in confirmed:
            handled[boiler] = end
            if finished is not None and end == through:
                finished[boiler] = through
    return handled


@dataclass
class PollSchedule:
    """Per-target retry deadlines. Keep polling other boilers while they make progress."""
    waiting: dict = field(default_factory=dict)
    boilers: set = field(default_factory=set)
    gaps_checked: set = field(default_factory=set)
    waiting_pairs: set = field(default_factory=set)

    def ready(self, finished, target):
        now = monotonic()
        return not self.waiting or not self.boilers or any(
            finished.get(b) != target and self.waiting.get(b, 0) <= now for b in self.boilers
        )

    def defer(self, boiler, at):
        self.waiting[boiler] = monotonic() + 300
        logger.info("КХД: котёл %s, нет продвижения после %s, следующая проверка через 5 мин "
                    "или при смене целевого часа", boiler, at)


def sync_once(store, settings, through, stop, *, finished=None, schedule=None) -> bool:
    """Return True only when all matched boilers have reached the requested hour."""
    boilers = warehouse_sensors(store, settings.station)
    with store.connection() as local, psycopg.connect(**settings.connection, autocommit=True) as remote:
        key = lock_number("monitoring/warehouse")
        if not local.execute("SELECT pg_try_advisory_lock(%s) AS ok", (key,)).fetchone()["ok"]:
            logger.info("КХД: синхронизация уже выполняется")
            return False
        local.commit()
        try:
            source = OpcWarehouse(remote, settings)
            groups = source_groups(source, boilers)

            # Check all inventories before writing. Each feed advances independently.
            plans = []
            for scope, group in groups.items():
                assigned = match_channels(source, group, scope)
                plans.append((scope, assigned))

            if schedule is not None:
                schedule.boilers = {b for _, assigned in plans for b in assigned}
            caught_up = True
            errors = []
            for scope, assigned in plans:
                if schedule is not None:
                    now = monotonic()
                    ready = {b: channels for b, channels in assigned.items() if schedule.waiting.get(b, 0) <= now}
                    if len(ready) != len(assigned):
                        caught_up = False
                    assigned = ready
                    for boiler in assigned:
                        schedule.waiting.pop(boiler, None)
                handled = {}
                if settings.group_read is True and len(assigned) > 1:
                    try:
                        handled = sync_aligned(local, store, source, scope, assigned, through, settings,
                                               stop, finished, schedule)
                    except (psycopg.Error, ValueError):
                        local.rollback()
                        logger.exception("КХД: не удалось объединить интервалы, проверяю котлы отдельно")
                for boiler, matching in assigned.items():
                    if boiler in handled:
                        caught_up = caught_up and handled[boiler] >= through
                        continue
                    if stop.is_set():
                        return False
                    try:
                        position = sync_position(local, boiler, store, settings)
                        local.commit()
                        if finished is not None and finished.get(boiler) == through and position[1] >= through:
                            continue
                        # A sample on the second boiler does not close this boiler's hour.
                        observed = source.latest_hour(list(matching), through, scope, since=position[1])
                        if observed is None:
                            if schedule is not None:
                                schedule.defer(boiler, position[1])
                            logger.warning("КХД: источник %s, котёл %s, нет новых качественных измерений",
                                           scope, boiler)
                            caught_up = False
                            continue
                        available = utc_hour(observed, settings.timezone)
                        source_current = available >= through
                        caught_up = caught_up and source_current
                        result = sync_boiler(
                            local, source, matching, boiler, min(through, available), store, settings, stop,
                            refresh=source_current, position=position,
                        )
                        if schedule is not None and not source_current and available <= position[1]:
                            schedule.defer(boiler, position[1])
                        if finished is not None and source_current and (result[1] if result else position[1]) >= through:
                            finished[boiler] = through
                        if result:
                            first, last, count = result
                            caught_up = caught_up and last >= through
                            logger.info("КХД: источник %s, котёл %s, %s – %s, %s значений", scope, boiler, first, last, count)
                    except Exception:
                        local.rollback()
                        logger.exception("КХД: ошибка загрузки котла %s", boiler)
                        errors.append(boiler)
            if settings.repair_gaps is True:
                checked = schedule.gaps_checked if schedule is not None else set()
                with gap_lock(local) as acquired:
                    if acquired:
                        for scope, assigned in plans:
                            repair_history(local, source, scope, assigned, through, store, settings, stop, checked)
                    else:
                        logger.info("КХД: проверка пропусков уже выполняется отдельно")
            if errors:
                raise RuntimeError(f"Синхронизация завершилась с ошибками у котлов: {errors}")
            return caught_up and not stop.is_set()
        finally:
            local.rollback()
            local.execute("SELECT pg_advisory_unlock(%s)", (key,))


def _gap_rounds(store, settings, stop, idle, status, deadlines):
    """Keep a single remote connection while advancing one interval per pair per round."""
    boilers = warehouse_sensors(store, settings.station)
    with psycopg.connect(**settings.connection, autocommit=True) as remote:
        source = OpcWarehouse(remote, settings)
        pairs = {}
        for scope, group in source_groups(source, boilers).items():
            try:
                assigned = match_channels(source, group, scope)
                for boiler, channels in assigned.items():
                    _, pair = pair_key(scope, source, channels)
                    pairs.setdefault((scope, pair), {})[boiler] = channels
            except Exception:
                logger.exception("КХД: проверка пропусков, ошибка справочника источника %s", scope)
        matched = {b for group in pairs.values() for b in group}
        for boiler in boilers.keys() - matched:
            deadlines[boiler] = monotonic() + 300
        while not stop.is_set():
            now = monotonic()
            due = {b for b in matched if deadlines.get(b, 0) <= now}
            if not due:
                return min(deadlines[b] for b in boilers)
            for (scope, _), group in pairs.items():
                pending = {b: channels for b, channels in group.items() if b in due}
                if not pending:
                    continue
                while not idle.is_set() and not stop.is_set():
                    status.update(state="waiting_live")
                    stop.wait(1)
                if stop.is_set():
                    return
                checked, completed = set(), set()
                status.update(state="running", boilers=sorted(pending))
                target = settings.through(pd.Timestamp.now(tz="UTC"))
                with store.connection() as local, gap_lock(local) as acquired:
                    if not acquired:
                        status.update(state="locked")
                        return monotonic() + 60
                    repair_history(local, source, scope, pending, target, store, settings, stop,
                                   checked, completed=completed)
                if stop.is_set():
                    return
                for boiler in completed:
                    deadlines[boiler] = monotonic() + 3600
                    logger.info("КХД: котёл %s, проверка пропусков завершена, повтор через час", boiler)
                for boiler in pending.keys() - checked:
                    deadlines[boiler] = monotonic() + 300
                    logger.warning("КХД: котёл %s, повтор проверки пропусков через 5 мин", boiler)
                status["checked_boilers"] = sorted(checked)


def _gap_loop(store, settings, stop, idle, status):
    deadlines = {}
    while not stop.is_set():
        if not idle.is_set():
            status.update(state="waiting_live")
            stop.wait(1)
            continue
        try:
            wake = _gap_rounds(store, settings, stop, idle, status, deadlines)
            if wake is None:
                return
            if status.get("state") != "locked":
                status.update(state="waiting", boilers=[])
            stop.wait(max(0, wake - monotonic()))
        except Exception:
            status.update(state="retrying")
            logger.exception("КХД: ошибка проверки пропусков, повтор через минуту")
            stop.wait(60)


def warehouse_loop(store, settings, stop, status=None):
    status = {} if status is None else status
    logger.info("КХД: проверка пропусков %s, начало %s",
                "включена" if settings.repair_gaps else "отключена",
                settings.gap_from or "с первого локального часа")
    status["gaps"] = {"enabled": settings.repair_gaps is True,
                      "from": str(settings.gap_from) if settings.gap_from is not None else None}
    idle = threading.Event()
    worker = None
    if settings.repair_gaps is True:
        worker = threading.Thread(target=_gap_loop, name="warehouse-gaps", daemon=True,
                                  args=(store, settings, stop, idle, status["gaps"]))
        worker.start()
        # The foreground loop owns the live watermark. --once still checks one interval.
        settings = replace(settings, repair_gaps=False)
    try:
        _live_loop(store, settings, stop, status, idle)
    finally:
        if worker is not None:
            stop.set()
            worker.join()


def _live_loop(store, settings, stop, status, idle):
    completed = None
    finished = {}
    schedule = PollSchedule()
    last_target = None
    while not stop.is_set():
        target = settings.through(pd.Timestamp.now(tz="UTC"))
        if target != last_target:
            schedule = PollSchedule()
            last_target = target
        if completed != target and schedule.ready(finished, target):
            idle.clear()
            try:
                status.update(state="running", target=target.isoformat())
                if sync_once(store, settings, target, stop, finished=finished, schedule=schedule):
                    completed = target
                    status.update(state="current", completed=target.isoformat())
                    logger.info("КХД: почасовая синхронизация завершена до %s", target)
                else:
                    status.update(state="pending")
            except Exception:
                status.update(state="retrying")
                logger.exception("КХД: синхронизация не завершена, повтор через минуту")
            finally:
                idle.set()
                status.update(waiting_boilers=sorted(schedule.waiting),
                              finished_boilers=sorted(b for b in schedule.boilers if finished.get(b) == target))
        stop.wait(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Одна синхронизация, затем выход")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if not warehouse_enabled():
        logger.info("Синхронизация отключена (KHD_ENABLED=false)")
        return
    store = PostgresStore()
    stop = threading.Event()
    try:
        settings = WarehouseSettings.from_env(store.settings.timezone)
        if args.once:
            if not sync_once(store, settings, settings.through(pd.Timestamp.now(tz="UTC")), stop):
                logger.warning("КХД: целевой час пока не достигнут")
        else:
            warehouse_loop(store, settings, stop)
    finally:
        store.close()


if __name__ == "__main__":
    main()
