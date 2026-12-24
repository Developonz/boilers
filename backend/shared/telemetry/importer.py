"""Import validated catalog entities and hourly observations into PostgreSQL."""

import argparse
import hashlib
import logging
import math
import os
import threading

import pandas as pd
import pyarrow.parquet as pq

from shared.storage.database import DatabaseUnavailable
from shared.storage.keys import digest, lock_number

from .import_sources import (
    equipment_links,
    input_paths,
    input_sources,
    key,
    load_inputs,
    source_path,
)

logger = logging.getLogger(__name__)


class ImportStopped(RuntimeError):
    """Roll back the active boiler without treating shutdown as an import failure."""


def check_stopped(stop_event):
    if stop_event is not None and stop_event.is_set():
        raise ImportStopped


def upsert_channels(conn, boiler, links):
    unit = boiler.registry_id
    old = conn.execute(
        """SELECT id,kod_itemopc,legacy_identifier,source_column,source_position,signal_type,name,unit
           FROM sensors WHERE boiler_id=%s""",
        (unit,),
    ).fetchall()
    prior = {r["kod_itemopc"]: r for r in old if r["kod_itemopc"] is not None}
    legacy = {r["legacy_identifier"]: r for r in old if r["legacy_identifier"] is not None}
    catalog_changed = False
    for sensor in boiler.sensors:
        previous = prior.get(sensor.opc)
        if previous is None and (old_sensor := legacy.get(sensor.opc)):
            if key(old_sensor["name"]) in {key(sensor.name), key(sensor.column)}:
                conn.execute("UPDATE sensors SET kod_itemopc=%s,legacy_identifier=NULL WHERE id=%s",
                             (sensor.opc, old_sensor["id"]))
                previous = old_sensor
        source = sensor.column if sensor.position is not None else None
        position, kind = sensor.position, sensor.kind
        if previous and previous["source_column"] is not None:
            if position is None:
                source, position, kind = previous["source_column"], previous["source_position"], previous["signal_type"]
            elif previous["signal_type"] != kind:
                raise ValueError(f"{sensor.opc}: изменение типа физического датчика требует отдельной миграции")
        if previous is None or (previous["source_column"], previous["source_position"], previous["signal_type"],
                                previous["name"], previous["unit"]) != (source, position, kind, sensor.name, sensor.unit):
            catalog_changed = True
        conn.execute(
            """INSERT INTO sensors(boiler_id,kod_itemopc,name,unit,signal_type,source_column,source_position)
            VALUES (%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT(boiler_id,kod_itemopc) DO UPDATE SET name=EXCLUDED.name,unit=EXCLUDED.unit,
            signal_type=EXCLUDED.signal_type,source_column=EXCLUDED.source_column,
            source_position=EXCLUDED.source_position""",
            (unit, sensor.opc, sensor.name, sensor.unit, kind, source, position),
        )
    selected = {sensor.opc for sensor in boiler.sensors}
    all_ids = {r["kod_itemopc"]: r["id"] for r in conn.execute(
        "SELECT kod_itemopc,id FROM sensors WHERE boiler_id=%s AND kod_itemopc IS NOT NULL", (unit,),
    ).fetchall()}
    sensor_ids = {opc: all_ids[opc] for opc in selected}
    expected_links = set()
    old_equipment = {r["external_id"]: r["name"] for r in conn.execute(
        "SELECT external_id,name FROM equipment WHERE boiler_id=%s", (unit,),
    )}
    for opc, code, name in sorted(links):
        if old_equipment.get(code) != name:
            catalog_changed = True
        identifier = conn.execute(
            """INSERT INTO equipment(boiler_id,external_id,name) VALUES (%s,%s,%s)
            ON CONFLICT(boiler_id,external_id) DO UPDATE SET name=EXCLUDED.name RETURNING id""",
            (unit, code, name),
        ).fetchone()["id"]
        expected_links.add((sensor_ids[opc], identifier))
    existing = conn.execute(
        "SELECT sensor_id,equipment_id FROM sensor_equipment WHERE sensor_id=ANY(%s)",
        (list(sensor_ids.values()),),
    ).fetchall()
    previous_links = {(r["sensor_id"], r["equipment_id"]) for r in existing}
    for association in sorted(previous_links - expected_links):
        conn.execute("DELETE FROM sensor_equipment WHERE sensor_id=%s AND equipment_id=%s", association)
    for association in sorted(expected_links - previous_links):
        conn.execute("INSERT INTO sensor_equipment(sensor_id,equipment_id) VALUES (%s,%s)", association)
    return sensor_ids, catalog_changed or previous_links != expected_links


def timestamp_batch(series, store):
    times = pd.DatetimeIndex(pd.to_datetime(series, errors="raise"))
    if times.hasnans or (times != times.floor("h")).any():
        raise ValueError("TimeValue должен содержать полные часы без пустых дат")
    if times.tz is None:
        times = times.tz_localize(store.settings.timezone, ambiguous="raise", nonexistent="raise")
    return times.tz_convert("UTC").to_pydatetime()


def import_history(conn, store, boiler, unit, ids, *, incremental=False, stop_event=None):
    prior = {row["batch_number"]: row["signature"] for row in conn.execute(
        "SELECT batch_number,signature FROM telemetry_import_batches WHERE boiler_id=%s", (unit,),
    )}
    signatures = {}
    conn.execute("CREATE TEMP TABLE stage_hours(timestamp timestamptz PRIMARY KEY) ON COMMIT DROP")
    conn.execute("""CREATE TEMP TABLE stage_values(
        sensor_id bigint, timestamp timestamptz, value_numeric float8, value_text text,
        PRIMARY KEY(sensor_id,timestamp)) ON COMMIT DROP""")
    parquet = pq.ParquetFile(boiler.data)
    sensors = [sensor for sensor in boiler.sensors if sensor.position is not None]
    columns = ["TimeValue", *(sensor.column for sensor in sensors)]
    measurement_count = hour_count = 0
    last_hour = None
    layout = digest([(sensor.column, ids[sensor.opc], sensor.kind) for sensor in sensors]).encode()
    for number, batch in enumerate(parquet.iter_batches(batch_size=1024, columns=columns)):
        check_stopped(stop_event)
        hours = timestamp_batch(batch.column("TimeValue").to_pandas(), store)
        if len(hours) and ((last_hour is not None and hours[0] <= last_hour)
                           or any(left >= right for left, right in zip(hours, hours[1:]))):
            raise ValueError(f"{boiler.data}: TimeValue должен быть отсортирован и без повторов")
        if len(hours):
            last_hour = hours[-1]
        checksum = hashlib.sha256(layout)
        checksum.update(batch.serialize())
        signature = checksum.hexdigest()
        signatures[number] = signature
        if incremental and prior.get(number) == signature:
            continue
        frame = batch.to_pandas().reindex(columns=columns).drop(columns="TimeValue")
        hour_count += len(hours)
        with conn.cursor().copy("COPY stage_hours(timestamp) FROM STDIN") as copy:
            for at in hours:
                copy.write_row((at,))
        with conn.cursor().copy("COPY stage_values FROM STDIN") as copy:
            for sensor in sensors:
                values = frame[sensor.column]
                if sensor.kind == "numeric":
                    if not pd.api.types.is_numeric_dtype(values):
                        values = pd.to_numeric(
                            values.astype("string").str.replace(",", ".", regex=False), errors="raise",
                        )
                    for at, value in zip(hours, values):
                        if pd.notna(value) and math.isfinite(value):
                            copy.write_row((ids[sensor.opc], at, float(value), None))
                            measurement_count += 1
                else:
                    for at, value in zip(hours, values):
                        if pd.notna(value):
                            copy.write_row((ids[sensor.opc], at, None, str(value)))
                            measurement_count += 1
    if not signatures:
        raise ValueError(f"{boiler.data}: файл не содержит часовых данных")
    check_stopped(stop_event)
    first_changed = None
    if hour_count:
        first_changed = conn.execute(
            """WITH new_hours AS (
                 INSERT INTO telemetry_hours(boiler_id,timestamp)
                 SELECT %s,timestamp FROM stage_hours ON CONFLICT DO NOTHING RETURNING timestamp
               ), changed AS (
                 INSERT INTO sensor_measurements SELECT * FROM stage_values
                 ON CONFLICT(sensor_id,timestamp) DO UPDATE SET
                   value_numeric=EXCLUDED.value_numeric,value_text=EXCLUDED.value_text
                 WHERE (sensor_measurements.value_numeric,sensor_measurements.value_text)
                    IS DISTINCT FROM (EXCLUDED.value_numeric,EXCLUDED.value_text)
                 RETURNING timestamp
               ), removed AS (
                 DELETE FROM sensor_measurements m USING stage_hours h
                 WHERE m.sensor_id=ANY(%s) AND m.timestamp=h.timestamp AND NOT EXISTS(
                     SELECT 1 FROM stage_values v WHERE (v.sensor_id,v.timestamp)=(m.sensor_id,m.timestamp))
                 RETURNING m.timestamp
               )
               SELECT LEAST((SELECT min(timestamp) FROM new_hours), (SELECT min(timestamp) FROM changed),
                            (SELECT min(timestamp) FROM removed)) AS first_changed""",
            (unit, [ids[sensor.opc] for sensor in sensors]),
        ).fetchone()["first_changed"]
    with conn.cursor() as cursor:
        cursor.executemany(
            """INSERT INTO telemetry_import_batches(boiler_id,batch_number,signature) VALUES (%s,%s,%s)
               ON CONFLICT(boiler_id,batch_number) DO UPDATE SET signature=EXCLUDED.signature""",
            [(unit, number, token) for number, token in signatures.items() if prior.get(number) != token],
        )
    conn.execute("DELETE FROM telemetry_import_batches WHERE boiler_id=%s AND batch_number >= %s",
                 (unit, len(signatures)))
    return hour_count, measurement_count, first_changed


def publish_telemetry_revision(conn, boiler_id, first_changed, *, catalog_changed=False, restored=False):
    revision = conn.execute(
        """INSERT INTO telemetry_revisions(boiler_id) VALUES (%s)
        ON CONFLICT(boiler_id) DO UPDATE SET revision=telemetry_revisions.revision+1 WHERE %s
        RETURNING revision""",
        (boiler_id, first_changed is not None or catalog_changed),
    ).fetchone()
    if revision:
        conn.execute(
            "INSERT INTO telemetry_revision_changes(boiler_id,revision,changed_from) VALUES (%s,%s,%s)",
            (boiler_id, revision["revision"], None if catalog_changed else first_changed),
        )
    if restored and first_changed is not None:
        conn.execute("""
            INSERT INTO hourly_recalculation_requests(boiler_id, first_hour) VALUES (%s,%s)
            ON CONFLICT (boiler_id) DO UPDATE SET
            first_hour=LEAST(hourly_recalculation_requests.first_hour, EXCLUDED.first_hour)
        """, (boiler_id, first_changed))
    if catalog_changed:
        conn.execute("DELETE FROM hourly_backfill WHERE boiler_id=%s", (boiler_id,))
    elif first_changed is not None:
        conn.execute("DELETE FROM hourly_backfill WHERE boiler_id=%s AND timestamp >= %s",
                     (boiler_id, first_changed))


def import_boiler(store, boiler, links, *, incremental=False, fingerprint=None, expected=None,
                  catalog_only=False, stop_event=None):
    with store.connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_number("monitoring/import"),))
        check_stopped(stop_event)
        if fingerprint is not None and fingerprint() != expected:
            raise RuntimeError(f"Файлы {boiler.boiler_name} изменились перед импортом")
        unit = boiler.registry_id
        if incremental and expected is not None and conn.execute(
            "SELECT 1 FROM telemetry_import_checkpoints WHERE boiler_id=%s AND signature=%s",
            (unit, expected),
        ).fetchone():
            return 0, 0
        ids, catalog_changed = upsert_channels(conn, boiler, links)
        if catalog_only:
            hours, count, first_changed = 0, 0, None
        else:
            hours, count, first_changed = import_history(
                conn, store, boiler, unit, ids, incremental=incremental, stop_event=stop_event,
            )
        check_stopped(stop_event)
        if fingerprint is not None and fingerprint() != expected:
            raise RuntimeError(f"Файлы {boiler.boiler_name} изменились во время импорта")
        publish_telemetry_revision(conn, unit, first_changed, catalog_changed=catalog_changed)
        if expected is not None:
            conn.execute(
                """INSERT INTO telemetry_import_checkpoints(boiler_id,signature) VALUES (%s,%s)
                   ON CONFLICT(boiler_id) DO UPDATE SET signature=EXCLUDED.signature, imported_at=now()""",
                (unit, expected),
            )
    return hours, count


def source_fingerprint(row, root, links, timezone, *, legacy=False):
    files = []
    for path in (*input_paths(row, root), links):
        stat = path.stat()
        files.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return digest([timezone, files] if legacy else ["kod_itemopc_catalog", timezone, files])


def import_sources(store, args, *, stop_event=None):
    rows = input_sources(store, args.boiler_id)
    fingerprints = {
        row["registry_id"]: (
            lambda item=row: source_fingerprint(item, args.root, args.links, store.settings.timezone)
        )
        for row in rows
    }
    selected = {name: fingerprint() for name, fingerprint in fingerprints.items()}
    catalog_only = set()
    if args.watch:
        with store.connection() as conn:
            saved = {r["boiler_id"]: r["signature"] for r in conn.execute(
                "SELECT boiler_id,signature FROM telemetry_import_checkpoints",
            )}
        selected = {unit: value for unit, value in selected.items() if value != saved.get(unit)}
        if not selected:
            return
        catalog_only = {
            row["registry_id"] for row in rows
            if row["registry_id"] in selected and saved.get(row["registry_id"]) == source_fingerprint(
                row, args.root, args.links, store.settings.timezone, legacy=True,
            )
        }
    boilers = load_inputs(store, args.root, rows=rows)
    links, unmatched = equipment_links(boilers, args.links)
    for line, value in unmatched[:30]:
        logger.warning("Строка связи %s: канал не найден: %s", line, value)
    if unmatched and not args.allow_unmatched_links:
        raise ValueError(f"Несопоставленных строк в файле связей: {len(unmatched)}")
    for boiler in boilers:
        check_stopped(stop_event)
        if boiler.scope not in selected:
            continue
        without_column = sum(sensor.position is None for sensor in boiler.sensors)
        print(
            f"{boiler.station_name} / {boiler.boiler_name}: {len(boiler.sensors)} датчиков, "
            f"{without_column} без столбца в Parquet, {len(links[boiler.scope])} связей", flush=True,
        )
        if args.check:
            continue
        try:
            hours, count = import_boiler(
                store, boiler, links[boiler.scope], incremental=args.watch,
                fingerprint=fingerprints[boiler.scope], expected=selected[boiler.scope],
                catalog_only=boiler.scope in catalog_only, stop_event=stop_event,
            )
        except ImportStopped:
            raise
        except (DatabaseUnavailable, OSError, ValueError, RuntimeError) as error:
            if not args.watch:
                raise
            logger.warning("%s: импорт будет повторён: %s", boiler.boiler_name, error)
        else:
            if boiler.scope in catalog_only:
                print(f"{boiler.boiler_name}: справочник обновлён, история уже загружена", flush=True)
            else:
                print(f"{boiler.boiler_name}: проверено {hours:,} часов, {count:,} значений", flush=True)


def poll_interval():
    interval = float(os.getenv("TELEMETRY_IMPORT_POLL_SECONDS", "60"))
    if not math.isfinite(interval) or interval < 1:
        raise ValueError("TELEMETRY_IMPORT_POLL_SECONDS должен быть не меньше 1")
    return interval


def watch_sources(store, args, interval, stop_event):
    while not stop_event.is_set():
        try:
            import_sources(store, args, stop_event=stop_event)
        except ImportStopped:
            return
        except (DatabaseUnavailable, OSError, ValueError, RuntimeError) as error:
            logger.warning("Импорт будет повторён: %s", error)
        stop_event.wait(interval)


class TelemetryImportWorker:
    def __init__(self, store, args, interval):
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=watch_sources, args=(store, args, interval, self.stop_event),
            name="telemetry-import", daemon=True,
        )

    @classmethod
    def from_env(cls, store, root, default_links):
        enabled = os.getenv("TELEMETRY_IMPORT_ENABLED", "false").strip().lower()
        if enabled in {"false", "0", ""}:
            return None
        if enabled not in {"true", "1"}:
            raise ValueError("TELEMETRY_IMPORT_ENABLED: true или false")
        if not store.enabled:
            raise ValueError("Для TELEMETRY_IMPORT_ENABLED=true нужен POSTGRES_ENABLED=true")
        configured = os.getenv("TELEMETRY_LINKS_FILE", "").strip()
        links = source_path(root, configured) if configured else default_links
        args = argparse.Namespace(
            boiler_id=[], root=root, links=links, watch=True, check=False, allow_unmatched_links=False,
        )
        return cls(store, args, poll_interval())

    def start(self):
        logger.info("Запуск встроенного импорта телеметрии")
        self.thread.start()

    def stop(self, timeout=10):
        self.stop_event.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=timeout)
        return self.thread.is_alive()
