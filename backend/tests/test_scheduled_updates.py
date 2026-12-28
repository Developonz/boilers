"""Check hourly OPC parity and month-effective model selection."""

import json
import os
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pandas as pd
import psycopg
from data_service.audit_channels import audit
from data_service.decode_states import repair
from data_service.fill_channels import fill
from data_service.repair_import import sync_repairs
from data_service.score_report import report
from data_service.fill_history import fill_history
from data_service import warehouse as wh
from data_service.warehouse import OpcWarehouse, PollSchedule, WarehouseSettings, sync_once, write_hours
from ml_service.jobs.monthly_inputs import RepairLabels, write_snapshot
from ml_service.regression.artifacts import deployed_regressor, regressor_candidates
from ml_service.repair_report import report as repair_report
from psycopg import sql
from shared.model_packages.scheduled import release_key, write_index
from shared.storage.database import DatabaseSettings, PostgresStore
from shared.telemetry.repair_states import RepairSnapshots


class ScheduledDeploymentTest(unittest.TestCase):
    def test_broken_classifier_affects_only_its_hours_and_confirmation_tail(self):
        from types import SimpleNamespace
        from ml_service.jobs.history_batch import _risk_block

        hours = pd.date_range("2026-10-01", periods=6, freq="h")
        old, new = Path("old"), Path("new")
        config = {"options": {"alarm_persist_hours": 2}, "preparation": {"step": "1h"},
                  "units": {"KA": {}}, "available_at": str(hours[0])}
        versions = [(hours[0], old, config), (hours[2], new, config)]
        def select(versions, at):
            active = [v for v in versions if v[0] <= at]
            return (*active[-1], .5, "test") if active else None
        head = SimpleNamespace(settings={}, _select=select,
                               _raw=lambda *a, **kw: pd.DataFrame({"TimeValue": hours}))
        runtime = SimpleNamespace(_dashboard_inference_lock=threading.Lock(),
                                  predict=lambda *a, **kw: (pd.DataFrame({"score": .9}, index=hours), []))
        errors = {}
        with patch("ml_service.jobs.history_batch.load_classifier", side_effect=[ValueError("bad export"), runtime]), \
             patch("ml_service.jobs.history_batch.artifact_identity", return_value="ok"):
            result = _risk_block(hours, versions, head, ("db", 1, 0, 0), failures=errors)
        self.assertEqual(set(errors), set(hours[:3]))
        self.assertTrue(result[hours[3]]["confirmed"])

    def test_new_bundle_keeps_previous_hours_on_previous_model(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(
            os.environ, MONTHLY_MODELS_ROOT=folder
        ):
            root = Path(folder).resolve()
            original, previous, current = (root / name for name in ("model", ".monthly/p", ".monthly/c"))
            dates = ["2026-09-01", "2026-10-01", "2026-11-01"]
            for path, date in zip((original, previous, current), dates):
                path.mkdir(parents=True)
                (path / "config.json").write_text(json.dumps({"available_at": date}), encoding="utf-8")
            key = release_key(root, original, "regressor")
            write_index(root, {key: [
                {"folder": ".monthly/p", "active_from": "2026-10-02T10:00:00"},
                {"folder": ".monthly/c", "active_from": "2026-11-02T11:00:00"},
            ]})
            choices = regressor_candidates(original)
            self.assertEqual(deployed_regressor(choices, pd.Timestamp("2026-10-02 09:00")), original)
            self.assertEqual(deployed_regressor(choices, pd.Timestamp("2026-11-02 10:00")), previous)
            self.assertEqual(deployed_regressor(choices, pd.Timestamp("2026-11-02 11:00")), current)


@unittest.skipUnless(os.getenv("TEST_POSTGRES_PORT"), "TEST_POSTGRES_PORT required")
class WarehouseIntegrationTest(unittest.TestCase):
    def test_snapshot_import_and_consumers(self):
        schema = "test_repairs_" + uuid4().hex[:16]
        connection = {
            "host": os.getenv("TEST_POSTGRES_HOST", "127.0.0.1"),
            "port": int(os.environ["TEST_POSTGRES_PORT"]),
            "dbname": os.getenv("TEST_POSTGRES_DB", "postgres"),
            "user": os.getenv("TEST_POSTGRES_USER", "postgres"),
            "password": os.getenv("TEST_POSTGRES_PASSWORD", ""),
        }
        store = PostgresStore(DatabaseSettings(enabled=True, schema=schema, timezone="UTC", **connection))
        options = WarehouseSettings(connection, schema, "UTC", None, None, 10, 2, 24, 1, 24, "")
        with psycopg.connect(**connection, autocommit=True) as admin, patch.dict(
            os.environ, {"KHD_REPAIRS_STATION": "НИТЭЦ"}, clear=True
        ):
            try:
                with store.connection() as conn:
                    conn.execute('''CREATE TABLE source (дата timestamp, "ОбъектПУ" text, "Оборудование" jsonb,
                                    тип_оборудования text, "ТипОбъекта" text)''')
                    conn.execute("""INSERT INTO source VALUES
                        ('2026-01-01','НИТЭЦ','[]','Турбины','ТЭЦ'),
                        ('2026-01-01','НИТЭЦ','[]','Котлы, корпуса','ГЭС'),
                        ('2026-01-01','Другая','[]','Котлы, корпуса','ТЭЦ')""")
                    for day, state in [(1, "ХР"), (2, "Вкл")]:
                        data = [{"Оборудование": "КА-5", "Состояние": state, "Ремонты": [{"Номер заявки": str(day)}]}]
                        kind = "Котлу, корпуса" if day == 1 else "Котлы, корпуса"
                        conn.execute("INSERT INTO source VALUES (%s,%s,%s,%s,'ТЭЦ')",
                                     (f"2026-01-0{day}", "НИТЭЦ", json.dumps(data), kind))
                self.assertEqual(sync_repairs(store, options, "source")["changed"], 2)
                self.assertEqual(sync_repairs(store, options, "source")["changed"], 0)
                lookup = RepairSnapshots(".", store=store, station="НИТЭЦ", shift_hours=5)
                at = pd.Timestamp("2026-01-02 04:00")
                station, boiler = {"name": "Н-ИТЭЦ"}, {"name": "КА-5"}
                self.assertEqual(lookup.lookup(station, boiler, at)["operatingState"], "cold_reserve")
                self.assertEqual(lookup.lookup({}, boiler, at)["operatingStateSource"], "telemetry")
                self.assertEqual(lookup.lookup(station, boiler, at + pd.Timedelta(days=2))["operatingStateSource"], "telemetry")
                with store.connection() as conn:
                    store._boiler(conn, ("1", "ka-5"))
                    conn.execute("UPDATE stations SET name='Н-ИТЭЦ'")
                with patch.dict(os.environ, {"KHD_REPAIRS_TABLE": "source"}), patch("builtins.print") as output:
                    repair_report(store, "2026-01-04 06:00")
                    self.assertIn("устарел", str(output.call_args))
                    self.assertIn("02.01.2026 05:00", str(output.call_args))
                labels = RepairLabels.from_store(store, "НИТЭЦ", at, 5)
                self.assertEqual(list(labels.records[("нитэц", "К-5")]), ["1"])
                with store.connection() as conn:
                    conn.execute("""UPDATE source SET "Оборудование"='[]'""")
                with self.assertRaises(ValueError):
                    sync_repairs(store, options, "source")
                with store.connection() as conn:
                    self.assertEqual(conn.execute("SELECT count(*) AS n FROM repair_snapshots").fetchone()["n"], 2)
            finally:
                store.close()
                admin.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))

    def test_numeric_text_is_repaired_once(self):
        schema = "test_states_" + uuid4().hex[:16]
        connection = {
            "host": os.getenv("TEST_POSTGRES_HOST", "127.0.0.1"),
            "port": int(os.environ["TEST_POSTGRES_PORT"]),
            "dbname": os.getenv("TEST_POSTGRES_DB", "postgres"),
            "user": os.getenv("TEST_POSTGRES_USER", "postgres"),
            "password": os.getenv("TEST_POSTGRES_PASSWORD", ""),
        }
        store = PostgresStore(DatabaseSettings(enabled=True, schema=schema, timezone="UTC", **connection))
        options = WarehouseSettings(connection, schema, "UTC", None, None, 10, 2, 24, 1, 24, "diskret_status")
        with psycopg.connect(**connection, autocommit=True) as admin, patch.dict(
            os.environ, KHD_SOURCE_SYSTEM_ID_1_2="151"
        ):
            try:
                with store.connection() as conn:
                    boiler = store._boiler(conn, ("station", "ka-1"))
                    conn.execute("UPDATE boilers SET name='КА-1' WHERE id=%s", (boiler,))
                    conn.execute("""
                        CREATE TABLE item_opc(source_system_id int, kod_itemopc int, kod_diskret text);
                        CREATE TABLE diskret_status(source_system_id int, kod_diskret int, status_val text, description text);
                        CREATE TABLE value_opc(source_system_id int, kod_itemopc int, curr_status int,
                                               time_value timestamp, curr_value float8, curr_text text);
                        INSERT INTO item_opc VALUES (151,42,'77'),(151,43,NULL);
                        INSERT INTO diskret_status VALUES (151,77,'1.0','Вкл'),(153,77,'1','Стоп');
                        INSERT INTO value_opc VALUES (151,42,192,'2026-01-01 00:00',1,'1'),
                            (151,42,192,'2026-01-01 01:00',1,NULL),
                            (151,42,192,'2026-01-01 02:00',2,'Резерв');
                    """)
                    conn.execute("""INSERT INTO sensors(boiler_id,kod_itemopc,name,source_column,signal_type)
                                    VALUES (%s,'42','МВ','МВ','categorical'),(%s,'43','Пар','Пар','numeric')""",
                                 (boiler, boiler))
                    conn.execute("""
                        INSERT INTO sensor_measurements
                        SELECT id,'2026-01-01'::timestamptz + n*interval '1 hour',NULL,v FROM sensors
                        CROSS JOIN (VALUES (1,'1'),(2,'1.0'),(3,'Резерв'),(4,'9')) x(n,v)
                        WHERE kod_itemopc='42';
                        INSERT INTO sensor_measurements SELECT id,'2026-01-01',1,NULL FROM sensors WHERE kod_itemopc='43';
                    """)
                src = OpcWarehouse(admin, options)
                src.inventory(["42"], "151")
                start = pd.Timestamp("2026-01-01", tz="UTC")
                rows = list(src._read(src.measurements, ["42"], "151", start, start + pd.Timedelta(hours=3)))
                self.assertEqual([r[3] for r in sorted(rows)], ["Вкл", "Вкл", "Резерв"])
                with store.connection() as conn:
                    conn.execute("""
                        INSERT INTO value_opc VALUES
                            (151,43,0,'2026-01-01 00:01',7,NULL),
                            (151,43,192,'2026-01-01 01:50',9,NULL),
                            (153,43,192,'2026-01-01 00:00',8,NULL);
                    """)
                with patch("builtins.print") as log:
                    report(store, 1, 3, "2026-01-01 03:00")
                self.assertIn("час отсутствует в telemetry_hours", str(log.call_args_list))
                for hour, reason in [(1, "нет качества 192"), (2, "покрытием 30 мин"),
                                     (3, "КХД даёт 1 ч, в PostgreSQL меньше")]:
                    with patch("builtins.print") as log:
                        audit(store, options, 1, f"2026-01-01 0{hour}:00", 1, ["43"])
                    self.assertIn(reason, str(log.call_args_list))
                with patch("builtins.print") as log:
                    audit(store, options, 1, "2026-01-01 03:00", 3, [])
                self.assertIn("нет отметки telemetry_hours", str(log.call_args_list))
                for apply in (False, True, True):
                    repair(store, options, apply=apply)
                    with store.connection() as conn:
                        values = conn.execute("SELECT * FROM sensor_measurements ORDER BY timestamp").fetchall()
                        self.assertEqual(values[0]["value_numeric"], 1)
                        expected = ["Вкл", "Вкл"] if apply else ["1", "1.0"]
                        self.assertEqual([v["value_text"] for v in values[1:]], expected + ["Резерв", "9"])
                        self.assertEqual(conn.execute("SELECT count(*) AS n FROM telemetry_revision_changes").fetchone()["n"], int(apply))
                with store.connection() as conn:
                    conn.execute("INSERT INTO telemetry_hours VALUES (%s,'2026-01-01 03:00Z')", (boiler,))
                for apply, count in [(False, 1), (True, 1), (True, 0)]:
                    self.assertEqual(fill(store, options, 1, "2026-01-01 03:00", 3, ["43"], apply=apply), count)
                with store.connection() as conn:
                    values = conn.execute("SELECT value_numeric, value_text FROM sensor_measurements "
                                          "WHERE timestamp='2026-01-01 03:00Z' ORDER BY value_numeric").fetchall()
                    self.assertEqual([r["value_numeric"] for r in values], [9, None])
                    self.assertEqual(values[1]["value_text"], "Резерв")
            finally:
                store.close()
                admin.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))

    def test_group_read_equivalence_late_feed_and_timeout(self):
        schema = "test_group_" + uuid4().hex[:16]
        connection = {"host": os.getenv("TEST_POSTGRES_HOST", "127.0.0.1"),
                          "port": int(os.environ["TEST_POSTGRES_PORT"]),
                          "dbname": os.getenv("TEST_POSTGRES_DB", "postgres"),
                          "user": os.getenv("TEST_POSTGRES_USER", "postgres"),
                          "password": os.getenv("TEST_POSTGRES_PASSWORD", "")}
        store = PostgresStore(DatabaseSettings(enabled=True, schema=schema, timezone="UTC", **connection))
        start = pd.Timestamp("2026-01-01 00:00Z")
        options = WarehouseSettings(connection, schema, "UTC", None, start, 10, 2, 24, 7, 24,
                                    "diskret_status", group_read=True)
        stop = threading.Event()
        with psycopg.connect(**connection, autocommit=True) as admin, patch.dict(
            os.environ, KHD_SOURCE_SYSTEM_ID_1_2="151"
        ):
            try:
                with store.connection() as conn:
                    ids = []
                    for n, kind in [(1, "numeric"), (2, "categorical")]:
                        boiler = store._boiler(conn, ("station", f"ka-{n}"))
                        ids.append(boiler)
                        conn.execute("UPDATE boilers SET name=%s WHERE id=%s", (f"КА-{n}", boiler))
                        conn.execute("""INSERT INTO sensors(boiler_id,kod_itemopc,name,source_column,signal_type)
                                        VALUES (%s,%s,'sensor','sensor',%s)""", (boiler, str(n), kind))
                    conn.execute("""
                        CREATE TABLE item_opc(source_system_id int, kod_itemopc int, kod_diskret int);
                        CREATE TABLE diskret_status(source_system_id int, kod_diskret int, status_val int, description text);
                        CREATE TABLE value_opc(source_system_id int, kod_itemopc int, curr_status int,
                                               time_value timestamp, curr_value float8);
                        INSERT INTO item_opc VALUES (151,1,NULL),(151,2,77);
                        INSERT INTO diskret_status VALUES (151,77,1,'Вкл'),(151,77,0,'Стоп');
                        INSERT INTO value_opc VALUES
                          (151,1,192,'2025-12-31 23:50',10),(151,1,192,'2026-01-01 00:30',20),
                          (151,2,192,'2025-12-31 23:45',1),(151,2,192,'2026-01-01 01:00',0),
                          (151,1,192,'2026-01-01 01:00',100),(151,1,192,'2026-01-01 02:00',200),
                          (151,2,0,'2026-01-01 02:00',1),(153,2,192,'2026-01-01 02:00',1);
                    """)
                first = start + pd.Timedelta(hours=1)
                second = start + pd.Timedelta(hours=2)
                with patch.object(OpcWarehouse, "_read", autospec=True, side_effect=OpcWarehouse._read) as read, \
                     patch.object(OpcWarehouse, "latest_hour", side_effect=AssertionError("extra probe")):
                    self.assertTrue(sync_once(store, options, first, stop))
                    self.assertEqual(read.call_count, 1)
                def results():
                    with store.connection() as conn:
                        return conn.execute("SELECT * FROM sensor_measurements ORDER BY sensor_id,timestamp").fetchall()
                rows = results()
                self.assertEqual([r["value_numeric"] for r in rows], [15, None])
                self.assertEqual(rows[1]["value_text"], "Вкл")
                self.assertTrue(sync_once(store, replace(options, group_read=False), first, stop))
                self.assertEqual(results(), rows)
                self.assertFalse(sync_once(store, options, second, stop))
                with store.connection() as conn:
                    marks = conn.execute("SELECT boiler_id,through_at FROM warehouse_sync_checkpoints").fetchall()
                    self.assertEqual({r["boiler_id"]: r["through_at"] for r in marks}, dict(zip(ids, [second, first])))
                    conn.execute("INSERT INTO value_opc VALUES (151,2,192,'2026-01-01 02:00',1)")
                self.assertIn(second, options.group_pause.values())
                options.group_pause.clear()
                with patch.object(OpcWarehouse, "_stage", side_effect=psycopg.errors.QueryCanceled()), \
                     self.assertLogs("uvicorn.error.warehouse", level="ERROR"):
                    self.assertTrue(sync_once(store, options, second, stop))
                self.assertEqual(results()[-1]["value_text"], "Стоп")
                with store.connection() as conn:
                    conn.execute("""INSERT INTO value_opc VALUES (151,1,192,'2026-01-03',10),
                                                                 (151,2,192,'2026-01-03',0)""")
                end = start + pd.Timedelta(days=2)
                with patch.object(OpcWarehouse, "_read", autospec=True, side_effect=OpcWarehouse._read) as read:
                    self.assertTrue(sync_once(store, options, end, stop))
                    self.assertEqual(read.call_count, 1)
                bulk = results()
                with store.connection() as conn:
                    conn.execute("UPDATE warehouse_sync_checkpoints SET through_at=%s", (second,))
                self.assertTrue(sync_once(store, replace(options, group_read=False), end, stop))
                self.assertEqual(results(), bulk)
                # One streamed read. Older seeds come from the separate last-before query.
                with store.connection() as conn:
                    conn.execute("UPDATE warehouse_sync_checkpoints SET through_at='2026-01-03 06:00Z'")
                    conn.execute("""INSERT INTO value_opc VALUES (151,1,192,'2026-01-03 07:00',99),
                                                                 (151,2,192,'2026-01-03 07:00',1)""")
                late = end + pd.Timedelta(hours=7)
                with patch.object(OpcWarehouse, "_read", autospec=True, side_effect=OpcWarehouse._read) as read:
                    self.assertTrue(sync_once(store, options, late, stop))
                    self.assertEqual(read.call_count, 1)
                recovered = [r for r in results() if r["timestamp"] == late]
                self.assertEqual(recovered[0]["value_numeric"], 10)
                self.assertEqual(recovered[1]["value_text"], "Стоп")
                # Different positions, one stream. Boiler 2 must retain its earlier local value.
                with store.connection() as conn:
                    conn.execute("UPDATE warehouse_sync_checkpoints SET through_at=%s WHERE boiler_id=%s",
                                 (late - pd.Timedelta(hours=2), ids[0]))
                    conn.execute("""INSERT INTO sensor_measurements(sensor_id,timestamp,value_text)
                        SELECT id,'2026-01-03 04:00Z','Архив' FROM sensors WHERE boiler_id=%s""", (ids[1],))
                    conn.execute("""INSERT INTO value_opc VALUES (151,1,192,'2026-01-03 08:00',111),
                                                               (151,2,192,'2026-01-03 08:00',0)""")
                target = late + pd.Timedelta(hours=1)
                with patch.object(OpcWarehouse, "_read", autospec=True, side_effect=OpcWarehouse._read) as read, \
                     patch.object(OpcWarehouse, "latest_hour", side_effect=AssertionError("extra probe")):
                    self.assertTrue(sync_once(store, options, target, stop))
                    self.assertEqual(read.call_count, 1)
                self.assertIn("Архив", [r["value_text"] for r in results()])
                # A warm hourly poll reuses the raw seeds at the overlap boundary.
                with store.connection() as conn:
                    conn.execute("""INSERT INTO value_opc VALUES (151,1,192,'2026-01-03 09:00',123),
                                                               (151,2,192,'2026-01-03 09:00',1)""")
                target += pd.Timedelta(hours=1)
                with patch.object(OpcWarehouse, "_read", autospec=True, side_effect=OpcWarehouse._read) as read:
                    self.assertTrue(sync_once(store, options, target, stop))
                    self.assertEqual(read.call_count, 1)
                    self.assertEqual(read.call_args.args[4], target - pd.Timedelta(hours=3))
                current = [r for r in results() if r["timestamp"] == target]
                self.assertEqual(current[0]["value_numeric"], 111)
                self.assertEqual(current[1]["value_text"], "Стоп")
                with store.connection() as conn:
                    conn.execute("DELETE FROM sensor_measurements WHERE timestamp=%s", (first,))
                # Only boiler 1 has a raw sample during the first hour.
                repair = replace(options, gap_from=first, repair_gaps=True)
                with patch.object(OpcWarehouse, "_read", autospec=True, side_effect=OpcWarehouse._read) as read:
                    self.assertTrue(sync_once(store, repair, target, stop, finished=dict.fromkeys(ids, target)))
                    self.assertEqual(read.call_count, 1)
                    self.assertEqual(set(read.call_args.args[2]), {"1", "2"})
                self.assertEqual([r["value_numeric"] for r in results() if r["timestamp"] == first], [15])
                # A manual pass must also recover fully absent hours, without
                # overwriting existing readings or moving either scheduler cursor.
                def positions():
                    with store.connection() as conn:
                        return [conn.execute(f"SELECT * FROM {name} ORDER BY boiler_id").fetchall()
                                for name in ("warehouse_gap_progress", "warehouse_sync_checkpoints")]
                before = positions()
                with store.connection() as conn:
                    conn.execute("DELETE FROM sensor_measurements WHERE timestamp=%s", (second,))
                    conn.execute("DELETE FROM telemetry_hours WHERE timestamp=%s", (second,))
                manual = replace(options, batch_hours=1, compact_gaps=True, gap_hours=168)
                with patch.object(WarehouseSettings, "through", return_value=target):
                    self.assertEqual(fill_history(store, manual, first, second + pd.Timedelta(hours=1)), 2)
                    self.assertEqual(fill_history(store, manual, first, second + pd.Timedelta(hours=1)), 0)
                self.assertEqual(positions(), before)
                self.assertEqual([r["value_numeric"] for r in results() if r["timestamp"] == second], [100, None])
                # Late corrected sample. Ordinary gap fill preserves the stored
                # value, explicit refresh corrects it once without moving cursors.
                with store.connection() as conn:
                    conn.execute("UPDATE sensor_measurements SET value_numeric=-1 WHERE timestamp=%s AND value_numeric IS NOT NULL", (second,))
                with patch.object(WarehouseSettings, "through", return_value=target):
                    until = second + pd.Timedelta(hours=1)
                    self.assertEqual(fill_history(store, manual, first, until), 0)
                    self.assertEqual(fill_history(store, manual, first, until, refresh=True), 1)
                    self.assertEqual(fill_history(store, manual, first, until, refresh=True), 0)
                self.assertEqual(positions(), before)
                self.assertEqual([r["value_numeric"] for r in results() if r["timestamp"] == second], [100, None])
                # Both boilers delayed: retry with a single probe, then commit only the ready boiler.
                target += pd.Timedelta(hours=1)
                schedule = PollSchedule()
                with self.assertLogs("uvicorn.error.warehouse", level="INFO") as logs:
                    self.assertFalse(sync_once(store, options, target, stop, schedule=schedule))
                self.assertTrue(any("2026-01-03 09:00:00+00:00" in line and "нет качества" in line
                                    for line in logs.output))
                schedule.waiting.clear()
                with patch.object(OpcWarehouse, "_read", side_effect=AssertionError("duplicate batch")), \
                     patch.object(OpcWarehouse, "latest_hour", autospec=True, side_effect=OpcWarehouse.latest_hour) as probe:
                    self.assertFalse(sync_once(store, options, target, stop, schedule=schedule))
                    self.assertEqual(probe.call_count, 1)
                    self.assertEqual(set(probe.call_args.args[1]), {"1", "2"})
                with store.connection() as conn:
                    conn.execute("INSERT INTO value_opc VALUES (151,1,192,'2026-01-03 10:00',150)")
                schedule.waiting.clear()
                finished = {}
                self.assertFalse(sync_once(store, options, target, stop, schedule=schedule, finished=finished))
                self.assertEqual(finished, {ids[0]: target})
            finally:
                store.close()
                admin.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))

    def test_local_dictionary_isolated_by_source(self):
        options = WarehouseSettings(
            connection={}, schema="pg_temp", timezone="UTC", station=None, start=None, lag=10,
            overlap=2, batch_hours=24, batches=1, carry_hours=24, discrete_table="diskret_status",
        )
        with psycopg.connect(
            host=os.getenv("TEST_POSTGRES_HOST", "127.0.0.1"), port=int(os.environ["TEST_POSTGRES_PORT"]),
            dbname=os.getenv("TEST_POSTGRES_DB", "postgres"), user=os.getenv("TEST_POSTGRES_USER", "postgres"),
            password=os.getenv("TEST_POSTGRES_PASSWORD", ""), autocommit=True,
        ) as db, patch.dict(os.environ, KHD_SOURCE_SYSTEM_ID_1_2="15", KHD_SOURCE_SYSTEM_ID_3_4="17"):
            db.execute("""
                CREATE TEMP TABLE item_opc(source_system_id int, kod_itemopc int, kod_diskret int);
                CREATE TEMP TABLE diskret_status(source_system_id int, kod_diskret int, status_val int, description text);
                CREATE TEMP TABLE value_opc(source_system_id int, kod_itemopc int, curr_status int,
                                            time_value timestamptz, curr_value float8);
                INSERT INTO item_opc VALUES (15,42,77),(17,42,77);
                INSERT INTO diskret_status VALUES (15,77,1,'Вкл'),(17,77,1,'Стоп');
                INSERT INTO value_opc VALUES (15,42,192,'2026-01-01 00:50Z',2),
                    (15,42,192,'2026-01-01 00:00Z',1),(17,42,192,'2026-01-01 00:00Z',1);
            """)
            source = OpcWarehouse(db, options)
            start = pd.Timestamp("2026-01-01T00:00Z")
            for boiler, scope, label in [(1, "15", "Вкл"), (3, "17", "Стоп")]:
                self.assertEqual(source.inventory(["42"], scope), {"42": None})
                sensors = {"42": {"id": boiler, "boiler_name": f"КА-{boiler}", "signal_type": "categorical"}}
                rows = list(source.aggregate(sensors, start, start + pd.Timedelta(hours=1), options))
                self.assertEqual([row[3] for row in rows], [label])
                bulk = list(source.batches(sensors, start, start + pd.Timedelta(days=2),
                                           replace(options, batches=2), threading.Event()))
                self.assertEqual(len(bulk), 2)
                self.assertEqual(bulk[0][1][0], rows[0])
                self.assertEqual(len(bulk[0][1]), 24)

    def test_weighted_hour_quality_state_and_checkpoint(self):
        suffix = uuid4().hex[:16]
        target, external = "test_target_" + suffix, "test_khd_" + suffix
        connection = {
            "host": os.getenv("TEST_POSTGRES_HOST", "127.0.0.1"),
            "port": int(os.environ["TEST_POSTGRES_PORT"]),
            "dbname": os.getenv("TEST_POSTGRES_DB", "postgres"),
            "user": os.getenv("TEST_POSTGRES_USER", "postgres"),
            "password": os.getenv("TEST_POSTGRES_PASSWORD", ""),
        }
        store = PostgresStore(DatabaseSettings(enabled=True, schema=target, timezone="UTC", **connection))
        options = WarehouseSettings(
            connection=connection, schema=external, timezone="UTC", station=None,
            start=pd.Timestamp("2026-11-06 10:00Z"), lag=10, overlap=2,
            batch_hours=24, batches=1, carry_hours=24, discrete_table="",
        )
        through = pd.Timestamp("2026-11-06 11:00Z")
        stop = threading.Event()
        with psycopg.connect(**connection, autocommit=True) as admin:
            try:
                admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(external)))
                admin.execute(sql.SQL("SET search_path TO {},public").format(sql.Identifier(external)))
                admin.execute("CREATE TABLE item_opc (kod_itemopc int PRIMARY KEY)")
                admin.execute("""CREATE TABLE value_opc (
                    kod_itemopc integer, time_value timestamp, curr_status int,
                    curr_value double precision, curr_text text
                )""")
                admin.execute("INSERT INTO item_opc VALUES (40), (41)")
                admin.execute("""
                    INSERT INTO value_opc VALUES
                    (40,'2026-11-06 09:45',192,10,NULL), (40,'2026-11-06 10:15',192,20,NULL),
                    (40,'2026-11-06 10:30',0,1000,NULL), (40,'2026-11-06 10:45',192,40,NULL),
                    (40,'2026-11-06 11:00',192,50,NULL),
                    (41,'2026-11-06 09:50',192,0,'Стоп'), (41,'2026-11-06 10:05',192,1,'Вкл'),
                    (41,'2026-11-06 10:40',192,0,'Стоп')
                """)
                with store.connection() as conn:
                    boiler = store._boiler(conn, ("station", "ka-5"))
                    conn.execute("""
                        INSERT INTO sensors(boiler_id,kod_itemopc,name,source_column,signal_type)
                        VALUES (%s,'40','Пар','Пар','numeric'),(%s,'41','МВ','МВ','categorical')
                    """, (boiler, boiler))
                sync_once(store, options, through, stop)
                with store.connection() as conn:
                    rows = conn.execute("""SELECT timestamp,value_numeric,value_text
                        FROM sensor_measurements ORDER BY sensor_id""").fetchall()
                    self.assertEqual([row["timestamp"] for row in rows], [through] * 2)
                    self.assertAlmostEqual(rows[0]["value_numeric"], 22.5)
                    self.assertEqual(rows[1]["value_text"], "Вкл")
                sync_once(store, options, through, stop)
                with store.connection() as conn:
                    self.assertEqual(conn.execute("SELECT revision FROM telemetry_revisions").fetchone()["revision"], 1)
                with store.connection() as conn:
                    write_hours(conn, [], boiler, through - pd.Timedelta(hours=1), through)
                    self.assertEqual(conn.execute("SELECT timestamp,value_numeric,value_text "
                                                  "FROM sensor_measurements ORDER BY sensor_id").fetchall(), rows)
                    self.assertEqual(conn.execute("SELECT revision FROM telemetry_revisions").fetchone()["revision"], 1)
                admin.execute("UPDATE value_opc SET curr_value=24 WHERE time_value='2026-11-06 10:15'")
                sync_once(store, options, through, stop)
                with store.connection() as conn:
                    value = conn.execute("SELECT value_numeric FROM sensor_measurements WHERE value_numeric IS NOT NULL")
                    self.assertAlmostEqual(value.fetchone()["value_numeric"], 24.5)
                    self.assertEqual(conn.execute("SELECT revision FROM telemetry_revisions").fetchone()["revision"], 2)
                    mark = conn.execute("SELECT through_at FROM warehouse_sync_checkpoints").fetchone()
                    self.assertEqual(mark["through_at"], through)
                    conn.execute("INSERT INTO telemetry_hours(boiler_id,timestamp) VALUES (%s,%s)",
                                 (boiler, through - pd.Timedelta(hours=1)))
                with tempfile.TemporaryDirectory() as directory:
                    folder = Path(directory)
                    repairs, snapshot = folder / "repairs.csv", folder / "training.parquet"
                    pd.DataFrame({"Дата": ["2026-11-06"], "Оборудование": ["[]"]}).to_csv(
                        repairs, index=False, encoding="utf-8",
                    )
                    cutoff = through.tz_localize(None)
                    labels = RepairLabels(repairs, cutoff, 0)
                    write_snapshot(store, {"registry_id": boiler, "options": {}, "tpp_name": "station"},
                                   "К-5", cutoff, snapshot, labels)
                    frame = pd.read_parquet(snapshot)
                    self.assertEqual(frame["Состояние"].tolist(), ["Работа", "Работа"])
                    self.assertEqual(frame["МВ"].iloc[-1], "Вкл")
                    self.assertAlmostEqual(frame["Пар"].iloc[-1], 24.5)
                # An empty timestamp, a missing timestamp and a carry-only hour before
                # the initial checkpoint. A populated hour must stay untouched.
                with store.connection() as conn:
                    conn.execute("""INSERT INTO telemetry_hours(boiler_id,timestamp)
                        VALUES (%s,'2026-11-06 05:00Z'),(%s,'2026-11-06 07:00Z')""", (boiler, boiler))
                    conn.execute("""INSERT INTO sensor_measurements(sensor_id,timestamp,value_numeric)
                        SELECT id,'2026-11-06 05:00Z',99 FROM sensors WHERE kod_itemopc='40'""")
                admin.execute("""INSERT INTO value_opc VALUES
                    (40,'2026-11-06 05:00',192,10,NULL),(40,'2026-11-06 06:00',192,20,NULL),
                    (40,'2026-11-06 08:00',0,30,NULL)""")
                repair = replace(options, repair_gaps=True)
                sync_once(store, repair, through, stop)
                with store.connection() as conn:
                    rows = conn.execute("""SELECT value_numeric FROM sensor_measurements
                        WHERE timestamp < '2026-11-06 10:00Z' ORDER BY timestamp""").fetchall()
                    self.assertEqual([r["value_numeric"] for r in rows], [99, 10, 20])
                    self.assertEqual(conn.execute("SELECT through_at FROM warehouse_sync_checkpoints").fetchone()["through_at"], through)
                    self.assertEqual(conn.execute("SELECT revision FROM telemetry_revisions").fetchone()["revision"], 3)
                admin.execute("INSERT INTO value_opc VALUES (40,'2026-11-06 07:00',192,42,NULL)")
                sync_once(store, repair, through, stop)
                with store.connection() as conn:
                    row = conn.execute("""SELECT value_numeric FROM sensor_measurements
                        WHERE timestamp='2026-11-06 08:00Z'""").fetchone()
                    self.assertEqual(row["value_numeric"], 42)
                # Only the missing state may be filled. The earlier hour is outside the configured range.
                admin.execute("INSERT INTO value_opc VALUES (41,'2026-09-01 00:00',192,1,'Вкл')")
                repair = replace(options, repair_gaps=True, gap_from=pd.Timestamp("2026-11-06 06:00Z"))
                sync_once(store, repair, through, stop)
                with store.connection() as conn:
                    states = conn.execute("""SELECT timestamp FROM sensor_measurements
                        WHERE value_text='Вкл' AND timestamp<'2026-11-06 10:00Z' ORDER BY timestamp""").fetchall()
                    self.assertEqual([r["timestamp"].hour for r in states], [6, 7, 8])
                    cursor = conn.execute("SELECT next_hour FROM warehouse_gap_progress").fetchone()
                    self.assertEqual(cursor["next_hour"], through - pd.Timedelta(hours=1))
                    self.assertEqual(conn.execute("SELECT through_at FROM warehouse_sync_checkpoints").fetchone()["through_at"], through)
                # Resume a partially completed pass, advancing the remaining three
                # one-hour batches immediately and then sleeping for one hour.
                with store.connection() as conn:
                    conn.execute("UPDATE warehouse_gap_progress SET next_hour='2026-11-06 07:00Z'")
                    conn.execute("DELETE FROM sensor_measurements WHERE timestamp='2026-11-06 08:00Z'")
                idle = threading.Event()
                idle.set()
                with (patch.object(wh, "monotonic", return_value=100),
                      patch.object(WarehouseSettings, "through", return_value=through),
                      patch.object(wh, "finish_gap", wraps=wh.finish_gap) as commit):
                    wake = wh._gap_rounds(store, replace(repair, batch_hours=1), stop, idle, {}, {})
                    self.assertEqual(wake, 3700)
                    self.assertEqual([call.args[1].window[2].hour for call in commit.call_args_list], [7, 8, 9])
                with store.connection() as conn:
                    restored = conn.execute("SELECT value_numeric FROM sensor_measurements "
                                            "WHERE timestamp='2026-11-06 08:00Z' AND value_numeric IS NOT NULL")
                    self.assertEqual(restored.fetchone()["value_numeric"], 42)
                    self.assertEqual(conn.execute("SELECT through_at FROM warehouse_sync_checkpoints").fetchone()["through_at"], through)
            finally:
                store.close()
                for name in (target, external):
                    admin.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(name)))
