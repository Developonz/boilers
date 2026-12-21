"""Check hourly OPC parity and month-effective model selection."""

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pandas as pd
import psycopg
from psycopg import sql

from ml_service.jobs.monthly_inputs import RepairLabels, write_snapshot
from shared.model_packages.scheduled import release_key, write_index
from ml_service.regression.artifacts import deployed_regressor, regressor_candidates
from shared.storage.database import DatabaseSettings, PostgresStore
from data_service.warehouse import WarehouseSettings, sync_once


class ScheduledDeploymentTest(unittest.TestCase):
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
    def test_weighted_hour_quality_state_and_checkpoint(self):
        suffix = uuid4().hex[:16]
        target, external = "test_target_" + suffix, "test_khd_" + suffix
        connection = dict(
            host=os.getenv("TEST_POSTGRES_HOST", "127.0.0.1"),
            port=int(os.environ["TEST_POSTGRES_PORT"]),
            dbname=os.getenv("TEST_POSTGRES_DB", "postgres"),
            user=os.getenv("TEST_POSTGRES_USER", "postgres"),
            password=os.getenv("TEST_POSTGRES_PASSWORD", ""),
        )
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
            finally:
                store.close()
                for name in (target, external):
                    admin.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(name)))
