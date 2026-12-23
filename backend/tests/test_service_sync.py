"""Service boundaries and warehouse scheduling without network access."""

import os
import threading
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
from data_service import app as data_service
from data_service import warehouse as wh
from fastapi.testclient import TestClient
from ml_service.jobs.observation_worker import ObservationWorker
from ml_service.regression.types import M_RUN, M_STOP, no_estimate_reason


class WarehouseTests(unittest.TestCase):
    def test_disabled_service_and_command_do_not_connect(self):
        env = {"KHD_ENABLED": "false", "KHD_HOST": "unused", "TELEMETRY_IMPORT_ENABLED": "false"}
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(data_service, "PostgresStore") as local,
            patch.object(wh, "PostgresStore") as manual,
            patch.object(wh.psycopg, "connect") as connect,
        ):
            with TestClient(data_service.app) as client:
                response = client.get("/health")
                self.assertEqual(response.json()["warehouse"], {"state": "disabled"})
            with patch("sys.argv", ["warehouse", "--once"]), patch.object(wh.logging, "basicConfig"):
                wh.main()
            local.return_value.close.assert_called_once()
            manual.assert_not_called()
            connect.assert_not_called()

    def test_mutually_exclusive_importers(self):
        with (
            patch.dict(os.environ, {"KHD_ENABLED": "true", "TELEMETRY_IMPORT_ENABLED": "true"}, clear=True),
            patch.object(data_service, "PostgresStore"),
            patch.object(data_service, "warehouse_loop") as loop,
            self.assertRaisesRegex(ValueError, "KHD_ENABLED.*TELEMETRY_IMPORT_ENABLED"),
            TestClient(data_service.app),
        ):
            self.fail("Conflicting importers started")
        loop.assert_not_called()

    def test_no_repeated_overlap_while_remote_feed_stalls(self):
        target = pd.Timestamp("2026-01-01T10:00:00Z")
        conn = MagicMock()
        conn.execute.return_value.fetchone.return_value = {"start_at": target - wh.HOUR, "through_at": target}
        with patch.object(wh, "write_hours") as write:
            wh.sync_boiler(conn, None, {}, 1, target, None, MagicMock(), threading.Event(), refresh=False)
            write.assert_not_called()

    def test_switch(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(wh.warehouse_enabled())
            os.environ["KHD_ENABLED"] = " TRUE "
            self.assertTrue(wh.warehouse_enabled())
            os.environ["KHD_ENABLED"] = "tru"
            with self.assertRaisesRegex(ValueError, "KHD_ENABLED"):
                wh.warehouse_enabled()

    def test_retry_until_complete_then_wait_for_next_hour(self):
        settings, stop, status = MagicMock(), MagicMock(), {}
        stop.is_set.side_effect = [False, False, False, True]
        settings.through.return_value = pd.Timestamp("2026-01-01T10:00:00Z")
        with patch.object(wh, "sync_once", side_effect=[False, True]) as sync:
            wh.warehouse_loop(MagicMock(), settings, stop, status)
        self.assertEqual(sync.call_count, 2)
        self.assertEqual(status["state"], "current")
        self.assertEqual(status["completed"], status["target"])

    def test_incomplete_batch_or_late_source_is_not_success(self):
        target = pd.Timestamp("2026-01-01T10:00:00Z")
        store, settings = MagicMock(), MagicMock()
        store.connection.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = {
            "ok": True, "start_at": target - 2 * wh.HOUR, "through_at": target - 2 * wh.HOUR,
        }
        settings.repair_gaps = False
        settings.connection = {}
        settings.timezone = "UTC"
        sensors = {1: [{"boiler_id": 1, "kod_itemopc": "42"}]}
        with patch.object(wh, "warehouse_sensors", return_value=sensors), patch.object(
            wh.psycopg, "connect"
        ), patch.object(wh, "OpcWarehouse") as source, patch.object(wh, "sync_boiler") as batch:
            source.return_value.scoped = False
            source.return_value.inventory.return_value = {"42": "signal"}
            for observed, last, expected in [
                (None, None, False),
                (target, target - wh.HOUR, False),
                (target - wh.HOUR, target - wh.HOUR, False),
                (target, target, True),
            ]:
                source.return_value.latest_hour.return_value = observed
                batch.return_value = (target - 2 * wh.HOUR, last, 1)
                self.assertIs(wh.sync_once(store, settings, target, threading.Event()), expected)

    def test_second_boiler_cannot_advance_the_first(self):
        target = pd.Timestamp("2026-01-01T10:00:00Z")
        store, settings = MagicMock(), MagicMock()
        settings.connection, settings.timezone = {}, "UTC"
        sensors = {n: [{"boiler_id": n, "boiler_name": f"КА-{n}", "kod_itemopc": str(n)}] for n in (1, 2)}
        with (
            patch.dict(os.environ, KHD_SOURCE_SYSTEM_ID_1_2="151"),
            patch.object(wh, "warehouse_sensors", return_value=sensors),
            patch.object(wh, "sync_position", return_value=(target - wh.HOUR, target - wh.HOUR, True)),
            patch.object(wh.psycopg, "connect"),
            patch.object(wh, "OpcWarehouse") as factory,
            patch.object(wh, "sync_boiler", return_value=None) as batch,
        ):
            src = factory.return_value
            src.scoped = True
            src.inventory.return_value = {"1": "КА-1", "2": "КА-2"}
            src.latest_hour.side_effect = [None, target]
            self.assertFalse(wh.sync_once(store, settings, target, threading.Event()))
            self.assertEqual([call.args[0] for call in src.latest_hour.call_args_list], [["1"], ["2"]])
            self.assertEqual([call.args[3] for call in batch.call_args_list], [2])
            src.latest_hour.reset_mock()
            src.latest_hour.side_effect = [target]
            settings.repair_gaps = False
            with patch.object(wh, "sync_position", return_value=(target - wh.HOUR, target, True)):
                self.assertTrue(wh.sync_once(store, settings, target, threading.Event(), finished={2: target}))
            self.assertEqual([call.args[0] for call in src.latest_hour.call_args_list], [["1"]])

    def test_closed_hour_is_included_without_future_hours(self):
        store, fleet, backlog = MagicMock(), MagicMock(), MagicMock()
        store.settings.timezone = "Asia/Irkutsk"
        fleet.boilers = [MagicMock()]
        backlog.due.return_value = []
        worker = ObservationWorker(store, fleet, MagicMock(), backlog=backlog, recipe=lambda _: "v")
        now = pd.Timestamp("2026-12-23T11:13:00+08:00")
        with patch("ml_service.jobs.observation_worker.pd.Timestamp") as clock:
            clock.now.return_value = now
            worker.tick()
        self.assertEqual(backlog.due.call_args.args[2], pd.Timestamp("2026-12-23 12:00"))

    def test_no_score_explanation(self):
        model = MagicMock(cfg={"run_col": "Пар"}, checked=["a", "b"])
        self.assertIn("нет значения нагрузки", no_estimate_reason(M_STOP, model, {}, {}))
        self.assertEqual(no_estimate_reason(M_STOP, model, {"Пар": 0}, {}), "котёл стоит")
        reason = no_estimate_reason(M_RUN, model, {"Пар": 180, "a": 0}, {"покрытие": .35}, ["b"])
        self.assertIn("35.0%", reason)
        self.assertIn("1 из 2", reason)
