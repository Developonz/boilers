"""Service boundaries and warehouse scheduling without network access."""

import os
import threading
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
from data_service import app as data_service
from data_service import warehouse as wh
from fastapi.testclient import TestClient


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
