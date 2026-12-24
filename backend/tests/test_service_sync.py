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
    def test_gap_worker_yields_to_live_and_retries_only_failed_boiler(self):
        settings, store, stop = MagicMock(), MagicMock(), MagicMock()
        settings.connection = {}
        stop.is_set.return_value = False
        idle = threading.Event()
        idle.set()
        stop.wait.side_effect = lambda seconds: idle.set()
        deadlines, visits = {}, []
        channels = {b: {str(b): {"boiler_id": b, "boiler_name": f"КА-{b}"}} for b in (1, 2, 3)}

        def scan(conn, source, scope, pending, target, db, cfg, event, checked, *, completed):
            self.assertTrue(idle.is_set())
            visits.append(sorted(pending))
            if len(visits) == 1:
                idle.clear()
                checked.add(2)  # boiler 1 failed, boiler 2 has more history
            else:
                checked.update(pending)
                completed.update(pending)

        with (
            patch.object(wh, "warehouse_sensors", return_value=channels),
            patch.object(wh, "match_channels", return_value=channels),
            patch.object(wh.psycopg, "connect"),
            patch.object(wh, "OpcWarehouse") as factory,
            patch.object(wh, "repair_history", side_effect=scan),
            patch.object(wh, "monotonic", return_value=100),
        ):
            factory.return_value.scoped = factory.return_value.use_dictionary = False
            wake = wh._gap_rounds(store, settings, stop, idle, {}, deadlines)
            self.assertEqual(visits, [[1, 2], [3], [2]])
            stop.wait.assert_called_once_with(1)
            self.assertEqual(wake, 400)
            self.assertEqual(deadlines, {1: 400, 2: 3700, 3: 3700})

    def test_gap_start_and_persistent_cursor(self):
        env = {"KHD_HOST": "test", "KHD_USER": "test", "KHD_GAP_REPAIR_ENABLED": "true",
               "KHD_GAP_REPAIR_FROM": "2026-12-01", "KHD_BATCH_HOURS": "24"}
        with patch.dict(os.environ, env, clear=True):
            cfg = wh.WarehouseSettings.from_env("Asia/Irkutsk")
            os.environ["KHD_GAP_REPAIR_FROM"] = "2026-12-01 12:30"
            with self.assertRaisesRegex(ValueError, "KHD_GAP_REPAIR_FROM"):
                wh.WarehouseSettings.from_env("Asia/Irkutsk")
        first = pd.Timestamp("2026-11-30 16:00Z")
        self.assertEqual(cfg.gap_from, first)
        db = MagicMock()
        target = first + 28 * wh.HOUR
        last = target - 2 * wh.HOUR
        db.execute.return_value.fetchone.side_effect = [
            None, {"next_hour": first + 24 * wh.HOUR, "pass_end": last},
            {"next_hour": last + wh.HOUR, "pass_end": last}]
        self.assertEqual(wh.gap_window(db, 1, target, cfg),
                         (first, first - wh.HOUR, first + 23 * wh.HOUR, last))
        self.assertEqual(wh.gap_window(db, 1, target + wh.HOUR, cfg),
                         (first, first + 23 * wh.HOUR, last, last))
        self.assertEqual(wh.gap_window(db, 1, target + wh.HOUR, cfg)[1], first - wh.HOUR)
        self.assertIsNone(wh.gap_window(db, 1, first, cfg))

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

    def test_stalled_source_waits_without_rereading_finished_boilers(self):
        target = pd.Timestamp("2026-01-01 10:00Z")
        settings, store, stop = MagicMock(), MagicMock(), MagicMock()
        settings.connection, settings.timezone = {}, "UTC"
        settings.repair_gaps = False
        settings.through.side_effect = [target] * 4 + [target + wh.HOUR]
        stop.is_set.side_effect = lambda: stop.wait.call_count >= 5
        sensors = {n: [{"boiler_id": n, "boiler_name": f"КА-{n}", "kod_itemopc": str(n)}] for n in (1, 2)}
        status = {}
        with (
            patch.object(wh, "warehouse_sensors", return_value=sensors) as catalog,
            patch.object(wh, "sync_position", return_value=(target - 2 * wh.HOUR, target, True)),
            patch.object(wh.psycopg, "connect"),
            patch.object(wh, "OpcWarehouse") as factory,
            patch.object(wh, "sync_boiler", return_value=None) as batch,
            patch.object(wh, "monotonic", side_effect=lambda: [0, 60, 240, 300, 360][stop.wait.call_count]),
        ):
            src = factory.return_value
            src.scoped = False
            src.inventory.return_value = {"1": "КА-1", "2": "КА-2"}
            src.latest_hour.side_effect = [target, None, None, target + wh.HOUR, None]
            batch.side_effect = [None, (target, target + wh.HOUR, 1)]
            wh.warehouse_loop(store, settings, stop, status)
        self.assertEqual(catalog.call_count, 3)
        self.assertEqual([c.args[0] for c in src.latest_hour.call_args_list], [["1"], ["2"], ["2"], ["1"], ["2"]])
        self.assertEqual([c.args[3] for c in batch.call_args_list], [1, 1])
        self.assertEqual(status["finished_boilers"], [1])
        self.assertEqual(status["waiting_boilers"], [2])
        self.assertEqual(status["state"], "pending")

    def test_history_uses_local_watermarks_once_per_target_while_feed_is_late(self):
        target = pd.Timestamp("2026-12-01 12:00Z")
        settings, store = MagicMock(), MagicMock()
        settings.connection = {}
        settings.repair_gaps = True
        settings.group_read = False
        settings.timezone = "UTC"
        sensors = {b: [{"boiler_id": b, "kod_itemopc": str(b)}] for b in (1, 2)}
        marks = {1: target, 2: target - 4 * wh.HOUR}
        schedule = wh.PollSchedule()
        with (
            patch.object(wh, "warehouse_sensors", return_value=sensors),
            patch.object(wh, "sync_position", side_effect=lambda c, b, *_: (target - 10 * wh.HOUR, marks[b], True)),
            patch.object(wh.psycopg, "connect"),
            patch.object(wh, "OpcWarehouse") as factory,
            patch.object(wh, "sync_boiler", return_value=None),
            patch.object(wh, "plan_gap", return_value=None) as repair,
        ):
            source = factory.return_value
            source.scoped = False
            source.inventory.return_value = {"1": "КА-1", "2": "КА-2"}
            source.latest_hour.side_effect = [target, None]
            finished = {}
            for _ in range(2):
                self.assertFalse(wh.sync_once(store, settings, target, threading.Event(),
                                              schedule=schedule, finished=finished))
            self.assertEqual([c.args[1:4:2] for c in repair.call_args_list], list(marks.items()))
            self.assertEqual(finished, {1: target})

    def test_other_boiler_keeps_loading_while_one_is_stalled(self):
        target = pd.Timestamp("2026-01-01 10:00Z")
        schedule = wh.PollSchedule(boilers={1, 2})
        with patch.object(wh, "monotonic", return_value=100):
            schedule.defer(1, target - wh.HOUR)
            self.assertTrue(schedule.ready({}, target))
            self.assertFalse(schedule.ready({2: target}, target))
        with patch.object(wh, "monotonic", return_value=400):
            self.assertTrue(schedule.ready({2: target}, target))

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
        hour = {"aakr_local_scale_coverage": 0, "aakr_supported": True,
                "aakr_context_distance": 1.294016, "aakr_support_limit": 1.83037}
        self.assertIn("локальный разброс", no_estimate_reason(M_RUN, model, {"Пар": 180}, hour))
        hour.update(aakr_supported=False, aakr_context_distance=2.0)
        self.assertIn("вне обученной области", no_estimate_reason(M_RUN, model, {"Пар": 180}, hour))
