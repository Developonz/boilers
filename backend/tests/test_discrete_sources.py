"""Check local OPC joins, ordering and source isolation."""

import os
import threading
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import pandas as pd
from data_service import warehouse as wh


@patch.dict(os.environ, {}, clear=True)
class TestDiscreteSources(TestCase):
    def source(self, table="diskret_status", text=False, scoped=False):
        self.db = MagicMock()
        self.cursor = self.db.cursor.return_value.__enter__.return_value
        self.settings = SimpleNamespace(
            schema="dw_gen", timezone="UTC", discrete_table=table, carry_hours=24
        )
        metadata = [
            {"koditemopc": "kod_itemopc", "koddiskret": "kod_diskret"},
            {k: k for k in ("koditemopc", "timevalue", "currvalue", "currstatus")},
            {
                "koddiskret": "kod_diskret",
                "statusval": "status_val",
                "description": "description",
                "sourcesystemid": "source_system_id",
            },
        ]
        if scoped:
            metadata[0]["sourcesystemid"] = "source_system_id"
            metadata[1]["sourcesystemid"] = "SourceSystemId"
        if text:
            metadata[1]["currtext"] = "curr_text"
        with patch.object(wh, "column_names", side_effect=metadata):
            return wh.OpcWarehouse(self.db, self.settings)

    def request(self, source, *numbers):
        sensors = {str(n): {"boiler_name": f"КА-{n}"} for n in numbers}
        start = pd.Timestamp("2026-01-01", tz="UTC")
        list(source.aggregate(sensors, start, start + wh.HOUR, self.settings))
        statement, params = self.cursor.execute.call_args.args
        query = statement.as_string()
        self.assertEqual(query.count("%s"), len(params))
        return query, params

    def test_every_pair(self):
        source = self.source()
        source.discrete_codes[None, "42"] = 77
        at = pd.Timestamp("2026-01-01", tz="UTC")
        for n in range(1, 9):
            first = n if n % 2 else n - 1
            scope = str(200 + first)
            self.db.execute.return_value.__iter__.return_value = [(77, 1, str(first))]
            self.cursor.__iter__.return_value = [(42, at, 1, None), (42, at, 2, None)]
            rows = list(source._read(source.measurements, ["42"], scope, at, at + wh.HOUR))
            self.assertEqual([r[3] for r in rows], [str(first), None])
        self.assertEqual(len(source.labels), 4)
        self.assertEqual(self.db.execute.call_count, 5)

    def test_local_order_and_carry(self):
        source = self.source(table="")
        start = pd.Timestamp("2026-01-01", tz="UTC")
        sensors = {"42": {"id": 42, "signal_type": "numeric"}}
        rows = [("42", start + wh.HOUR / 2, 30, None), ("42", start, 10, None)]
        for limit in (1, 10):
            ordered = list(wh.local_order(rows, limit))
            self.assertEqual([int(r[2]) for r in ordered], [10, 30])
        with patch.object(source, "_read", side_effect=[[
            ("42", start - wh.HOUR, 12, None), ("42", start - 2 * wh.HOUR, 3, None)
        ], rows, []]) as read:
            first = list(source.aggregate(sensors, start, start + wh.HOUR, self.settings))
            second = list(source.aggregate(sensors, start + wh.HOUR, start + 2 * wh.HOUR, self.settings))
            self.assertEqual(read.call_count, 3)
            self.assertEqual([first[0][2], second[0][2]], [20, 30])

    def test_retry_preserves_seed_and_drops_partial_results(self):
        source = self.source(table="")
        start = pd.Timestamp("2026-01-01", tz="UTC")
        sensors = {"42": {"id": 42, "signal_type": "numeric"}}
        self.settings.carry_hours = 3

        def read(query, codes, source_id, left, right):
            if right <= start:
                yield ("42", start - wh.HOUR, 10, None)
            elif right - left > wh.HOUR:
                yield ("42", start, 99, None)
                raise wh.psycopg.errors.QueryCanceled()
            elif left == start + wh.HOUR:
                yield ("42", left, 20, None)

        with patch.object(source, "_read", read), self.assertLogs(wh.logger, level="WARNING"):
            rows = list(source.aggregate(sensors, start, start + 5 * wh.HOUR, self.settings))
        self.assertEqual([(r[1], r[2]) for r in rows],
                         [(start + n * wh.HOUR, v) for n, v in enumerate([10, 20, 20, 20, 20], 1)])

    def test_bulk_matches_small_windows_and_retries_without_duplicates(self):
        source = self.source(table="")
        start = pd.Timestamp("2026-01-01", tz="UTC")
        end = start + 48 * wh.HOUR
        sensors = {"42": {"id": 42, "signal_type": "numeric"},
                   "43": {"id": 43, "signal_type": "categorical"}}
        self.settings.bulk_hours = 168
        self.settings.batch_hours = 24
        self.settings.batches = 7
        samples = [("42", start + n * wh.HOUR, n, None) for n in (45, 24, 10, 3, -1, -3)]
        samples.extend([("43", start + n * wh.HOUR, n, str(n)) for n in (40, 6, 0)])

        def read(query, codes, scope, left, right):
            yield from (r for r in samples if r[0] in codes and left <= r[1] < right)

        with patch.object(source, "_read", side_effect=read) as calls:
            expected = sorted(source.aggregate(sensors, start, end, self.settings))
            calls.reset_mock()
            batches = list(source.batches(sensors, start, end, self.settings, threading.Event()))
            self.assertEqual(calls.call_count, 1)
            self.assertEqual([b[0] for b in batches], [start + 24 * wh.HOUR, end])
            self.assertEqual(sorted(row for _, rows in batches for row in rows), expected)

        def timeout(query, codes, scope, left, right):
            if right - left > 48 * wh.HOUR:
                yield ("42", start, 999, None)
                raise wh.psycopg.errors.QueryCanceled()
            yield from read(query, codes, scope, left, right)

        with patch.object(source, "_read", timeout), self.assertLogs(wh.logger, level="WARNING"):
            retry = list(source.batches(sensors, start, end, self.settings, threading.Event()))
            self.assertEqual(sorted(row for _, rows in retry for row in rows), expected)

    def test_unlimited_carry_and_restart(self):
        source = self.source(table="", scoped=True)
        start = pd.Timestamp("2026-01-01", tz="UTC")
        old = start - 90 * 24 * wh.HOUR
        sensors = {"42": {"id": 42, "signal_type": "numeric", "boiler_name": "КА-1"},
                   "43": {"id": 43, "signal_type": "categorical", "boiler_name": "КА-1"}}
        os.environ["KHD_SOURCE_SYSTEM_ID_1_2"] = "15"
        self.db.execute.reset_mock()
        self.db.execute.return_value.__iter__.return_value = [(42, old, 10, None), (43, old, 0, "Выкл")]
        with patch.object(source, "_read", return_value=[]):
            rows = list(source.aggregate(sensors, start, start + wh.HOUR, self.settings))
            self.assertEqual({r[0]: r[2:] for r in rows}, {42: (10, None), 43: (None, "Выкл")})
            query, params = self.db.execute.call_args.args
            self.assertEqual(query.as_string().count("%s"), len(params))
            self.assertEqual(params[0], "15")
            self.assertEqual(params[-2:], (192, start - 24 * wh.HOUR))
            source.carry.clear()
            list(source.aggregate(sensors, start + wh.HOUR, start + 2 * wh.HOUR, self.settings))
            self.assertEqual(self.db.execute.call_count, 1)
            source.seed_cache.clear()
            self.settings.bulk_hours = self.settings.batch_hours = 24
            self.settings.batches = 1
            batches = list(source.batches(sensors, start, start + 24 * wh.HOUR, self.settings, threading.Event()))
            self.assertEqual(len(batches[0][1]), 48)
            self.assertEqual(self.db.execute.call_count, 2)

    def test_invalid_source(self):
        source = self.source()
        with self.assertRaisesRegex(ValueError, "KHD_SOURCE_SYSTEM_ID_5_6"):
            self.request(source, 6)
        for numbers in [(1, 3), (9,)]:
            with self.assertRaises(ValueError):
                self.request(source, *numbers)
        self.cursor.execute.assert_not_called()

    def test_empty_source_dictionary(self):
        source = self.source(text=True)
        with self.assertRaisesRegex(ValueError, "source_system_id=15"):
            source.channel_labels(["42"], "15")

    def test_no_dictionary_join(self):
        for source in [self.source(table=""), self.source(text=True)]:
            self.assertNotIn("LEFT JOIN", source.measurements.as_string())

    def test_all_queries_are_scoped(self):
        os.environ["KHD_SOURCE_SYSTEM_ID_1_2"] = "15"
        for table in ("diskret_status", ""):
            source = self.source(table=table, scoped=True)
            self.db.execute.return_value.fetchall.return_value = [("42", "КА-1", 77)]
            source.inventory(["42"], "15")
            source.latest_hour(["42"], pd.Timestamp("2026-01-01", tz="UTC"), "15")
            for call in self.db.execute.call_args_list[-2:]:
                query, params = call.args
                self.assertEqual(params[:2], ("15", ["42"]))
                self.assertEqual(query.as_string().count("%s"), len(params))
            self.assertIn('WHERE "source_system_id"=%s', source.codes.as_string())
            self.db.execute.return_value.__iter__.return_value = [(77, 1, "Вкл")]
            if source.use_dictionary:
                source._labels("15")
            self.db.execute.return_value.__iter__.return_value = []
            query, params = self.request(source, 1)
            for statement in (query, source.probe.as_string(), source.last_available.as_string()):
                self.assertIn('v."SourceSystemId"=%s', statement)
                for forbidden in ("JOIN", "ORDER BY", "DISTINCT", "item_opc", "diskret_status"):
                    self.assertNotIn(forbidden, statement)
            self.assertEqual(params[0], "15")
            self.db.execute.return_value.fetchall.return_value = [
                ("42", "a", 77),
                ("42", "b", 77),
            ]
            with self.assertRaisesRegex(ValueError, "source_system_id=15.*42"):
                source.inventory(["42"], "15")

    def test_probe_and_late_feed_stay_within_backlog(self):
        source = self.source(scoped=True)
        target = pd.Timestamp("2026-01-02T12:00Z")
        since = target - 60 * wh.HOUR
        fetch = self.db.execute.return_value.fetchone
        fetch.side_effect = [(target,), None, None, (since + wh.HOUR,), None]
        self.db.execute.reset_mock()
        self.assertEqual(source.latest_hour(["42"], target, "15", since=since), target)
        self.assertEqual(self.db.execute.call_count, 1)
        self.assertEqual(source.latest_hour(["42"], target, "15", since=since), since + wh.HOUR)
        self.assertIsNone(source.latest_hour(["42"], target, "15", since=target))
        recent = target - 24 * wh.HOUR
        probe = (target, target + wh.HOUR)
        self.assertEqual([call.args[1][-2:] for call in self.db.execute.call_args_list],
                         [probe, probe, (recent, target), (since, recent), probe])
        for call in self.db.execute.call_args_list:
            query = call.args[0].as_string()
            self.assertNotIn("LATERAL", query)
            self.assertIn('v."timevalue" >= %s AND v."timevalue" < %s', query)

    def test_separate_watermarks_for_repeated_code(self):

        os.environ.update(KHD_SOURCE_SYSTEM_ID_1_2="15", KHD_SOURCE_SYSTEM_ID_3_4="17")
        target = pd.Timestamp("2026-01-01", tz="UTC")
        store, settings = MagicMock(), MagicMock()
        store.connection.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = {
            "ok": True, "start_at": target - 2 * wh.HOUR, "through_at": target - 2 * wh.HOUR,
        }
        settings.connection = {}
        settings.timezone = "UTC"
        sensors = {
            n: [{"boiler_id": n, "boiler_name": f"КА-{n}", "kod_itemopc": "42"}]
            for n in (1, 3)
        }
        with (
            patch.object(wh, "warehouse_sensors", return_value=sensors),
            patch.object(wh.psycopg, "connect"),
            patch.object(wh, "OpcWarehouse") as factory,
            patch.object(wh, "sync_boiler", return_value=None) as batch,
        ):
            src = factory.return_value
            src.scoped = True
            src.inventory.return_value = {"42": "signal"}
            src.latest_hour.side_effect = [target, target - wh.HOUR]
            self.assertFalse(wh.sync_once(store, settings, target, threading.Event()))
            self.assertEqual(
                [call.args[1] for call in src.inventory.call_args_list], ["15", "17"]
            )
            self.assertEqual(
                [call.args[3:5] for call in batch.call_args_list],
                [(1, target), (3, target - wh.HOUR)],
            )

            batch.reset_mock()
            src.latest_hour.side_effect = [wh.psycopg.errors.QueryCanceled(), target]
            with self.assertLogs(wh.logger, level="ERROR"), self.assertRaises(RuntimeError):
                wh.sync_once(store, settings, target, threading.Event())
            self.assertEqual([call.args[3] for call in batch.call_args_list], [3])
