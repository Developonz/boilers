"""Verify actual JOIN clauses against a dictionary containing duplicate state codes."""

import os
import sqlite3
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
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            ATTACH DATABASE ':memory:' AS dw_gen;
            CREATE TABLE dw_gen.diskret_status(kod_diskret INT, status_val INT, source_system_id INT, description TEXT);
            CREATE TABLE i(discrete_code INT);
            INSERT INTO i VALUES (77);
            CREATE TABLE v(currvalue INT);
            INSERT INTO v VALUES (1),(2);
        """)
        for first in (1, 3, 5, 7):
            os.environ[f"KHD_SOURCE_SYSTEM_ID_{first}_{first + 1}"] = str(200 + first)
            db.execute(
                "INSERT INTO dw_gen.diskret_status VALUES (77,1,?,?)",
                (200 + first, str(first)),
            )
        for n in range(1, 9):
            query, params = self.request(source, n)
            join = query[
                query.index("LEFT JOIN") : query.index("WHERE v.")
            ].replace("%s", "?")
            result = db.execute(
                "SELECT d.description FROM i CROSS JOIN v "
                + join
                + " ORDER BY v.currvalue",
                params[1:2],
            ).fetchall()
            self.assertEqual(result, [(str(n if n % 2 else n - 1),), (None,)])

    def test_retry_preserves_seed_and_drops_partial_results(self):
        source = self.source(table="")
        start = pd.Timestamp("2026-01-01", tz="UTC")
        sensors = {"42": {"id": 42, "signal_type": "numeric"}}
        self.settings.carry_hours = 3

        def read(query, codes, source_id, left, right):
            if query is source.previous:
                yield ("42", start - wh.HOUR, 10, None)
            elif right - left > wh.HOUR:
                yield ("42", start, 99, None)
                raise wh.psycopg.errors.QueryCanceled()
            elif left == start + wh.HOUR:
                yield ("42", left, 20, None)

        with patch.object(source, "_read", read), self.assertLogs(wh.logger, level="WARNING"):
            rows = list(source.aggregate(sensors, start, start + 5 * wh.HOUR, self.settings))
        self.assertEqual([(r[1], r[2]) for r in rows],
                         [(start + n * wh.HOUR, v) for n, v in enumerate([10, 20, 20, 20], 1)])

    def test_invalid_source(self):
        source = self.source()
        with self.assertRaisesRegex(ValueError, "KHD_SOURCE_SYSTEM_ID_5_6"):
            self.request(source, 6)
        for numbers in [(1, 3), (9,)]:
            with self.assertRaises(ValueError):
                self.request(source, *numbers)
        self.cursor.execute.assert_not_called()

    def test_no_dictionary(self):
        for source in [self.source(table=""), self.source(text=True)]:
            self.assertNotIn("LEFT JOIN", source.measurements.as_string())

    def test_all_queries_are_scoped(self):
        os.environ["KHD_SOURCE_SYSTEM_ID_1_2"] = "15"
        for table in ("diskret_status", ""):
            source = self.source(table=table, scoped=True)
            self.db.execute.return_value.fetchall.return_value = [("42", "КА-1")]
            source.inventory(["42"], "15")
            source.latest_hour(["42"], pd.Timestamp("2026-01-01", tz="UTC"), "15")
            for call in self.db.execute.call_args_list[-2:]:
                query, params = call.args
                self.assertIn('WHERE "source_system_id"=%s', query.as_string())
                self.assertEqual(params[:2], ("15", ["42"]))
                self.assertEqual(query.as_string().count("%s"), len(params))
            self.assertIn('v."SourceSystemId"=i.opc_source', source.latest.as_string())
            query, params = self.request(source, 1)
            self.assertIn('v."SourceSystemId"=i.opc_source', query)
            self.assertIn('v."SourceSystemId"=i.opc_source', source.previous.as_string())
            self.assertEqual(params[0], "15")
            if table:
                self.assertEqual(params[2], "15")
            self.db.execute.return_value.fetchall.return_value = [
                ("42", "a"),
                ("42", "b"),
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
        import threading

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
