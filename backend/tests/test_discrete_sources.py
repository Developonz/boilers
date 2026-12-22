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
    def source(self, table="diskret_status", text=False):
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
                query.index("LEFT JOIN") : query.index("ORDER BY i.code")
            ].replace("%s", "?")
            result = db.execute(
                "SELECT d.description FROM i CROSS JOIN v "
                + join
                + " ORDER BY v.currvalue",
                params[-1:],
            ).fetchall()
            self.assertEqual(result, [(str(n if n % 2 else n - 1),), (None,)])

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
