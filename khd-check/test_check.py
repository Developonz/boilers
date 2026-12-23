import os
from datetime import datetime
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import check


def schema(*names):
    return SimpleNamespace(description=[SimpleNamespace(name=n) for n in names])


@patch.dict(os.environ, {}, clear=True)
class TestCheck(TestCase):
    def setUp(self):
        self.args = SimpleNamespace(code=["100"], hours=1, boiler=None)
        self.db = MagicMock()
        self.codes = MagicMock()
        self.codes.fetchall.return_value = [(1,)]
        self.history = MagicMock()
        self.history.fetchall.return_value = [("100", datetime(2026, 1, 1), 1, None)]
        self.fresh = MagicMock()
        self.db.execute.side_effect = [
            None,
            schema("Kod_ItemOPC"),
            schema("kod_itemopc", "time_value", "currstatus", "curr_value"),
            self.codes,
            self.history,
            self.fresh,
        ]

    def test_read(self):
        self.assertEqual(check.run(self.db, self.args), 0)
        for call in self.db.execute.call_args_list:
            stmt = call.args[0]
            query = stmt if isinstance(stmt, str) else stmt.as_string()
            self.assertTrue(query.strip().startswith("SELECT"))
            self.assertNotIn("diskret_status", query)

    def test_duplicate(self):
        self.codes.fetchall.return_value = [(1,), (1,)]
        self.assertEqual(check.run(self.db, self.args), 2)

    def test_missing(self):
        self.history.fetchall.return_value = []
        self.assertEqual(check.run(self.db, self.args), 2)

    def test_stale(self):
        self.fresh.fetchone.return_value = None
        self.assertEqual(check.run(self.db, self.args), 2)

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            check.field({}, "currstatus")

    def test_optional_table(self):
        os.environ["KHD_DISCRETE_TABLE"] = "diskret_status"
        self.db.execute.side_effect = [
            schema("kod_itemopc", "kod_diskret"),
            schema("kod_itemopc", "timestamp", "currstatus", "currvalue", "curr_text"),
            schema("kod_diskret", "status_val", "description", "source_system_id"),
        ]
        os.environ["KHD_SOURCE_SYSTEM_ID_3_4"] = "17"
        statement = check.query(self.db, 4)[0].as_string()
        self.assertIn("diskret_status", statement)
        self.assertIn("COALESCE", statement)
        self.assertIn("curr_text", statement)
        self.assertIn("source_system_id", statement)
        self.assertIn("'17'", statement)

    def test_missing_pair(self):
        with self.assertRaisesRegex(ValueError, "KHD_SOURCE_SYSTEM_ID_7_8"):
            check.source_system_id(7)

    def test_scoped_channel(self):
        os.environ["KHD_SOURCE_SYSTEM_ID_5_6"] = "37"
        self.db.execute.side_effect = [
            schema("Kod_ItemOPC", "source_system_id"),
            schema(
                "kod_itemopc", "timestamp", "currstatus", "currvalue", "SourceSystemId"
            ),
        ]
        query, _, items = check.query(self.db, 6)
        self.assertEqual(query.as_string().count("'37'"), 2)
        self.assertIn("'37'", items.as_string())
