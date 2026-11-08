"""File and database builders share repair rules without connecting to a database."""

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_tools import repair_schema as R


class RepairSchemaTests(unittest.TestCase):
    def test_nested_and_python_literal_json_are_read_consistently(self):
        value = [{"Оборудование": "КА-5", "Ремонты": [{"Тип": "ТР"}]}]
        for source in (value, json.dumps(value), json.dumps(json.dumps(value)), repr(value)):
            self.assertEqual(R.parse_json(source), value)
        for source in (None, "", "broken {"):
            self.assertIsNone(R.parse_json(source))

    def test_mixed_snapshot_dates_do_not_swap_day_and_month(self):
        actual = R.snapshot_dates(pd.Series(["2025-07-01", "05.01.2024 12:30", "bad", ""]))
        self.assertEqual(actual.iloc[0], pd.Timestamp("2025-07-01"))
        self.assertEqual(actual.iloc[1], pd.Timestamp("2024-01-05 12:30"))
        self.assertTrue(actual.iloc[2:].isna().all())

    def test_builders_use_the_same_functions_and_preserve_source_specific_name_rules(self):
        from data_tools import opc_to_wide as files
        from data_tools import opc_to_wide_db as database
        from data_tools import parse_repairs as tickets

        for name in ("parse_json", "repair_type", "repair_category", "state_of", "snapshot_dates"):
            self.assertIs(getattr(files, name), getattr(R, name))
            self.assertIs(getattr(database, name), getattr(R, name))
        self.assertIs(tickets.parse_json, R.parse_json)
        self.assertEqual(files.unit_key("КА–5 Расход", strict=True), "К-5")
        self.assertIsNone(files.unit_key("Температура", strict=True))
        self.assertEqual(tickets.unit_key("КА-5"), "К-5")

    def test_existing_annotation_priority_and_categories_are_preserved(self):
        self.assertEqual(R.repair_type("Текущий ремонт"), "ТР")
        self.assertEqual(R.repair_category("неотложный"), "НО")
        self.assertEqual(R.repair_category("внеплановый"), "Внеплановый")
        for kind in ("ХР", "ВПр", "ЗРР", "ИСП"):
            self.assertEqual(R.state_of(kind, "АВ"), "Резерв")
        self.assertEqual(R.state_of("ТР", "Плановый"), "Плановый ремонт")
        self.assertEqual(R.state_of("АР", "АВ"), "Аварийный ремонт")
        self.assertGreater(R.STATES.index(R.ST_FAIL), R.STATES.index(R.ST_PLAN))
