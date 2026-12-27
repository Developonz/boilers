import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from openpyxl import Workbook

from diagnostics.catalog import compile_condition, load_rules
from diagnostics.expressions import Compiler
from diagnostics.hourly import Engine
from diagnostics.operators import OPERATORS, register


class ParserTest(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(
            pd.DataFrame({"X": [4], "Y": [0]}, index=pd.date_range("2026", periods=1))
        )

    def test_invalid(self):
        for text in (
            "abs([X],1)>0",
            "z(1)>[X]",
            "sum([X]>0)>1",
            "[X] И [Y]",
            "span_valid(3,[X],[Y])>0",
            "[X] > 1 # comment",
            "[X] > 1e999",
            "([X]>1) И (2>1)",
            "map([X],[Y])>1",
            "abs(__import__('os'))>[X]",
            "lag_s([X],-1)>0",
            "[X] > True",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                compile_condition(text)

    def test_branch_evidence(self):
        expr = compile_condition("all_running15([Y]) ИЛИ [X] ≥ 4")
        result = self.engine._run(expr)
        self.assertEqual(result.evidence, {"X"})
        self.assertEqual(len(result.issues), 1)
        self.assertTrue(result.checks[0]["passed"])

    @patch.dict(OPERATORS)
    def test_register_and_share(self):
        calls = []

        @register("twice", "series")
        def twice(x):
            calls.append(1)
            return 2 * x

        with self.assertRaises(ValueError):
            register("twice", "series")(twice)
        compiler = Compiler()
        a, b = [compiler.compile(f"twice([X]) > {limit}") for limit in [7, 9]]
        self.assertIs(a.args[0], b.args[0])
        self.assertTrue(self.engine.evaluate(a, [], set()).iloc[-1])
        self.assertFalse(self.engine.evaluate(b, [], set()).iloc[-1])
        self.assertEqual(len(calls), 1)
        self.assertEqual(compiler.compile("z(z([X])) > 2").history, 336)

    def test_invalid_branch_disables_whole_rule(self):
        with TemporaryDirectory() as tmp:
            book = Workbook()
            sheet = book.active
            sheet.title = "Правила"
            sheet.append(["Правило", "Событие"] + ["-"] * 8)
            sheet.append(["KA1-1", "A", None, "сразу [X]>0\nсразу nope([X])>0"])
            sheet.append(["KA1-2", "B", None, "сразу [X]>0"])
            path = Path(tmp) / "test.xlsx"
            book.save(path)
            a, b = load_rules(path)
            self.assertIn("D2, проверка 2", a["reason"])
            self.assertIn("nope", a["reason"])
            self.assertFalse(a["tests"])
            self.assertTrue(b["tests"])
