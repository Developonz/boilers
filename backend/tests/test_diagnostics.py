import os
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pandas as pd
from data_service.diagnostic_service import Diagnostics, resolve
from data_service.warehouse import WarehouseSettings
from psycopg import sql
from shared.storage.database import DatabaseSettings, PostgresStore
from shared.telemetry.importer import publish_telemetry_revision

from diagnostics.catalog import compile_condition, load_rules
from diagnostics.hourly import Engine

BOOK = Path(__file__).resolve().parents[2] / "diagnostics" / "KA_rules.xlsx"


class HourlyTest(unittest.TestCase):
    def test_rule_comparison_in_public_dashboard(self):
        from ml_service.dashboard.views import public_dashboard_payload

        for model in ({"evaluated": True, "expected": 545, "fact": 556},
                      {"evaluated": True, "expected": 545}):
            parameter = {"type": "numeric", "current": 556, "model": model}
            public = public_dashboard_payload({"parameters": {"T": parameter}})
            data = public["parameters"]["T"]["model"]
            self.assertEqual((data["fact"], data["deviation"]), (556, 11))

    def test_catalog(self):
        rules = load_rules(BOOK)
        self.assertEqual(len(rules), 274)
        self.assertEqual(sum(len(r["tests"]) for r in rules), 726)
        for text in ["eval([X]) > 2", "[Y].method() > 2", "[a] - [b]", "[a] > 1 > 0"]:
            with self.assertRaises(ValueError):
                compile_condition(text)

    def test_gap_and_boundaries(self):
        rule = next(r for r in load_rules(BOOK) if r["id"] == "KA4-П02")
        e = Engine(
            pd.DataFrame(
                {"4RA11T001A": [540, 555, 556, 557]},
                index=pd.date_range("2026", periods=5, freq="h").delete(3),
            )
        )
        snap = e.snapshot(rule)
        self.assertEqual(snap["state"], "hit")
        self.assertEqual(snap["branches"][0]["history"], "001?1")
        self.assertEqual(snap["branches"][0]["streak"], 1)
        self.assertIsNone(snap["branches"][1]["hit"])

    def test_z_causal(self):
        e = Engine(
            pd.DataFrame(
                {"T": [0, 2] * 84 + [5]},
                index=pd.date_range("2026", periods=169, freq="h"),
            )
        )
        self.assertEqual(e.evaluate(["z", ["item", "T"]], [], set()).iloc[-1], 4)
        self.assertTrue(
            pd.isna(e.evaluate(["lag_s", ["item", "T"], 600], [], set()).iloc[-1])
        )

    def test_evidence_and_disabled_rules(self):
        expr = compile_condition("([X] > 1) ИЛИ ([Y] > 1)")
        engine = Engine(
            pd.DataFrame({"X": [5], "Y": [0]}, index=pd.date_range("2026", periods=1))
        )
        rule = {
            "reason": "",
            "tests": [
                {
                    "condition": expr,
                    "formula": "example",
                    "timing": "сразу",
                    "items": ["X", "Y"],
                }
            ],
        }
        self.assertEqual(engine.snapshot(rule)["branches"][0]["evidence"], ["X"])
        rule["reason"] = "отключено"
        self.assertEqual(engine.snapshot(rule)["state"], "unknown")

    def test_mapping(self):
        self.assertEqual(
            resolve({"1": 1, "2": 2}, [("1", "X", None), ("2", "X", None)], "К-1"), {}
        )
        self.assertEqual(resolve({"1": 1}, [("1", "X", "КА-2 Т")], "К-1"), {})

    @unittest.skipUnless(os.getenv("TEST_POSTGRES_PORT"), "TEST_POSTGRES_PORT required")
    def test_pg(self):
        schema = "test_rules_" + uuid4().hex[:12]
        conn = {
            "host": "127.0.0.1",
            "port": int(os.environ["TEST_POSTGRES_PORT"]),
            "dbname": "postgres",
            "user": "postgres",
        }
        store = PostgresStore(DatabaseSettings(enabled=True, schema=schema, **conn))
        try:
            with store.connection() as c:
                boiler = store._boiler(c, ("station", "ka-1"))
                c.execute("UPDATE boilers SET name='КА-1' WHERE id=%s", (boiler,))
                station = c.execute("SELECT external_id FROM stations").fetchone()[
                    "external_id"
                ]
                c.execute("""CREATE TABLE item_opc(source_system_id int,kod_itemopc int,item_id text);
                          INSERT INTO item_opc VALUES(151,42,'1RA11T001A'),(153,42,'1RA12T001A')""")
                c.execute(
                    """INSERT INTO sensors(boiler_id,kod_itemopc,name,source_column,signal_type)
                             VALUES (%s,'42','Пар','Пар','numeric')""",
                    (boiler,),
                )
                c.execute(
                    "INSERT INTO telemetry_hours VALUES (%s,'2026-01-01')", (boiler,)
                )
                c.execute(
                    "INSERT INTO sensor_measurements SELECT id,'2026-01-01',556,NULL FROM sensors"
                )
                publish_telemetry_revision(c, boiler, None, catalog_changed=True)
            svc = Diagnostics(store, BOOK)
            svc.station = station
            with patch.dict(os.environ, KHD_SOURCE_SYSTEM_ID_1_2="151"):
                svc.refresh(
                    WarehouseSettings(
                        conn, schema, "UTC", station, None, 10, 2, 24, 1, 24, ""
                    )
                )

            def get():
                result = svc.read(station, "ka-1", "2026-01-01 08:00")
                self.assertEqual(set(result["channels"]), {"1RA11T001A"})
                return next(r for r in result["rules"] if r["id"] == "KA1-П02")["state"]

            self.assertEqual(get(), "hit")
            with store.connection() as c:
                row = c.execute("""
                    SELECT r->'tests'->0->'condition' AS expr
                    FROM diagnostic_hours h JOIN diagnostic_catalogs d
                      ON d.version=h.result->>'catalogVersion',
                    jsonb_array_elements(d.rules) r WHERE r->>'id'='KA1-П02'
                """).fetchone()
                rule = next(r for r in svc.rules[1] if r["id"] == "KA1-П02")
                self.assertEqual(row["expr"], rule["tests"][0]["condition"].to_dict())
            with patch.object(Engine, "snapshot", side_effect=AssertionError):
                self.assertEqual(get(), "hit")
            with store.connection() as c:
                c.execute("UPDATE sensor_measurements SET value_numeric=550")
                publish_telemetry_revision(
                    c, boiler, store.timestamp("2026-01-01 08:00")
                )
            self.assertEqual(get(), "partial")
        finally:
            with store.connection() as c:
                c.execute(
                    sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
                )
            store.close()
