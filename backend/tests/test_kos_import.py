import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pandas as pd
from data_service.kos_import import sync
from data_service.warehouse import WarehouseSettings
from ml_service.regression.kos import Kos, aakr_health, method, target, use_kos
from psycopg import sql
from shared.storage.database import DatabaseSettings, PostgresStore
from shared.telemetry.kos_source import KosSource
from shared.telemetry.postgres_source import PostgresTelemetry


class ImportTest(unittest.TestCase):
    def test_switch(self):
        service = SimpleNamespace(use_kos=True)
        with patch.dict(os.environ, KOS_ENABLED="false", KHD_KOS_TABLE="unfinished", KHD_KOS_SHIFT_H="invalid"):
            self.assertIsNone(KosSource.from_env())
            self.assertFalse(use_kos(service))
            self.assertEqual(method(service), "aakr-ratio-v1")
        with patch.dict(os.environ, KOS_ENABLED="true", KHD_KOS_TABLE=""):
            self.assertTrue(use_kos(service))
            self.assertNotEqual(method(service), "aakr-ratio-v1")
            self.assertFalse(use_kos(SimpleNamespace(use_kos=False)))

    def test_scope(self):
        with patch.dict(os.environ, KHD_STATION_ID="1"):
            self.assertTrue(target("1", "КА-1"))
            self.assertFalse(target("1", "КА-10"))
            self.assertFalse(target("1", "КА-2"))
            self.assertFalse(target("2", "КА-1"))
        scores = aakr_health(
            pd.Series([0.5, 1.0, 1.5, 3.0]),
            SimpleNamespace(health_good=0.5, health_zero=3.0),
        )
        self.assertEqual(scores.tolist(), [100, 50, 38, 0])

    def test_missing_side(self):
        facts = pd.DataFrame(
            {"КА-1 Разрежение в топке слева": [-5], "КА-1 Разрежение в топке": [-4]}
        )
        self.assertEqual(Kos(facts).details()["coverage"], 0)

    @unittest.skipUnless(os.getenv("TEST_POSTGRES_PORT"), "TEST_POSTGRES_PORT required")
    def test_hourly(self):
        schema = "test_kos_" + uuid4().hex[:14]
        db = {
            "host": "127.0.0.1",
            "user": "postgres",
            "dbname": "postgres",
            "port": int(os.environ["TEST_POSTGRES_PORT"]),
        }
        store = PostgresStore(DatabaseSettings(enabled=True, schema=schema, **db))
        wh = WarehouseSettings(
            db, schema, "Asia/Irkutsk", "plant", None, 10, 2, 24, 1, 24, ""
        )
        try:
            with store.connection() as c:
                unit = store._boiler(c, ("plant", "ka-1"))
                c.execute("UPDATE boilers SET name='КА-1' WHERE id=%s", (unit,))
                station = c.execute("SELECT external_id FROM stations").fetchone()[
                    "external_id"
                ]
                c.execute(
                    "INSERT INTO telemetry_hours VALUES (%s,'2026-01-01 00:00+00')",
                    (unit,),
                )
                c.execute("""CREATE TABLE metrics ("Дата" timestamp, "Оборудование" text, "ОбъектПУ" text, "Показатель" text,"Значение" text);
                INSERT INTO metrics VALUES
                 ('2026-01-01 08:00','КА-1','Н-ИТЭЦ','a','1,2'),
                 ('2026-01-01 08:00','КА-1','Н-ИТЭЦ','b','0.15'),
                 ('2026-01-01 08:00','КА-2','Н-ИТЭЦ','b','9'),
                 ('2026-01-01 08:00','КА-1','ТЭЦ','a','8'),
                 ('2026-01-01 09:00','КА-1','Н-ИТЭЦ','a','1.3')""")
            with patch.dict(
                os.environ,
                KHD_STATION_ID=station,
                KHD_KOS_SCHEMA=schema,
                KHD_KOS_TABLE="metrics",
                KHD_KOS_STATION="Н-ИТЭЦ",
                KHD_KOS_ALPHA="a",
                KHD_KOS_LEAKAGE="b",
                KHD_KOS_LEAKAGE_DIVISOR="1",
                KHD_KOS_SHIFT_H="0",
            ):
                cfg = KosSource.from_env()
                end = store.timestamp("2026-01-01 09:00")
                self.assertEqual(sync(store, wh, cfg, end, True), (2, 2))
                self.assertEqual(sync(store, wh, cfg, end, False), (2, 0))
                src = PostgresTelemetry(store, unit, {})
                frame = pd.DataFrame(
                    {
                        "КПД": 87,
                        "Тух средняя": 195,
                        "Разрежение в топке слева": -5,
                        "Разрежение в топке справа": -1,
                        "Q4": 0.7,
                    },
                    index=pd.date_range("2026-01-01 08:00", periods=2, freq="h"),
                )
                score = Kos(frame, src)
                self.assertEqual(score.scores.iloc[0], 82)
                self.assertEqual(score.details(0)["parts"][4]["fact"], -3.0)
                self.assertTrue(pd.isna(score.scores.iloc[-1]))
                with store.connection() as c:
                    c.execute(
                        "UPDATE metrics SET \"Значение\"='1.3' WHERE \"Значение\"='1,2'"
                    )
                self.assertEqual(sync(store, wh, cfg, end, False), (2, 1))
                self.assertEqual(Kos(frame, src).scores.iloc[0], 88)
                service = SimpleNamespace(use_kos=True)
                prior = method(service)
                with patch.dict(os.environ, KHD_KOS_LEAKAGE_DIVISOR="100"):
                    self.assertNotEqual(method(service), prior)
                    self.assertEqual(KosSource.from_env().key, cfg.key)
                    for raw, expected in [(10, 68), (15, 88)]:
                        with store.connection() as c:
                            c.execute("UPDATE kos_hourly SET leakage=%s WHERE leakage IS NOT NULL", (raw,))
                        updated = Kos(frame, src)
                        self.assertEqual(updated.details(0)["parts"][3]["fact"], raw / 100)
                        self.assertEqual(updated.scores.iloc[0], expected)
                        self.assertTrue(pd.isna(updated.scores.iloc[1]))
        finally:
            with store.connection() as c:
                c.execute(
                    sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
                )
            store.close()
