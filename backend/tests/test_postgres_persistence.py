"""Run against an isolated PostgreSQL 16 schema with TEST_POSTGRES_PORT set."""

import io
import os
import sys
import tempfile
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from ml_service.jobs.observation_worker import ObservationWorker
from ml_service.risk.persistence import ClassifierCache
from shared.storage.database import DatabaseSettings, DatabaseUnavailable, PostgresStore


@unittest.skipUnless(
    os.getenv("TEST_POSTGRES_PORT"), "Set TEST_POSTGRES_PORT for real PostgreSQL checks"
)
class PostgresTests(unittest.TestCase):
    def setUp(self):
        self.schema = "test_toir_" + uuid.uuid4().hex
        self.settings = DatabaseSettings(
            enabled=True,
            host=os.getenv("TEST_POSTGRES_HOST", "127.0.0.1"),
            port=int(os.environ["TEST_POSTGRES_PORT"]),
            dbname=os.getenv("TEST_POSTGRES_DB", "postgres"),
            user=os.getenv("TEST_POSTGRES_USER", "postgres"),
            password=os.getenv("TEST_POSTGRES_PASSWORD", ""),
            schema=self.schema,
        )
        self.store = PostgresStore(self.settings)
        self.store.initialize()
        self.scope = ("tpp", "5")
        self.at = pd.Timestamp("2025-01-01 12:00")
        self.parameters = [
            dict(
                column="temp",
                name="Температура",
                sensor_id=None,
                equipment=[dict(code="M1", name="Двигатель"), dict(code="F1", name="Вентилятор")],
                deviation=1.234567890123,
            )
        ]

    def tearDown(self):
        from psycopg import sql

        self.assertTrue(self.schema.startswith("test_toir_") and len(self.schema) == 42)
        with self.store.connection() as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))
        self.store.close()

    def record(self, model="m1", inputs="d1"):
        return self.store.observations(
            self.scope, ("ТЭЦ", "К-5"), self.at, model, inputs, self.parameters
        )["temp"]

    def test_classifier_releases_pool_while_predicting_and_reuses_saved_results(self):
        self.record()
        store = PostgresStore(replace(self.settings, pool_size=2, manage_schema=False))
        barrier = threading.Barrier(2)

        def compute():
            barrier.wait(timeout=3)
            with store.connection() as conn:
                self.assertEqual(conn.execute("SELECT current_schema() AS name").fetchone()["name"], self.schema)
            return {"status": "ok", "score": .7, "threshold": .5, "risk": True}

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                scores = list(pool.map(lambda i: store.classifier(self.scope, self.at, "risk", str(i), compute), range(2)))
            self.assertTrue(all(score["cacheSource"] == "computed" for score in scores))
            cached = store.classifier(self.scope, self.at, "risk", "0", lambda: self.fail("Recomputed classifier"))
            self.assertEqual(cached["cacheSource"], "postgresql")
            self.assertEqual(cached["_calculation_id"], scores[0]["_calculation_id"])
        finally:
            store.close()

    def test_sql_error_reports_state_without_disabling_pool(self):
        with self.assertRaisesRegex(DatabaseUnavailable, "22012"):
            with self.store.connection() as conn:
                conn.execute("SELECT 1/0")
        with self.store.connection() as conn:
            self.assertEqual(conn.execute("SELECT 1 AS value").fetchone()["value"], 1)

    def test_real_catboost_persists_across_service_restart_and_data_append(self):
        root = Path(__file__).resolve().parents[2] / "training"
        sys.path[:0] = [str(root), str(root / "checks")]
        from lib.risk import direct_dataset, direct_fit, direct_options
        from test_direct_risk import context

        from ml_service.risk.artifacts import load_classifier
        from ml_service.risk.classifier import ClassifierService

        c, cfg = context(2600, failures=[500, 1200, 1900])
        options = direct_options(
            dict(
                horizon_hours=168,
                iterations=3,
                depth=2,
                threads=1,
                early_stopping_rounds=2,
                train_end=str(c["frame"].index[900]),
                validation_end=str(c["frame"].index[1700]),
            )
        )
        x, meta, schema, _ = direct_dataset({"К-1": c}, cfg, options)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            with redirect_stdout(io.StringIO()):
                package, *_ = direct_fit(
                    x,
                    meta,
                    schema,
                    options,
                    folder / "trained",
                    verbose=False,
                    contexts={"К-1": c},
                    cfg=cfg,
                    experiment=dict(method="unit", name="К-1", variant="full", fold="fold_01"),
                )
            self.assertEqual(package["deployment"]["status"], "ready")
            raw = c["frame"].rename_axis("TimeValue").reset_index()
            path = folder / "hourly.parquet"
            raw.to_parquet(path, index=False)

            def service():
                head = ClassifierService(
                    folder,
                    "hourly.parquet",
                    dict(model_dir="trained/model", unit="К-1", horizon_hours=168),
                )
                head.persistence = ClassifierCache(self.store, self.scope)
                return head

            at = c["frame"].index[2200]
            native = load_classifier(folder / "trained/model")
            with patch.object(native, "predict", wraps=native.predict) as predict:
                a = service().evaluate(at)
                self.assertEqual(a["status"], "ok", a)
                b = service().evaluate(at)
                self.assertEqual(b["cacheSource"], "postgresql", b)
                self.assertEqual(a["score"], b["score"])
                self.assertEqual(predict.call_count, 1)
                future = raw.iloc[[-1]].copy()
                future["TimeValue"] += pd.Timedelta("1h")
                pd.concat([raw, future], ignore_index=True).to_parquet(path, index=False)
                appended = service().evaluate(at)
                self.assertEqual(appended["cacheSource"], "postgresql", appended)
                self.assertEqual(predict.call_count, 1)
                raw.loc[2190, "temperature"] += 3
                raw.to_parquet(path, index=False)
                changed = service().evaluate(at)
                self.assertEqual(changed["status"], "ok", changed)
                self.assertEqual(predict.call_count, 2)
                from ml_service.jobs.history_batch import _risk_block
                from shared.telemetry.access import file_version

                head = service()
                hours = pd.date_range(at, periods=3, freq='h')
                versions, _ = head._versions()
                batch = _risk_block(hours, versions, head, file_version(path))
                self.assertEqual(list(batch), list(hours))
                self.assertEqual(batch[at]['probability'], changed['score'])
                self.assertEqual(batch[at]['confirmed'], changed['confirmed'])


class WorkerTests(unittest.TestCase):
    def test_does_not_jump_over_backlog_to_latest_hour(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "hourly.parquet"
            hours = pd.date_range("2025-01-01", periods=100, freq="h")
            pd.DataFrame({"TimeValue": hours}).to_parquet(path, index=False)
            store = SimpleNamespace(
                settings=SimpleNamespace(timezone="Asia/Irkutsk"),
                due_hours=lambda *args: list(hours[:24]),
                advance=lambda *args: None,
            )
            boiler = SimpleNamespace(
                key=("t", "5"),
                service=SimpleNamespace(hourly_path=path, model_root=Path(temporary) / "absent"),
                classifier=None,
            )
            calls = []
            worker = ObservationWorker(
                store,
                SimpleNamespace(boilers=[boiler]),
                lambda at, b: calls.append(at) or {"storage": {"status": "ok"}},
            )
            worker.tick()
            self.assertEqual(calls, list(hours[:24]))


if __name__ == "__main__":
    unittest.main()
