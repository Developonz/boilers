"""Run against an isolated PostgreSQL 16 schema with TEST_POSTGRES_PORT set."""

import io
import os
import sys
import tempfile
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from database import DatabaseSettings, DatabaseUnavailable, PostgresStore, ReviewConflict
from expert_api import review_router
from monitoring import ClassifierCache
from observation_worker import ObservationWorker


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
            self.scope, ("ТЭЦ", "К-5"), self.at, model, inputs, self.parameters, True
        )["temp"]

    def test_226_sensors_use_constant_query_count_and_preserve_observation_mapping(self):
        parameters = [
            dict(
                column=f"c{i}",
                name=f"Sensor {i}",
                deviation=i / 100,
                equipment=[
                    {"code": "pump-a", "name": "Pump A"},
                    {"code": "pump-b", "name": "Pump B"},
                ]
                if i % 10 == 0
                else [],
            )
            for i in range(226)
        ]
        parameters.append(
            dict(
                column="alias",
                name="Sensor 0",
                deviation=9.5,
                equipment=[{"code": "pump-a", "name": "Pump A"}],
            )
        )
        statements = []
        original = self.store.connection

        class Connection:
            def __init__(self, connection):
                self.connection = connection

            def execute(self, sql, *args, **kwargs):
                statements.append(str(sql))
                return self.connection.execute(sql, *args, **kwargs)

        @contextmanager
        def counted():
            with original() as connection:
                yield Connection(connection)

        at = pd.Timestamp("2026-11-01")
        with patch.object(self.store, "connection", counted):
            records = self.store.observations(
                self.scope, ("Station", "Boiler"), at, "model", "input1", parameters, True
            )
        self.assertLessEqual(len(statements), 7)
        self.assertEqual(records["c0"][0]["f_id"], records["alias"][0]["f_id"])
        self.assertNotEqual(
            records["c0"][0]["observation_id"], records["alias"][0]["observation_id"]
        )
        self.assertEqual(len(records["c0"]), 2)
        with original() as conn:
            versions = conn.execute(
                "SELECT id,xmin::text AS version FROM sensor_registry ORDER BY id"
            ).fetchall()
            saved = conn.execute(
                "SELECT id,f_id,sensor_deviation,risk FROM sensor_observations"
            ).fetchall()
        by_id = {row["id"]: row for row in saved}
        for parameter in parameters:
            for record in records[parameter["column"]]:
                row = by_id[record["observation_id"]]
                self.assertEqual(row["f_id"], record["f_id"])
                self.assertEqual(row["sensor_deviation"], parameter["deviation"])
                self.assertIs(row["risk"], True)
        statements.clear()
        with patch.object(self.store, "connection", counted):
            second = self.store.observations(
                self.scope,
                ("Station", "Boiler"),
                at + pd.Timedelta("1h"),
                "model",
                "input2",
                parameters,
                False,
            )
        self.assertLessEqual(len(statements), 6)
        self.assertEqual(second["c0"][0]["sensor_id"], records["c0"][0]["sensor_id"])
        with original() as conn:
            unchanged = conn.execute(
                "SELECT id,xmin::text AS version FROM sensor_registry ORDER BY id"
            ).fetchall()
        self.assertEqual(
            unchanged, versions, "Unchanged registry rows should not be rewritten each hour"
        )

    def test_minimal_schema_full_comments_and_no_duplicate_observations(self):
        first = self.record()
        self.assertEqual(first, self.record())
        with self.store.connection() as conn:
            columns = conn.execute(
                """SELECT a.attname,col_description(c.oid,a.attnum) AS description
                FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                JOIN pg_attribute a ON a.attrelid=c.oid
                WHERE n.nspname=%s AND c.relname='sensor_observations' AND a.attnum>0 ORDER BY a.attnum""",
                (self.schema,),
            ).fetchall()
            self.assertEqual(
                [c["attname"] for c in columns],
                ["id", "f_id", "sensor_deviation", "risk", "timestamp"],
            )
            self.assertTrue(all(c["description"] for c in columns))
            rows = conn.execute("SELECT * FROM sensor_observations ORDER BY id").fetchall()
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["sensor_deviation"], 1.234567890123)
            self.assertEqual(rows[0]["timestamp"].hour, 4)  # Source is Irkutsk, DB returns UTC.
        self.assertEqual(first[0]["sensor_id"], first[1]["sensor_id"])

    def test_reviews_are_version_scoped_append_only_and_optimistic(self):
        record = self.record()[0]
        args = (self.scope, record["f_id"], record["observation_id"])
        rejected = self.store.review(*args, "rejected", "false_alarm", "Штатный режим")
        self.assertEqual(
            self.store.review(*args, "rejected", "false_alarm", "Штатный режим")["id"],
            rejected["id"],
        )
        with self.assertRaises(ReviewConflict):
            self.store.review(*args, "confirmed", "sensor_fault")
        confirmed = self.store.review(
            *args, "confirmed", "sensor_fault", "Канал неисправен", rejected["id"]
        )
        self.assertEqual(confirmed["supersedes_id"], rejected["id"])
        self.assertEqual(self.store.reviews(self.scope, "m1")[0]["decision"], "confirmed")
        self.assertEqual(self.store.reviews(self.scope, "m2"), [])
        self.record("m2")
        with self.store.connection() as conn:
            self.assertEqual(
                conn.execute("SELECT count(*) AS n FROM expert_reviews").fetchone()["n"], 2
            )
        with self.assertRaises(ValueError):
            self.store.review(
                ("other", "5"), record["f_id"], record["observation_id"], "rejected", "false_alarm"
            )

    def test_concurrent_classifier_and_sensor_writes_are_idempotent(self):
        calls = []

        def compute():
            calls.append(1)
            return dict(status="ok", risk=False, score=0.2, threshold=0.5, horizonHours=168)

        with ThreadPoolExecutor(max_workers=4) as pool:
            values = list(
                pool.map(
                    lambda _: self.store.classifier(
                        self.scope, self.at, "model", "inputs", compute
                    ),
                    range(4),
                )
            )
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(v["risk"] is False for v in values))
        with ThreadPoolExecutor(max_workers=4) as pool:
            observations = list(pool.map(lambda _: self.record(), range(4)))
        self.assertTrue(all(value == observations[0] for value in observations))

    def test_withdraw_rejection_preserves_history_and_migrates_existing_schema(self):
        from monitoring import DashboardPersistence

        record = self.record()[0]
        args = (self.scope, record["f_id"], record["observation_id"])
        rejected = self.store.review(*args, "rejected", "false_alarm", "Штатный режим")
        # Reproduce the schema used before withdrawals were introduced.
        with self.store.connection() as conn:
            conn.execute(
                "ALTER TABLE expert_reviews DROP CONSTRAINT expert_reviews_decision_values_v2"
            )
            conn.execute(
                "ALTER TABLE expert_reviews DROP CONSTRAINT expert_reviews_decision_problem_v2"
            )
            conn.execute(
                "ALTER TABLE expert_reviews DROP CONSTRAINT expert_reviews_withdraw_previous_v2"
            )
            conn.execute(
                "ALTER TABLE expert_reviews ADD CHECK (decision IN ('confirmed','rejected'))"
            )
            conn.execute(
                "ALTER TABLE expert_reviews ADD CHECK ((decision='confirmed' AND problem_type IN ('sensor_fault','equipment_fault','process_anomaly')) OR (decision='rejected' AND problem_type IN ('false_alarm','regime_change')))"
            )
        upgraded = PostgresStore(self.settings)
        try:
            upgraded.initialize()
            withdrawn = upgraded.review(
                *args, "withdrawn", "false_alarm", "Вернуть в мониторинг", rejected["id"]
            )
            self.assertEqual(withdrawn["supersedes_id"], rejected["id"])
            self.assertEqual(upgraded.reviews(self.scope, "m1")[0]["decision"], "withdrawn")
            parameter = dict(riskLevel="B", riskScore=2.4)
            DashboardPersistence._decorate(parameter, withdrawn)
            self.assertFalse(parameter["alarmSuppressed"])
            self.assertEqual(parameter["riskLevel"], "B")
            self.assertEqual(parameter["riskScore"], 2.4)
            self.assertEqual(
                upgraded.review(
                    *args, "withdrawn", "false_alarm", "Вернуть в мониторинг", rejected["id"]
                )["id"],
                withdrawn["id"],
            )
            with self.assertRaises(ReviewConflict):
                upgraded.review(*args, "withdrawn", "false_alarm", "Ещё раз", withdrawn["id"])
            with upgraded.connection() as conn:
                rows = conn.execute("SELECT decision FROM expert_reviews ORDER BY id").fetchall()
                self.assertEqual([row["decision"] for row in rows], ["rejected", "withdrawn"])
        finally:
            upgraded.close()

    def test_unknown_is_null_and_inference_failures_are_not_ready_cache_entries(self):
        calls = []

        def compute():
            calls.append(1)
            return dict(status="error", risk=None, reason="catboost missing")

        for _ in range(2):
            self.store.classifier(self.scope, self.at, "model", "data", compute)
        self.assertEqual(len(calls), 2)
        parameters = [dict(column="x", name="x", sensor_id=None, equipment=[], deviation=None)]
        self.store.observations(self.scope, ("ТЭЦ", "К-5"), self.at, "m", "d", parameters, None)
        with self.store.connection() as conn:
            row = conn.execute("SELECT * FROM sensor_observations").fetchone()
        self.assertIsNone(row["sensor_deviation"])
        self.assertIsNone(row["risk"])

    def test_new_hours_start_latest_backlog_is_bounded_and_history_is_on_demand(self):
        hours = pd.date_range("2025-01-01", periods=100, freq="h")
        self.assertEqual(self.store.due_hours(self.scope, hours), [hours[-1]])
        self.store.advance(self.scope, hours[-1])
        later = pd.date_range(hours[0], periods=160, freq="h")
        due = self.store.due_hours(self.scope, later, 24)
        self.assertEqual(due, list(later[100:124]))
        # Processing a historical view does not move the automatic writer's cursor.
        self.record()
        self.assertEqual(self.store.due_hours(self.scope, later, 24), due)

    def test_expert_http_authentication_validation_and_conflicts(self):
        from fastapi import FastAPI, HTTPException
        from fastapi.testclient import TestClient

        record = self.record()[0]
        identity = {"sub": "reader", "roles": []}

        def authentication():
            if not identity:
                raise HTTPException(401)
            return identity

        app = FastAPI()
        fleet = SimpleNamespace(select=lambda t, b: SimpleNamespace(key=(t, b)))
        app.include_router(review_router(self.store, fleet, authentication))
        body = dict(
            tpp_id="tpp",
            boiler_id="5",
            f_id=record["f_id"],
            observation_id=record["observation_id"],
            decision="rejected",
            problem_type="false_alarm",
        )
        with TestClient(app) as client:
            self.assertTrue(client.get("/api/expert-review-capabilities").json()["canReview"])
            response = client.post("/api/expert-reviews", json=body)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(
                client.post(
                    "/api/expert-reviews",
                    json={**body, "decision": "confirmed", "problem_type": "sensor_fault"},
                ).status_code,
                409,
            )
            self.assertEqual(
                client.post(
                    "/api/expert-reviews", json={**body, "problem_type": "sensor_fault"}
                ).status_code,
                422,
            )
            restored = client.post(
                "/api/expert-reviews",
                json={**body, "decision": "withdrawn", "supersedes_id": response.json()["id"]},
            )
            self.assertEqual(restored.status_code, 200, restored.text)
            self.assertEqual(restored.json()["decision"], "withdrawn")
            self.assertEqual(
                client.post(
                    "/api/expert-reviews", json={**body, "decision": "withdrawn"}
                ).status_code,
                422,
            )
            identity.clear()
            self.assertEqual(client.post("/api/expert-reviews", json=body).status_code, 401)

    def test_real_catboost_persists_across_service_restart_and_data_append(self):
        root = Path(__file__).resolve().parent.parent / "training"
        sys.path[:0] = [str(root), str(root / "checks")]
        import classifier_service
        from lib.risk import direct_dataset, direct_fit, direct_options
        from test_direct_risk import context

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
                head = classifier_service.ClassifierService(
                    folder,
                    "hourly.parquet",
                    dict(model_dir="trained/model", unit="К-1", horizon_hours=168),
                )
                head.persistence = ClassifierCache(self.store, self.scope)
                return head

            at = c["frame"].index[2200]
            native = classifier_service._load(folder / "trained/model")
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

    def test_real_dashboard_suppression_preserves_raw_kts_and_sensor_coefficients(self):
        root = Path(__file__).resolve().parent.parent / "training"
        sys.path[:0] = [str(root), str(root / "checks")]
        import main
        from fleet_config import Boiler, Fleet
        from k2_model import K2Service
        from lib.training.pipeline import run
        from monitoring import DashboardPersistence
        from test_runtime_performance import fixture

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            cfg = fixture(folder)
            cfg["models"] = ["AAKR"]
            cfg["threshold_policy"]["methods"] = ["global"]
            with redirect_stdout(io.StringIO()):
                run(cfg)
            registry = pd.read_csv(folder / "out/models.csv")
            model_path = (
                Path(registry.iloc[-1]["model_dir"])
                if "model_dir" in registry
                else Path(registry.iloc[-1]["path"])
            )
            path = folder / "source/К-1/hourly.parquet"
            raw = pd.read_parquet(path)
            raw.loc[raw.index[-12:], "pressure"] += 10
            raw.to_parquet(path, index=False)
            service = K2Service(
                folder,
                str(path),
                str(model_path),
                "mean::instant",
                None,
                24,
                0.5,
                3,
                [1, 2, 3],
                model_unit="К-1",
            )
            boiler = Boiler(
                dict(id="tpp", name="ТЭЦ"),
                dict(
                    id="5",
                    name="К-1",
                    description="",
                    modelAccuracy=0.84,
                    modelAccuracyMetric="precision",
                ),
                service,
            )
            fleet = Fleet([boiler])

            async def identity():
                return {"sub": "expert-user", "roles": ["expert"]}

            original_overrides = dict(main.app.dependency_overrides)
            main.app.dependency_overrides[main.require_authentication] = identity
            try:
                with (
                    patch.object(main, "STORE", self.store),
                    patch.object(main, "FLEET", fleet),
                    patch.object(main, "PERSISTENCE", DashboardPersistence(self.store)),
                    patch.object(main.HOUR_WORKER, "start"),
                    patch.object(main.HOUR_WORKER, "stop"),
                ):
                    # Routes constructed at import retain their store/fleet; install a separate
                    # router app for POST, while testing the real dashboard GET directly.
                    first = main.automatic_bundle(None, boiler)
                    self.assertEqual(first["storage"]["status"], "ok", first.get("storage"))
                    self.assertEqual(
                        first.get("cacheSource"), "computed", first.get("cacheWarning")
                    )
                    service._cache.clear()
                    main._bundle_cache.clear()
                    with patch.object(
                        service, "evaluate", side_effect=AssertionError("Native inference repeated")
                    ):
                        restored = main.get_dashboard_data("tpp", "5", None)
                        detail = main.get_parameter("pressure", "tpp", "5", None)
                    self.assertEqual(restored["cacheSource"], "postgresql")
                    self.assertTrue(detail["timeline"])
                    self.assertEqual(
                        restored["summary"]["healthSeries"], first["summary"]["healthSeries"]
                    )
                    self.assertEqual(
                        restored["parameters"]["pressure"]["observations"],
                        first["parameters"]["pressure"]["observations"],
                    )
                    restarted = K2Service(
                        folder,
                        str(path),
                        str(model_path),
                        "mean::instant",
                        None,
                        24,
                        0.5,
                        3,
                        [1, 2, 3],
                        model_unit="К-1",
                    )
                    other_device = Boiler(boiler.tpp, boiler.unit, restarted)
                    self.assertIsNone(restarted._model)
                    with (
                        patch.object(main, "FLEET", Fleet([other_device])),
                        patch.object(
                            restarted,
                            "evaluate",
                            side_effect=AssertionError("Restart recomputed detector"),
                        ),
                    ):
                        recovered = main.get_dashboard_data("tpp", "5", None)
                        self.assertEqual(recovered["cacheSource"], "postgresql")
                        self.assertTrue(
                            main.get_parameter("pressure", "tpp", "5", None)["timeline"]
                        )
                        self.assertTrue(
                            main.get_data("tpp", "5", None, limit=100, offset=0)["data"]
                        )
                        self.assertTrue(main.get_columns("tpp", "5", None)["columns"])
                        with patch.object(
                            main.REPAIRS,
                            "lookup",
                            return_value=dict(
                                operatingState="repair",
                                operatingStateLabel="Аварийный ремонт",
                                operatingStateSource="repairs",
                            ),
                        ):
                            relabeled = main.get_dashboard_data("tpp", "5", None)
                            self.assertEqual(relabeled["overview"]["operatingState"], "repair")
                            self.assertEqual(
                                relabeled["summary"]["healthScore"], first["summary"]["healthScore"]
                            )
                        other_device.classifier = SimpleNamespace(
                            evaluate=lambda at: dict(
                                status="ok", risk=True, horizonHours=168, score=0.8, threshold=0.5
                            )
                        )
                        independent = main.get_dashboard_data("tpp", "5", None)
                        self.assertTrue(independent["classifier"]["risk"])
                        self.assertEqual(independent["cacheSource"], "postgresql")
                        with self.store.connection() as conn:
                            record = conn.execute(
                                "SELECT risk FROM sensor_observations WHERE id=%s",
                                (
                                    independent["parameters"]["pressure"]["observations"][0][
                                        "observation_id"
                                    ],
                                ),
                            ).fetchone()
                        self.assertIs(record["risk"], True)
                    p = first["parameters"]["pressure"]
                    self.assertGreater(p["riskScore"], 1)
                    observation = p["observations"][0]
                    self.store.review(
                        boiler.key,
                        observation["f_id"],
                        observation["observation_id"],
                        "rejected",
                        "false_alarm",
                    )
                    second = main.get_dashboard_data("tpp", "5", None)
                    self.assertEqual(second["cacheSource"], "postgresql")
                    self.assertEqual(
                        second["summary"]["healthScore"], first["summary"]["healthScore"]
                    )
                    self.assertEqual(second["parameters"]["pressure"]["riskScore"], p["riskScore"])
                    self.assertTrue(second["parameters"]["pressure"]["alarmSuppressed"])
                    self.assertFalse(
                        any(
                            a.get("kind") == "sensor" and a.get("column") == "pressure"
                            for a in second["alerts"]
                        )
                    )
                    self.assertFalse(
                        any(
                            s.get("column") == "pressure"
                            for a in second["alerts"]
                            for s in a.get("sensors", [])
                        )
                    )
                    self.assertFalse(first["parameters"]["pressure"].get("alarmSuppressed"))
                    self.assertEqual(second["overview"]["modelAccuracy"], 0.84)
                    with patch.object(
                        self.store,
                        "initialize",
                        side_effect=DatabaseUnavailable("temporary outage"),
                    ):
                        offline = main.get_dashboard_data("tpp", "5", None)
                    self.assertTrue(offline["parameters"]["pressure"]["alarmSuppressed"])
                    self.assertEqual(offline["overview"]["storage"]["status"], "unavailable")
                    self.assertFalse(offline["parameters"]["pressure"].get("observations"))
            finally:
                main.app.dependency_overrides = original_overrides

    def test_automatic_risk_is_recorded_even_without_a_regressor(self):
        import main
        from monitoring import DashboardPersistence

        frame = pd.DataFrame({"load": [200.0], "temp": [110.0]}, index=[self.at])
        boiler = SimpleNamespace(
            key=self.scope,
            tpp={"id": "tpp", "name": "ТЭЦ"},
            unit={"id": "5", "name": "К-5"},
            classifier=SimpleNamespace(
                evaluate=lambda at: dict(status="ok", risk=True, horizonHours=168)
            ),
            service=SimpleNamespace(
                data=lambda: (frame, ["load", "temp"], []),
                clamp=lambda at: at,
                data_range=lambda: {},
                model_root=Path("absent"),
                last_performance={},
            ),
        )
        with (
            patch.object(main, "STORE", self.store),
            patch.object(main, "PERSISTENCE", DashboardPersistence(self.store)),
            patch.object(main, "get_bundle", side_effect=main.DataUnavailable("No detector")),
        ):
            result = main.automatic_bundle(self.at, boiler)
        self.assertEqual(result["storage"]["status"], "ok", result)
        with self.store.connection() as conn:
            rows = conn.execute("SELECT * FROM sensor_observations").fetchall()
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["risk"] is True and r["sensor_deviation"] is None for r in rows))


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
