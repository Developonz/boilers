"""PostgreSQL contracts: normalized results survive cache deletion and upgrades."""

import os
import tempfile
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ml_service.dashboard import details as dashboard_details
from ml_service.dashboard import views as dashboard_views
from shared.storage.database import DatabaseSettings, PostgresStore, ReviewConflict
from shared.storage.keys import digest


@unittest.skipUnless(
    os.getenv("TEST_POSTGRES_PORT"), "Set TEST_POSTGRES_PORT for real PostgreSQL checks"
)
class NormalizedStorageTests(unittest.TestCase):
    def setUp(self):
        self.settings = DatabaseSettings(
            enabled=True,
            host=os.getenv("TEST_POSTGRES_HOST", "127.0.0.1"),
            port=int(os.environ["TEST_POSTGRES_PORT"]),
            dbname=os.getenv("TEST_POSTGRES_DB", "postgres"),
            user=os.getenv("TEST_POSTGRES_USER", "postgres"),
            password=os.getenv("TEST_POSTGRES_PASSWORD", ""),
            schema="test_toir_" + uuid.uuid4().hex,
        )
        self.store = PostgresStore(self.settings)
        self.store.initialize()
        self.scope, self.at = ("station", "5"), pd.Timestamp("2026-01-01 12:00")
        self.parameters = [
            dict(
                column="t",
                name="Temperature",
                sensor_id="opc-t",
                deviation=1.234567890123,
                equipment=[dict(code="m1", name="Motor 1"), dict(code="m2", name="Motor 2")],
            )
        ]

    def tearDown(self):
        from psycopg import sql

        with self.store.connection() as conn:
            conn.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.settings.schema))
            )
        self.store.close()

    def record(self, model="m", inputs="x", scope=None, parameters=None, at=None):
        return self.store.observations(
            scope or self.scope,
            ("Station", "Boiler"),
            at or self.at,
            model,
            inputs,
            parameters or self.parameters,
            details={
                "artifact_hash": "artifact-" + model,
                "method": "AAKR",
                "result": dict(score=2.0, threshold=1.0, health_coefficient=30, is_anomaly=True),
            },
        )

    def test_one_observation_for_two_mechanisms_and_full_column_comments(self):
        result = self.record()
        self.assertEqual(result, self.record())
        self.assertEqual(len(result["t"]), 2)
        self.assertEqual(result["t"][0]["observation_id"], result["t"][1]["observation_id"])
        with self.store.connection() as conn:
            row = conn.execute("SELECT * FROM sensor_observations").fetchone()
            self.assertEqual(set(row), {
                "id", "calculation_id", "sensor_id", "sensor_deviation",
                "channel_name", "expected", "norm_low", "norm_high", "contribution", "display",
            })
            self.assertEqual(row["sensor_deviation"], 1.234567890123)
            stamp = conn.execute("SELECT timestamp FROM calculations").fetchone()["timestamp"]
            self.assertEqual(stamp.hour, 4)
            missing = conn.execute(
                """SELECT c.relname,a.attname FROM pg_class c
                JOIN pg_namespace n ON n.oid=c.relnamespace JOIN pg_attribute a ON a.attrelid=c.oid
                WHERE n.nspname=%s AND c.relkind='r' AND c.relname NOT LIKE 'legacy_%%'
                  AND a.attnum>0 AND NOT a.attisdropped AND col_description(c.oid,a.attnum) IS NULL""",
                (self.settings.schema,),
            ).fetchall()
            self.assertEqual(missing, [])

    def test_reviews_and_model_scope_survive_all_dashboard_cache_deletion(self):
        record = self.record()["t"][0]
        args = (self.scope, record["equipment_id"], record["observation_id"])
        rejected = self.store.review(*args, "rejected", "false_alarm", "normal")
        self.assertEqual(
            rejected["id"], self.store.review(*args, "rejected", "false_alarm", "normal")["id"]
        )
        with self.store.connection() as conn:
            conn.execute("DELETE FROM dashboard_cache")
            conn.execute("DELETE FROM legacy_prediction_cache")
        self.assertEqual(self.store.reviews(self.scope, "m")[0]["decision"], "rejected")
        self.assertEqual(self.store.reviews(self.scope, "other"), [])
        self.assertEqual(self.record()["t"][0]["observation_id"], record["observation_id"])
        with self.assertRaises(ReviewConflict):
            self.store.review(*args, "confirmed", "sensor_fault")
        restored = self.store.review(*args, "withdrawn", "false_alarm", "", rejected["id"])
        self.assertEqual(restored["decision"], "withdrawn")
        with self.store.connection() as conn:
            self.assertEqual(
                conn.execute("SELECT count(*) AS n FROM expert_reviews").fetchone()["n"], 2
            )

    def test_hourly_graph_preserves_month_versions_and_skips_future_models(self):
        from ml_service.dashboard.health_history import health_points

        at = pd.Timestamp("2026-02-01 01:00")
        settings = {"view": "mean::instant"}
        for timestamp, available, model, kts in (
            ("2026-01-31 23:00", "2026-01-01", "january", 81),
            ("2026-02-01 01:00", "2026-02-01", "february", 63),
            ("2026-01-31 23:00", "2026-02-01", "future", 99),
            ("2026-01-31 23:00", "2026-01-01", "wrong-view", 22),
        ):
            self.store.observations(
                self.scope, ("Station", "Boiler"), pd.Timestamp(timestamp), model, "fixture",
                self.parameters, details=dict(
                    available_at=available,
                    settings={"view": "top5::instant"} if model == "wrong-view" else settings,
                    result={"health_coefficient": kts},
                ),
            )
        result = health_points(self.store, self.scope, at,
                               {"start": "2026-01-31 23:00"}, settings, 63)
        self.assertEqual([point["value"] for point in result], [81, None, 63])

    def test_older_mechanism_cards_recover_past_states_from_db_without_scoring(self):
        state_point = dict(column="motor_state", name="ДС-А", sensor_id="opc-state",
                           signal_type="categorical")
        ids = {}
        for lag, mode, state in ((2, "working", "Скорость 1"), (1, "stopped", "Выключен"),
                                 (0, "working", "Скорость 2")):
            t = self.at - pd.Timedelta(hours=lag)
            rec = self.record(at=t, parameters=[state_point])["motor_state"][0]
            ids[lag] = rec["calculation_id"]
            self.store.save_dashboard_hour(rec["calculation_id"], "view", "input", ["source"],
                {"state": {"operatingState": mode}}, None,
                [dict(observation_id=rec["observation_id"], channel_name="motor_state",
                      display={"currentLabel": state})])
        with self.store.connection() as conn:
            sensor = conn.execute("SELECT id FROM sensors WHERE legacy_identifier='opc-state'").fetchone()
        result = self.store.previous_mechanism_states(ids[0], [sensor["id"]], self.at, "working")
        self.assertEqual(result, {sensor["id"]: ["Скорость 1"]})

    def test_classifier_is_one_boiler_result_and_does_not_duplicate_sensors(self):
        observations = self.record()
        calls = []

        def compute():
            calls.append(1)
            return dict(
                status="ok", score=0.8, threshold=0.5, risk=True, confirmed=False, horizonHours=168
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(
                pool.map(
                    lambda _: self.store.classifier(self.scope, self.at, "c", "x", compute),
                    range(4),
                )
            )
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(r["risk"] is True for r in results))
        self.assertEqual(self.record(), observations)
        with self.store.connection() as conn:
            self.assertEqual(
                conn.execute("SELECT count(*) AS n FROM classifier_results").fetchone()["n"], 1
            )
            self.assertEqual(
                conn.execute("SELECT count(*) AS n FROM sensor_observations").fetchone()["n"], 1
            )
        self.assertEqual(self.store.monitoring()[0]["equipment_names"], ["Motor 1", "Motor 2"])
        self.store.review(
            self.scope, None, observations["t"][0]["observation_id"], "rejected", "false_alarm"
        )
        row = self.store.monitoring()[0]
        self.assertTrue(row["risk"])
        self.assertEqual(row["equipment_names"], [])

    def test_old_risk_is_not_carried_into_new_hour_and_errors_are_retried(self):
        self.store.classifier(
            self.scope,
            self.at,
            "c",
            "x",
            lambda: dict(status="ok", score=0.2, threshold=0.5, risk=False, horizonHours=168),
        )
        self.record(at=self.at + pd.Timedelta("1h"))
        self.assertIsNone(self.store.monitoring()[0]["risk"])
        calls = []
        for _ in range(2):
            self.store.classifier(
                self.scope,
                self.at,
                "bad",
                "x",
                lambda: calls.append(1) or dict(status="error", risk=None),
            )
        self.assertEqual(len(calls), 2)

    def test_group_version_is_shared_and_concurrent_sensor_writes_are_idempotent(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            values = list(pool.map(lambda _: self.record(), range(4)))
        self.assertTrue(all(v == values[0] for v in values))
        self.record(scope=("station", "6"))
        with self.store.connection() as conn:
            self.assertEqual(
                conn.execute("SELECT count(*) AS n FROM model_versions").fetchone()["n"], 1
            )
            self.assertEqual(
                conn.execute("SELECT count(*) AS n FROM sensor_observations").fetchone()["n"], 2
            )

    def test_226_sensors_are_bulk_written_and_unknown_does_not_become_zero(self):
        parameters = [
            dict(
                column="s" + str(i),
                name="S" + str(i),
                sensor_id="s" + str(i),
                deviation=None if i == 0 else i / 10,
                equipment=[],
            )
            for i in range(226)
        ]
        records = self.record(parameters=parameters)
        self.assertEqual(len(records), 226)
        self.assertIsNone(records["s0"][0]["equipment_id"])
        with self.store.connection() as conn:
            self.assertEqual(
                conn.execute("SELECT count(*) AS n FROM sensor_observations").fetchone()["n"], 226
            )
            self.assertIsNone(
                conn.execute(
                    "SELECT sensor_deviation FROM sensor_observations ORDER BY id LIMIT 1"
                ).fetchone()["sensor_deviation"]
            )

    def test_cursor_is_separate_and_old_views_do_not_move_it(self):
        hours = pd.date_range("2025-01-01", periods=100, freq="h")
        self.assertEqual(self.store.due_hours(self.scope, hours), [hours[-1]])
        self.store.advance(self.scope, hours[-1])
        later = pd.date_range(hours[0], periods=160, freq="h")
        due = self.store.due_hours(self.scope, later)
        self.assertEqual(due, list(later[100:124]))
        self.record()
        self.assertEqual(self.store.due_hours(self.scope, later), due)

    def test_missing_regressor_does_not_duplicate_null_sensors_when_risk_changes(self):
        from types import SimpleNamespace

        import main
        from ml_service.dashboard.persistence import DashboardPersistence

        frame = pd.DataFrame(dict(load=[200.0], temperature=[110.0]), index=[self.at])
        boiler = SimpleNamespace(
            key=self.scope,
            tpp=dict(name="Station"),
            unit=dict(name="Boiler"),
            service=SimpleNamespace(data=lambda: (frame, list(frame), []), clamp=lambda at: at),
        )
        with (
            patch.object(main.runtime.presenter, "store", self.store),
            patch.object(main.runtime.presenter, "persistence", DashboardPersistence(self.store)),
        ):
            for risk in (True, False):
                result = main.runtime.snapshots.persist_without_regressor(
                    boiler, self.at, dict(status="ok", risk=risk, horizonHours=168)
                )
                self.assertEqual(result["status"], "ok")
        with self.store.connection() as conn:
            self.assertEqual(
                conn.execute("SELECT count(*) AS n FROM sensor_observations").fetchone()["n"], 2
            )
            self.assertEqual(
                conn.execute("SELECT status FROM calculations").fetchone()["status"], "no_estimate"
            )

    def test_populated_legacy_schema_migrates_reviews_snapshots_and_orphans_once(self):
        from dataclasses import replace

        from psycopg import sql
        from psycopg.types.json import Jsonb

        settings = replace(self.settings, schema="test_toir_" + uuid.uuid4().hex)
        upgraded = PostgresStore(settings)
        try:
            with self.store.connection() as conn:
                conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(settings.schema)))
                conn.execute(
                    sql.SQL("SET LOCAL search_path TO {},pg_catalog").format(
                        sql.Identifier(settings.schema)
                    )
                )
                for migration in sorted(
                    (Path(__file__).resolve().parents[1] / "shared" / "migrations").glob("00[1-4]*.sql")
                ):
                    conn.execute(migration.read_text(encoding="utf-8"))
                bindings, observations = [], []
                for code in ("m1", "m2"):
                    binding = conn.execute(
                        """INSERT INTO sensor_registry(tpp_id,tpp_name,boiler_id,
                        boiler_name,sensor_id,sensor_name,equipment_id,equipment_name)
                        VALUES ('station','Station','5','Boiler','opc-t','Temperature',%s,%s) RETURNING id""",
                        (code, code),
                    ).fetchone()["id"]
                    observation = conn.execute(
                        """INSERT INTO sensor_observations(f_id,sensor_deviation,risk,timestamp)
                        VALUES (%s,1.7,true,%s) RETURNING id""",
                        (binding, self.store.timestamp(self.at)),
                    ).fetchone()["id"]
                    bindings.append(binding)
                    observations.append(observation)
                orphan = conn.execute(
                    """INSERT INTO sensor_observations(f_id,sensor_deviation,risk,timestamp)
                    VALUES (%s,2.1,NULL,%s) RETURNING id""",
                    (bindings[0], self.store.timestamp(self.at - pd.Timedelta("1h"))),
                ).fetchone()["id"]
                records = [
                    dict(f_id=b, observation_id=o, sensor_id="opc-t", equipment_id="m" + str(i + 1))
                    for i, (b, o) in enumerate(zip(bindings, observations))
                ]
                conn.execute(
                    """INSERT INTO prediction_cache(cache_key,cache_kind,tpp_id,boiler_id,timestamp,
                    model_key,input_key,payload,observation_ids) VALUES ('old','observations','station','5',%s,
                    'm','x',%s,%s)""",
                    (self.store.timestamp(self.at), Jsonb({"t": records}), observations),
                )
                snapshot = dict(overview={}, parameters={"Temperature": dict(observations=records)})
                conn.execute(
                    """INSERT INTO prediction_cache(cache_key,cache_kind,tpp_id,boiler_id,timestamp,
                    model_key,input_key,payload) VALUES (%s,'dashboard','station','5',%s,'snap','x',%s)""",
                    (
                        digest(["dashboard", self.scope, str(self.at), "snap", "x"]),
                        self.store.timestamp(self.at),
                        Jsonb(snapshot),
                    ),
                )
                conn.execute(
                    """INSERT INTO expert_reviews(f_id,observation_id,decision,problem_type)
                    VALUES (%s,%s,'rejected','false_alarm')""",
                    (bindings[0], observations[0]),
                )
                conn.execute(
                    """INSERT INTO prediction_cache(cache_key,cache_kind,tpp_id,boiler_id,
                    timestamp,model_key,input_key,payload) VALUES ('old-classifier','classifier',
                    'station','5',%s,'classifier-content-key','inputs',%s)""",
                    (
                        self.store.timestamp(self.at),
                        Jsonb(
                            dict(
                                status="ok",
                                score=0.8,
                                threshold=0.5,
                                risk=True,
                                confirmed=False,
                                horizonHours=168,
                            )
                        ),
                    ),
                )
            upgraded.initialize()
            reviews = upgraded.reviews(self.scope, "m")
            self.assertEqual(len(reviews), 1)
            self.assertEqual(reviews[0]["decision"], "rejected")
            migrated_risk = upgraded.classifier(
                self.scope,
                self.at,
                "classifier-content-key",
                "inputs",
                lambda: self.fail("Migrated classifier was rerun"),
            )
            self.assertEqual(migrated_risk["cacheSource"], "postgresql")
            self.assertTrue(migrated_risk["risk"])
            restored = upgraded.dashboard_snapshot(self.scope, self.at, "snap", "x")
            values = restored["parameters"]["Temperature"]["observations"]
            self.assertEqual(values[0]["observation_id"], values[1]["observation_id"])
            self.assertNotIn("f_id", values[0])
            with upgraded.connection() as conn:
                self.assertEqual(
                    conn.execute("SELECT count(*) AS n FROM sensor_observations").fetchone()["n"], 2
                )
                self.assertEqual(
                    conn.execute("SELECT count(*) AS n FROM legacy_observation_map").fetchone()[
                        "n"
                    ],
                    3,
                )
                self.assertEqual(
                    conn.execute(
                        "SELECT observation_id FROM legacy_observation_map WHERE legacy_id=%s",
                        (orphan,),
                    ).fetchone()["observation_id"],
                    orphan,
                )
                self.assertEqual(
                    conn.execute("SELECT count(*) AS n FROM legacy_sensor_observations").fetchone()[
                        "n"
                    ],
                    3,
                )
            upgraded._initialized = False
            upgraded.initialize()
            self.assertEqual(len(upgraded.reviews(self.scope, "m")), 1)
        finally:
            upgraded.close()
            with self.store.connection() as conn:
                conn.execute(
                    sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                        sql.Identifier(settings.schema)
                    )
                )

    def test_restart_and_cache_clear_preserve_native_model_results_and_reviews(self):
        import sys

        training = Path(__file__).resolve().parents[2] / "training"
        sys.path[:0] = [str(training), str(training / "checks")]
        import io
        from contextlib import redirect_stdout

        from lib.training.pipeline import run
        from test_runtime_performance import fixture

        import main
        from ml_service.dashboard.fleet_registry import Boiler
        from ml_service.dashboard.persistence import DashboardPersistence
        from ml_service.regression.service import RegressorService

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            cfg = fixture(folder)
            cfg["models"] = ["AAKR"]
            cfg["threshold_policy"]["methods"] = ["global"]
            with redirect_stdout(io.StringIO()):
                run(cfg)
            registry = pd.read_csv(folder / "out/models.csv")
            model_path = Path(registry.iloc[-1]["model_dir"])
            path = folder / "source/К-1/hourly.parquet"
            raw = pd.read_parquet(path)
            for name, value in zip(("КПД", "Тух средняя", "Альфа", "Присосы воздуха в КШ",
                                    "Разрежение в топке слева", "Разрежение в топке справа", "Q4"), (87,195,1.2,.15,-4,-2,.7)):
                raw[name] = value
            raw.to_parquet(path, index=False)
            service = RegressorService(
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
                dict(id="station", name="Station"),
                dict(id="5", name="К-1", description="БКЗ для проверки"),
                service,
            )
            with (
                patch.object(main.runtime.presenter, "store", self.store),
                patch.object(main.runtime.presenter, "persistence", DashboardPersistence(self.store)),
            ):
                first = main.runtime.snapshots.dashboard_snapshot(None, boiler)
                self.assertEqual(first["storage"]["status"], "ok", first.get("storage"))
                self.assertIsNotNone(first["storage"]["calculationId"])
                self.assertNotIn("_timelines", first)
                self.assertNotIn("_window_records", first)
                self.assertIsNotNone(first["summary"]["healthSeries"][-2]["value"])
                with self.store.connection() as conn:
                    self.assertEqual(conn.execute("SELECT count(*) AS n FROM dashboard_cache").fetchone()["n"], 0)
                    self.assertEqual(conn.execute("SELECT description FROM boilers WHERE external_id='5'").fetchone()["description"],
                                     "БКЗ для проверки")
                    self.assertEqual(conn.execute("SELECT unit FROM sensors WHERE name='pressure'").fetchone()["unit"], "МПа")
                from lib.research.monitoring_export import _equipment, equipment_mapping

                equipment_path = folder / "equipment.csv"
                pd.DataFrame(
                    dict(
                        sensor_name=["pressure", "temperature"], equipment_name=["Boiler", "Boiler"]
                    )
                ).to_csv(equipment_path, index=False)
                raw = pd.read_parquet(path)
                names, missing = _equipment(
                    raw,
                    dict(unit="К-1", regressor_dir=str(model_path)),
                    pd.Timestamp(raw.TimeValue.max()),
                    equipment_mapping(equipment_path),
                )
                self.assertIsInstance(names, list)
                with (
                    patch.object(service, "evaluate", side_effect=AssertionError("Native inference repeated")),
                    patch("ml_service.dashboard.snapshot_cache.read_telemetry", side_effect=AssertionError("Summary read sensor channels")),
                    patch.object(dashboard_details, "read_hourly", wraps=dashboard_details.read_hourly) as read_hour,
                ):
                    restored = main.runtime.snapshots.dashboard_snapshot(None, boiler)
                    public = dashboard_views.public_dashboard_payload(restored)
                    pressure = next(p for p in public["parameters"].values() if p["column"] == "pressure")
                    self.assertNotIn("current", pressure)
                    self.assertNotIn("expected", pressure["model"])
                    read_hour.assert_not_called()
                    detail = main.runtime.details.render_parameter(boiler, restored, pressure["name"])
                    self.assertEqual(read_hour.call_args.args[2], ["pressure"])
                    self.assertIsNotNone(detail["current"])
                    self.assertIsNotNone(detail["timeline"][-1]["low"])
                    self.assertIsNone(detail["timeline"][-2].get("low"))
                self.assertEqual(restored["cacheSource"], "postgresql")
                self.assertEqual(
                    first["summary"]["healthSeries"], restored["summary"]["healthSeries"]
                )
                parameter = next(
                    p
                    for p in first["parameters"].values()
                    if p.get("type") == "numeric" and p.get("observations")
                )
                observation = parameter["observations"][0]
                self.store.review(
                    boiler.key,
                    observation["equipment_id"],
                    observation["observation_id"],
                    "rejected",
                    "false_alarm",
                )
                presented = main.runtime.presenter.present_dashboard_snapshot(restored, boiler)
                self.assertTrue(presented["parameters"][parameter["name"]]["alarmSuppressed"])
                self.assertEqual(
                    presented["parameters"][parameter["name"]]["riskScore"], parameter["riskScore"]
                )
                self.assertEqual(
                    presented["summary"]["healthScore"], first["summary"]["healthScore"]
                )
                # A previously saved full snapshot can supply the anchor
                # without evaluating the historical hour again.
                earlier = pd.Timestamp(raw.TimeValue.max()) - pd.Timedelta(hours=1)
                archive = main.runtime.snapshots.compute_dashboard_snapshot(earlier, boiler)
                cache = main.runtime.snapshots.new_snapshot_cache()
                from shared.telemetry.access import file_version

                source = file_version(path)
                model_key = cache.model_identity(boiler, earlier)
                input_key = cache.input_identity(path, earlier, source)
                archive.update(_source_version=list(source), _snapshot_input_key=input_key,
                               _risk_revision=cache.risk_revision(boiler, earlier))
                self.store.save_dashboard_snapshot(boiler.key, earlier, model_key, input_key, archive)
                with (
                    patch.object(service, "evaluate", side_effect=AssertionError("Legacy hour recalculated")),
                    patch("ml_service.dashboard.snapshot_cache.read_telemetry", side_effect=AssertionError("Legacy prefix read")),
                ):
                    old = main.runtime.snapshots.dashboard_snapshot(earlier, boiler)
                    self.assertEqual(old["storage"]["calculationId"], archive["storage"]["calculationId"])
                    self.assertIn("_hourly_calculation", old)
                    updated = main.runtime.snapshots.dashboard_snapshot(None, boiler)
                    self.assertIsNotNone(updated["summary"]["healthSeries"][-2]["value"])
