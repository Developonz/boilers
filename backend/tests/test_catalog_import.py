"""PostgreSQL integration for catalog import, runtime reads and normalized CSV."""

import csv
import io
import json
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4
from zipfile import ZipFile

import pandas as pd
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from psycopg import sql

from shared import auth as dashboard_auth
from shared.auth import get_keycloak_client, require_authentication
from shared.auth.security import require_export_authentication
from ml_service.dashboard import details as dashboard_details
from api.export_routes import (
    ARCHIVE_EXPORTS,
    EXPORTS,
    archive_chunks,
    export_router,
)
from ml_service.dashboard.fleet_registry import load_fleet
from data_service.import_monitoring_data import main as import_command
from ml_service.jobs.backfill import HistoricalHours
from ml_service.regression.telemetry import read_hourly
from shared.storage.database import DatabaseSettings, PostgresStore
from shared.storage.fleet_import import import_fleet
from shared.telemetry.access import file_version, read_telemetry, telemetry_moment
from shared.telemetry.import_sources import (
    BoilerInput,
    Sensor,
    equipment_links,
    load_inputs,
    physical_sensors,
)
from shared.telemetry.importer import (
    TelemetryImportWorker,
    import_boiler,
    import_sources,
    source_fingerprint,
)
from shared.telemetry.postgres_source import PostgresTelemetry


class ExportAuthTest(unittest.TestCase):
    def test_download_link_uses_session_and_preserves_bearer_access(self):
        keycloak = Mock(get_user_info=AsyncMock(return_value={"sub": "reader"}))
        app = FastAPI()
        app.include_router(export_router(None, require_export_authentication))
        app.dependency_overrides[get_keycloak_client] = lambda: keycloak

        @app.get("/protected", dependencies=[Depends(require_authentication)])
        def protected():
            return {}

        with TestClient(app) as client:
            self.assertEqual(client.get("/api/export?all=true").status_code, 401)
            client.cookies.set("access_token", "browser-token")
            for headers in ({"Sec-Fetch-Site": "none"}, {"Sec-Fetch-Site": "same-origin"}, {}):
                response = client.get("/api/export", headers=headers)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["Cache-Control"], "private, no-store")
                keycloak.get_user_info.assert_awaited_with("browser-token")
            for headers in (
                {"Sec-Fetch-Site": "cross-site"},
                {"Sec-Fetch-Site": "same-site"},
                {"Origin": "https://another.example"},
                {"Authorization": "Basic invalid"},
            ):
                self.assertEqual(client.get("/api/export", headers=headers).status_code, 401)
            self.assertEqual(client.get("/protected").status_code, 401)
            response = client.get("/api/export", headers={"Authorization": "Bearer client-token"})
            self.assertEqual(response.status_code, 200)
            keycloak.get_user_info.assert_awaited_with("client-token")
            keycloak.get_user_info.side_effect = ValueError("expired")
            self.assertEqual(client.get("/api/export", headers={"Sec-Fetch-Site": "none"}).status_code, 401)


class SensorRegistryTest(unittest.TestCase):
    def test_typography_is_matched_only_unambiguously(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "hourly.parquet"
            registry = data.with_name("sensors.csv")
            column = "Расход\N{NO-BREAK SPACE}пара "
            frame = pd.DataFrame({"TimeValue": [pd.Timestamp("2025-03-01")], column: [1.]})
            frame.to_parquet(data)
            registry.write_text("kod;col;kind\n001;расход пара;num\n", encoding="utf-8")
            channel, = physical_sensors(data, registry)
            self.assertEqual((channel.opc, channel.column, channel.position), ("001", column, 1))
            frame["Расход  пара"] = 2.
            frame.to_parquet(data)
            with self.assertRaisesRegex(ValueError, "неоднозначен"):
                physical_sensors(data, registry)
            registry.write_text("kod;col;kind\n001;Другой датчик;num\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "без однозначного OPC-кода"):
                physical_sensors(data, registry)

    def test_equipment_csv_uses_boiler_prefix_for_shared_opc_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mapping.csv"
            shared = Sensor("1412", "Давление", "Давление", None, "numeric", 1)
            boilers = [
                BoilerInput(i, "1", "Н-ИТЭЦ", f"К-{i}", f"Котёл № {i}", path, [shared])
                for i in (1, 2, 10)
            ]
            header = "Код оборудования,Оборудование / элемент,Kod_ItemOPC,ItemID OPC,Наименование OPC-показателя\n"
            path.write_text(
                header + "0019,Насос,1412,any.item,КА-01 Давление\n"
                "0020,Двигатель,1412,any.item,ka-2 Давление\n"
                "0021,Вентилятор,1412,any.item,КA–10 Давление\n",
                encoding="utf-8-sig",
            )
            links, unmatched = equipment_links(boilers, path)
            self.assertFalse(unmatched)
            self.assertEqual(links, {
                1: {("1412", "0019", "Насос")},
                2: {("1412", "0020", "Двигатель")},
                10: {("1412", "0021", "Вентилятор")},
            })
            path.write_text(header + "0019,Насос,1412,any.item,КА-9 Давление\n", encoding="utf-8")
            links, unmatched = equipment_links(boilers, path)
            self.assertFalse(links)
            self.assertEqual(unmatched, [(2, "1412 (КА-9 Давление)")])
            path.write_text(header + "0019,Насос,1412,any.item,Давление\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "неоднозначная привязка.*К-1.*К-2.*К-10"):
                equipment_links(boilers, path)


@unittest.skipUnless(os.getenv("TEST_POSTGRES_PORT"), "TEST_POSTGRES_PORT required")
class CatalogImportTest(unittest.TestCase):
    def setUp(self):
        self.owner = PostgresStore(DatabaseSettings(
            enabled=True, dbname="postgres", user="postgres",
            port=int(os.environ["TEST_POSTGRES_PORT"]), schema="test_toir_" + uuid4().hex[:16],
        ))
        self.runtime = PostgresStore(replace(
            self.owner.settings, catalog_required=True, manage_schema=False,
        ))
        self.addCleanup(self.owner.close)
        self.addCleanup(self.runtime.close)
        self.addCleanup(self.drop_schema)

    def drop_schema(self):
        with self.owner.connection() as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.owner.settings.schema)))

    def fixture(self, root, *, reader=None):
        data = root / "hourly.parquet"
        frame = pd.DataFrame({
            "TimeValue": pd.date_range("2025-03-01", periods=3, freq="h"),
            "Давление": [3.1, None, None],
            "Режим": ["Работа", "Смена", None],
            "Состояние": ["из архива"] * 3,
        })
        frame.to_parquet(data, index=False)
        (root / "sensors.csv").write_text(
            "kod;col;kind\n0007;Давление;num\n008;Режим;text\n", encoding="utf-8"
        )
        with self.owner.connection() as conn:
            station = conn.execute(
                "SELECT register_monitoring_station(%s) AS id", ("ТЭЦ-1",)
            ).fetchone()["id"]
            for unit in ("К-1", "К-2"):
                boiler = conn.execute(
                    "INSERT INTO boilers(station_id,external_id,name) VALUES (%s,%s,%s) RETURNING id",
                    (station, unit, unit),
                ).fetchone()["id"]
                conn.execute(
                    "INSERT INTO boiler_import_sources(boiler_id,parquet_path) VALUES (%s,%s)",
                    (boiler, "hourly.parquet"),
                )
                conn.execute("SELECT assign_monitoring_package(%s,'regressor','models/common')", (boiler,))
                conn.execute(
                    "SELECT assign_monitoring_package(%s,'classifier','models/shared-risk',%s::jsonb)",
                    (boiler, '{"unit":"' + unit + '"}'),
                )
        links = root / "links.csv"
        links.write_text(
            "tpp_name;boiler_id;Kod_ItemOPC;Код оборудования;Оборудование / элемент\n"
            "ТЭЦ-1;К-1;0007;0019;Насос\nТЭЦ-1;К-1;0007;020;Двигатель\n", encoding="utf-8"
        )
        return data, frame, load_inputs(reader or self.runtime, root), links

    def test_generated_station_ids_follow_first_insert_and_survive_repeat(self):
        with self.owner.connection() as conn:
            def register(name):
                return conn.execute("SELECT register_monitoring_station(%s) AS id", (name,)).fetchone()["id"]

            self.assertEqual(register("Западная ТЭЦ"), 1)
            self.assertEqual(register(" западная  тэц "), 1)
            self.assertEqual(register("Восточная ТЭЦ"), 2)
            self.assertEqual(register("Западная ТЭЦ"), 1)
            self.assertEqual(register("Северная ТЭЦ"), 3)
            self.assertEqual(
                [(row["id"], row["external_id"]) for row in conn.execute(
                    "SELECT id,external_id FROM stations ORDER BY id"
                )],
                [(1, "1"), (2, "2"), (3, "3")],
            )
        with patch.dict(os.environ, {"POSTGRES_ENABLED": "true"}, clear=True):
            settings = DatabaseSettings.from_env()
        self.assertTrue(settings.catalog_required)
        self.assertFalse(settings.manage_schema)

    def test_result_schema_upgrade_preserves_references_and_refreshes_only_catalog(self):
        original_glob = Path.glob

        def before_upgrade(path, pattern):
            return (item for item in original_glob(path, pattern) if item.name != "012_monitoring_result_schema.sql")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(Path, "glob", before_upgrade):
                _, _, boilers, links = self.fixture(root, reader=self.owner)
            boiler_id = boilers[0].registry_id
            with (root / "sensors.csv").open("a", encoding="utf-8") as registry:
                registry.write("009;Резерв;num\n")
            row = self.owner.catalog_import_sources([boiler_id])[0]
            signature = source_fingerprint(row, root, links, self.owner.settings.timezone, legacy=True)
            with self.owner.connection() as conn:
                def sensor(external, name, column):
                    return conn.execute(
                        """INSERT INTO sensors(boiler_id,external_id,name,source_column,source_position)
                           VALUES (%s,%s,%s,%s,%s) RETURNING id""",
                        (boiler_id, external, name, column, 1 if column else None),
                    ).fetchone()["id"]

                pressure = sensor("0007", "Давление", "Давление")
                reserve = sensor("009", "Резерв", None)
                legacy = sensor("ПСУ-А/Sta_out", "Старый канал", None)
                model = conn.execute(
                    "INSERT INTO model_versions(kind,method,artifact_hash) VALUES ('regressor','AAKR','old') RETURNING id"
                ).fetchone()["id"]
                at = pd.Timestamp("2025-03-01")
                calculation = conn.execute(
                    """INSERT INTO calculations(calculation_key,boiler_id,model_version_id,timestamp,input_hash,
                       settings_hash,settings,status) VALUES ('old',%s,%s,%s,'input','settings','{}','no_estimate')
                       RETURNING id""",
                    (boiler_id, model, self.owner.timestamp(at)),
                ).fetchone()["id"]
                conn.execute(
                    """INSERT INTO regressor_results(calculation_id,dashboard_key,dashboard_input_hash,dashboard_meta)
                       VALUES (%s,'dashboard','input','{"state":{"operatingState":"working"}}')""",
                    (calculation,),
                )
                observation = conn.execute(
                    "INSERT INTO sensor_observations(calculation_id,sensor_id) VALUES (%s,%s) RETURNING id",
                    (calculation, pressure),
                ).fetchone()["id"]
                conn.execute(
                    """INSERT INTO sensor_model_details(observation_id,channel_name,expected,norm_low,norm_high)
                       VALUES (%s,'Давление',3,2,4)""",
                    (observation,),
                )
                conn.execute(
                    """INSERT INTO expert_reviews(observation_id,decision,problem_type)
                       VALUES (%s,'rejected','false_alarm')""",
                    (observation,),
                )
                conn.execute("INSERT INTO telemetry_hours(boiler_id,timestamp) VALUES (%s,%s)",
                             (boiler_id, self.owner.timestamp(at)))
                conn.execute(
                    "INSERT INTO telemetry_import_checkpoints(boiler_id,signature) VALUES (%s,%s)",
                    (boiler_id, signature),
                )
                self.owner._migrate(conn)

            args = SimpleNamespace(boiler_id=[boiler_id], root=root, links=links, watch=True,
                                   check=False, allow_unmatched_links=False)
            with patch("shared.telemetry.importer.import_history") as history:
                import_sources(self.runtime, args)
                history.assert_not_called()
            hour = self.runtime.dashboard_hour(("1", "К-1"), at, "dashboard", input_key="input")
            self.assertEqual(hour["id"], calculation)
            self.assertIsNone(hour["score"])
            self.assertEqual([(item["observation_id"], item["expected"]) for item in hour["sensors"]],
                             [(observation, 3.), (observation, 3.)])
            with self.runtime.connection() as conn:
                self.assertEqual(conn.execute("SELECT count(*) AS n FROM regressor_results").fetchone()["n"], 0)
                self.assertEqual(conn.execute("SELECT observation_id FROM expert_reviews").fetchone()["observation_id"],
                                 observation)
                self.assertEqual(conn.execute("SELECT norm_high FROM sensor_model_details").fetchone()["norm_high"], 4)
                ids = {item["id"]: (item["kod_itemopc"], item["legacy_identifier"]) for item in conn.execute(
                    "SELECT id,kod_itemopc,legacy_identifier FROM sensors WHERE boiler_id=%s", (boiler_id,)
                )}
                self.assertEqual(ids[pressure], ("0007", None))
                self.assertEqual(ids[reserve], ("009", None))
                self.assertEqual(ids[legacy], (None, "ПСУ-А/Sta_out"))

    def test_catalog_keeps_link_without_measurements_and_preserves_old_values(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, frame, boilers, links = self.fixture(root)
            with (root / "sensors.csv").open("a", encoding="utf-8") as registry:
                registry.write("009;Канал без замеров;num\n")
            with links.open("a", encoding="utf-8") as stream:
                stream.write("ТЭЦ-1;К-1;009;022;Узел\n")
            boilers = load_inputs(self.runtime, root)
            associations, unmatched = equipment_links(boilers, links)
            self.assertEqual(unmatched, [])
            boiler = boilers[0]
            self.assertEqual(import_boiler(self.runtime, boiler, associations[boiler.scope]), (3, 3))
            with self.runtime.connection() as conn:
                match = conn.execute(
                    """SELECT s.source_column,e.external_id AS equipment_code
                       FROM sensors s JOIN sensor_equipment se ON se.sensor_id=s.id
                       JOIN equipment e ON se.equipment_id=e.id
                       WHERE s.boiler_id=%s AND s.kod_itemopc='009'""",
                    (boiler.registry_id,),
                ).fetchone()
                self.assertEqual(match, {"source_column": None, "equipment_code": "022"})
            source = PostgresTelemetry(self.runtime, boiler.registry_id, {})
            self.assertEqual(source.columns(), ("TimeValue", "Давление", "Режим"))

            frame = frame.drop(columns="Давление")
            frame.loc[len(frame)] = [pd.Timestamp("2025-03-01 03:00"), "Работа", "из архива"]
            frame.to_parquet(data, index=False)
            boiler = load_inputs(self.runtime, root)[0]
            self.assertEqual(import_boiler(self.runtime, boiler, associations[boiler.scope]), (4, 3))
            result = read_telemetry(source)
            self.assertEqual(result["Давление"].iloc[0], 3.1)
            self.assertTrue(pd.isna(result["Давление"].iloc[-1]))

    def test_import_existing_fleet_with_one_command_and_keep_old_links(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data_dir = root / "data" / "telemetry"
            risk_dir = root / "models" / "risk"
            for path in (data_dir, risk_dir, root / "models" / "shared"):
                path.mkdir(parents=True)
            pd.DataFrame({"TimeValue": [pd.Timestamp("2025-03-01")], "Давление": [3.1]}).to_parquet(
                data_dir / "hourly.parquet", index=False,
            )
            (data_dir / "sensors.csv").write_text("kod;col;kind\n0007;Давление;num\n", encoding="utf-8")
            config = {
                "defaults": {
                    "data_path": r"C:\\backup\\data\\telemetry\\hourly.parquet",
                    "model_dir": "/old/app/models/shared",
                    "alarm_view": "top5::instant",
                },
                "boilers": [
                    {"tpp_id": "2", "tpp_name": "Западная ТЭЦ", "ka_id": "К-1", "name": "Котёл 1",
                     "repair_station": "ЗТЭЦ", "load_sources": ["Расход А", "Расход Б"],
                     "classifier": {"threshold_rule": "alarm_budget_recall", "models": [
                         {"model_dir": "models/risk", "unit": "К-1", "horizon_hours": 168, "threshold": 0.7},
                     ]}},
                    {"tpp_id": "old-east", "tpp_name": "Восточная ТЭЦ", "ka_id": "К-1", "name": "Котёл 1"},
                    {"enabled": False},
                ],
            }
            legacy = root / "data" / "saved-fleet.json"
            legacy.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8-sig")
            settings = self.owner.settings
            with (
                patch.dict(os.environ, {
                    "POSTGRES_ENABLED": "true", "POSTGRES_PORT": str(settings.port),
                    "POSTGRES_SCHEMA": settings.schema, "POSTGRES_HOST": settings.host,
                    "POSTGRES_DB": settings.dbname, "POSTGRES_USER": settings.user,
                    "FLEET_CONFIG": "data/saved-fleet.json",
                }, clear=True),
                patch("sys.argv", ["shared.telemetry.importer.py", "--root", str(root),
                                   "--env-file", str(root / "unused.env"), "--init-schema", "--import-fleet"]),
            ):
                import_command()
                import_command()

            fleet = self.runtime.catalog_fleet()
            self.assertEqual([row["tpp_id"] for row in fleet], ["1", "2"])
            first = fleet[0]["options"]
            self.assertEqual(first["load_sources"], ["Расход А", "Расход Б"])
            self.assertEqual(first["repair_station"], "ЗТЭЦ")
            self.assertEqual(first["alarm_view"], "top5::instant")
            self.assertEqual(first["model_dir"], "models/shared")
            self.assertEqual(first["classifier"]["models"][0]["threshold"], 0.7)
            self.assertEqual(first["classifier"]["models"][0]["threshold_rule"], "alarm_budget_recall")
            links = root / "links.csv"
            links.write_text(
                "tpp_id;ka_id;Kod_ItemOPC;Код оборудования;Оборудование / элемент\n"
                "2;К-1;0007;0019;Насос\n",
                encoding="utf-8",
            )
            boilers = load_inputs(self.runtime, root)
            resolved, unmatched = equipment_links(boilers, links)
            self.assertFalse(unmatched)
            self.assertEqual(resolved, {fleet[0]["registry_id"]: {("0007", "0019", "Насос")}})
            links.write_text(links.read_text(encoding="utf8").replace("tpp_id", "station_id"), encoding="utf8")
            resolved, unmatched = equipment_links(boilers, links)
            self.assertFalse(unmatched)
            self.assertEqual(resolved, {fleet[1]["registry_id"]: {("0007", "0019", "Насос")}})
            with self.owner.connection() as conn:
                self.assertEqual(conn.execute("SELECT count(*) AS n FROM model_packages").fetchone()["n"], 2)

            config["boilers"][0]["alarm_view"] = "mean::instant"
            config["boilers"][1]["model_dir"] = "models/missing"
            legacy.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "models/missing"):
                import_fleet(self.runtime, legacy, root)
            self.assertEqual(self.runtime.catalog_fleet()[0]["options"]["alarm_view"], "top5::instant")

    def test_dashboard_lifespan_imports_registered_channels_in_background(self):
        import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, frame, boilers, mapping = self.fixture(root)
            source = PostgresTelemetry(self.runtime, boilers[0].registry_id, {})
            with patch.dict(os.environ, TELEMETRY_IMPORT_ENABLED="false"):
                self.assertIsNone(TelemetryImportWorker.from_env(self.runtime, root, mapping))

            def wait_for_rows(count):
                deadline = time.monotonic() + 8
                actual = 0
                while time.monotonic() < deadline:
                    with self.owner.connection() as conn:
                        actual = conn.execute(
                            "SELECT count(*) AS n FROM telemetry_hours WHERE boiler_id=%s",
                            (source.boiler_id,),
                        ).fetchone()["n"]
                    if actual == count:
                        return
                    time.sleep(.05)
                self.assertEqual(actual, count)

            with (
                patch.dict(os.environ, TELEMETRY_IMPORT_ENABLED="true", TELEMETRY_LINKS_FILE=str(mapping),
                           TELEMETRY_IMPORT_POLL_SECONDS="1"),
                patch.object(main.runtime.presenter, "store", self.runtime),
                patch.object(main.runtime, "worker", Mock(stop=Mock(return_value=False))),
                patch.object(main.runtime, "calculations", Mock(close=Mock(return_value=0))),
                patch.object(main.runtime, "settings", replace(main.runtime.settings, base_dir=root)),
                TestClient(main.app),
            ):
                wait_for_rows(3)
                self.assertEqual(source.columns(), ("TimeValue", "Давление", "Режим"))
                self.assertEqual(source.catalog["Давление"]["equipment"][0]["code"], "0019")
                frame.loc[len(frame)] = [pd.Timestamp("2025-03-01 03:00"), 4.4, "Работа", "архив"]
                replacement = data.with_name("new.parquet")
                frame.to_parquet(replacement, index=False)
                replacement.replace(data)
                wait_for_rows(4)
                self.assertEqual(read_telemetry(source).iloc[-1]["Давление"], 4.4)

    def test_upgrade_normalizes_existing_model_paths(self):
        glob = Path.glob

        def before_catalog_migration(path, pattern):
            paths = glob(path, pattern)
            if pattern == "*.sql" and path.name == "migrations":
                return (item for item in paths if not item.name.startswith("009_"))
            return paths

        with patch.object(Path, "glob", before_catalog_migration), self.owner.connection() as conn:
            conn.execute("INSERT INTO stations(external_id,name) VALUES ('old','ТЭЦ')")
            for boiler in ("К-1", "К-2"):
                unit = conn.execute(
                    """INSERT INTO boilers(station_id,external_id,name)
                    SELECT id,%s,%s FROM stations WHERE external_id='old' RETURNING id""",
                    (boiler, boiler),
                ).fetchone()["id"]
                conn.execute(
                    """INSERT INTO boiler_runtime_settings(boiler_id,options) VALUES (%s,
                    '{"alarm_view":"mean::instant","model_dir":"models/shared",
                     "history_dir":"models/shared/history",
                     "classifier":{"threshold_rule":"budget","models":[
                       {"model_dir":"models/risk","unit":"К-1","horizon_hours":168},
                       {"model_dir":"models/risk-24h","horizon_hours":24}
                     ]}}')""",
                    (unit,),
                )
        with self.owner.connection() as conn:
            self.owner._migrate(conn)
            self.assertEqual(conn.execute("SELECT count(*) AS n FROM model_packages").fetchone()["n"], 4)
            self.assertEqual(conn.execute("SELECT count(*) AS n FROM boiler_model_assignments").fetchone()["n"], 8)
            self.assertEqual(conn.execute("SELECT options FROM boiler_runtime_settings ORDER BY boiler_id")
                             .fetchone()["options"], {"alarm_view": "mean::instant"})
        rows = self.runtime.catalog_fleet()
        self.assertEqual([row["tpp_id"] for row in rows], ["old", "old"])
        options = rows[0]["options"]
        self.assertEqual(options["history_dir"], "models/shared/history")
        self.assertEqual(
            options["classifier"]["models"][0],
            {"model_dir": "models/risk", "threshold_rule": "budget", "unit": "К-1", "horizon_hours": 168},
        )

    def test_import_catalog_wide_round_trip_and_filtered_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            data, frame, boilers, mapping = self.fixture(Path(folder))
            links, unmatched = equipment_links(boilers, mapping)
            self.assertEqual(unmatched, [])
            for boiler in boilers:
                self.assertEqual(import_boiler(self.owner, boiler, links[boiler.scope]), (3, 3))
            fleet = self.runtime.catalog_fleet()
            self.assertEqual([row["ka_id"] for row in fleet], ["К-1", "К-2"])
            self.assertEqual([row["options"]["model_dir"] for row in fleet], ["models/common"] * 2)
            self.assertEqual(
                [row["options"]["classifier"]["models"][0]["unit"] for row in fleet], ["К-1", "К-2"]
            )
            boiler_id = fleet[0]["registry_id"]
            source = PostgresTelemetry(self.runtime, boiler_id, self.runtime.catalog_channels(boiler_id))
            self.assertEqual(source.catalog["Давление"]["external_id"], "0007")
            self.assertEqual([e["code"] for e in source.catalog["Давление"]["equipment"]], ["0019", "020"])
            pd.testing.assert_frame_equal(
                read_telemetry(source), frame.drop(columns="Состояние"), check_dtype=False,
            )
            loaded = load_fleet(Path(folder), "ignored.json", {}, {
                "window_hours": 24, "health_good": .5, "health_zero": 3., "levels": (1., 2., 3.),
            }, store=self.runtime)
            service = loaded.select("1", "К-1").service
            self.assertEqual(telemetry_moment(service.hourly_path)[0], pd.Timestamp("2025-03-01 02:00"))
            with patch.dict(os.environ, DASHBOARD_START_DATE="2025-03-01"), patch.object(
                service.hourly_path, "read", wraps=service.hourly_path.read,
            ) as read:
                _, (paused, _, _) = service.paused_data(pd.Timestamp("2025-03-01 01:00"))
                service.paused_data(pd.Timestamp("2025-03-01 02:00"))
                service.data_range()
                self.assertEqual(read.call_count, 1)
                self.assertIsNotNone(read.call_args.kwargs["start"])
                self.assertIsNotNone(read.call_args.kwargs["end"])
            pd.testing.assert_frame_equal(paused, service.data()[0])
            window, _, _ = read_hourly(service.hourly_path, start="2025-03-01 01:00", end="2025-03-01 02:00")
            self.assertEqual(window["Режим"].tolist(), ["Смена", None])
            revision = file_version(source)
            import_boiler(self.owner, boilers[0], links[boilers[0].scope])
            self.assertEqual(file_version(source), revision)
            frame.loc[0, "Давление"] = None
            frame.loc[1, "Давление"] = 4.2
            frame.to_parquet(data, index=False)
            import_boiler(self.owner, boilers[0], links[boilers[0].scope])
            self.assertGreater(file_version(source)[1], revision[1])
            self.assertTrue(pd.isna(read_telemetry(source).iloc[0]["Давление"]))
            self.assertEqual(read_telemetry(source).iloc[1]["Давление"], 4.2)
            self.assertEqual(import_boiler(self.owner, boilers[1], links[boilers[1].scope]), (3, 3))

        with self.assertRaisesRegex(ValueError, "отсутствует"):
            self.runtime.observations(("99", "К-3"), None, pd.Timestamp("2025-03-01"),
                                      "model", "input", [])
        at = pd.Timestamp("2025-03-01 01:00")
        saved = self.runtime.observations(
            ("1", "К-1"), ("Гадание", "Другой котёл"), at, "model", "input",
            [{"column": "Давление", "name": "Подменённый датчик", "sensor_id": "fake",
              "deviation": 1.5, "equipment": [{"name": "Подмена", "code": "fake"}]},
             {"column": "Вычисляемый сигнал", "name": "Сумма", "deviation": 2.1}],
            details={"result": {"score": 0.0, "threshold": 0.5, "health_coefficient": 100, "is_anomaly": False}},
        )
        self.assertEqual(len(saved["Давление"]), 2)
        self.assertNotIn("Вычисляемый сигнал", saved)
        self.assertEqual(saved["Давление"][0]["sensor_id"], "0007")

        observation = saved["Давление"][0]
        self.runtime.observations(("1", "К-1"), None, at, "legacy", "old-input", [])
        self.runtime.observations(("1", "К-1"), None, at, "unavailable", "input", [],
                                  details={"status": "no_estimate", "reason": "Нет оценки"})
        self.runtime.classifier(
            ("1", "К-1"), at, "classifier", "input",
            lambda: dict(status="ok", score=0.8, threshold=0.5, risk=True, confirmed=False),
        )
        with self.owner.connection() as conn:
            legacy = conn.execute(
                """INSERT INTO sensors(boiler_id,legacy_identifier,name)
                   SELECT boiler_id,'legacy-item/Sta_out','Старый сигнал'
                   FROM calculations WHERE id=%s RETURNING id""",
                (observation["calculation_id"],),
            ).fetchone()["id"]
            conn.execute("INSERT INTO sensor_equipment(sensor_id,equipment_id) VALUES (%s,%s)",
                         (legacy, observation["equipment_id"]))
            legacy_observation = conn.execute(
                """INSERT INTO sensor_observations(calculation_id,sensor_id) VALUES (%s,%s) RETURNING id""",
                (observation["calculation_id"], legacy),
            ).fetchone()["id"]
            conn.execute(
                """UPDATE sensor_observations o
                   SET channel_name=d.channel,expected=d.expected,norm_low=d.norm_low,norm_high=d.norm_high,
                       contribution=d.contribution
                   FROM (VALUES (%s,'Давление',3,2,4,10),(%s,'Старый сигнал',4,3,5,20))
                   d(id,channel,expected,norm_low,norm_high,contribution)
                   WHERE o.id=d.id""",
                (observation["observation_id"], legacy_observation),
            )

        app = FastAPI()
        app.include_router(export_router(self.runtime, require_export_authentication))
        keycloak = Mock(get_user_info=AsyncMock(return_value={"sub": "reader"}))
        app.dependency_overrides[get_keycloak_client] = lambda: keycloak
        with TestClient(app) as client:
            client.cookies.set("access_token", "browser-token")
            client.headers["Sec-Fetch-Site"] = "none"
            root = "/api/export/tables"
            for table in EXPORTS:
                response = client.get(f"{root}/{table}")
                self.assertEqual(response.status_code, 200, table)
                self.assertTrue(response.headers["Content-Type"].startswith("text/csv"))
            self.assertEqual(client.get(f"{root}/sensor_measurements").status_code, 404)
            self.assertEqual(client.get(f"{root}/boiler_import_sources").status_code, 404)
            packages = list(csv.DictReader(io.StringIO(client.get(f"{root}/model_packages").text)))
            assignments = list(csv.DictReader(io.StringIO(
                client.get(f"{root}/boiler_model_assignments").text
            )))
            self.assertEqual(len(packages), 2)
            self.assertEqual(len(assignments), 4)
            response = client.get(f"{root}/sensors")
            sensors = list(csv.DictReader(io.StringIO(response.text)))
            self.assertEqual(len(sensors), 4)
            self.assertEqual({row["kod_itemopc"] for row in sensors}, {"0007", "008"})
            equipment = list(csv.DictReader(io.StringIO(client.get(f"{root}/sensor_equipment").text)))
            self.assertEqual(len(equipment), 2)
            self.assertTrue({row["sensor_id"] for row in equipment} <= {row["id"] for row in sensors})
            regressor_rows = list(csv.DictReader(io.StringIO(client.get(f"{root}/regressor_results").text)))
            self.assertEqual([(row["score"], row["is_anomaly"]) for row in regressor_rows], [("0", "false")])
            risk_rows = list(csv.DictReader(io.StringIO(client.get(f"{root}/classifier_results").text)))
            self.assertEqual([(row["risk"], row["confirmed"]) for row in risk_rows], [("true", "false")])
            response = client.get(f"{root}/sensor_observations?from=2025-03-01&to=2025-03-02")
            self.assertEqual(response.status_code, 200)
            row, = csv.DictReader(io.StringIO(response.text))
            detail, = csv.DictReader(io.StringIO(client.get(
                f"{root}/sensor_model_details?from=2025-03-01&to=2025-03-02",
            ).text))
            self.assertEqual(row["id"], str(observation["observation_id"]))
            self.assertEqual(detail["observation_id"], row["id"])
            self.assertEqual((row["expected"], row["norm_low"], row["norm_high"], row["contribution"]),
                             ("3", "2", "4", "10"))
            response = client.get(f"{root}/sensor_observations?from=2025-03-02&to=2025-03-03")
            self.assertEqual(list(csv.DictReader(io.StringIO(response.text))), [])

            for period, count in (("", 1), ("&from=2025-03-02&to=2025-03-03", 0)):
                response = client.get(f"/api/export?all=true{period}")
                self.assertEqual(response.status_code, 200, response.text[:255])
                self.assertEqual(response.headers["Content-Type"], "application/zip")
                self.assertEqual(response.headers["Cache-Control"], "private, no-store")
                with ZipFile(io.BytesIO(response.content)) as archive:
                    self.assertEqual(set(archive.namelist()), {f"{name}.csv" for name in ARCHIVE_EXPORTS})
                    self.assertNotIn("sensor_model_details.csv", archive.namelist())
                    self.assertIsNone(archive.testzip())
                    self.assertEqual(len(archive.read("sensors.csv").splitlines()), 5)
                    self.assertEqual(len(archive.read("sensor_observations.csv").splitlines()), count + 1)
            self.assertEqual(client.get("/api/export?all=true&from=bad").status_code, 422)
            self.assertTrue(client.get("/api/export").headers["Content-Type"].startswith("text/csv"))

    def test_archive_uses_one_snapshot_during_concurrent_write(self):
        with self.owner.connection() as conn:
            station = conn.execute(
                "SELECT register_monitoring_station('До экспорта') AS id"
            ).fetchone()["id"]
        stream = archive_chunks(self.runtime, None, None)
        try:
            head = next(stream)
            with self.owner.connection() as conn:
                conn.execute(
                    "INSERT INTO boilers(station_id,external_id,name) VALUES (%s,'К-1','К-1')",
                    (station,),
                )
            body = head + b"".join(stream)
        finally:
            stream.close()
        with ZipFile(io.BytesIO(body)) as archive:
            self.assertEqual(len(archive.read("stations.csv").splitlines()), 2)
            self.assertEqual(len(archive.read("boilers.csv").splitlines()), 1)

    def test_backfill_survives_restart_retries_gaps_and_invalidates_corrected_suffix(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, frame, boilers, mapping = self.fixture(root)
            args = SimpleNamespace(boiler_id=[], root=root, links=mapping, watch=True,
                                   check=False, allow_unmatched_links=False)
            import_sources(self.owner, args)
            unit = boilers[0].registry_id
            timeline = list(frame.TimeValue)
            first, second, last = timeline
            end = last + pd.Timedelta(hours=5)
            queue = HistoricalHours(self.runtime)
            historic = first - pd.Timedelta(days=14)
            with self.owner.connection() as conn:
                conn.execute("INSERT INTO telemetry_hours(boiler_id,timestamp) VALUES (%s,%s)",
                             (unit, self.owner.timestamp(historic)))
            self.assertEqual(queue.due(unit, None, end, "models-v1", 12), timeline)
            self.assertEqual(queue.due(unit, None, end, "models-v1", 12, through=historic), [historic])
            self.assertEqual(queue.due(unit, first, end, "models-v1", 12, through=second), [second, first])
            self.assertEqual(queue.due(unit, second, end, "models-v1", 12), [second, last])
            self.assertEqual(queue.due(unit, first, end, "models-v1", 12), timeline)
            token = queue.claim(unit, first)
            self.assertIsNotNone(token)
            self.assertIsNone(queue.claim(unit, first))
            queue.finish(unit, first, token)
            self.assertEqual(queue.due(unit, first, end, "models-v1", 12, through=second), [second])
            queue.finish(unit, second, queue.claim(unit, second), "temporary error")
            queue.finish(unit, last, queue.claim(unit, last))
            source = PostgresTelemetry(self.runtime, unit, self.runtime.catalog_channels(unit))
            initial_version = file_version(source)
            for hour in (first, second):
                rows = self.runtime.observations(
                    ("1", "К-1"), None, hour, "model", "inputs", [{"column": "Давление", "deviation": 1.2}],
                )
                calc = rows["Давление"][0]["calculation_id"]
                self.runtime.save_dashboard_hour(calc, "dashboard-model", "input", initial_version, {}, None, [])

            queue = HistoricalHours(self.runtime)
            self.assertEqual(queue.due(unit, first, end, "models-v1", 12), [])
            with self.owner.connection() as conn:
                conn.execute(
                    "UPDATE hourly_backfill SET retry_at=now() WHERE boiler_id=%s AND status='retry'", (unit,),
                )
            self.assertEqual(queue.due(unit, first, end, "models-v1", 12), [second])
            old_claim = queue.claim(unit, second)
            self.assertIsNotNone(old_claim)
            added = last + pd.Timedelta(hours=1)
            frame.loc[len(frame)] = [added, 2.0, "Новый час", "архив"]
            frame.to_parquet(data, index=False)
            import_sources(self.owner, args)
            self.assertEqual(queue.due(unit, first, end, "models-v1", 12), [added])
            with ThreadPoolExecutor(max_workers=1) as pool:
                with self.owner.connection() as writer:
                    writer.execute("SELECT calculation_id FROM dashboard_hours WHERE calculation_id=%s FOR UPDATE",
                                   (calc,)).fetchone()
                    reading = pool.submit(self.runtime.dashboard_hour, ("1", "К-1"), second,
                                          "dashboard-model", source=file_version(source), accept_prior_source=True)
                    self.assertIsNotNone(reading.result(2))
            queue.finish(unit, added, queue.claim(unit, added))

            frame.loc[1, "Давление"] = 4.2
            frame.to_parquet(data, index=False)
            import_sources(self.owner, args)
            queue.finish(unit, second, old_claim)
            self.assertEqual(queue.due(unit, first, end, "models-v1", 12), [second, last, added])
            self.assertIsNone(self.runtime.dashboard_hour(
                ("1", "К-1"), second, "dashboard-model", source=file_version(source), accept_prior_source=True,
            ))
            self.assertIsNotNone(self.runtime.dashboard_hour(
                ("1", "К-1"), first, "dashboard-model", source=file_version(source), accept_prior_source=True,
            ))
            self.assertEqual(queue.due(unit, first, end, "models-v2", 12), [first, second, last, added])

            with patch("shared.telemetry.importer.import_boiler", side_effect=AssertionError("already imported")):
                import_sources(self.owner, args)

    def test_gap_reopens_old_history_and_repairs_only_reopen_affected_hours(self):
        from data_service.warehouse import insert_missing
        from shared.telemetry.repair_states import RepairSnapshots

        with tempfile.TemporaryDirectory() as folder:
            _, frame, boilers, _ = self.fixture(Path(folder))
            unit = boilers[0].registry_id
            import_boiler(self.owner, boilers[0], [])
            first, second, last = list(frame.TimeValue)
            until = last + pd.Timedelta(hours=1)
            old = first - pd.Timedelta(days=20)
            repairs = RepairSnapshots(Path(folder), store=self.runtime, station="test", shift_hours=5,
                                      max_age_hours=1, timezone=self.runtime.settings.timezone)
            queue = HistoricalHours(self.runtime, repairs)
            self.assertEqual(queue.due(unit, None, until, "model", 10), [first, second, last])
            with self.owner.connection() as conn:
                sensor = conn.execute("SELECT id FROM sensors WHERE boiler_id=%s AND signal_type='numeric'",
                                      (unit,)).fetchone()["id"]
                self.assertEqual(insert_missing(conn, unit, [(sensor, self.owner.timestamp(old), 10., None)]), 1)
            due = queue.due(unit, None, until, "model", 10)
            self.assertEqual(due, [first, second, last, old])
            for at in due:
                queue.finish(unit, at, queue.claim(unit, at))
            with self.owner.connection() as conn:
                conn.execute("INSERT INTO repair_snapshots(station,snapshot_at,equipment) VALUES ('test',%s,'[]')",
                             (second - pd.Timedelta(hours=5),))
            self.assertEqual(queue.due(unit, None, until, "model", 10), [second, last])
            for at in [second, last]:
                queue.finish(unit, at, queue.claim(unit, at))
            self.assertEqual(queue.due(unit, None, until, "model", 10), [])
            with self.owner.connection() as conn:
                conn.execute("UPDATE repair_snapshots SET updated_at=clock_timestamp() WHERE station='test'")
            self.assertEqual(queue.due(unit, None, until, "model", 10), [second, last])

    def test_regressor_and_classifier_read_only_the_requested_prefix(self):
        from ml_service.regression.service import RegressorService
        from ml_service.risk.classifier import ClassifierService
        from shared.telemetry.importer import publish_telemetry_revision

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, frame, boilers, _ = self.fixture(root)
            unit = boilers[0].registry_id
            import_boiler(self.owner, boilers[0], [])
            source = PostgresTelemetry(self.runtime, unit, self.runtime.catalog_channels(unit))
            end = frame.TimeValue.max()
            version = source.version()
            reg = RegressorService(root, "", "", "test", None, 24, .5, 3, (1, 2, 3))
            reg.telemetry_source = source
            head = ClassifierService(root, "", {})
            head.path = source
            config = {"units": {"unit": {"aliases": {}, "roles": {"Давление": "numeric"}}}}
            read = source.read

            def append_during_read(*args, **kwargs):
                data = read(*args, **kwargs)
                added = self.owner.timestamp(end + pd.Timedelta(hours=1))
                with self.owner.connection() as conn:
                    conn.execute("INSERT INTO telemetry_hours(boiler_id,timestamp) VALUES (%s,%s)", (unit, added))
                    publish_telemetry_revision(conn, unit, added)
                return data

            with patch.object(source, "read", side_effect=append_during_read):
                result, _, _ = reg.history_window(None, end, version)
            self.assertEqual(result.index.max(), end)
            self.assertEqual(head._raw(config, "unit", version, through=end).TimeValue.max(), end)
            self.assertGreater(head._raw(config, "unit", source.version()).TimeValue.max(), end)

    def test_batch_revisions_require_a_complete_unchanged_prefix(self):
        from shared.storage.history_batch import BatchChanged, save_history_block
        from shared.telemetry.importer import publish_telemetry_revision

        with tempfile.TemporaryDirectory() as folder:
            _, frame, boilers, _ = self.fixture(Path(folder))
            unit = boilers[0].registry_id
            import_boiler(self.owner, boilers[0], [])
            source = PostgresTelemetry(self.runtime, unit, self.runtime.catalog_channels(unit))
            end = frame.TimeValue.max()
            initial = source.version()
            for hours in (1, 2):
                with self.owner.connection() as conn:
                    publish_telemetry_revision(conn, unit, self.owner.timestamp(end + pd.Timedelta(hours=hours)))
            self.assertTrue(source.matches_window(initial, end))
            self.assertFalse(source.matches_window(initial, end + pd.Timedelta(hours=1)))
            self.assertFalse(source.matches_window(initial, None))
            for boundary in (end, end - pd.Timedelta(days=1), None):
                before = source.version()
                with self.owner.connection() as conn:
                    publish_telemetry_revision(conn, unit, self.owner.timestamp(boundary) if boundary is not None else None,
                                               catalog_changed=boundary is None)
                self.assertFalse(source.matches_window(before, end))
                with self.assertRaisesRegex(BatchChanged, "Изменились входные"):
                    save_history_block(self.runtime, ("1", "К-1"), unit, uuid4(), before, [{"at": end}])
            before = source.version()
            with self.owner.connection() as conn:
                conn.execute("UPDATE telemetry_revisions SET revision=revision+1 WHERE boiler_id=%s", (unit,))
            self.assertFalse(source.matches_window(before, end))

    def test_bulk_history_scores_a_window_once_and_publishes_all_tables(self):
        from ml_service.dashboard.fleet_registry import Fleet
        from ml_service.dashboard.snapshot_cache import DashboardSnapshotCache
        from ml_service.dashboard.views import technical_state
        from ml_service.jobs.history_batch import HistoricalBatch
        from ml_service.jobs.queue import DashboardCalculations

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, frame, boilers, _ = self.fixture(root)
            unit = boilers[0].registry_id
            import_boiler(self.owner, boilers[0], [])
            source = PostgresTelemetry(self.runtime, unit, self.runtime.catalog_channels(unit))
            import main
            grid, _, _ = dashboard_details.read_hourly(source)
            times = pd.DatetimeIndex(frame.TimeValue)
            view = 'mean::instant'
            # Additional raw telemetry columns are independent of the AAKR input list.
            for name, value in zip(("КПД", "Тух средняя", "Альфа", "Присосы воздуха в КШ",
                                    "Разрежение в топке слева", "Разрежение в топке справа", "Q4"), (87,195,1.2,.15,-4,-2,.7)):
                grid[name] = value
            calls = []

            def score(raw):
                # Another connection imports a newer hour before this block can publish.
                from shared.telemetry.importer import publish_telemetry_revision
                added = self.owner.timestamp(times[-1] + pd.Timedelta(hours=1))
                with self.owner.connection() as conn:
                    conn.execute("INSERT INTO telemetry_hours(boiler_id,timestamp) VALUES (%s,%s)", (unit, added))
                    publish_telemetry_revision(conn, unit, added)
                calls.append(raw.index)
                hourly = pd.DataFrame({(view, 'сглаженная'): 3., (view, 'порог'): 2.,
                    (view, 'отношение'): 1.5, (view, 'тревога'): True}, index=raw.index)
                values = pd.DataFrame({'Давление': 2.}, index=raw.index)
                expected = pd.concat({'факт': values, 'ожидание': values, 'разброс': values}, axis=1).swaplevel(axis=1)
                return SimpleNamespace(hourly=hourly, mode=pd.Series('работа', index=raw.index),
                    sensor_errors={view: values}, expected=expected, contrib_share={view: values*50}, missing=[])

            native = SimpleNamespace(cfg={'causal_cleaning': True, 'method': 'AAKR', 'available_at': '2025-01-01'},
                artifact_key='batch-aa', model=SimpleNamespace(score=score), inputs=['Давление', 'Режим'],
                state_columns={'Режим'}, checked=['Давление'], conditions=[], run_col='Давление',
                view={'name': view}, q={'Давление': .5}, bools=[])
            service = SimpleNamespace(hourly_path=source, _lock=__import__('threading').RLock(),
                model=lambda: native, model_for=lambda *_: native,
                data=lambda: self.fail('History must read only a bounded telemetry window'),
                history_window=lambda start, end, version: (grid.loc[start:end], [], []), view_name=view,
                window_h=24, history_h=264, model_unit='К-1', health_good=.5, health_zero=3., levels=(1, 2, 3))
            boiler = SimpleNamespace(key=('1', 'К-1'), service=service, tpp={'id': '1', 'name': 'ТЭЦ-1'},
                unit={'id': 'К-1', 'name': 'К-1', 'description': ''}, classifier=None)
            cache = SimpleNamespace(risk_revisions=lambda _, hours: dict.fromkeys(hours, 'risk'), model_identity=lambda *_: 'dashboard')
            processor = HistoricalBatch(self.runtime, cache, lambda *_: {}, technical_state,
                                        lambda *_: {'title': 'AAKR'})
            queue = HistoricalHours(self.runtime)
            token, leased = queue.claim_many(unit, times)
            weekly = dict(kind='classifier', artifact='batch-risk', method='CatBoost', available='2025-01-01',
                settings={}, probability=.8, threshold=.6, rule='configured', risk=True, confirmed=False,
                details={'status': 'ok', 'horizonHours': 168})
            with patch('ml_service.jobs.history_batch._classifier', return_value={times[-1]: weekly}):
                self.assertEqual(processor.run(boiler, pd.DatetimeIndex(leased).sort_values(), token), 3)
            self.assertEqual(len(calls), 1)
            self.assertEqual(queue.claim_many(unit, times)[1], [])
            self.assertEqual(queue.due(unit, times[0], times[-1] + pd.Timedelta(hours=2), "v1", 12),
                             [times[-1] + pd.Timedelta(hours=1)])
            hour = self.runtime.dashboard_hour(boiler.key, times[-1], 'dashboard', source=file_version(source),
                                               accept_prior_source=True)
            self.assertEqual(hour['score'], 3.)
            self.assertEqual(hour['health_coefficient'], 82.)
            self.assertTrue(hour['is_anomaly'])
            self.assertTrue(hour['classifier']['risk'])
            self.assertEqual({r['channel_name'] for r in hour['sensors']}, {'Давление', 'Режим'})
            restored = main.runtime.presenter.render_hourly_dashboard(self.runtime, boiler, times[-1],
                                                   {'start': times[0].isoformat()}, hour)
            self.assertEqual(restored['summary']['healthScore'], 82.)
            self.assertIsNone(restored['parameters']['Давление']['current'])
            first_hour = self.runtime.dashboard_hour(boiler.key, times[0], 'dashboard', source=file_version(source),
                                                   accept_prior_source=True)
            first_saved = main.runtime.presenter.render_hourly_dashboard(
                self.runtime, boiler, times[0], {'start': times[0].isoformat()}, first_hour)
            self.assertEqual(first_saved['parameters']['Давление']['current'], 3.1)
            self.assertEqual(restored['parameters']['Давление']['model']['expected'], 2.)
            self.assertFalse(restored['summary']['healthHistoryPending'])
            duplicate_labels = dict(hour, sensors=[dict(row, name='Параметр') for row in hour['sensors']])
            separate = main.runtime.presenter.render_hourly_dashboard(
                self.runtime, boiler, times[-1], {'start': times[0].isoformat()}, duplicate_labels
            )
            self.assertEqual(
                {p['column'] for p in separate['parameters'].values()},
                {'Давление', 'Режим'},
            )
            self.assertEqual(len(separate['summary']['states']), 1)
            with self.runtime.connection() as conn:
                self.assertEqual(conn.execute('SELECT count(*) AS n FROM regressor_results').fetchone()['n'], 3)
                self.assertEqual(conn.execute('SELECT count(*) AS n FROM sensor_observations').fetchone()['n'], 6)
                self.assertEqual(conn.execute('SELECT count(*) AS n FROM classifier_results').fetchone()['n'], 1)
                conn.execute('UPDATE regressor_results SET health_coefficient=NULL WHERE calculation_id<>%s',
                             (hour['id'],))
            service.evaluate = Mock(side_effect=AssertionError('Saved hours must not be recalculated'))
            fleet = Fleet([boiler])
            snapshots = DashboardSnapshotCache(self.runtime, hourly_renderer=main.runtime.presenter.render_hourly_dashboard)
            snapshots.model_identity = cache.model_identity
            snapshots.risk_revision = lambda *_: 'risk'
            calculations = DashboardCalculations(fleet, service.evaluate,
                revision=lambda *_: 'stable', restore=main.runtime.snapshots.restore_dashboard_snapshot)
            self.addCleanup(calculations.close)
            overrides = dict(main.app.dependency_overrides)
            main.app.dependency_overrides[dashboard_auth.require_authentication] = lambda: {"sub": "reader"}
            try:
                with (patch.dict(os.environ, DASHBOARD_START_DATE='2025-03-01'),
                      patch.object(main.runtime.presenter, 'store', self.runtime),
                      patch.object(main.runtime, 'fleet', fleet),
                      patch.object(main.runtime.fleet_overview, 'fleet', fleet),
                      patch.object(main.runtime.snapshots, 'cache', snapshots),
                      patch.object(main.runtime, 'calculations', calculations)):
                    client = TestClient(main.app)
                    params = dict(tpp_id=boiler.key[0], ka_id=boiler.key[1], at=times[-1].isoformat())
                    dashboard = client.get('/api/dashboard', params={**params,
                                           'progressive': 'true', 'include_fleet': 'false'})
                    self.assertEqual(dashboard.status_code, 200, dashboard.text)
                    self.assertEqual(dashboard.json()['cacheSource'], 'postgresql')
                    self.assertFalse(dashboard.json()['summary']['healthHistoryPending'])
                    self.assertIsNone(dashboard.json()['unit']['outputMw'])
                    fleet_response = client.get('/api/fleet-overview', params={**params, 'progressive': 'true'})
                    self.assertEqual(fleet_response.status_code, 200, fleet_response.text)
                    fleet_payload = fleet_response.json()
                    self.assertTrue(fleet_payload['calculation']['complete'])
                    self.assertEqual(fleet_payload['calculation']['ready'], 1)
                    self.assertIsNone(fleet_payload['summary']['totalGenerationMw'])
                    station = fleet_payload['stations'][0]
                    self.assertIsNone(station['generationMw'])
                    self.assertIsNone(station['loadPct'])
                    self.assertIsNone(station['efficiencyPct'])
                    self.assertIsNone(station['boilerGrossEfficiencyPct'])
                    self.assertEqual(station['units'][0]['healthScore'], 82.)
                    response = client.get('/api/health-series', params=params)
                    self.assertEqual(response.status_code, 200, response.text)
                    graph = response.json()['healthSeries']
                    self.assertEqual([p['value'] for p in graph], [None, None, 82.])
                    service.evaluate.assert_not_called()

                    version = source.version()
                    with self.owner.connection() as conn:
                        conn.execute('UPDATE telemetry_revisions SET revision=%s WHERE boiler_id=%s',
                                     (version[1] + 1, unit))
                        conn.execute('INSERT INTO telemetry_revision_changes VALUES (%s,%s,%s)',
                                     (unit, version[1] + 1, self.owner.timestamp(times[-1])))
                    settings = {k: v for k, v in hour['settings'].items() if k != 'review_key'}
                    valid = self.runtime.hourly_health(boiler.key, times[-1], 168, settings,
                                                       source=source.version())
                    self.assertEqual([row['timestamp'] for row in valid],
                                     [self.runtime.timestamp(at) for at in times[:-1]])
            finally:
                main.app.dependency_overrides.clear()
                main.app.dependency_overrides.update(overrides)
