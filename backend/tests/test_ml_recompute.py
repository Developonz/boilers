"""An isolated dashboard preview still uses the normal telemetry and model selection."""

import os
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
from ml_service.dashboard import routes, runtime, snapshots
from ml_service.dashboard.settings import DashboardSettings


class ModelPreviewTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = Mock(
            enabled=True, settings=SimpleNamespace(catalog_required=True, pool_size=5)
        )
        self.head = SimpleNamespace()
        self.boiler = SimpleNamespace(
            service=Mock(
                hourly_path=Path("hourly"), view_name="test", last_performance={}
            ),
            key=("t", "1"),
            tpp={},
            unit={},
            classifier=Mock(heads=[self.head]),
        )
        self.fleet = SimpleNamespace(
            boilers=[self.boiler], stations=lambda: [{}], select=lambda *_: self.boiler
        )
        self.at = pd.Timestamp("2026-12-20 10:00")
        self.repairs = Mock(
            path=None,
            shift_hours=5,
            max_age_hours=24,
            timezone="UTC",
            allow_single_station=True,
            version=1,
        )
        self.repairs.lookup.return_value = {}

    def build(self, value):
        with (
            patch.dict(os.environ, ML_RECOMPUTE=value, KHD_REPAIRS_TABLE=""),
            patch.object(runtime, "PostgresStore", return_value=self.store),
            patch.object(runtime, "load_fleet", return_value=self.fleet),
            patch.object(runtime, "RepairSnapshots", return_value=self.repairs),
        ):
            app = runtime.DashboardRuntime.from_environment(Path("."))
        self.addCleanup(app.calculations.close)
        return app

    async def test_runtime_modes(self):
        for value, preview in [("false", False), ("true", True)]:
            app = self.build(value)
            self.assertEqual(app.settings.recompute, preview)
            self.assertEqual(self.head.persistence is None, preview)
            self.assertEqual(app.calculations.restore is None, preview)
            with patch.object(app.worker, "start") as start:
                async with app.inference_lifespan():
                    self.assertEqual(start.called, not preview)
        with (
            patch.dict(os.environ, ML_RECOMPUTE="yesplease"),
            self.assertRaisesRegex(ValueError, "ML_RECOMPUTE"),
        ):
            DashboardSettings.from_environment(Path("."), self.store)

    def test_hour_uses_models_without_result_storage(self):
        app = self.build("true")
        engine = app.snapshots
        self.boiler.service.evaluate.return_value = ev = SimpleNamespace(at=self.at)
        self.boiler.classifier.evaluate.return_value = {
            "status": "ok",
            "horizonHours": 168,
            "score": 0.27,
        }
        bundle = {
            "ev": ev,
            "summary": {},
            "alerts": [],
            "kpis": [],
            "parameters": {"x": {"column": "x"}},
        }
        with (
            patch.object(engine.residents, "using", return_value=nullcontext()),
            patch.object(
                engine.cache, "get", side_effect=AssertionError("cached result")
            ),
            patch.object(snapshots, "telemetry_moment", return_value=(self.at, {})),
            patch.object(engine.presenter, "build_bundle", return_value=bundle),
            patch.object(
                snapshots, "overview_of", return_value={"asOf": self.at.isoformat()}
            ),
            patch.object(snapshots, "technical_state", return_value={}),
            patch.object(snapshots, "unit_card", return_value={}),
        ):
            self.assertIsNone(engine.restore_dashboard_snapshot(self.at, self.boiler))
            result = engine.dashboard_snapshot(self.at, self.boiler)
            self.assertEqual(
                engine.persist_without_regressor(self.boiler, self.at, {})["status"],
                "preview",
            )
        self.boiler.service.evaluate.assert_called_once_with(self.at)
        self.boiler.classifier.evaluate.assert_called_once_with(self.at)
        self.assertEqual(result["classifier"]["score"], 0.27)
        self.assertEqual(result["storage"]["status"], "preview")
        self.assertTrue(result["summary"]["healthHistoryPending"])
        self.assertIsNone(result["_review_model_key"])
        self.assertEqual(self.store.method_calls, [])

    def test_chart_skips_saved_points_and_masks_repairs(self):
        app = self.build("true")
        grid = pd.date_range(end=self.at, periods=3, freq="h")
        self.repairs.lookup_many.return_value = {
            grid[1]: {"operatingState": "repair", "operatingStateSource": "repairs"}
        }
        self.boiler.service.evaluate.return_value = SimpleNamespace(
            health=pd.Series([52, 61, 73], index=grid), health_window_start=grid[0]
        )
        app.calculations.queue._background_after = 0
        endpoint = next(
            r.endpoint
            for r in routes.monitoring_router(app).routes
            if r.path == "/api/health-series"
        )
        with (
            patch.object(
                routes,
                "telemetry_moment",
                return_value=(self.at, {"minAsOf": grid[0].isoformat()}),
            ),
            patch.object(app.snapshots.cache, "revision", return_value="v1"),
            patch.object(
                app,
                "calculation_response",
                side_effect=lambda job: job.future.result(5),
            ),
        ):
            result = endpoint("t", "1", self.at.isoformat())
        self.assertEqual([p["value"] for p in result["healthSeries"]], [52, None, 73])
        self.store.hourly_health.assert_not_called()
