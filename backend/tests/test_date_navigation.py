"""Date navigation works while all inference tasks are still pending."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
from fastapi import HTTPException
from fastapi.testclient import TestClient

from shared import auth as dashboard_auth
from ml_service.dashboard import details as dashboard_details
from ml_service.dashboard import http as dashboard_http
from ml_service.dashboard import routes as dashboard_routes


class DateNavigationTests(unittest.TestCase):
    def test_data_page_reads_only_requested_hours_and_channels(self):
        at = pd.Timestamp("2026-10-01 13:00")
        boiler = SimpleNamespace(service=SimpleNamespace(window_h=5, hourly_path=Path("unused")))
        payload = {
            "overview": {"asOf": at.isoformat()},
            "parameters": {
                "pressure": {"type": "numeric", "column": "pressure"},
                "temperature": {"type": "numeric", "column": "temperature"},
            },
        }
        page = pd.date_range(at - pd.Timedelta(hours=3), periods=2, freq="h", name="TimeValue")
        frame = pd.DataFrame({"pressure": [1.0, 2.0]}, index=page)
        with patch.object(dashboard_details, "read_hourly", return_value=(frame, ["pressure"], [])) as read:
            result = json.loads(dashboard_details.render_data(boiler, payload, "pressure", 2, 1).body)
            read.assert_called_once_with(boiler.service.hourly_path, ["pressure"], ["pressure"], page[0], page[-1])
            self.assertEqual(result["total"], 5)
            self.assertEqual([r["pressure"] for r in result["data"]], [1.0, 2.0])
            self.assertEqual(json.loads(dashboard_details.render_data(boiler, payload, "pressure", 2, 5).body)["data"], [])
            with self.assertRaises(HTTPException) as error:
                dashboard_details.render_data(boiler, payload, "bogus", 2, 1)
            self.assertEqual(error.exception.status_code, 422)
            self.assertEqual(read.call_count, 1)

    def test_chart_request_fills_cached_last_point_across_model_months(self):
        import main
        from ml_service.jobs.queue import CalculationQueue

        anchor = pd.Timestamp("2026-10-01 13:00")
        grid = pd.date_range(end=anchor, periods=168, freq="h")
        repair = grid[-4]

        def evaluate(at):
            model_start = at.to_period("M").start_time
            history = grid[grid <= at]
            return SimpleNamespace(
                health=pd.Series(80 if at.month == 10 else 70, index=history),
                health_window_start=model_start,
            )

        service = SimpleNamespace(hourly_path=Path("unused"), view_name="test",
                                  evaluate=Mock(side_effect=evaluate))
        boiler = SimpleNamespace(key=("t", "1"), service=service, tpp={}, unit={})
        timezone = "Asia/Irkutsk"
        store = SimpleNamespace(enabled=True, settings=SimpleNamespace(timezone=timezone),
                                hourly_health=lambda *args: [
                                    {"timestamp": anchor.tz_localize(timezone), "health_coefficient": 95},
                                    {"timestamp": repair.tz_localize(timezone), "health_coefficient": 37},
                                ])
        queue = CalculationQueue(workers=1)
        queue._background_after = 0
        self.addCleanup(queue.close)
        overrides = dict(main.app.dependency_overrides)
        self.addCleanup(main.app.dependency_overrides.update, overrides)
        self.addCleanup(main.app.dependency_overrides.clear)
        main.app.dependency_overrides[dashboard_auth.require_authentication] = lambda: {"sub": "reader"}
        with (
            patch.object(main.runtime, "check_selection", return_value=boiler),
            patch.object(main.runtime.presenter, "store", store),
            patch.object(main.runtime.snapshots, "cache", SimpleNamespace(store=store, revision=lambda *args, **kw: "source")),
            patch.object(main.runtime, "calculations", SimpleNamespace(queue=queue)),
            patch.object(dashboard_routes, "telemetry_moment", return_value=(anchor, {"minAsOf": grid[0].isoformat()})),
            patch.object(main.runtime.presenter.repairs, "lookup_many", side_effect=lambda tpp, unit, hours: {
                at: dict(operatingState="repair", operatingStateSource="repairs") if at == repair else {}
                for at in hours
            }),
        ):
            client = TestClient(main.app)
            response = client.get("/api/health-series?tpp_id=t&ka_id=1&at=2026-10-01T13:00")
            task = response.json()["calculation"]
            queue.find(task["id"]).future.result(2)
            response = client.get(f"/api/calculations/{task['id']}")
            self.assertEqual(response.status_code, 200, response.text)
            series = response.json()["healthSeries"]
        self.assertEqual(len(series), 168)
        self.assertEqual(series[0]["value"], 70)
        self.assertIsNone(series[-4]["value"])
        self.assertEqual(series[-2]["value"], 80)
        self.assertEqual(series[-1]["value"], 95)
        self.assertEqual(service.evaluate.call_count, 2)

    def test_chart_uses_hours_saved_while_waiting_in_the_queue(self):
        from ml_service.jobs.queue import CalculationQueue

        anchor = pd.Timestamp("2026-10-01 13:00")
        first = anchor - pd.Timedelta(hours=1)
        service = SimpleNamespace(
            hourly_path=Path("unused"), view_name="test",
            evaluate=Mock(side_effect=AssertionError("Both hours are already saved")),
        )
        boiler = SimpleNamespace(key=("t", "1"), service=service, tpp={}, unit={})
        zone = "Asia/Irkutsk"
        rows = [{"timestamp": at.tz_localize(zone), "health_coefficient": kts}
                for at, kts in ((first, 73), (anchor, 81))]
        store = SimpleNamespace(
            enabled=True, settings=SimpleNamespace(timezone=zone),
            hourly_health=Mock(side_effect=[rows[1:], rows]),
        )
        queue = CalculationQueue(workers=1)
        queue._background_after = 0
        self.addCleanup(queue.close)
        runtime = SimpleNamespace(
            settings=SimpleNamespace(recompute=False),
            check_selection=lambda *_: boiler,
            presenter=SimpleNamespace(
                store=store, repairs=SimpleNamespace(lookup_many=lambda *_: {}),
            ),
            snapshots=SimpleNamespace(cache=SimpleNamespace(store=store, revision=lambda *a, **kw: "source")),
            calculations=SimpleNamespace(queue=queue),
            calculation_response=lambda job: job.future.result(2),
        )
        route = next(route for route in dashboard_routes.monitoring_router(runtime).routes
                     if route.path == "/api/health-series")
        with patch.object(dashboard_routes, "telemetry_moment", return_value=(anchor, {"minAsOf": first.isoformat()})):
            payload = route.endpoint("t", "1", anchor.isoformat())
        self.assertEqual([p["value"] for p in payload["healthSeries"]], [73, 81])
        service.evaluate.assert_not_called()

    def test_configured_date_is_enforced_without_trimming_model_history(self):
        import os

        from fastapi import HTTPException

        from shared.telemetry.access import telemetry_moment

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, DASHBOARD_START_DATE="2026-01-03", DASHBOARD_TIMEZONE="Asia/Irkutsk"
        ):
            path = Path(tmp) / "hourly.parquet"
            times = pd.date_range("2026-01-01", periods=200, freq="h")
            pd.DataFrame({"TimeValue": times}).to_parquet(path, index=False)
            at, limits = telemetry_moment(path, pd.Timestamp("2026-01-03"))
            self.assertEqual(at, times[48])
            self.assertEqual(limits["minAsOf"], times[48].isoformat())
            self.assertEqual(limits["start"], times[0].isoformat())
            with self.assertRaises(HTTPException) as blocked:
                dashboard_http.parse_at("2026-01-02T23:00")
            self.assertEqual(blocked.exception.status_code, 422)
            self.assertEqual(dashboard_http.parse_at("2026-01-02T16:00:00Z"), times[48])

    def test_date_range_reads_only_timestamps_without_queue_or_model(self):
        import main
        from ml_service.dashboard.fleet_registry import Fleet
        from shared.telemetry.access import read_telemetry

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hourly.parquet"
            times = pd.date_range("2026-01-01", periods=200, freq="h")
            pd.DataFrame({"TimeValue": times, "pressure": 5.0}).to_parquet(path, index=False)
            forbidden = Mock(
                side_effect=AssertionError("Inference or queue used for date navigation")
            )
            service = SimpleNamespace(hourly_path=path, model=forbidden, evaluate=forbidden)
            boiler = SimpleNamespace(
                key=("t", "1"),
                tpp=dict(id="t", name="ТЭЦ"),
                unit=dict(id="1", name="К-1"),
                service=service,
            )
            previous = dict(main.app.dependency_overrides)
            main.app.dependency_overrides[dashboard_auth.require_authentication] = lambda: {"sub": "reader"}
            try:
                with (
                    patch.object(main.runtime, "fleet", Fleet([boiler])),
                    patch.object(main.runtime, "calculations", SimpleNamespace(begin=forbidden)),
                    patch("shared.telemetry.access.read_telemetry", wraps=read_telemetry) as reader,
                ):
                    client = TestClient(main.app)
                    response = client.get("/api/data-range?tpp_id=t&ka_id=1")
                    self.assertEqual(response.status_code, 200, response.text)
                    dates = response.json()["dataRange"]
                    self.assertEqual(dates["start"], times[0].isoformat())
                    self.assertEqual(dates["end"], times[-1].isoformat())
                    self.assertEqual(dates["minAsOf"], times[0].isoformat())
                    self.assertEqual(reader.call_args.kwargs["columns"], ["TimeValue"])
                    forbidden.assert_not_called()
            finally:
                main.app.dependency_overrides.clear()
                main.app.dependency_overrides.update(previous)

    def test_repair_mode_is_available_for_requested_hour_before_any_queue_or_inference(self):
        import main
        from ml_service.dashboard.fleet_registry import Fleet

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hourly.parquet"
            times = pd.date_range("2026-01-01", periods=200, freq="h")
            pd.DataFrame({"TimeValue": times, "pressure": 5.0}).to_parquet(path, index=False)
            forbidden = Mock(
                side_effect=AssertionError("Native inference/queue used for repair metadata")
            )
            service = SimpleNamespace(hourly_path=path, model=forbidden, evaluate=forbidden)
            boiler = SimpleNamespace(
                key=("t", "1"),
                tpp=dict(id="t", name="ТЭЦ"),
                unit=dict(id="1", name="К-1"),
                service=service,
            )
            repair = dict(
                operatingState="planned_no_penalty",
                operatingStateLabel="Плановый ремонт",
                operatingStateSource="repairs",
            )
            overrides = dict(main.app.dependency_overrides)
            main.app.dependency_overrides[dashboard_auth.require_authentication] = lambda: {"sub": "reader"}
            try:
                with (
                    patch.object(main.runtime, "fleet", Fleet([boiler])),
                    patch.object(main.runtime, "calculations", SimpleNamespace(begin=forbidden)),
                    patch.object(main.runtime.presenter.repairs, "lookup", return_value=repair) as lookup,
                ):
                    response = TestClient(main.app).get(
                        "/api/data-range?tpp_id=t&ka_id=1&at=2026-01-07T12:00"
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json()
                    self.assertEqual(result["operatingState"], "planned_no_penalty")
                    self.assertTrue(result["assessmentPaused"])
                    self.assertEqual(result["classifier"]["status"], "not_applicable")
                    self.assertIsNone(result["classifier"]["risk"])
                    self.assertEqual(lookup.call_args.args[-1], pd.Timestamp("2026-01-07 12:00"))
                    forbidden.assert_not_called()
            finally:
                main.app.dependency_overrides.clear()
                main.app.dependency_overrides.update(overrides)


if __name__ == "__main__":
    unittest.main()
