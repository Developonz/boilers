"""Real HTTP polling and partial fleet output, with gated synthetic calculations."""

from types import SimpleNamespace
from unittest.mock import patch
import threading
import unittest

from fastapi.testclient import TestClient
from calculation_queue import CalculationQueue, DashboardCalculations


class ProgressiveDashboardTests(unittest.TestCase):
    def test_selected_response_does_not_wait_for_the_rest_and_polling_does_not_recompute(self):
        import main
        from fleet_config import Fleet

        selected_started, selected_release = threading.Event(), threading.Event()
        background_started, background_release = threading.Event(), threading.Event()
        boilers = [
            SimpleNamespace(
                key=("t", str(i)),
                tpp={"id": "t", "name": "ТЭЦ"},
                unit={"id": str(i), "name": f"К-{i}", "description": ""},
            )
            for i in (1, 2)
        ]
        calls = []

        def calculate(at, boiler):
            calls.append(boiler.key)
            started, release = (
                (selected_started, selected_release)
                if boiler is boilers[0]
                else (background_started, background_release)
            )
            started.set()
            if not release.wait(3):
                raise TimeoutError("test gate")
            unit = main.empty_unit(boiler.unit, None)
            unit.update(
                dataAvailable=True,
                healthScore=90,
                technicalStatus="normal",
                operatingMode="running",
                lastUpdate="2026-11-01T00:00:00",
                classifier={"status": "ok", "risk": False},
            )
            return {
                "unit": unit,
                "overview": {"dataRange": {"start": "2026-01-01", "end": "2026-11-01"}},
                "summary": {},
                "parameters": {},
                "alerts": [],
            }

        fleet = Fleet(boilers)
        calculations = DashboardCalculations(fleet, calculate, None, CalculationQueue(workers=2))
        overrides = dict(main.app.dependency_overrides)
        main.app.dependency_overrides[main.require_authentication] = lambda: {"sub": "test"}
        try:
            with (
                patch.object(main, "FLEET", fleet),
                patch.object(main, "CALCULATIONS", calculations),
            ):
                # Do not enter lifespan: no telemetry worker or real store is required.
                client = TestClient(main.app)
                response = client.get("/api/dashboard?tpp_id=t&ka_id=1&progressive=true&client_id=browser&focus_seq=1")
                self.assertEqual(response.status_code, 202, response.text)
                progress = response.json()["calculation"]
                self.assertTrue(selected_started.wait(1))
                self.assertFalse(background_started.is_set())
                overview_url = f"/api/fleet-overview?progressive=true&tpp_id=t&ka_id=1&run_id={progress['fleetId']}"
                for _ in range(3):
                    partial = client.get(overview_url).json()
                    self.assertEqual(partial["calculation"]["ready"], 0)
                    self.assertIsNone(partial["stations"][0]["units"][1]["healthScore"])
                    self.assertNotIn("classifier", partial["stations"][0]["units"][1])
                selected_release.set()
                calculations.queue.find(progress["id"]).future.result(1)
                self.assertTrue(background_started.wait(1))
                response = client.get(
                    f"/api/calculations/{progress['id']}?fleet_id={progress['fleetId']}"
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["unit"]["id"], "1")
                partial = client.get(overview_url).json()
                self.assertEqual(partial["calculation"]["ready"], 1)
                self.assertFalse(partial["calculation"]["complete"])
                self.assertFalse(background_release.is_set())
                background_release.set()
                run, _ = calculations.begin(None, boilers[0], run_id=progress["fleetId"])
                run.jobs[boilers[1].key].future.result(1)
                complete = client.get(overview_url).json()
                self.assertTrue(complete["calculation"]["complete"])
                self.assertEqual(complete["summary"]["unitsWithData"], 2)
                self.assertEqual(calls, [boilers[0].key, boilers[1].key])
                self.assertEqual(client.get("/api/calculations/missing").status_code, 410)
        finally:
            selected_release.set()
            background_release.set()
            calculations.close()
            main.app.dependency_overrides.clear()
            main.app.dependency_overrides.update(overrides)


if __name__ == "__main__":
    unittest.main()
