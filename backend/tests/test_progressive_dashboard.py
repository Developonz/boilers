"""Real HTTP polling and partial fleet output, with gated synthetic calculations."""

import asyncio
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import anyio.to_thread
import httpx
from fastapi.testclient import TestClient

from shared import auth as dashboard_auth
from ml_service.dashboard import views as dashboard_views
from ml_service.jobs.queue import CalculationQueue, DashboardCalculations


class AsyncDashboardTests(unittest.IsolatedAsyncioTestCase):
    async def test_waiting_and_cancelled_call_leave_http_worker_and_shared_job_available(self):
        import main
        from ml_service.dashboard.fleet_registry import Fleet

        started, release = threading.Event(), threading.Event()
        boiler = SimpleNamespace(key=("t", "1"), tpp={"id": "t"}, unit={"id": "1"})
        fleet = Fleet([boiler])
        calls = []

        def calculate(*_):
            calls.append(1)
            started.set()
            if not release.wait(4):
                raise TimeoutError("test gate")
            return {"overview": {}, "unit": {}, "summary": {}, "parameters": {}}

        async def authenticated():
            return {"sub": "reader"}

        calculations = DashboardCalculations(fleet, calculate)
        limiter = anyio.to_thread.current_default_thread_limiter()
        previous_limit = limiter.total_tokens
        limiter.total_tokens = 1
        try:
            with (patch.object(main.runtime, "fleet", fleet), patch.object(main.runtime.fleet_overview, "fleet", fleet), patch.object(main.runtime, "calculations", calculations),
                  patch.dict(main.app.dependency_overrides, {dashboard_auth.require_authentication: authenticated})):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                             base_url="http://testserver") as client:
                    url = "/api/dashboard?tpp_id=t&ka_id=1"
                    first = asyncio.create_task(client.get(url))
                    self.assertTrue(await asyncio.to_thread(started.wait, 1))
                    metadata = await asyncio.wait_for(client.get("/api/tpps"), 1)
                    self.assertEqual(metadata.status_code, 200)
                    first.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await first
                    release.set()
                    response = await asyncio.wait_for(client.get(url), 1)
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(calls, [1])
        finally:
            limiter.total_tokens = previous_limit
            release.set()
            calculations.close()

    async def test_keycloak_session_reuses_transport_and_keeps_requests_stateless(self):
        from shared.auth import KeycloakClient

        requests = []

        def handle(request):
            requests.append(request)
            return httpx.Response(200, json={"sub": "reader"},
                                  headers={"Set-Cookie": "session=first-user; Path=/"})

        client = httpx.AsyncClient
        def make_client(*args, **kwargs):
            return client(*args, **kwargs, transport=httpx.MockTransport(handle))

        keycloak = KeycloakClient(server_url="https://sso.example.com")
        with patch("shared.auth.keycloak_client.httpx.AsyncClient", side_effect=make_client) as factory:
            async with keycloak.session():
                await keycloak.get_user_info("first")
                await keycloak.get_user_info("second")
            self.assertEqual(factory.call_count, 1)
        self.assertEqual([request.headers["authorization"] for request in requests], ["Bearer first", "Bearer second"])
        self.assertTrue(all("cookie" not in request.headers for request in requests))


class ProgressiveDashboardTests(unittest.TestCase):
    def test_detail_selection_restores_only_selected_boiler_during_fleet_load(self):
        import main
        from ml_service.dashboard.fleet_registry import Fleet

        boilers = [SimpleNamespace(key=("t", str(i)), tpp={"id": "t"}, unit={"id": str(i)})
                   for i in range(3)]
        waiting, release = threading.Event(), threading.Event()
        restored = []

        def restore(at, boiler):
            restored.append(boiler.key)
            if boiler is boilers[1]:
                waiting.set()
                release.wait(3)
            return {"unit": {"id": boiler.key[1]}, "summary": {"healthHistoryPending": False}}

        def calculate(*_):
            self.fail("Saved boiler must not run inference")

        fleet = Fleet(boilers)
        calculations = DashboardCalculations(fleet, calculate, restore=restore, revision=lambda *_: "same")
        self.addCleanup(calculations.close)
        with (patch.object(main.runtime, "fleet", fleet), patch.object(main.runtime.fleet_overview, "fleet", fleet), patch.object(main.runtime, "calculations", calculations),
              patch.dict(main.app.dependency_overrides, {dashboard_auth.require_authentication: lambda: {"sub": "test"}})):
            client = TestClient(main.app)
            url = "/api/dashboard?tpp_id=t&progressive=true&include_fleet=false&ka_id="
            first = client.get(url + "0")
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(restored, [boilers[0].key])
            background = threading.Thread(target=calculations.begin, args=(None, boilers[0]),
                                          kwargs={"interactive": False})
            background.start()
            try:
                self.assertTrue(waiting.wait(1))
                response = client.get(url + "2")
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["unit"]["id"], "2")
                self.assertFalse(release.is_set())
                self.assertTrue(background.is_alive())
                self.assertEqual(client.get(url + "0").status_code, 200)
                self.assertEqual(restored, [boiler.key for boiler in boilers])
            finally:
                release.set()
                background.join(4)

    def test_selected_response_does_not_wait_for_the_rest_and_polling_does_not_recompute(self):
        import main
        from ml_service.dashboard.fleet_registry import Fleet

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
            unit = dashboard_views.empty_unit(boiler.unit, None)
            unit.update(
                dataAvailable=True,
                healthScore=90,
                technicalStatus="normal",
                operatingMode="running",
                lastUpdate="2026-11-01T00:00:00",
                classifier={"status": "ok", "risk": False},
            )
            if boiler is boilers[0]:
                for key in ("outputMw", "steamOutputTph", "loadPct", "efficiencyPct", "boilerGrossEfficiencyPct"):
                    del unit[key]
            else:
                unit.update(outputMw=12.5, steamOutputTph=80, loadPct=70,
                            efficiencyPct=91, boilerGrossEfficiencyPct=92)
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
        main.app.dependency_overrides[dashboard_auth.require_authentication] = lambda: {"sub": "test"}
        try:
            with (
                patch.object(main.runtime, "fleet", fleet), patch.object(main.runtime.fleet_overview, "fleet", fleet),
                patch.object(main.runtime, "calculations", calculations),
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
                self.assertIsNone(partial["summary"]["totalGenerationMw"])
                self.assertIsNone(partial["stations"][0]["efficiencyPct"])
                self.assertFalse(background_release.is_set())
                background_release.set()
                run, _ = calculations.begin(None, boilers[0], run_id=progress["fleetId"])
                run.jobs[boilers[1].key].future.result(1)
                complete = client.get(overview_url).json()
                self.assertTrue(complete["calculation"]["complete"])
                self.assertEqual(complete["summary"]["unitsWithData"], 2)
                self.assertEqual(complete["summary"]["totalGenerationMw"], 12.5)
                self.assertEqual(complete["stations"][0]["steamOutputTph"], 80)
                self.assertEqual(complete["stations"][0]["loadPct"], 70)
                self.assertEqual(complete["stations"][0]["efficiencyPct"], 91)
                self.assertEqual(complete["summary"]["averageBoilerGrossEfficiencyPct"], 92)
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
