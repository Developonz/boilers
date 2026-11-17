"""Scheduling guarantees tested with gates, without telemetry or native models."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch
import threading
import unittest

from calculation_queue import CalculationBusy, CalculationQueue, DashboardCalculations


class CalculationQueueTests(unittest.TestCase):
    def setUp(self):
        self.queue = CalculationQueue(workers=2, ttl=30)
        self.gates = []

    def tearDown(self):
        for gate in self.gates:
            gate.set()
        self.queue.close()

    def blocked(self, value):
        started, release = threading.Event(), threading.Event()
        self.gates.append(release)

        def calculate():
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test gate was not released")
            return value

        return calculate, started, release

    def test_cold_start_background_waits_for_selected_result(self):
        background_started = threading.Event()
        bg = self.queue.request(("b",), ("b",), lambda: background_started.set(), foreground=False)
        calculate, started, release = self.blocked(5)
        selected = self.queue.request(("a",), ("a",), calculate)
        self.assertTrue(started.wait(1))
        self.assertFalse(background_started.is_set())
        release.set()
        self.assertEqual(selected.future.result(1), 5)
        bg.future.result(1)
        self.assertTrue(background_started.is_set())

    def test_foreground_has_reserved_lane_during_background_work(self):
        self.queue.request(("first",), ("first",), lambda: 1).future.result(1)
        calculate, started, release = self.blocked(2)
        bg = self.queue.request(("slow",), ("slow",), calculate, foreground=False)
        self.assertTrue(started.wait(1))
        selected = self.queue.request(("selected",), ("selected",), lambda: 3)
        self.assertEqual(selected.future.result(1), 3)
        self.assertFalse(bg.future.done())
        release.set()

    def test_promotion_and_concurrent_requests_compute_once(self):
        calculate, started, release = self.blocked(7)
        bg = self.queue.request(("a",), ("a",), calculate, foreground=False)
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = list(
                pool.map(lambda _: self.queue.request(("a",), ("a",), calculate), range(12))
            )
        self.assertTrue(started.wait(1))
        self.assertTrue(all(job is bg for job in jobs))
        release.set()
        self.assertEqual(bg.future.result(1), 7)
        self.assertIs(self.queue.request(("a",), ("a",), lambda: 99), bg)

    def test_different_hours_of_same_boiler_never_overlap(self):
        calculate, started, release = self.blocked(8)
        first = self.queue.request(("hour1",), ("same",), calculate)
        self.assertTrue(started.wait(1))
        second_started = threading.Event()
        second = self.queue.request(("hour2",), ("same",), lambda: second_started.set())
        self.assertEqual(second.status, "queued")
        self.assertFalse(second_started.is_set())
        release.set()
        first.future.result(1)
        second.future.result(1)

    def test_failed_job_does_not_block_background_and_force_can_retry(self):
        def fail():
            raise ValueError("invalid artifact")

        with self.assertLogs('calculation_queue', level='ERROR'):
            failed = self.queue.request(("bad",), ("a",), fail)
            with self.assertRaisesRegex(ValueError, "invalid artifact"):
                failed.future.result(1)
        self.assertEqual(failed.status, "failed")
        bg = self.queue.request(("next",), ("b",), lambda: 4, foreground=False)
        self.assertEqual(bg.future.result(1), 4)
        retry = self.queue.request(("bad",), ("a",), lambda: 5, refresh=True)
        self.assertNotEqual(retry.id, failed.id)
        self.assertEqual(retry.future.result(1), 5)

    def test_stable_fleet_run_has_partial_results_and_promotes_selected(self):
        boilers = [SimpleNamespace(key=("t", str(i)), tpp={"id": "t"}) for i in range(3)]
        first_calc, first_started, first_release = self.blocked({"unit": {"id": "0"}})
        second_calc, second_started, second_release = self.blocked({"unit": {"id": "1"}})
        functions = [first_calc, second_calc, lambda: {"unit": {"id": "2"}}]
        fleet = DashboardCalculations(
            SimpleNamespace(boilers=boilers),
            lambda at, b: functions[int(b.key[1])](),
            lambda at, b: {},
            self.queue,
        )
        run, first = fleet.begin("2026-01", boilers[0])
        self.assertTrue(first_started.wait(1))
        self.assertFalse(second_started.is_set())
        first_release.set()
        first.future.result(1)
        self.assertTrue(second_started.wait(1))
        again, selected = fleet.begin("2026-01", boilers[2], run_id=run.id)
        self.assertIs(run, again)
        self.assertEqual(selected.future.result(1)["unit"]["id"], "2")
        self.assertFalse(run.jobs[boilers[1].key].future.done())
        second_release.set()
        run.jobs[boilers[1].key].future.result(1)
        # Refreshing an expert decision re-presents only that boiler.
        refreshed, _ = fleet.begin("2026-01", boilers[2], refresh=True)
        self.assertIs(refreshed.jobs[boilers[0].key], run.jobs[boilers[0].key])

    def test_close_cancels_queued_jobs_and_unblocks_waiters(self):
        job = self.queue.request(("pending",), ("p",), lambda: 1, foreground=False)
        self.queue.close()
        self.assertEqual(job.status, "cancelled")

    def test_unchanged_fleet_jobs_survive_ttl_and_only_changed_boiler_recalculates(self):
        boilers = [SimpleNamespace(key=("t", str(i)), tpp={"id": "t"}) for i in range(2)]
        versions = {b.key: 1 for b in boilers}
        calls = []
        def compute(at, boiler):
            calls.append(boiler.key)
            return {"storage": {"status": "ok"}}
        fleet = DashboardCalculations(SimpleNamespace(boilers=boilers), compute, None, self.queue,
                                      revision=lambda at, boiler: versions[boiler.key])
        run, _ = fleet.begin("2026-01-01", boilers[0])
        for job in run.jobs.values():
            job.future.result(1)
            job.finished -= 90
        run.created -= 90
        again, selected = fleet.begin("2026-01-01", boilers[1])
        self.assertTrue(selected.future.done())
        self.assertEqual(calls.count(boilers[0].key), 1)
        self.assertEqual(calls.count(boilers[1].key), 1)
        versions[boilers[1].key] += 1
        _, changed = fleet.begin("2026-01-01", boilers[1], run_id=again.id)
        changed.future.result(1)
        self.assertEqual(calls.count(boilers[0].key), 1)
        self.assertEqual(calls.count(boilers[1].key), 2)

    def test_saved_boiler_is_ready_while_selected_uncached_one_is_still_running(self):
        boilers = [SimpleNamespace(key=("t", str(i)), tpp={"id": "t"}) for i in range(2)]
        calculate, started, release = self.blocked({"storage": {"status": "ok"}})
        calls = []
        def compute(at, boiler):
            calls.append(boiler.key)
            return calculate()
        fleet = DashboardCalculations(SimpleNamespace(boilers=boilers), compute, None, self.queue,
            revision=lambda *args: "stable",
            restore=lambda at, boiler: {"storage": {"status": "ok"}} if boiler is boilers[1] else None)
        run, selected = fleet.begin("2026-01-01", boilers[0])
        self.assertTrue(started.wait(1))
        self.assertFalse(selected.future.done())
        self.assertEqual(run.jobs[boilers[1].key].status, "ready")
        self.assertEqual(calls, [boilers[0].key])
        release.set()

    def test_background_continues_after_an_interactive_selection_was_demoted(self):
        self.queue._interactive_seen = True
        self.queue._interactive_ready = False
        self.queue._background_after = 0
        job = self.queue.request(("background",), ("boiler",), lambda: 9, foreground=False)
        self.assertEqual(job.future.result(1), 9)

    def test_automatic_work_also_runs_without_a_browser(self):
        with patch.dict("os.environ", DASHBOARD_STARTUP_GRACE_SECONDS="0"):
            queue = CalculationQueue(workers=2)
        try:
            job = queue.request(("new-hour",), ("boiler",), lambda: 11, foreground=False)
            self.assertEqual(job.future.result(1), 11)
        finally:
            queue.close()

    def test_pending_queue_is_bounded_without_discarding_active_jobs(self):
        queue = CalculationQueue(workers=1, capacity=16)
        try:
            jobs = [queue.request((i,), (i,), lambda: 1, foreground=False) for i in range(16)]
            with self.assertRaises(CalculationBusy):
                queue.request(("overflow",), ("overflow",), lambda: 1, foreground=False)
            self.assertTrue(all(job.status == "queued" for job in jobs))
            selected = queue.request(("selected",), ("selected",), lambda: 9)
            self.assertEqual(selected.future.result(1), 9)
            self.assertEqual(sum(job.future.cancelled() for job in jobs), 1)
        finally:
            queue.close()

    def test_automatic_receipt_does_not_retain_hourly_telemetry(self):
        boiler = SimpleNamespace(key=("t", "1"))
        self.queue.request(("prime",), ("prime",), lambda: 1).future.result(1)
        large_history = object()
        calculations = DashboardCalculations(
            SimpleNamespace(boilers=[boiler]),
            None,
            lambda at, b: {"storage": {"status": "ok"}, "ev": large_history},
            self.queue,
        )
        result = calculations.automatic_hour("2026-01-01", boiler)
        self.assertEqual(result, {"storage": {"status": "ok"}})
        self.assertTrue(
            all(
                "ev" not in job.future.result()
                for job in self.queue._jobs.values()
                if job.key[0] == "observation"
            )
        )

    def test_latest_browser_selection_wins_without_demoting_another_browser(self):
        queue = CalculationQueue(workers=1)
        calculate, started, release = self.blocked({"unit": {"id": "0"}})
        boilers = [SimpleNamespace(key=("t", str(i)), tpp={"id": "t"}) for i in range(4)]
        calculations = DashboardCalculations(
            SimpleNamespace(boilers=boilers),
            lambda at, b: calculate() if b is boilers[0] else {"unit": {"id": b.key[1]}},
            None,
            queue,
        )
        try:
            run, _ = calculations.begin(None, boilers[0], client_id="a", focus_seq=1)
            self.assertTrue(started.wait(1))
            _, previous = calculations.begin(None, boilers[1], client_id="a", focus_seq=2)
            _, current = calculations.begin(None, boilers[2], client_id="a", focus_seq=3)
            self.assertFalse(previous.foreground)
            self.assertTrue(current.foreground)
            calculations.begin(None, boilers[1], run_id=run.id, interactive=False)
            self.assertFalse(previous.foreground, "Fleet polling must not restore old priority")
            calculations.begin(None, boilers[1], client_id="b", focus_seq=1)
            calculations.begin(None, boilers[3], client_id="a", focus_seq=4)
            self.assertTrue(previous.foreground, "The other browser still needs its selection")
            self.assertFalse(current.foreground)
            calculations.begin(None, boilers[2], client_id="a", focus_seq=2)
            self.assertFalse(current.foreground, "A late older request must not steal priority")
        finally:
            release.set()
            queue.close()


if __name__ == "__main__":
    unittest.main()
