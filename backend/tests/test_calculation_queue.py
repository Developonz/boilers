"""Scheduling guarantees tested with gates, without telemetry or native models."""

import os
import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from ml_service.jobs.observation_worker import ObservationWorker
from ml_service.jobs.queue import (
    CalculationBusy,
    CalculationQueue,
    DashboardCalculations,
    SelectionSuperseded,
)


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

    def test_idle_background_worker_continues_while_an_independent_selection_runs(self):
        self.queue.request(("initial",), ("a",), lambda: 1).future.result(1)
        calculate, started, release = self.blocked(2)
        foreground = self.queue.request(("selected",), ("a",), calculate)
        self.assertTrue(started.wait(1))
        same_boiler = self.queue.request(("same",), ("a",), lambda: 3, foreground=False)
        independent = self.queue.request(("other",), ("b",), lambda: 4, foreground=False)
        self.assertEqual(independent.future.result(1), 4)
        self.assertEqual(same_boiler.status, "queued")
        release.set()
        self.assertEqual(foreground.future.result(1), 2)
        self.assertEqual(same_boiler.future.result(1), 3)

    def test_chart_history_priority_keeps_foreground_first(self):
        order = []
        calculate, started, release = self.blocked(5)
        foreground = self.queue.request(("selected",), ("a",), calculate)
        self.assertTrue(started.wait(1))
        fleet = self.queue.request(("fleet",), ("b",), lambda: order.append("fleet"), foreground=False)
        history = self.queue.request(("history",), ("a",), lambda: order.append("history"),
                                     foreground=False, priority=True)
        self.assertFalse(history.future.done())
        release.set()
        foreground.future.result(1)
        fleet.future.result(1)
        self.assertEqual(order, ["history", "fleet"])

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

    def test_active_hour_is_shared_without_reloading_its_metadata(self):
        boiler = SimpleNamespace(key=("t", "1"))
        calculate, started, release = self.blocked({"unit": {"id": "1"}})
        revision, restore = Mock(return_value="stable"), Mock(return_value=None)
        calculations = DashboardCalculations(
            SimpleNamespace(boilers=[boiler]), lambda *_: calculate(), queue=self.queue,
            revision=revision, restore=restore,
        )
        first = calculations.foreground_job(None, boiler)
        self.assertTrue(started.wait(1))
        try:
            self.assertIs(calculations.foreground_job(None, boiler), first)
            revision.assert_called_once_with(None, boiler)
            restore.assert_called_once_with(None, boiler)
        finally:
            release.set()

    def test_visible_fleet_runs_before_new_history_blocks_with_one_worker(self):
        queue = CalculationQueue(workers=1)
        self.addCleanup(queue.close)
        calculate, started, release = self.blocked("selected")
        first = queue.request(("selected",), ("1",), calculate, visible=True)
        self.assertTrue(started.wait(1))
        order = []
        fleet = queue.request(("fleet",), ("2",), lambda: order.append("fleet"),
                              foreground=False, prerequisite=first.future, visible=True)
        history = queue.request(("history",), ("3",), lambda: order.append("history"),
                                foreground=False, priority=True)
        release.set()
        fleet.future.result(1)
        history.future.result(1)
        self.assertEqual(order, ["fleet", "history"])

    def test_queued_snapshot_becomes_ready_from_storage_without_waiting_for_worker(self):
        queue = CalculationQueue(workers=1)
        self.addCleanup(queue.close)
        calculate, started, release = self.blocked("other boiler")
        queue.request(("occupied",), ("other",), calculate)
        self.assertTrue(started.wait(1))
        boiler = SimpleNamespace(key=("t", "1"))
        payload = {"unit": {"id": "1"}}
        restore = Mock(side_effect=[None, payload])
        calculations = DashboardCalculations(
            SimpleNamespace(boilers=[boiler]), lambda *_: self.fail("Already in PostgreSQL"),
            queue=queue, restore=restore, revision=lambda *_: "version",
        )
        try:
            queued = calculations._request(None, boiler, foreground=False, visible=True)
            self.assertEqual(queued.status, "queued")
            selected = calculations.foreground_job(None, boiler)
            self.assertIs(queued, selected)
            self.assertEqual(queued.future.result(0), payload)
        finally:
            release.set()

    def test_external_prerequisite_wakes_an_idle_worker(self):
        queue = CalculationQueue(workers=1)
        queue._background_after = 0
        self.addCleanup(queue.close)
        prerequisite = Future()
        waiting = threading.Event()
        select = queue._next

        def next_job(interactive_only):
            job = select(interactive_only)
            if job is None:
                waiting.set()
            return job

        with patch.object(queue, "_next", side_effect=next_job):
            child = queue.request(("dependent",), ("1",), lambda: 7,
                                  foreground=False, prerequisite=prerequisite)
            self.assertTrue(waiting.wait(1))
            prerequisite.set_result(None)
            self.assertEqual(child.future.result(1), 7)

    def test_result_callback_does_not_block_other_workers(self):
        native, started, release = self.blocked(1)
        callback, publishing, release_callback = self.blocked(None)
        first = self.queue.request(("first",), ("boiler",), native)
        self.assertTrue(started.wait(1))
        first.future.add_done_callback(lambda _: callback())
        try:
            release.set()
            self.assertTrue(publishing.wait(1))
            second = self.queue.request(("second",), ("other",), lambda: 2)
            self.assertEqual(second.future.result(1), 2)
        finally:
            release_callback.set()

    def test_reusing_pending_job_preserves_fifo_and_a_running_job_cannot_be_cancelled(self):
        queue = CalculationQueue(workers=1)
        self.addCleanup(queue.close)
        calculate, started, release = self.blocked(1)
        active = queue.request(("active",), ("1",), calculate)
        self.assertTrue(started.wait(1))
        self.assertFalse(active.future.cancel())
        order = []
        first = queue.request(("first",), ("2",), lambda: order.append("first"))
        second = queue.request(("second",), ("3",), lambda: order.append("second"))
        self.assertIs(queue.request(("first",), ("2",), self.fail), first)
        release.set()
        second.future.result(1)
        self.assertEqual(order, ["first", "second"])

    def test_visible_burst_also_leaves_a_slot_for_persistent_history(self):
        queue = CalculationQueue(workers=1)
        self.addCleanup(queue.close)
        hold, started, release = self.blocked(None)
        queue.request(("selected",), ("selected",), hold)
        self.assertTrue(started.wait(1))
        order = []
        count = queue._visible_burst + 2
        fleet = [queue.request(("fleet", n), ("fleet", n), lambda: order.append("fleet"),
                               foreground=False, visible=True) for n in range(count)]
        history = queue.request(("history",), ("history",), lambda: order.append("history"),
                                foreground=False)
        release.set()
        history.future.result(1)
        fleet[-1].future.result(1)
        self.assertEqual(order.index("history"), queue._visible_burst)

    def test_fleet_recovers_once_capacity_returns_without_new_run(self):
        queue = CalculationQueue(workers=1, capacity=16)
        self.addCleanup(queue.close)
        hold, started, release = self.blocked(None)
        queue.request(("active",), ("active",), hold)
        self.assertTrue(started.wait(1))
        fillers = [queue.request(("fill", i), ("fill", i), lambda: None, foreground=False)
                   for i in range(15)]
        first, second = [SimpleNamespace(key=("t", str(n)), tpp={"id": "t"}) for n in range(2)]
        calls = []
        calculations = DashboardCalculations(
            SimpleNamespace(boilers=[first, second]),
            lambda at, boiler: calls.append(boiler.key) or {"unit": {"id": boiler.key[-1]}},
            queue=queue, restore=lambda at, boiler: {"unit": {"id": "0"}} if boiler is first else None,
        )
        run, _ = calculations.begin(None, first, interactive=False)
        self.assertTrue(run.jobs[second.key].retryable)
        deferred = run.jobs[second.key]
        calculations.resume_fleet(run)
        self.assertIs(run.jobs[second.key], deferred)
        queue.cancel_background(fillers[-1:])
        calculations.resume_fleet(run)
        self.assertIsNot(run.jobs[second.key], deferred)
        release.set()
        self.assertEqual(run.jobs[second.key].future.result(1), {"unit": {"id": "1"}})
        self.assertEqual(calls, [second.key])

    def test_recent_fleet_poll_resumes_work_after_view_eviction(self):
        queue = CalculationQueue(workers=1)
        self.addCleanup(queue.close)
        primary, other = [SimpleNamespace(key=("t", str(n)), tpp={"id": "t"}) for n in range(2)]
        hold, started, release = self.blocked({"unit": {"id": "0"}})
        calculations = DashboardCalculations(
            SimpleNamespace(boilers=[primary, other]),
            lambda at, boiler: hold() if at == "one" and boiler is primary else {"unit": {"id": boiler.key[-1]}},
            queue=queue,
        )
        first, _ = calculations.begin("one", primary, interactive=False)
        self.assertTrue(started.wait(1))
        try:
            for at in ("two", "three", "four", "five"):
                calculations.begin(at, primary, interactive=False)
            self.assertNotIn(first.id, calculations._runs)
            pending = first.jobs[other.key]
            self.assertEqual(pending.status, "queued")
            resumed, _ = calculations.begin("one", primary, run_id=first.id, interactive=False)
            self.assertIs(resumed.jobs[other.key], pending)
        finally:
            release.set()
        self.assertEqual(pending.future.result(1), {"unit": {"id": "1"}})

    def test_slow_older_selection_cannot_enqueue_after_newer_selection_starts_reading(self):
        boiler = SimpleNamespace(key=("t", "1"), tpp={"id": "t"})
        older, old_started, release_old = self.blocked(None)
        newer, new_started, release_new = self.blocked(None)
        calls = []
        calculations = DashboardCalculations(
            SimpleNamespace(boilers=[boiler]), lambda at, _: calls.append(at) or {},
            queue=self.queue, restore=lambda at, _: older() if at == "old" else newer(),
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(calculations.focus, "old", boiler, client_id="a", focus_seq=1)
            try:
                self.assertTrue(old_started.wait(1))
                second = pool.submit(calculations.focus, "new", boiler, client_id="a", focus_seq=2)
                self.assertTrue(new_started.wait(1))
                release_old.set()
                with self.assertRaises(SelectionSuperseded):
                    first.result(1)
            finally:
                release_old.set()
                release_new.set()
            second.result(1).future.result(1)
        self.assertEqual(calls, ["new"])

    def test_saturated_backfill_defers_without_counting_a_failure(self):
        hours = pd.date_range("2026-01-01", periods=2, freq="h")
        backlog = Mock()
        backlog.claim_many.return_value = ("token", list(hours))
        worker = ObservationWorker(
            None, None, None, backlog=backlog,
            calculate_batch=Mock(side_effect=CalculationBusy("full")),
        )
        worker.chunk = len(hours)
        self.assertTrue(worker._process_blocks(1, SimpleNamespace(key=("t", "1")), hours, priority=False))
        backlog.retry_many.assert_called_once_with(1, "token")
        self.assertEqual(worker._retries, 0)

    def test_backfill_checks_capacity_before_leasing_hours(self):
        backlog = Mock()
        worker = ObservationWorker(None, None, None, backlog=backlog, can_schedule=lambda: False)
        self.assertTrue(worker.tick())
        backlog.due.assert_not_called()
        backlog.claim_many.assert_not_called()

    def test_legacy_cursor_never_advances_past_an_unwritten_hour(self):
        hours = pd.date_range("2026-01-01", periods=2, freq="h")
        boiler = SimpleNamespace(key=("t", "1"), service=SimpleNamespace(hourly_path=Path("unused")))
        store = Mock(settings=SimpleNamespace(timezone="Asia/Irkutsk"))
        store.due_hours.return_value = list(hours)
        calculate = Mock(return_value={"storage": {"status": "unavailable"}})
        worker = ObservationWorker(store, SimpleNamespace(boilers=[boiler]), calculate)
        with (
            patch("ml_service.jobs.observation_worker.read_telemetry", return_value=pd.DataFrame({"TimeValue": hours})),
            patch("ml_service.jobs.observation_worker.file_version", return_value="revision"),
        ):
            worker.tick()
        calculate.assert_called_once_with(hours[0], boiler)
        store.advance.assert_not_called()

    def test_successful_focus_replaces_failed_preparation_in_open_fleet(self):
        first, second = [SimpleNamespace(key=("t", str(n)), tpp={"id": "t"}) for n in range(2)]
        first_result = {"unit": {"id": "0"}}
        second_result = {"unit": {"id": "1"}}
        restore = Mock(side_effect=[first_result, OSError("Storage interrupted"), second_result])
        calculations = DashboardCalculations(
            SimpleNamespace(boilers=[first, second]), lambda *_: self.fail("Expected cached result"),
            queue=self.queue, restore=restore, revision=lambda *_: "version",
        )
        with self.assertLogs("ml_service.jobs.queue", level="ERROR"):
            run, _ = calculations.begin(None, first, interactive=False)
        self.assertEqual(run.jobs[second.key].status, "failed")
        selected = calculations.focus(None, second)
        self.assertIs(run.jobs[second.key], selected)
        self.assertEqual(selected.future.result(1), second_result)

    def test_failed_job_does_not_block_background_and_force_can_retry(self):
        def fail():
            raise ValueError("invalid artifact")

        with self.assertLogs('ml_service.jobs.queue', level='ERROR'):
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

    def test_blocked_fleet_restore_is_shared_and_does_not_block_a_different_hour(self):
        boiler = SimpleNamespace(key=("t", "1"), tpp={"id": "t"})
        restore_old, started, release = self.blocked({"hour": "old"})
        calls = []

        def restore(at, _):
            calls.append(at)
            return restore_old() if at == "old" else {"hour": at}

        fleet = DashboardCalculations(SimpleNamespace(boilers=[boiler]), lambda *_: self.fail("native work"),
                                      queue=self.queue, restore=restore)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(fleet.begin, "old", boiler, interactive=False)
            try:
                self.assertTrue(started.wait(1))
                pending, selected = pool.submit(fleet.begin, "old", boiler, interactive=False,
                                                wait=False).result(1)
                self.assertIsNone(selected)
                self.assertFalse(pending.done())
                _, ready = pool.submit(fleet.begin, "new", boiler, interactive=False).result(1)
                self.assertEqual(ready.future.result(1), {"hour": "new"})
            finally:
                release.set()
            run, _ = first.result(1)
            self.assertIs(pending.result(1), run)
        self.assertEqual(calls, ["old", "new"])

    def test_background_continues_after_an_interactive_selection_was_demoted(self):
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

    def test_background_and_user_share_a_running_hour_and_pause_other_background(self):
        from concurrent.futures import ThreadPoolExecutor

        boilers = [SimpleNamespace(key=("t", str(i)), tpp={"id": "t"}) for i in range(2)]
        started, release = threading.Event(), threading.Event()
        calls = []

        def calculate(at, boiler):
            calls.append((at, boiler.key))
            if boiler is boilers[0]:
                started.set()
                if not release.wait(3):
                    raise RuntimeError("fixture not released")
            return {"storage": {"status": "ok"}, "overview": {"asOf": at}}

        queue = CalculationQueue(workers=3)
        queue._background_after = 0
        fleet = DashboardCalculations(SimpleNamespace(boilers=boilers), calculate, queue=queue,
                                      resolve_hour=lambda at, _: at or "2026-01-01 12:00")
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                task = pool.submit(fleet.automatic_hour, "2026-01-01 12:00", boilers[0])
                self.assertTrue(started.wait(1))
                run, selected = fleet.begin(None, boilers[0])
                self.assertTrue(selected.foreground)
                self.assertEqual(run.jobs[boilers[1].key].status, "queued")
                release.set()
                self.assertEqual(task.result(1)["storage"]["status"], "ok")
                self.assertEqual(selected.future.result(1)["overview"]["asOf"], "2026-01-01 12:00")
                run.jobs[boilers[1].key].future.result(1)
                self.assertEqual([key for _, key in calls], [b.key for b in boilers])
        finally:
            release.set()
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

    def test_backfill_runs_consecutive_hours_of_two_boilers_with_one_lookup(self):
        boilers = [SimpleNamespace(key=("t", str(i)), service=SimpleNamespace(
            hourly_path=SimpleNamespace(boiler_id=i))) for i in range(2)]
        fleet = SimpleNamespace(boilers=boilers)
        hours = list(pd.date_range("2026-01-01", periods=3, freq="h"))
        completed = {i: [] for i in range(2)}
        first_hours = threading.Barrier(2)

        def calculate(at, boiler):
            if at == hours[0]:
                first_hours.wait(timeout=3)
            return {"storage": {"status": "ok"}, "classifier": {"status": "disabled"}}

        def restore(*_):
            self.fail("Backfill must use the normal calculation's storage lookup")

        def finish(boiler_id, at, token, problem):
            self.assertIsNone(problem)
            completed[boiler_id].append(at)

        queue = CalculationQueue(workers=3)
        queue._background_after = 0
        try:
            calculations = DashboardCalculations(fleet, calculate, queue=queue, restore=restore)
            worker = ObservationWorker(
                SimpleNamespace(settings=SimpleNamespace(timezone="UTC")), fleet,
                calculations.automatic_hour, parallelism=2, recipe=lambda boiler: "model",
                backlog=SimpleNamespace(due=lambda *_: hours, claim=lambda *_: "token", finish=finish),
            )
            self.assertTrue(worker.tick())
            self.assertEqual(completed, {0: hours, 1: hours})
            self.assertEqual(worker._finished, 6)
        finally:
            queue.close()

    def test_history_month_selection_is_processed_in_bounded_chunks(self):
        blocks = []
        hours = pd.date_range('2026-01-01', periods=400, freq='h')
        boiler = SimpleNamespace(key=('t', '1'))
        backlog = SimpleNamespace(claim_many=lambda _, block: ('token', list(block)))

        def calculate(boiler, times, token, *, priority):
            blocks.append(len(times))
            return len(times), {}

        with patch.dict(os.environ, POSTGRES_BULK_HOURS='744', POSTGRES_BULK_CHUNK_HOURS='168',
                        POSTGRES_BULK_WORKERS='1'):
            worker = ObservationWorker(None, None, None, backlog=backlog,
                                       calculate_batch=calculate, parallelism=2)
        self.assertTrue(worker._process_blocks(1, boiler, hours, priority=False))
        self.assertEqual(blocks, [168, 168, 64])
        self.assertEqual(worker.parallelism, 1)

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
            with self.assertRaises(SelectionSuperseded):
                calculations.begin(None, boilers[2], client_id="a", focus_seq=2)
            self.assertFalse(current.foreground, "A late older request must not steal priority")
        finally:
            release.set()
            queue.close()


if __name__ == "__main__":
    unittest.main()
