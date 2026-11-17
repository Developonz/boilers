"""One bounded inference queue for interactive requests and automatic observations.

The interactive lane never starts background work. Native inference already in
progress is allowed to finish; queued work can be promoted without a second fit
or prediction. Only one calculation for a boiler may run at a time.
"""

import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass, field


class CalculationBusy(RuntimeError):
    """The bounded pending queue is full; HTTP clients may retry later."""


@dataclass
class Calculation:
    key: tuple
    boiler_key: tuple
    calculate: object
    foreground: bool
    prerequisite: object = None
    revision: object = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    future: Future = field(default_factory=Future)
    started: float = 0
    finished: float = 0

    @property
    def status(self):
        if self.future.cancelled():
            return "cancelled"
        if self.future.done():
            return "failed" if self.future.exception() is not None else "ready"
        return "running" if self.started else "queued"

    def progress(self):
        return {"id": self.id, "status": self.status, "pollAfterMs": 1000}


class CalculationQueue:
    def __init__(self, workers=None, ttl=None, capacity=256):
        # One lane stays free of fleet warm-up and observation backfill.
        self.workers = max(1, int(workers or os.getenv("DASHBOARD_WORKERS", "2")))
        self.ttl = float(ttl if ttl is not None else os.getenv("DASHBOARD_CACHE_SECONDS", "30"))
        self.capacity = max(16, capacity)
        self._condition = threading.Condition(threading.RLock())
        self._jobs = OrderedDict()
        self._ids = {}
        self._running = set()
        self._threads = []
        self._closed = False
        self._interactive_ready = False
        self._interactive_seen = False
        self._background_after = time.monotonic() + max(
            0, float(os.getenv("DASHBOARD_STARTUP_GRACE_SECONDS", "5"))
        )

    def request(
        self, key, boiler_key, calculate, *, foreground=True, refresh=False, prerequisite=None,
        revision=None, retain=False, cached_result=None,
    ):
        with self._condition:
            if self._closed:
                raise RuntimeError("Calculation queue is stopped")
            job = self._jobs.get(key)
            if job is not None:
                status = job.status
                lifetime = 3 if status == "failed" else self.ttl
                unchanged = job.revision == revision
                retained = retain and status == "ready" and self._can_retain(job)
                reusable = (
                    status in ("queued", "running")
                    or (
                        status == "ready"
                        and not refresh
                        and unchanged
                        and (retained or time.monotonic() - job.finished < lifetime)
                    )
                    or (
                        status == "failed"
                        and not refresh
                        and unchanged
                        and time.monotonic() - job.finished < lifetime
                    )
                )
                if reusable:
                    self._interactive_seen |= foreground
                    job.foreground |= foreground
                    if foreground and job.future.done():
                        self._interactive_ready = True
                    self._jobs.move_to_end(key)
                    self._condition.notify_all()
                    return job
            if cached_result is None and sum(not item.future.done() for item in self._jobs.values()) >= self.capacity:
                victim = (
                    next(
                        (
                            item
                            for item in reversed(self._jobs.values())
                            if not item.foreground and item.status == "queued"
                        ),
                        None,
                    )
                    if foreground
                    else None
                )
                if victim is None:
                    raise CalculationBusy(
                        "Очередь расчётов заполнена. Повторите обновление через несколько секунд."
                    )
                victim.future.cancel()
            self._interactive_seen |= foreground
            job = Calculation(key, boiler_key, calculate, foreground, prerequisite, revision)
            self._jobs[key] = job
            self._ids[job.id] = job
            if cached_result is not None:
                job.finished = time.monotonic()
                job.future.set_result(cached_result)
                self._interactive_ready |= foreground
                self._prune()
                self._condition.notify_all()
                return job
            self._prune()
            if not self._threads:
                for index in range(self.workers):
                    thread = threading.Thread(
                        target=self._work,
                        args=(index == 0 and self.workers > 1,),
                        name=f"inference-{'interactive' if index == 0 else index}",
                        daemon=True,
                    )
                    self._threads.append(thread)
                    thread.start()
            self._condition.notify_all()
            return job

    def _prune(self):
        for key, job in list(self._jobs.items()):
            if len(self._jobs) <= self.capacity:
                break
            if job.future.done():
                del self._jobs[key]
        retained = {job.id for job in self._jobs.values()}
        for identifier, job in list(self._ids.items()):
            if len(self._ids) <= self.capacity * 2:
                break
            if identifier not in retained and job.future.done():
                del self._ids[identifier]

    def find(self, identifier):
        with self._condition:
            return self._ids.get(identifier)

    def retained(self, key, revision):
        """No I/O under the queue lock; completed cache lookups happen outside it."""
        with self._condition:
            job = self._jobs.get(key)
            if job is None:
                return False
            if job.status in ("queued", "running"):
                return True
            return (job.status == "ready" and job.revision == revision
                    and (revision is not None or time.monotonic() - job.finished < self.ttl)
                    and self._can_retain(job))

    @staticmethod
    def _can_retain(job):
        payload = job.future.result()
        return (isinstance(payload, dict)
                and payload.get("storage", {}).get("status") != "unavailable"
                and (payload.get("classifier") or {}).get("status") not in ("error", "unavailable"))

    def _next(self, interactive_only):
        # Automatic observations must also work without an open browser. Give a
        # cold interactive request first choice, then allow unattended work.
        foreground_pending = any(job.foreground and job.status in ("queued", "running")
                                 for job in self._jobs.values())
        background_ready = self._interactive_ready or (
            time.monotonic() >= self._background_after and not foreground_pending
        )
        pending = [
            job
            for job in self._jobs.values()
            if job.status == "queued"
            and job.boiler_key not in self._running
            and (
                job.foreground
                or (
                    not interactive_only
                    and background_ready
                    and (job.prerequisite is None or job.prerequisite.done())
                )
            )
        ]
        return next((job for job in pending if job.foreground), pending[0] if pending else None)

    def _work(self, interactive_only):
        while True:
            with self._condition:
                job = self._next(interactive_only)
                while job is None and not self._closed:
                    remaining = self._background_after - time.monotonic()
                    self._condition.wait(timeout=remaining if remaining > 0 else None)
                    job = self._next(interactive_only)
                if self._closed:
                    return
                job.started = time.monotonic()
                self._running.add(job.boiler_key)
            try:
                result = job.calculate()
            except Exception as exc:
                error = exc
                logging.getLogger(__name__).exception("Calculation %s failed", job.key)
            else:
                error = None
            with self._condition:
                job.finished = time.monotonic()
                self._running.discard(job.boiler_key)
                if job.foreground:
                    self._interactive_ready = True
                if error is None:
                    job.future.set_result(result)
                else:
                    job.future.set_exception(error)
                self._condition.notify_all()

    def cancel_background(self, jobs):
        with self._condition:
            for job in jobs:
                if not job.foreground and job.status == "queued":
                    job.future.cancel()
            self._condition.notify_all()

    def demote(self, job):
        with self._condition:
            job.foreground = False
            self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            for job in self._jobs.values():
                if job.status == "queued":
                    job.future.cancel()
            self._condition.notify_all()
        for thread in self._threads:
            thread.join(timeout=1)


@dataclass
class FleetRun:
    at: object
    jobs: dict
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created: float = field(default_factory=time.monotonic)


class DashboardCalculations:
    """Keep a stable set of jobs while a fleet response is polled incrementally."""

    def __init__(self, fleet, calculate, automatic, queue=None, revision=None, restore=None):
        self.fleet, self.calculate, self.automatic = fleet, calculate, automatic
        self.queue = queue or CalculationQueue(capacity=max(32, len(fleet.boilers) * 4))
        self._lock = threading.RLock()
        self._runs = OrderedDict()
        self._focuses = {}
        self.revision = revision
        self.restore = restore

    @staticmethod
    def key(at, boiler):
        return (*boiler.key, str(at) if at is not None else "latest")

    def _request(self, at, boiler, **options):
        token = None
        if self.revision is not None:
            token = self.revision(at, boiler)
            options.update(revision=token, retain=token is not None)
        if (self.restore is not None and not options.get("refresh")
                and not self.queue.retained(self.key(at, boiler), token)):
            # A saved result is ready immediately, even while the selected
            # boiler's native calculation is running. No dependency wait for DB hits.
            cached = self.restore(at, boiler)
            if cached is not None:
                options["cached_result"] = cached
        return self.queue.request(
            self.key(at, boiler), boiler.key, lambda: self.calculate(at, boiler), **options
        )

    def begin(
        self,
        at,
        primary,
        *,
        refresh=False,
        refresh_all=False,
        run_id=None,
        interactive=True,
        client_id=None,
        focus_seq=0,
    ):
        with self._lock:
            now = time.monotonic()
            self._focuses = {
                key: value for key, value in self._focuses.items() if now - value[2] < 300
            }
            previous = self._focuses.get(client_id)
            current_focus = interactive and (not previous or focus_seq >= previous[0])
            run = (
                self._runs.get(run_id)
                if run_id
                else next((r for r in reversed(self._runs.values()) if str(r.at) == str(at)), None)
            )
            if run is not None and str(run.at) != str(at):
                run = None
            complete = run is not None and all(job.future.done() for job in run.jobs.values())
            expired = (
                run is not None and complete and time.monotonic() - run.created > self.queue.ttl
            )
            if run is None or (not run_id and (refresh or expired)):
                first = self._request(
                    at, primary, foreground=current_focus or not interactive, refresh=refresh
                )
                jobs = {primary.key: first}
                # The selected boiler is the only eligible calculation at cold start.
                ordered = sorted(self.fleet.boilers, key=lambda b: b.tpp["id"] != primary.tpp["id"])
                for boiler in ordered:
                    if boiler.key != primary.key:
                        jobs[boiler.key] = self._request(
                            at,
                            boiler,
                            foreground=False,
                            refresh=refresh_all,
                            prerequisite=first.future,
                        )
                run = FleetRun(at, jobs)
                self._runs[run.id] = run
                while len(self._runs) > 4:
                    _, old = self._runs.popitem(last=False)
                    referenced = {
                        job.id for other in self._runs.values() for job in other.jobs.values()
                    }
                    self.queue.cancel_background(
                        [job for job in old.jobs.values() if job.id not in referenced]
                    )
            else:
                # Switching to a queued boiler promotes its existing job, not a duplicate.
                job = run.jobs[primary.key]
                if current_focus and job.status != "cancelled":
                    run.jobs[primary.key] = self._request(at, primary, foreground=True)
                elif current_focus and job.status == "cancelled":
                    run.jobs[primary.key] = self._request(
                        at, primary, foreground=True, refresh=True
                    )
            selected = run.jobs[primary.key]
            if client_id and current_focus:
                self._focuses[client_id] = (focus_seq, selected, now)
                if previous and previous[1] is not selected:
                    # A superseded selection loses priority, unless another
                    # browser is still waiting for that same calculation.
                    if not any(value[1] is previous[1] for value in self._focuses.values()):
                        self.queue.demote(previous[1])
            return run, selected

    def automatic_hour(self, at, boiler):
        # Automatic storage shares the concurrency budget and boiler exclusion.
        def persist():
            result = self.automatic(at, boiler)
            # ObservationWorker needs only the storage receipt. Retaining a full
            # bundle here would pin an entire telemetry history for every hour.
            return {"storage": result.get("storage", {})}

        job = self.queue.request(
            ("observation", *self.key(at, boiler)),
            boiler.key,
            persist,
            foreground=False,
            refresh=True,
        )
        return job.future.result()

    def close(self):
        self.queue.close()
