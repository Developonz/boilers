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

from shared.profiling import measure_hour


class CalculationBusy(RuntimeError):
    """The bounded pending queue is full; HTTP clients may retry later."""


class SelectionSuperseded(RuntimeError):
    """A newer selection from the same browser has replaced this request."""


@dataclass
class Calculation:
    key: tuple
    boiler_key: tuple
    calculate: object
    foreground: bool
    prerequisite: object = None
    revision: object = None
    keep: bool = True
    visible: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    future: Future = field(default_factory=Future)
    queued_at: float = field(default_factory=time.monotonic)
    started: float = 0
    finished: float = 0
    timings: dict = field(default_factory=dict)

    @property
    def status(self):
        if self.future.done():
            if self.future.cancelled():
                return "cancelled"
            return "failed" if self.future.exception() is not None else "ready"
        return "running" if self.started else "queued"

    @property
    def retryable(self):
        status = self.status
        return status == "cancelled" or (
            status == "failed" and isinstance(self.future.exception(), CalculationBusy)
        )

    def progress(self):
        elapsed = time.monotonic() - self.queued_at
        poll_ms = min(5000, 1000 + int(elapsed // 10) * 1000)
        return {"id": self.id, "status": self.status, "pollAfterMs": poll_ms}


class CalculationQueue:
    _visible_burst = 4
    _interactive_burst = 4

    def __init__(self, workers=None, ttl=None, capacity=256):
        # One lane stays free of fleet warm-up and observation backfill.
        self.workers = max(1, int(workers or os.getenv("DASHBOARD_WORKERS", "3")))
        self.ttl = float(ttl if ttl is not None else os.getenv("DASHBOARD_CACHE_SECONDS", "30"))
        self.capacity = max(16, capacity)
        self._condition = threading.Condition(threading.RLock())
        self._jobs = OrderedDict()
        self._ids = {}
        self._running = set()
        self._threads = []
        self._closed = False
        self._interactive_ready = False
        self._interactive_busy = False
        self._visible_streak = 0
        self._interactive_streak = 0
        self._background_after = time.monotonic() + max(
            0, float(os.getenv("DASHBOARD_STARTUP_GRACE_SECONDS", "5"))
        )

    def request(
        self, key, boiler_key, calculate, *, foreground=True, refresh=False, prerequisite=None,
        revision=None, retain=False, cached_result=None, keep=True, priority=False, visible=False,
    ):
        with self._condition:
            if self._closed:
                raise RuntimeError("Calculation queue is stopped")
            job = self._jobs.get(key)
            if job is not None:
                status = job.status
                if status == "queued" and cached_result is not None:
                    job.revision = revision
                    job.finished = time.monotonic()
                    job.future.set_result(cached_result)
                    return self._reuse(job, foreground, keep, priority, visible)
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
                    return self._reuse(job, foreground, keep, priority, visible)
            if cached_result is None and sum(not item.future.done() for item in self._jobs.values()) >= self.capacity:
                victim = (
                    min(
                        (
                            item
                            for item in reversed(self._jobs.values())
                            if not item.foreground and item.status == "queued"
                        ),
                        key=lambda item: item.visible,
                        default=None,
                    )
                    if foreground
                    else None
                )
                if victim is None:
                    raise CalculationBusy(
                        "Очередь расчётов заполнена. Повторите обновление через несколько секунд."
                    )
                victim.future.cancel()
            job = Calculation(key, boiler_key, calculate, foreground, prerequisite, revision, keep, visible)
            self._jobs[key] = job
            self._jobs.move_to_end(key, last=not priority)
            self._ids[job.id] = job
            if cached_result is not None:
                job.finished = time.monotonic()
                job.future.set_result(cached_result)
                self._interactive_ready |= foreground
                self._prune()
                self._condition.notify_all()
                return job
            if prerequisite is not None and not prerequisite.done():
                prerequisite.add_done_callback(self._notify_workers)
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

    def _reuse(self, job, foreground, keep, priority, visible):
        job.foreground |= foreground
        job.keep |= keep
        job.visible |= visible
        if foreground and job.future.done():
            self._interactive_ready = True
        if job.future.done():
            self._jobs.move_to_end(job.key)
        elif priority and not job.started:
            self._jobs.move_to_end(job.key, last=False)
        self._condition.notify_all()
        return job

    def _notify_workers(self, _):
        with self._condition:
            self._condition.notify_all()

    def reuse_active(self, key, *, foreground=True, keep=True, priority=False, visible=False,
                     running_only=False):
        """Promote an existing job without checking model and database metadata again."""
        with self._condition:
            if self._closed:
                return None
            job = self._jobs.get(key)
            if job is not None and not job.future.done() and (not running_only or job.started):
                return self._reuse(job, foreground, keep, priority, visible)
            return None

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

    def has_background_slot(self):
        with self._condition:
            return not self._closed and sum(
                not job.future.done() for job in self._jobs.values()
            ) < self.capacity

    def retained(self, key, revision):
        """No I/O under the queue lock; completed cache lookups happen outside it."""
        with self._condition:
            job = self._jobs.get(key)
            if job is None:
                return False
            if job.status == "running":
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
        background = None
        visible = None
        foreground = None
        starting_interactive = False
        for job in self._jobs.values():
            status = job.status
            if job.foreground and status in ("queued", "running"):
                starting_interactive = True
            if status != "queued" or job.boiler_key in self._running:
                continue
            if job.foreground:
                if interactive_only:
                    return job
                foreground = foreground or job
            elif not interactive_only and (job.prerequisite is None or job.prerequisite.done()):
                if job.visible:
                    visible = visible or job
                else:
                    background = background or job
        # The first interactive response has priority over all warm-up.
        background_allowed = self._interactive_ready or (
            not starting_interactive and time.monotonic() >= self._background_after
        )
        next_background = None
        if background_allowed:
            next_background = (
                background if background is not None and self._visible_streak >= self._visible_burst
                else visible or background
            )
        if foreground is None:
            return next_background
        # The reserved worker always takes its next request. A general worker
        # alternates after a burst so heavy traffic also lets background work through.
        if self.workers > 1 and not self._interactive_busy:
            return None
        if next_background is not None and self.workers > 1 and self._interactive_streak >= self._interactive_burst:
            return next_background
        return foreground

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
                if not job.future.set_running_or_notify_cancel():
                    continue
                job.started = time.monotonic()
                self._running.add(job.boiler_key)
                if interactive_only:
                    self._interactive_busy = True
                    self._condition.notify_all()
                elif job.foreground:
                    self._interactive_streak = min(self._interactive_burst, self._interactive_streak + 1)
                else:
                    self._interactive_streak = 0
                    self._visible_streak = min(self._visible_burst, self._visible_streak + 1) if job.visible else 0
            result = None
            try:
                with measure_hour() as job.timings:
                    result = job.calculate()
            except BaseException as exc:
                error = exc if isinstance(exc, Exception) else RuntimeError(f"Calculation interrupted: {exc!r}")
                logging.getLogger(__name__).exception("Calculation %s failed", job.key)
            else:
                error = None
            with self._condition:
                job.finished = time.monotonic()
                self._running.discard(job.boiler_key)
                if job.foreground:
                    self._interactive_ready = True
                self._condition.notify_all()
            # Future callbacks may acquire application locks or do other work.
            # Publishing outside the queue lock leaves other workers free.
            try:
                if error is None:
                    job.future.set_result(result)
                else:
                    job.future.set_exception(error)
            finally:
                with self._condition:
                    if interactive_only:
                        self._interactive_busy = False
                    self._condition.notify_all()
            del job, result, error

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

    def discard_background_result(self, job):
        with self._condition:
            if not job.keep and job.future.done():
                if self._jobs.get(job.key) is job:
                    self._jobs.pop(job.key)
                self._ids.pop(job.id, None)

    def close(self, timeout=1):
        with self._condition:
            self._closed = True
            for job in list(self._jobs.values()):
                if job.status == "queued":
                    job.future.cancel()
            self._condition.notify_all()
        deadline = time.monotonic() + timeout
        for thread in self._threads:
            thread.join(timeout=max(0, deadline - time.monotonic()))
        return sum(thread.is_alive() for thread in self._threads)


@dataclass
class FleetRun:
    at: object
    jobs: dict
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created: float = field(default_factory=time.monotonic)
    accessed: float = field(default_factory=time.monotonic)
    retrying: set = field(default_factory=set)


@dataclass
class BrowserSelection:
    sequence: int
    accessed: float
    job: Calculation | None = None


class DashboardCalculations:
    """Keep a stable set of jobs while a fleet response is polled incrementally."""

    def __init__(self, fleet, calculate, automatic=None, queue=None, revision=None, restore=None,
                 resolve_hour=None):
        self.fleet, self.calculate, self.automatic = fleet, calculate, automatic
        self.queue = queue or CalculationQueue(capacity=max(32, len(fleet.boilers) * 4))
        self._lock = threading.RLock()
        self._focus_lock = threading.Lock()
        self._runs = OrderedDict()
        self._creating_runs = {}
        self._focuses = {}
        self.revision = revision
        self.restore = restore
        self.resolve_hour = resolve_hour

    @staticmethod
    def key(at, boiler):
        return (*boiler.key, str(at) if at is not None else "latest")

    def _request(self, at, boiler, *, check_ready_cache=True, submit=None, **options):
        if self.resolve_hour is not None:
            at = self.resolve_hour(at, boiler)
        key = self.key(at, boiler)
        can_restore = check_ready_cache and self.restore is not None and not options.get("refresh")
        reuse_options = dict(
            foreground=options.get("foreground", True), keep=options.get("keep", True),
            priority=options.get("priority", False), visible=options.get("visible", False),
            running_only=can_restore,
        )
        reuse = self.queue.reuse_active
        active = reuse(key, **reuse_options) if submit is None else submit(reuse, key, **reuse_options)
        if active is not None:
            return active
        token = None
        if check_ready_cache and self.revision is not None:
            token = self.revision(at, boiler)
            options.update(revision=token, retain=token is not None)
        if can_restore and not self.queue.retained(key, token):
            # A saved result is ready immediately, even while the selected
            # boiler's native calculation is running. No dependency wait for DB hits.
            cached = self.restore(at, boiler)
            if cached is not None:
                options["cached_result"] = cached
        arguments = (key, boiler.key, lambda: self.calculate(at, boiler))
        request = self.queue.request
        return request(*arguments, **options) if submit is None else submit(request, *arguments, **options)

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
        on_focus=None,
        wait=True,
    ):
        selected = (self.focus(at, primary, refresh=refresh, client_id=client_id,
                               focus_seq=focus_seq, on_focus=on_focus)
                    if interactive else None)
        key = str(at)
        with self._lock:
            now = time.monotonic()
            run = self._runs.get(run_id)
            if run is not None and str(run.at) != key:
                run = None
            if run is None:
                run = next((r for r in reversed(self._runs.values()) if str(r.at) == key), None)
            complete = run is not None and all(job.future.done() for job in run.jobs.values())
            expired = (
                complete
                and now - max((job.finished or run.created for job in run.jobs.values()),
                              default=run.created) > self.queue.ttl
            )
            if run is not None and (run.id == run_id or not (refresh or expired)):
                run.accessed = now
                self._runs.move_to_end(run.id)
                if selected is not None:
                    run.jobs[primary.key] = selected
                return run, run.jobs[primary.key]
            pending = self._creating_runs.get(key)
            owner = pending is None
            if owner:
                pending = self._creating_runs[key] = Future()
        if owner:
            self._create_run(at, primary, selected, refresh, refresh_all, key, pending)
        if not wait and not pending.done():
            return pending, selected
        return self.join_run(pending.result(), primary, selected)

    def join_run(self, run, primary, selected):
        with self._lock:
            if selected is not None:
                run.jobs[primary.key] = selected
            return run, run.jobs[primary.key]

    def _create_run(self, at, primary, selected, refresh, refresh_all, key, pending):
        try:
            first = selected or self._fleet_job(at, primary, foreground=True, refresh=refresh)
            jobs = {primary.key: first}
            ordered = sorted(self.fleet.boilers, key=lambda b: b.tpp["id"] != primary.tpp["id"])
            for boiler in ordered:
                if boiler.key != primary.key:
                    jobs[boiler.key] = self._fleet_job(at, boiler, foreground=False, refresh=refresh_all,
                                                       prerequisite=first.future)
            run = FleetRun(at, jobs)
            with self._lock:
                self._runs[run.id] = run
                if len(self._runs) > 4:
                    _, old = self._runs.popitem(last=False)
                    # A browser can resume polling even after the view was evicted.
                    # Only cancel work from an old, unobserved view.
                    if len(self._creating_runs) == 1 and time.monotonic() - old.accessed > max(30, self.queue.ttl):
                        referenced = {job.id for other in self._runs.values() for job in other.jobs.values()}
                        self.queue.cancel_background(job for job in old.jobs.values() if job.id not in referenced)
            pending.set_result(run)
        except BaseException as error:
            pending.set_exception(error)
        finally:
            with self._lock:
                del self._creating_runs[key]

    def _fleet_job(self, at, boiler, **options):
        try:
            return self._request(at, boiler, visible=True, **options)
        except Exception as error:
            if not isinstance(error, CalculationBusy):
                logging.getLogger(__name__).exception("Unable to prepare fleet job %s / %s", boiler.key, at)
            job = Calculation(self.key(at, boiler), boiler.key, None, False)
            job.finished = time.monotonic()
            job.future.set_exception(error)
            return job

    def resume_fleet(self, run):
        """Recheck deferred boiler jobs without duplicating work across pollers."""
        for boiler in self.fleet.boilers:
            key = boiler.key
            with self._lock:
                job = run.jobs[key]
                if key in run.retrying or not job.retryable:
                    continue
                if not self.queue.has_background_slot():
                    return
                run.retrying.add(key)
            try:
                replacement = self._fleet_job(run.at, boiler, foreground=False)
                with self._lock:
                    if run.jobs[key] is job:
                        run.jobs[key] = replacement
            finally:
                with self._lock:
                    run.retrying.remove(key)

    def focus(self, at, boiler, *, refresh=False, client_id=None, focus_seq=0, on_focus=None):
        """Serve one selection without waiting for the fleet's database reads."""
        submit = None
        selection = None
        if client_id:
            selection = self._select_browser(client_id, focus_seq)

            def submit(operation, *args, **options):
                with self._focus_lock:
                    self._check_focus(client_id, selection)
                    job = operation(*args, **options)
                    if job is not None and job is not selection.job:
                        previous = selection.job
                        selection.job = job
                        if previous is not None:
                            self._demote_unselected(previous)
                    return job

        # Resolve telemetry and read storage outside the selection lock.
        job = self._request(at, boiler, refresh=refresh, submit=submit)
        with self._focus_lock:
            self._check_focus(client_id, selection)
            if on_focus is not None and job.key[-1] != "latest":
                summary = job.future.result().get("summary", {}) if job.status == "ready" else {}
                if summary.get("healthHistoryPending") is not False:
                    on_focus(boiler, job.key[-1])
            with self._lock:
                for run in self._runs.values():
                    if run.at == at:
                        run.jobs[boiler.key] = job
        return job

    def _select_browser(self, client_id, sequence):
        now = time.monotonic()
        with self._focus_lock:
            expired = [key for key, current in self._focuses.items() if now - current.accessed >= 300]
            for key in expired:
                old = self._focuses.pop(key)
                if old.job is not None:
                    self._demote_unselected(old.job)
            previous = self._focuses.get(client_id)
            if previous is not None and previous.sequence == sequence:
                previous.accessed = now
                return previous
            if previous is not None and previous.sequence > sequence:
                raise SelectionSuperseded("Для вкладки уже выбран другой котёл или час")
            selection = BrowserSelection(sequence, now)
            self._focuses[client_id] = selection
            if previous is not None and previous.job is not None:
                self._demote_unselected(previous.job)
            return selection

    def _check_focus(self, client_id, selection):
        if selection is not None and self._focuses.get(client_id) is not selection:
            raise SelectionSuperseded("Для вкладки уже выбран другой котёл или час")

    def _demote_unselected(self, job):
        if not any(current.job is job for current in self._focuses.values()):
            self.queue.demote(job)

    def foreground_hour(self, at, boiler):
        return self.foreground_job(at, boiler).future.result()

    def foreground_job(self, at, boiler):
        return self._request(at, boiler, foreground=True)

    def automatic_block(self, processor, boiler, hours, token, *, priority=False):
        started = time.monotonic()
        job = self.queue.request(('history-block', *boiler.key, str(token)), boiler.key,
            lambda: processor.run(boiler, hours, token), foreground=False, keep=False, priority=priority)
        try:
            while True:
                try:
                    count = job.future.result(timeout=60)
                    break
                except TimeoutError:
                    if job.future.done():
                        count = job.future.result()
                        break
                    logging.getLogger('uvicorn.error.backfill').info(
                        'Фоновый расчёт: %s · пакет %s ч (%s — %s), состояние %s',
                        boiler.key[-1], len(hours), hours[0], hours[-1], job.status,
                    )
            return count, dict(job.timings, queue=max(0, job.started - started))
        finally:
            self.queue.discard_background_result(job)

    def automatic_hour(self, at, boiler, *, priority=False):
        if self.automatic is None:
            started = time.monotonic()
            # The calculation itself checks permanent storage. Restoring a full
            # dashboard up front is only needed for interactive requests.
            job = self._request(at, boiler, foreground=False, keep=False, priority=priority,
                                check_ready_cache=False)
            try:
                while True:
                    try:
                        result = job.future.result(timeout=60)
                        break
                    except TimeoutError:
                        if job.future.done():
                            result = job.future.result()
                            break
                        logging.getLogger("uvicorn.error.backfill").info(
                            "Фоновый расчёт: %s / %s, состояние %s", boiler.key[-1], at, job.status,
                        )
                timings = dict(job.timings) if job.finished >= started else {}
                timings["queue"] = max(0, (job.started or job.finished) - started)
                return {"storage": result.get("storage", {}), "classifier": result.get("classifier"),
                        "timings": timings}
            finally:
                self.queue.discard_background_result(job)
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

    def close(self, timeout=1):
        return self.queue.close(timeout)
