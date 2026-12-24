"""Schedule persistent historical hours or use the legacy file cursor."""

import logging
import os
import threading
import time
from collections import Counter
from concurrent.futures import CancelledError, ThreadPoolExecutor

import pandas as pd

from shared.storage.database import DatabaseUnavailable
from shared.telemetry.access import file_version, read_telemetry
from shared.telemetry.period import dashboard_start

from .queue import CalculationBusy
from .resident_models import resident_mib

logger = logging.getLogger(__name__)
progress_logger = logging.getLogger("uvicorn.error.backfill")


class ObservationWorker:
    def __init__(self, store, fleet, calculate, operating_state=None, *, backlog=None, recipe=None,
                 parallelism=1, calculate_batch=None, can_schedule=None):
        self.store, self.fleet, self.calculate = store, fleet, calculate
        self.operating_state = operating_state
        self.backlog = backlog
        self.recipe = recipe
        self.calculate_batch = calculate_batch
        self.can_schedule = can_schedule
        self.parallelism = max(1, parallelism)
        self.interval = float(os.getenv("POSTGRES_POLL_SECONDS", "60"))
        self.batch = int(os.getenv("POSTGRES_BATCH_HOURS", "24"))
        if calculate_batch is not None:
            self.batch = int(os.getenv('POSTGRES_BULK_HOURS', '168'))
            self.chunk = min(self.batch, int(os.getenv('POSTGRES_BULK_CHUNK_HOURS', '168')))
            self.parallelism = min(self.parallelism, max(1, int(os.getenv('POSTGRES_BULK_WORKERS', '1'))))
            if self.chunk < 1:
                raise ValueError('POSTGRES_BULK_CHUNK_HOURS должен быть не меньше 1')
        if self.interval < 1 or self.batch < 1 or (calculate_batch is not None and self.batch > 744):
            raise ValueError('POSTGRES_POLL_SECONDS >= 1, POSTGRES_BATCH_HOURS >= 1, POSTGRES_BULK_HOURS 1..744')
        self.stop_event = threading.Event()
        self._wake = threading.Event()
        self._focus_lock = threading.Lock()
        self._history_focus = None
        self.thread = None
        self._seen = {}
        self._progress_lock = threading.Lock()
        self._report_at = 0
        self._last_report = None
        self._timing_totals = Counter()
        self._timed_hours = 0
        self._finished = self._retries = 0

    def prioritize_history(self, boiler, at):
        if self.backlog is None or at is None:
            return
        at = pd.Timestamp(at)
        with self._focus_lock:
            previous = self._history_focus
            if previous is not None and (previous[0].key, previous[1]) == (boiler.key, at):
                return
            self._history_focus = (boiler, at)
            self._wake.set()
        progress_logger.info("Фоновый расчёт: приоритет недели графика %s до %s",
                             boiler.key[-1], at)

    def _report_history(self, message):
        with self._progress_lock:
            now = time.monotonic()
            if now >= self._report_at:
                rate = ""
                if self._last_report is not None:
                    reported_at, finished = self._last_report
                    rate = f", темп {60 * (self._finished - finished) / (now - reported_at):.1f} котло-часа/мин"
                parts = ""
                if self._timed_hours:
                    labels = {"queue": "очередь", "regressor": "регрессор", "classifier": "классификатор",
                              "postgres": "PostgreSQL", "telemetry": "чтение вне SQL", "other": "прочее"}
                    parts = f". Среднее на час ({self._timed_hours} замеров): " + ", ".join(
                        f"{label} {self._timing_totals[name] / self._timed_hours:.2f} с"
                        for name, label in labels.items())
                    self._timing_totals.clear()
                    self._timed_hours = 0
                progress_logger.info("Фоновый расчёт: %s. Завершено часов: %s, попыток с ошибкой: %s%s%s",
                                     message, self._finished, self._retries, rate, parts)
                self._last_report = (now, self._finished)
                self._report_at = now + 60

    def tick(self):
        if self.backlog is not None:
            return self._historical_tick()
        for boiler in self.fleet.boilers:
            if self.stop_event.is_set():
                break
            try:
                path = boiler.service.hourly_path
                data = read_telemetry(path, columns=["TimeValue"])
                hours = (
                    pd.DatetimeIndex(pd.to_datetime(data["TimeValue"], errors="raise"))
                    .sort_values()
                    .unique()
                )
                now = pd.Timestamp.now(self.store.settings.timezone).tz_localize(None).floor("h")
                hours = hours[hours <= now]
                if not len(hours):
                    continue
                due = self.store.due_hours(boiler.key, hours, self.batch)
                # Also revisit latest when artifacts change; RAM/disk caches avoid native repeats.
                from shared.model_packages.identity import artifact_identity
                from ml_service.regression.operating_policy import assessment_paused

                state = self.operating_state(boiler, hours[-1]) if self.operating_state else {}
                paused = assessment_paused(state)

                try:
                    from ml_service.regression.artifacts import find_model_dir
                    version = (('paused',state.get('operatingState'),state.get('operatingStateAsOf'))
                               if paused else artifact_identity(find_model_dir(boiler.service.model_root)))
                except Exception:
                    version = None
                classifier = getattr(boiler, "classifier", None)
                class_versions = []
                for head in ([] if paused else getattr(classifier, "heads", [])):
                    try:
                        class_versions.extend(artifact_identity(c[1]) for c in head._versions()[0])
                    except Exception:
                        class_versions.append("unavailable")
                stamp = (file_version(path), version, tuple(class_versions))
                if not due and self._seen.get(boiler.key) != stamp:
                    due.append(hours[-1])
                complete = True
                for at in due:
                    if self.stop_event.is_set():
                        complete = False
                        break
                    try:
                        bundle = self.calculate(at, boiler)
                        if bundle.get("storage", {}).get("status") == "ok":
                            self.store.advance(boiler.key, at)
                        else:
                            complete = False
                            break
                    except (CalculationBusy, CancelledError):
                        complete = False
                        break
                    except Exception as exc:
                        complete = False
                        logger.warning(
                            "Hour %s / %s not persisted: %s", boiler.key, at, type(exc).__name__
                        )
                        break
                if complete:
                    self._seen[boiler.key] = stamp
            except DatabaseUnavailable:
                return  # Retry on the next tick, not once per sensor/boiler.
            except Exception as exc:
                logger.warning("Automatic observations %s: %s", boiler.key, type(exc).__name__)

    def _historical_tick(self):
        if self.can_schedule is not None and not self.can_schedule():
            # Use the short busy poll without repeatedly claiming and releasing database leases.
            return True
        cutoff = dashboard_start()
        now = pd.Timestamp.now(self.store.settings.timezone).tz_localize(None).floor("h")
        # telemetry_hours marks the end of a closed interval. due() uses an exclusive bound.
        until = now + pd.Timedelta(hours=1)
        scheduled = []
        with self._focus_lock:
            focus = self._history_focus
        focused = False
        if focus is not None:
            boiler, anchor = focus
            boiler_id = boiler.service.hourly_path.boiler_id
            try:
                due = self.backlog.due(boiler_id, cutoff, until, self.recipe(boiler), min(self.batch, 48), through=anchor)
                if due:
                    scheduled.append((boiler_id, boiler, due))
                    focused = True
            except DatabaseUnavailable:
                return False
            except Exception as error:
                logger.warning("Cannot schedule chart history for %s: %s", boiler.key, error)
        for boiler in (() if focused and self.calculate_batch is None else self.fleet.boilers):
            if self.stop_event.is_set():
                return False
            if focused and boiler.key == focus[0].key:
                continue
            boiler_id = boiler.service.hourly_path.boiler_id
            try:
                due = self.backlog.due(boiler_id, cutoff, until, self.recipe(boiler), self.batch)
                if due:
                    scheduled.append((boiler_id, boiler, due))
            except DatabaseUnavailable:
                return False
            except Exception as error:
                logger.warning("Cannot schedule historical hours for %s: %s", boiler.key, error)
        due_count = sum(len(hours) for _, _, hours in scheduled)
        if focused:
            self._report_history(f"неделя графика {focus[0].key[-1]} до {focus[1]:%d.%m.%Y %H:%M}, "
                                 f"доступно в текущей партии {due_count} ч")
        else:
            self._report_history(f"доступно в текущей партии {due_count} ч" if due_count else
                                 "нет готовых заданий, ожидание импорта, новых часов или повтора")
        if focused and self.calculate_batch is None:
            return self._process_hours(*scheduled[0], priority=True)
        def process(batch):
            priority = focused and batch[1].key == focus[0].key
            if self.calculate_batch is not None:
                return self._process_blocks(*batch, priority=priority)
            return self._process_hours(*batch, priority=priority)
        workers = min(self.parallelism, len(scheduled))
        if workers <= 1:
            claimed = False
            for batch in scheduled:
                claimed = process(batch) or claimed
            return claimed
        # Consecutive hours reuse the boiler's telemetry and warmed model. The
        # inference queue still owns worker slots and excludes same-boiler jobs.
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="backfill") as pool:
            return any(list(pool.map(process, scheduled)))

    def _process_blocks(self, boiler_id, boiler, hours, *, priority):
        from shared.storage.history_batch import BatchChanged

        from .history_batch import BatchUnsupported

        claimed = False
        pending = pd.DatetimeIndex(sorted(set(hours)))
        while len(pending) and not self.stop_event.is_set() and not self._wake.is_set():
            end = pending.searchsorted(pending[0] + pd.Timedelta(hours=self.chunk))
            block, pending = pending[:end], pending[end:]
            token, leased = self.backlog.claim_many(boiler_id, block)
            if not leased:
                continue
            claimed = True
            times = pd.DatetimeIndex(sorted(leased))
            try:
                count, timings = self.calculate_batch(boiler, times, token, priority=priority)
            except BatchUnsupported as error:
                self.backlog.retry_many(boiler_id, token)
                progress_logger.warning("%s: почасовой расчёт (%s)", boiler.key[-1], error)
                self._process_hours(boiler_id, boiler, times, priority=priority)
                continue
            except (CancelledError, BatchChanged):
                self.backlog.retry_many(boiler_id, token)
                continue
            except CalculationBusy:
                self.backlog.retry_many(boiler_id, token)
                break
            except Exception as error:
                progress_logger.exception("Ошибка пакетного расчёта %s за %s — %s, на повтор %d ч",
                                          boiler.key[-1], times[0], times[-1], len(times))
                self.backlog.retry_many(boiler_id, token, str(error) or type(error).__name__)
                with self._progress_lock:
                    self._retries += len(times)
                continue
            with self._progress_lock:
                timings['other'] = max(0, timings.get('total', 0) - sum(
                    timings.get(name, 0) for name in ('regressor', 'classifier', 'postgres', 'telemetry')))
                self._timing_totals.update(timings)
                self._timed_hours += len(times)
                self._finished += count
                self._retries += len(times) - count
            rss = resident_mib()
            memory = f', RAM процесса {rss:.0f} МиБ' if rss is not None else ''
            self._report_history(f"пакет {boiler.key[-1]} · завершено {count} из {len(times)} ч · {times[0]:%d.%m.%Y %H:%M} — "
                                 f"{times[-1]:%d.%m.%Y %H:%M}{memory}")
        return claimed

    def _process_hours(self, boiler_id, boiler, hours, *, priority=False):
        claimed = False
        for at in hours:
            if self.stop_event.is_set() or self._wake.is_set():
                break
            start = time.perf_counter()
            token = self.backlog.claim(boiler_id, at)
            journal_seconds = time.perf_counter() - start
            if token is None:
                continue
            claimed = True
            timings = None
            try:
                bundle = self.calculate(at, boiler, priority=True) if priority else self.calculate(at, boiler)
                timings = bundle.get("timings")
                storage = bundle.get("storage", {})
                risk = bundle.get("classifier") or {}
                problem = storage.get("retry")
                if storage.get("status") != "ok":
                    problem = storage.get("reason") or "Расчёт не сохранён"
                if risk.get("status") in {"error", "unavailable"}:
                    problem = risk.get("reason") or "Не удалось рассчитать риск"
            except CancelledError:
                self.backlog.defer(boiler_id, at, token)
                continue
            except CalculationBusy:
                self.backlog.defer(boiler_id, at, token)
                break
            except Exception as error:
                problem = str(error) or type(error).__name__
                logger.warning("Historical hour %s / %s: %s", boiler.key, at, problem)
            start = time.perf_counter()
            self.backlog.finish(boiler_id, at, token, problem)
            journal_seconds += time.perf_counter() - start
            with self._progress_lock:
                if timings:
                    other = max(0, timings.get("total", 0) - sum(
                        timings.get(name, 0) for name in ("regressor", "classifier", "postgres", "telemetry")))
                    self._timing_totals.update(timings)
                    self._timing_totals.update(postgres=journal_seconds, other=other)
                    self._timed_hours += 1
                if problem:
                    self._retries += 1
                else:
                    self._finished += 1
            self._report_history(f"последний час {boiler.key[-1]} / {at:%d.%m.%Y %H:%M}")
        return claimed

    def start(self):
        if not self.store.enabled:
            return
        enabled = os.getenv("POSTGRES_AUTO_HOURS", "true").strip().lower() not in ("false", "0")
        progress_logger.info("Фоновый расчёт %s (POSTGRES_AUTO_HOURS=%s, одновременно котлов: %s)",
                             "включён" if enabled else "выключен", enabled,
                             self.parallelism if self.backlog is not None else 1)
        if not enabled:
            return
        if self.calculate_batch is not None:
            progress_logger.info('Пакетный расчёт истории включён: до %s часов за блок, %s фоновых потоков',
                                 self.chunk, self.parallelism)

        def run():
            while not self.stop_event.is_set():
                self._wake.clear()
                busy = False
                try:
                    self.store.initialize()
                    busy = self.tick()
                except DatabaseUnavailable as error:
                    self._report_history(f"ожидание PostgreSQL ({error})")
                except Exception:
                    progress_logger.exception("Фоновый расчёт прерван, будет повтор")
                if not self.stop_event.is_set():
                    self._wake.wait(0.15 if busy else self.interval)

        self.thread = threading.Thread(target=run, name="new-hour-observations", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self._wake.set()
        if self.thread is not None:
            self.thread.join(timeout=10)
            return self.thread.is_alive()
        return False
