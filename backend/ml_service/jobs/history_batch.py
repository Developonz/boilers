"""Score historical model windows once and publish their hourly results."""

import logging
import math
import os
from itertools import groupby
from types import SimpleNamespace

import numpy as np
import pandas as pd
from ml_service.regression.kos import Kos, use_kos, aakr_health, method

from shared.model_packages.identity import artifact_identity
from shared.model_packages.scheduled import models_root
from ml_service.regression.artifacts import deployed_regressor, model_available, regressor_candidates
from ml_service.regression.operating_policy import assessment_paused
from ml_service.regression.service import regressor_settings
from ml_service.regression.types import (
    M_PRESTOP,
    M_RUN,
    M_STOP,
    HistoricalModelUnavailable,
    no_estimate_reason,
)
from ml_service.risk.artifacts import load_classifier
from ml_service.risk.classifier import unavailable
from ml_service.risk.preparation import classifier_source
from shared.storage.database import DatabaseUnavailable
from shared.storage.history_batch import BatchChanged, save_history_block
from shared.storage.keys import digest
from shared.telemetry.access import file_version, read_json
from shared.telemetry.mechanism_states import current_state_checks, state_value
from shared.telemetry.steam_load import steam_load

from shared.profiling import measure_stage, numerical_budget
from .resident_models import HistoryResidents


class BatchUnsupported(RuntimeError):
    pass


def _finite(value):
    return float(value) if pd.notna(value) and math.isfinite(value) else None


def _regressor_windows(hours, repairs, service, final):
    configs, groups = {}, {}
    candidates = regressor_candidates(service.model_root) if final is not None and models_root() else []
    for at in hours:
        month = at.to_period('M')
        paused = assessment_paused(repairs[at])
        if paused:
            package = 'paused'
        elif not candidates and model_available(final.cfg, at, require_boundary=True):
            package = 'final'
        elif deployed := deployed_regressor(candidates, at):
            package = deployed
        else:
            if month not in configs:
                folder = service.months().get(month)
                configs[month] = (folder, read_json(folder / 'config.json')) if folder else (None, None)
            folder, cfg = configs[month]
            package = folder if cfg is not None and model_available(cfg, at) else 'unavailable'
        groups.setdefault((month, package), []).append(at)
    for (_, package), members in groups.items():
        yield package, pd.DatetimeIndex(members)


def _risk_block(hours, versions, head, source_version, *, failures=None):
    available = [v for v in versions if v[0] <= hours[-1]]
    if not available:
        return {}
    defaults = [float(v[2]['options'].get('alarm_persist_hours', 3)) for v in available]
    persist = float(head.settings.get('persist_hours', max(defaults)))
    if not 0 < persist <= 168:
        raise BatchUnsupported('Недопустимое окно подтверждения риска')
    first = hours[0] - pd.Timedelta(hours=math.ceil(persist) - 1)
    index = pd.date_range(first, hours[-1], freq='h')
    selected = {at: head._select(versions, at) for at in index}
    exceedance = pd.Series(False, index=index)
    results, counts = {}, {}
    for _, members in groupby(index, key=lambda at: selected[at][1] if selected[at] else None):
        window = pd.DatetimeIndex(list(members))
        selected_model = selected[window[-1]]
        if selected_model is None:
            continue
        _, folder, config, threshold, rule = selected_model
        if pd.Timedelta(config['preparation']['step']) != pd.Timedelta(hours=1):
            raise BatchUnsupported('Пакет классификатора работает на другой сетке')
        unit = head.settings.get('unit') or (next(iter(config['units'])) if len(config['units']) == 1 else None)
        if unit not in config['units']:
            raise BatchUnsupported('В классификаторе отсутствует выбранный котёл')
        try:
            # Validate the package before fetching a potentially large telemetry prefix.
            runtime = load_classifier(folder)
            artifact = artifact_identity(folder)
            raw = head._raw(config, unit, source_version, through=hours[-1])
            valid = window.intersection(pd.DatetimeIndex(pd.to_datetime(raw['TimeValue'], errors='coerce')))
            if not len(valid):
                continue
            with runtime._dashboard_inference_lock, classifier_source(source_version):
                prediction, missing = runtime.predict(raw, unit, valid[-1], start=window[0],
                                                      aliases=head.settings.get('aliases'))
        except (DatabaseUnavailable, BatchUnsupported):
            raise
        except (OSError, ValueError, RuntimeError) as error:
            if failures is None:
                raise
            # Include the next model's confirmation window when it uses this package.
            for at in hours:
                if at < window[0] or selected[at] is None:
                    continue
                options = selected[at][2]['options']
                steps = math.ceil(float(head.settings.get('persist_hours', options.get('alarm_persist_hours', 3))))
                if at - pd.Timedelta(hours=steps - 1) <= window[-1]:
                    failures[at] = f"{folder.name}: {type(error).__name__}: {error}"[:600]
            continue
        settings = {k: v for k, v in head.settings.items() if k != 'model_dir'}
        key = digest([artifact, threshold, rule, settings])
        for at, value in prediction['score'].reindex(valid).dropna().items():
            choice = selected[at]
            threshold, rule = choice[3:5]
            risk = bool(value >= threshold)
            exceedance.at[at] = risk
            if at not in hours:
                continue
            hours_to_confirm = float(head.settings.get('persist_hours', config['options'].get('alarm_persist_hours', 3)))
            counts[at] = math.ceil(hours_to_confirm)
            results[at] = dict(
                kind='classifier', artifact=artifact, method='CatBoost', available=config['available_at'],
                settings={**settings, 'review_key': key}, probability=float(value), threshold=threshold, rule=rule,
                risk=risk, details=dict(status='ok', kind='classifier', label='Есть' if risk else 'Нет',
                    asOf=at.isoformat(), horizonHours=168, missingSensors=sorted(set(missing)),
                    modelVersion=folder.name, availableAt=config['available_at'], persistHours=hours_to_confirm),
            )
    for points in set(counts.values()):
        stable = exceedance.rolling(points, min_periods=points).sum().eq(points)
        for at, count in counts.items():
            if count == points:
                results[at]['confirmed'] = bool(stable.at[at])
    return results


def _classifier(boiler, hours, source_version, failures):
    candidates = getattr(boiler.classifier, 'heads', ())
    for head in candidates:
        declared = head.settings.get('horizon_hours')
        if not head.enabled or (declared is not None and int(declared) != 168):
            continue
        with head._lock:
            try:
                versions, _ = head._versions()
                versions = [v for v in versions if int(v[2]['options']['horizon_hours']) == 168]
                if versions:
                    return _risk_block(hours, versions, head, source_version, failures=failures)
            finally:
                head._data = head._data_key = None
    return {}


def _model_matrices(result, lm, hours, channels):
    view = lm.view['name']
    if (view, 'сглаженная') not in result.hourly or (view, 'порог') not in result.hourly:
        raise BatchUnsupported('Эта версия регрессора использует обычный почасовой расчёт')
    target = result.sensor_errors[view].reindex(columns=channels).abs()
    exp = result.expected
    if exp is not None and not exp.empty:
        fact = exp.xs('факт', axis=1, level=1).reindex_like(target)
        center = exp.xs('ожидание', axis=1, level=1).reindex_like(target)
        scale = exp.xs('разброс', axis=1, level=1).reindex_like(target)
        target = target.where(fact.notna() & center.notna() & scale.notna())
        half = scale.mul(pd.Series(lm.q, dtype=float).reindex(channels), axis=1)
    else:
        center = half = target * np.nan
    smoothed = target.rolling(f"{int(lm.cfg.get('smooth_steps', 6))}h", min_periods=1).mean().where(target.notna())
    share = result.contrib_share.get(view, target * np.nan).reindex_like(target)
    return [f.reindex(hours).to_numpy(float) for f in (smoothed, center, center - half, center + half, share)]


def _window_trends(sensors, hours, width):
    grid = pd.date_range(hours[0] - pd.Timedelta(hours=width - 1), hours[-1], freq='h')
    values = sensors.reindex(grid).select_dtypes(include='number')
    windows = np.lib.stride_tricks.sliding_window_view(values.to_numpy(float), width, axis=0)
    valid = np.isfinite(windows)
    count = valid.sum(axis=2)
    ordinal = (np.cumsum(valid, axis=2) - 1) * valid
    y = np.where(valid, windows, 0.)
    sx, sy = ordinal.sum(axis=2), y.sum(axis=2)
    divisor = count * np.square(ordinal).sum(axis=2) - sx * sx
    with np.errstate(divide='ignore', invalid='ignore'):
        slope = (count * (ordinal * y).sum(axis=2) - sx * sy) / divisor
        relative = np.where(sy != 0, slope / np.abs(sy / count) * 100, np.nan)
    trends = np.select([relative > .5, relative < -.5], ['increasing', 'decreasing'], default='stable')
    return pd.DataFrame(trends, columns=values.columns, index=grid[width-1:]).reindex(
        index=hours, columns=sensors.columns, fill_value='stable').to_numpy()


def _boiler_alert(state, ratio):
    if ratio is None or ratio <= 1:
        return []
    critical = state['modelAlarm']
    return [dict(kind='model', id='history-model', parameter='Тревога' if critical else 'Отклонение выше допустимого',
                 active=True, riskLevel='A' if critical else 'B', riskScore=ratio, category='Boiler',
                 categoryLabel='Котёл', message=state['healthTrend'], sensors=[], equipment=[],
                 recommendation='Проверить оборудование котлоагрегата.')]


def _sensor_rows(metadata, levels, evaluated, reason, values, observed, raw, trends, checks):
    deviation, center, low, high, share = values
    for j, (channel, name, category, role, usual, paused) in enumerate(metadata):
        value = _finite(deviation[j]) if evaluated else None
        level = 'N' if value is None else next((tag for cut, tag in levels if value >= cut), 'G')
        display = dict(riskLevel=level, count=int(observed[j]), role=role, trendDirection=trends[j],
                       notEvaluatedReason=None if value is not None else reason)
        if category:
            label = state_value(raw[j])
            display.update(currentLabel=label, usualState=usual,
                           unusual=usual is not None and label is not None and usual != label)
            if usual is not None or paused:
                display['usualStateSource'] = 'model' if usual is not None else None
            if channel in checks:
                display['stateCheck'] = checks[channel]
        yield (name, value, _finite(center[j]), _finite(low[j]), _finite(high[j]),
               _finite(share[j]) if value is not None else None, display)


def _clear_prepared_frames(lm):
    for runtime in (lm.model, getattr(lm.model, 'core', None)):
        if hasattr(runtime, '_prepared_cache'):
            runtime._prepared_cache = None


class HistoricalBatch:
    def __init__(self, store, cache, repair_at, state_of, model_brief, residents=None, *, repair_hours=None):
        self.store, self.cache = store, cache
        self.repair_at, self.state_of, self.model_brief = repair_at, state_of, model_brief
        self.repair_hours = repair_hours
        self.residents = residents or HistoryResidents(int(os.getenv('POSTGRES_BULK_WORKERS', '1')))

    def run(self, boiler, hours, token):
        with self.residents.using(boiler.service):
            return self._run(boiler, hours, token)

    def _run(self, boiler, hours, token):
        source = boiler.service.hourly_path
        version = file_version(source)
        repairs = (
            self.repair_hours(boiler, hours) if self.repair_hours is not None
            else {at: self.repair_at(boiler, at) for at in hours}
        )
        working = pd.DatetimeIndex([at for at in hours if not assessment_paused(repairs[at])])
        failures = {}
        try:
            with measure_stage('classifier', excluding=('postgres', 'telemetry')):
                risks = _classifier(boiler, working, version, failures) if len(working) else {}
        except (DatabaseUnavailable, BatchUnsupported):
            raise
        except (OSError, ValueError, RuntimeError) as error:
            failures = dict.fromkeys(working, f"{type(error).__name__}: {error}"[:600])
            risks = {}
        if failures:
            logging.getLogger("uvicorn.error.backfill").warning(
                "Классификатор риска %s, на повтор %d из %d ч. Первая причина — %s",
                boiler.key[-1], len(failures), len(working), next(iter(failures.values())),
            )
        service = boiler.service
        with service._lock:
            final = service.model() if len(working) else None
            catalog = {name.strip(): channel for name, channel in source.catalog.items()}
            rows = []
            for package, times in _regressor_windows(hours, repairs, service, final):
                lm = None
                if package not in ('paused', 'unavailable'):
                    try:
                        lm = service.model_for(times[0], final)
                    except HistoricalModelUnavailable:
                        pass
                if lm is not None and service.history_h is None:
                    frame, _, _ = service.history_window(None, times[-1], version)
                else:
                    warm = service.window_h if lm is None else max(
                        service.window_h, service.history_h, int(lm.cfg.get('smooth_steps', 6)), 168)
                    left = times[0] - pd.Timedelta(hours=warm - 1)
                    frame, _, _ = service.history_window(left, times[-1], version)
                rows.extend(self._rows(boiler, times, package == 'paused', lm, frame, catalog, repairs,
                                       risks, failures))
        if self.repair_hours is not None and repairs != self.repair_hours(boiler, hours):
            raise BatchChanged("Изменились заявки во время пакетного расчёта")
        # The database checks the revision and the queue claim atomically at publication.
        return save_history_block(self.store, boiler.key, source.boiler_id, token, version, rows)

    def _rows(self, boiler, hours, paused, lm, frame, catalog, repairs, risks, failures):
        service = boiler.service
        view = service.view_name
        result = None
        if lm is not None:
            if not lm.cfg.get('causal_cleaning') and lm.cfg.get('version') != '02-v4':
                raise BatchUnsupported('У модели отдельная почасовая подготовка телеметрии')
            # Anchor warm-up at the first hour. Both the preparation and native
            # predictor operate once on an ordered, causally sliced block.
            warm = max(service.history_h or 0, int(lm.cfg.get('smooth_steps', 6)), 168)
            start = frame.index[0] if service.history_h is None else hours[0] - pd.Timedelta(hours=warm - 1)
            with measure_stage('regressor', excluding=('postgres', 'telemetry')):
                numerical_budget()
                try:
                    result = lm.model.score(frame.loc[start:hours[-1]])
                finally:
                    _clear_prepared_frames(lm)
        artifact = lm.artifact_key if lm is not None else digest(['history-unscored', 'paused' if paused else 'unavailable'])
        config = lm.cfg if lm is not None else {}
        settings = dict(regressor_settings(service), review_key=digest([artifact, config, view]))
        allowed = set(lm.inputs) | lm.state_columns if lm is not None else set(catalog)
        checked = set(lm.checked) if lm is not None else set()
        conditions = set(lm.conditions) | {lm.run_col} if lm is not None else set()
        usual = dict(lm.bools) if lm is not None else {}
        channels = [c for c in frame if c in catalog and c in allowed]
        metadata = [(c, catalog[c].get('source_column', c), catalog[c]['signal_type'] == 'categorical',
                     'checked' if c in checked else 'condition' if c in conditions else 'none',
                     state_value(usual.get(c)), paused) for c in channels]
        levels = tuple(zip(reversed(service.levels), 'ABV'))
        left = hours[0] - pd.Timedelta(hours=service.window_h - 1)
        sensors = frame.loc[left:hours[-1], channels]
        observed = sensors.isna().astype('int8').rsub(1).rolling(f'{service.window_h}h', min_periods=1).sum()
        observed = observed.reindex(hours).fillna(0).to_numpy(int)
        raw = sensors.reindex(hours).to_numpy(object)
        trends = _window_trends(sensors, hours, service.window_h)
        if result is not None:
            deviation, center, low, high, share = _model_matrices(result, lm, hours, channels)
            hourly = result.hourly[view].reindex(hours)
            modes = result.mode.reindex(hours)
            brief = self.model_brief(service, lm)
        else:
            blank = np.full((len(hours), len(channels)), np.nan)
            deviation = center = low = high = share = blank
            hourly = pd.DataFrame(index=hours)
            modes = pd.Series(M_STOP if paused else 'неизвестно', index=hours)
            brief = {'title': 'Оценка регрессора недоступна', 'view': view}

        identities = {}
        valid_hours = [at for at in hours if at not in failures]
        risk_revisions = self.cache.risk_revisions(boiler, valid_hours) if not paused and valid_hours else {}
        kos = Kos(frame.reindex(hours), getattr(service, "hourly_path", None)) if use_kos(service) and not paused else None
        scores = kos.scores if kos else aakr_health(hourly.get("отношение",pd.Series(np.nan,index=hours)),service)
        health_method=method(service)
        for i, at in enumerate(hours):
            repair = repairs[at]
            mode = modes.at[at]
            hour = hourly.iloc[i]
            ratio = _finite(hour.get('отношение')) if mode in (M_RUN, M_PRESTOP) else None
            score, threshold = _finite(hour.get('сглаженная')), _finite(hour.get('порог'))
            evaluated = ratio is not None and score is not None and threshold is not None
            alarm = bool(hour.get('тревога', False)) if evaluated else None
            active = not paused and mode in (M_RUN, M_PRESTOP)
            health = int(scores.iloc[i]) if active and pd.notna(scores.iloc[i]) else None
            reason = None if evaluated else (
                'Оценка не выполняется: ' + repair['operatingStateLabel'] if paused else
                'Нет доступной исторической модели' if lm is None else
                no_estimate_reason(mode, lm, frame.loc[at], hour, result.missing))
            state = self.state_of(SimpleNamespace(mode_now=mode, lm=SimpleNamespace(cfg=config), ratio_now=ratio,
                                    not_scored_reason=reason, alarm_now=bool(alarm), health_method=health_method, kos=kos.details(i) if active and kos else None, health_now=health))
            detector = dict(kind='regressor', artifact=artifact, method=config.get('method') or config.get('title') or
                ('paused' if paused else 'unavailable'),
                available=config.get('available_at') or config.get('trained_until'), settings=settings,
                status='ok' if evaluated else 'no_estimate', reason=reason,
                score=score if evaluated else None, threshold=threshold if evaluated else None, health=health, anomaly=alarm)
            risk_error = failures.get(at)
            risk = None if risk_error else risks.get(at)
            risk_status = (risk['details'] if risk is not None else
                           unavailable(reason if paused else 'Нет оценки риска за выбранный час',
                                       'not_applicable' if paused else 'no_estimate'))
            revision = self.cache.risk_revision(boiler, at) if paused else risk_revisions.get(at)
            if risk_error:
                risk_status = unavailable(risk_error, 'error')
                revision = None
            ident = digest(repair)
            if ident not in identities:
                identities[ident] = self.cache.model_identity(boiler, at) if paused or lm is not None else None
            load_model = lm or getattr(service, '_model', None)
            sources = boiler.unit.get('loadSources')
            load = steam_load(frame, at, load_model, sources) if load_model is not None or sources else {}
            meta = dict(state=state, prefix=boiler.unit['name'], risk_status=risk_status,
                        risk_revision=revision, missing=[dict(name=c, column=c) for c in result.missing]
                        if result is not None else [], alerts=_boiler_alert(state, ratio),
                        overview=dict(model=brief, steamOutputTph=load.get('value'), steamLoadSources=load.get('sources', [])), unit={})
            checks = current_state_checks(result, at)
            entries = _sensor_rows(metadata, levels, evaluated, reason,
                                   (deviation[i], center[i], low[i], high[i], share[i]),
                                   observed[i], raw[i], trends[i], checks)
            yield dict(at=at, detector=detector, classifier=risk, dashboard_key=identities[ident],
                       meta=meta, sensors=entries, retry=risk_error)
