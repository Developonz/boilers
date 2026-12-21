"""Offline inference of notebook 04 bundles with causal version selection."""
import hashlib
import importlib.util
import json
import threading
import time
from pathlib import Path

import pandas as pd

from shared.profiling import numerical_budget
from shared.model_packages.runtime import bootstrap, package_path
from shared.telemetry.access import read_telemetry
from shared.telemetry.causal_cleaning import install_window_acceleration


class LifetimeService:
    def __init__(self, base_dir, data_path, settings):
        if not isinstance(settings, dict):
            raise ValueError('lifetime должен быть объектом настроек')
        if not isinstance(settings.get('enabled', True), bool):
            raise ValueError('lifetime.enabled: true или false')
        self.base = Path(base_dir)
        self.path = self.resolve(data_path)
        self.settings = dict(settings)
        self.root = self.resolve(settings.get('model_dir') or '__lifetime_not_configured__')
        self._lock = threading.RLock()
        self._runtime = None
        self._runtime_key = None
        self._cache_key = None
        self._cache = None
        self.last_performance = {}

    def _remember(self, key, result):
        self._cache_key, self._cache = key, result
        return result

    def resolve(self, value):
        path = Path(value)
        return path if path.is_absolute() else self.base / path

    def _versions(self):
        if (self.root / 'index.json').exists():
            rows = json.loads((self.root / 'index.json').read_text(encoding='utf-8'))
            folders = [package_path(self.root, row['folder']) for row in rows]
        elif (self.root / 'config.json').exists():
            folders = [self.root]
        else:
            folders = sorted(self.root.glob('*/model'))
        if not folders:
            raise ValueError('Не найден полный экспорт времени до аварии: ' + str(self.root))
        versions = []
        identity = None
        for folder in folders:
            config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
            if config.get('version') != 'time-to-failure-1':
                raise ValueError('Нужен полный пакет модели из 04')
            signature = (config.get('method'), config.get('feature_set'), config.get('horizon_hours'), tuple(sorted(config['units'])), config.get('source_id'))
            if identity is not None and signature != identity:
                raise ValueError('В lifetime.model_dir смешаны разные модели, источники, горизонты или группы котлов; укажите каталог versions одного эксперимента')
            identity = signature
            versions.append((pd.Timestamp(config['available_at']), folder, config))
        return sorted(versions, key=lambda v: v[0])

    def _load(self, folder):
        manifest_path = folder / 'manifest.json'
        key = (str(folder), hashlib.sha256(manifest_path.read_bytes()).hexdigest())
        if key != self._runtime_key:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            required = {'model.py', 'state.joblib', 'config.json', 'lib/artifacts/bundles.py', 'lib/risk/lifetime/portable.py'}
            if not required.issubset(manifest):
                raise ValueError('Неполный пакет времени до аварии')
            if (folder / 'runtime_ref.json').exists():
                try:
                    bootstrap(folder).read_bundle(folder)
                except ValueError as error:
                    raise ValueError('Изменён файл или повреждён пакет времени до аварии: ' + str(error)) from error
            else:
                for name, checksum in manifest.items():
                    if hashlib.sha256(package_path(folder, name).read_bytes()).hexdigest() != checksum:
                        raise ValueError('Изменён файл пакета времени до аварии: ' + name)
            spec = importlib.util.spec_from_file_location('_dashboard_lifetime_' + key[1][:16], folder / 'model.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._runtime = module.load(folder)
            self.last_performance['fast_inputs'] = install_window_acceleration(self._runtime)
            self._runtime_key = key
        return self._runtime

    def evaluate(self, at=None):
        with self._lock:
            started = time.perf_counter()
            self.last_performance['evaluation_cached'] = False
            try:
                if not self.settings.get('enabled', True):
                    return dict(status='disabled', reason='Модель времени до аварии отключена')
                if at is None:
                    at = pd.to_datetime(read_telemetry(self.path, columns=['TimeValue']).TimeValue, errors='coerce').max()
                at = pd.Timestamp(at).floor('h')
                if pd.isna(at):
                    raise ValueError('Нет корректного времени телеметрии')
                versions = [v for v in self._versions() if v[0] <= at]
                if not versions:
                    return dict(status='not_yet_available', reason='На выбранную дату модель срока ещё не доступна')
                _, folder, config = versions[-1]
                unit = self.settings.get('unit')
                if not unit and len(config['units']) == 1:
                    unit = config['units'][0]
                if unit not in config['units']:
                    raise ValueError('Укажите lifetime.unit из списка: ' + ', '.join(config['units']))
                files = [self.path, folder / 'manifest.json']
                for field in ('regressor_scores_path', 'regressor_errors_path'):
                    if self.settings.get(field):
                        files.append(self.resolve(self.settings[field]))
                key = (str(at), str(folder), tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files))
                if key == self._cache_key:
                    self.last_performance['evaluation_cached'] = True
                    return self._cache
                runtime = self._load(folder)
                numerical_budget()
                package = runtime.package
                frozen = package['deployment_preparation']['units'][unit]
                aliases = {**frozen.get('aliases', {}), **self.settings.get('aliases', {})}
                import pyarrow.parquet as pq
                names = pq.read_schema(self.path).names
                columns = [c for c in names if c == 'TimeValue' or aliases.get(str(c).strip(), str(c).strip()) in frozen['roles']]
                raw = read_telemetry(self.path, columns=columns)
                kwargs = dict(aliases=self.settings.get('aliases'))
                if config.get('required_regressor'):
                    if not self.settings.get('regressor_scores_path'):
                        raise ValueError('Для этой модели нужны regressor_scores_path и история того же регрессора из 02; для работы без неё выберите sensors + continuous')
                    scores = read_telemetry(self.resolve(self.settings['regressor_scores_path'])).copy(deep=False)
                    if 'TimeValue' in scores:
                        scores = scores.set_index('TimeValue')
                    scores.index = pd.to_datetime(scores.index)
                    kwargs['regressor_scores'] = scores.loc[:at]
                    if self.settings.get('regressor_source'):
                        kwargs['regressor_source'] = self.settings['regressor_source']
                    if self.settings.get('regressor_errors_path'):
                        errors = read_telemetry(self.resolve(self.settings['regressor_errors_path'])).copy(deep=False)
                        if 'TimeValue' in errors:
                            errors = errors.set_index('TimeValue')
                        errors.index = pd.to_datetime(errors.index)
                        kwargs['regressor_errors'] = errors.loc[:at]
                output = runtime.predict(raw, unit, at, **kwargs)
                row = output.iloc[-1]
                if row['status'] != 'predicted':
                    return self._remember(key, dict(status=str(row['status']), reason='Нет пригодных измерений или котёл вне режима оценки', asOf=at.isoformat()))
                number = lambda name: float(row[name]) if name in row and pd.notna(row[name]) else None
                hours = number('predicted_hours')
                result = dict(status='ok', hours=hours, days=hours / 24 if hours is not None else None,
                              lowerHours=number('lower_hours'), upperHours=number('upper_hours'),
                              probability=number('probability_within_horizon'), horizonHours=config['horizon_hours'],
                              timeStatus=row.get('time_status'), reason=None if hours is not None else 'Вероятность аварии внутри горизонта меньше 50%; медианный срок не определён',
                              asOf=at.isoformat(), availableAt=config['available_at'], unit=unit, featureSet=config['feature_set'])
                return self._remember(key, result)
            except Exception as exc:
                return dict(status='error', hours=None, reason=str(exc))
            finally:
                elapsed = time.perf_counter() - started
                self.last_performance['total_seconds'] = elapsed
                if not self.last_performance['evaluation_cached']:
                    self.last_performance['last_uncached_seconds'] = elapsed
