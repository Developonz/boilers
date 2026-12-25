"""Independent data/model services for the configured boilers."""
import logging
import math
from dataclasses import dataclass
from pathlib import Path

from ml_service.regression.service import RegressorService
from ml_service.regression.kos import target
from ml_service.regression.types import DataUnavailable
from ml_service.risk.classifier import ClassifierHeads
from shared.storage.fleet_import import read_fleet_json
from shared.telemetry.postgres_source import PostgresTelemetry


@dataclass
class Boiler:
    tpp: dict
    unit: dict
    service: RegressorService
    classifier: object = None
    catalog: dict | None = None

    @property
    def key(self):
        return self.tpp['id'], self.unit['id']


class Fleet:
    def __init__(self, boilers):
        self.boilers = list(boilers)
        if not self.boilers:
            raise ValueError('В конфигурации нет включённых котлов.')
        keys = [b.key for b in self.boilers]
        if len(keys) != len(set(keys)):
            raise ValueError('Пара ТЭЦ / котёл повторяется в конфигурации.')

    def select(self, tpp_id=None, ka_id=None):
        found = [b for b in self.boilers if (not tpp_id or b.tpp['id'] == tpp_id)
                 and (not ka_id or b.unit['id'] == ka_id)]
        if not found:
            raise DataUnavailable('Для выбранной ТЭЦ и котла нет настройки данных и модели.')
        if ka_id and not tpp_id and len(found) > 1:
            raise DataUnavailable('Этот номер котла есть на нескольких ТЭЦ: укажите ТЭЦ.')
        return found[0]

    def stations(self):
        result = {}
        for b in self.boilers:
            station = result.setdefault(b.tpp['id'], dict(b.tpp, ka_count=0))
            station['ka_count'] += 1
        return list(result.values())


def load_fleet(base_dir, configured, fallback, service_defaults, *, store=None):
    """Paths in JSON are absolute or relative to the dashboard folder, like .env."""
    path = Path(configured) if configured else base_dir / 'data' / 'boilers.json'
    if not path.is_absolute():
        path = base_dir / path
    database_catalog = store is not None and store.enabled and store.settings.catalog_required
    if database_catalog:
        rows, defaults = [
            {**row["options"], **{key: value for key, value in row.items() if key != "options"},
             "data_path": "__postgresql__"}
            for row in store.catalog_fleet()
        ], {"view": "mean::instant"}
    elif not path.exists():
        if configured:
            raise ValueError(f'Не найден FLEET_CONFIG: {path}')
        rows, defaults = [fallback], {}
    else:
        rows, defaults = read_fleet_json(path)
    boilers = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Каждый котёл должен быть объектом JSON.')
        if row.get('enabled', True) is False:
            continue
        cfg = {**service_defaults, **defaults, **row}
        load_sources = cfg.get('load_sources')
        if load_sources is not None and (
            not isinstance(load_sources, list) or not load_sources
            or not all(isinstance(value, str) and value.strip() for value in load_sources)
            or len(set(load_sources)) != len(load_sources)
        ):
            raise ValueError('load_sources: непустой список уникальных названий датчиков нагрузки')
        for name in ('tpp_id', 'ka_id', 'name', 'data_path', 'model_dir'):
            if not isinstance(cfg.get(name), str) or not cfg[name].strip():
                raise ValueError(f'Для котла обязательно поле {name}.')
        history = cfg.get('history_days')
        if history is not None and (not isinstance(history, int) or isinstance(history, bool) or history < 4):
            raise ValueError('history_days: null (вся история) или целое число не меньше 4.')
        window = cfg['window_hours']
        if not isinstance(window, int) or isinstance(window, bool) or window < 1:
            raise ValueError('window_hours должен быть положительным целым числом.')
        if cfg.get('risk_display') == 'lifetime':
            logging.getLogger(__name__).warning('%s: время до аварии отключено; используется классификатор', cfg['name'])
        accuracy = cfg.get('model_accuracy')
        if accuracy is not None and (isinstance(accuracy, bool) or not isinstance(accuracy, (float, int)) or not math.isfinite(accuracy) or not 0 <= accuracy <= 1):
            raise ValueError('model_accuracy: null или число от 0 до 1')
        metric = cfg.get('model_accuracy_metric', 'precision')
        if not isinstance(metric, str) or not metric.strip() or len(metric) > 40:
            raise ValueError('model_accuracy_metric: непустое название метрики, до 40 символов')
        service = RegressorService(base_dir, cfg['data_path'], cfg['model_dir'], cfg.get('alarm_view') or cfg.get('view', 'mean::instant'), history,
                            window, cfg['health_good'], cfg['health_zero'], cfg['levels'],
                            months_dir=cfg.get('history_dir', ''), model_unit=cfg.get('model_unit', ''))
        service.use_kos = target(cfg["tpp_id"],cfg["name"])
        classifier = (ClassifierHeads(base_dir, cfg['data_path'], {**cfg['classifier'], 'primary_horizon': 168})
                      if cfg.get('classifier') else None)
        catalog = None
        if database_catalog:
            channels = store.catalog_channels(cfg["registry_id"])
            service.telemetry_source = PostgresTelemetry(store, cfg["registry_id"], channels)
            catalog = {name.strip(): channel for name, channel in channels.items()}
            for head in getattr(classifier, "heads", []):
                head.path = service.telemetry_source
        boilers.append(Boiler(
            dict(id=cfg['tpp_id'], name=cfg.get('tpp_name', cfg['tpp_id'])),
            dict(id=cfg['ka_id'], name=cfg['name'], description=cfg.get('description', ''),
                 repairStation=cfg.get('repair_station'),repairUnit=cfg.get('repair_unit'),
                 loadSources=load_sources,
                 modelAccuracy=accuracy,modelAccuracyMetric=metric.strip()),
            service, classifier, catalog))
    names = {}
    for b in boilers:
        if b.tpp['id'] in names and names[b.tpp['id']] != b.tpp['name']:
            raise ValueError('У одной ТЭЦ указаны разные названия.')
        names[b.tpp['id']] = b.tpp['name']
    return Fleet(boilers)
