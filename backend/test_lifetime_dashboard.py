"""Real standalone 04 inference, per-boiler settings and instrument tags."""
import ast
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

BACKEND = Path(__file__).resolve().parent
TRAINING = next(parent / 'training' for parent in BACKEND.parents if (parent / 'training/lib').is_dir())
sys.path[:0] = [str(TRAINING), str(TRAINING / 'checks')]
from lifetime_service import LifetimeService
from lib.config import lifetime_options
from lib.risk.lifetime.dataset import LifetimeDataset, calendar_bounds
from lib.risk.lifetime.models import predictions
from lib.risk.lifetime.training import TimeToFailureTrainer
from test_lifetime import fixture


def functions(*names, **scope):
    tree = ast.parse((BACKEND / 'main.py').read_text(encoding='utf-8'))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'main_functions', 'exec'), scope)
    return scope


class TagsTests(unittest.TestCase):
    def test_instrument_tags_and_words(self):
        categorize = functions('is_state_name', 'categorize_column', re=re)['categorize_column']
        for name, category in [('К-5 F123', 'Flow'), ('F_питательная вода', 'Flow'), ('FT-12', 'Flow'), ('FIC123', 'Flow'), ('T12', 'Temperature'), ('TT.123', 'Temperature'), ('P123', 'Pressure'), ('PT-13', 'Pressure'), ('PIC123', 'Pressure'), ('Температура воды', 'Temperature'), ('Fuel', 'Other'), ('Frequency', 'Other'), ('F состояние', 'State')]:
            self.assertEqual(categorize(name), category, name)


class RefreshEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_temporary_provider_failure_keeps_a_retryable_status(self):
        from types import SimpleNamespace
        class HTTPError(Exception):
            def __init__(self, status_code, detail):
                self.status_code, self.detail = status_code, detail
        tree = ast.parse((BACKEND / 'main.py').read_text(encoding='utf-8'))
        node = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == 'refresh_token')
        node.decorator_list = []
        program = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
        class ProviderError(Exception):
            def __init__(self, status):self.status_code = status
        async def body():return {'refresh_token': 'test'}
        for status in (401, 503):
            async def refresh(token):raise ProviderError(status)
            scope = dict(HTTPException=HTTPError, get_keycloak_client=lambda:SimpleNamespace(refresh_token=refresh))
            exec(compile(ast.fix_missing_locations(program), 'refresh_endpoint', 'exec'), scope)
            with self.assertRaises(HTTPError) as caught:
                await scope['refresh_token'](SimpleNamespace(json=body))
            self.assertEqual(caught.exception.status_code, status)


class LifetimeDashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        contexts, cfg, _, original = fixture()
        cls.options = lifetime_options({**original, 'trigger': 'continuous', 'feature_sets': ['sensors']})
        cls.data = LifetimeDataset.prepare(contexts, cfg, cls.options, progress=lambda _: None)
        bounds = calendar_bounds(cls.data, cls.options)
        cls.available = bounds['validation_end']
        cls.at = cls.available + pd.Timedelta('12h')
        cls.package, _, _ = TimeToFailureTrainer(cls.options).fit(cls.data.features, cls.data.meta, cls.data.schema, contexts, cfg, bounds, 'Empirical', 'sensors', cls.root / 'version', progress=lambda _: None)
        contexts['К-1']['frame'].rename_axis('TimeValue').reset_index().to_parquet(cls.root / 'hourly.parquet')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def service(self, **settings):
        return LifetimeService(self.root, 'hourly.parquet', {'model_dir': 'version/model', 'unit': 'К-1', **settings})

    def test_real_export_matches_offline_prediction(self):
        service = self.service()
        result = service.evaluate(self.at)
        self.assertEqual(result['status'], 'ok', result)
        window = service._runtime.predict.__globals__['WindowModel']
        self.assertTrue(getattr(window.features.__globals__['clean'], '_dashboard_fast', False))
        x = self.data.features.loc[[(self.at, 'К-1')], self.package['columns']]
        expected = predictions(self.package['model'], x, self.options).iloc[0]
        if pd.isna(expected.predicted_hours):
            self.assertIsNone(result['hours'])
            self.assertIn('медианный срок', result['reason'])
        else:
            self.assertEqual(result['hours'], float(expected.predicted_hours))
        self.assertAlmostEqual(result['probability'], float(expected.probability_within_horizon))
        self.assertEqual(result['horizonHours'], 240)

    def test_unavailable_is_never_a_zero_time_or_no_risk(self):
        self.assertEqual(self.service().evaluate(self.available - pd.Timedelta('1h'))['status'], 'not_yet_available')
        self.assertEqual(self.service(unit='К-8').evaluate(self.at)['status'], 'error')
        self.assertEqual(self.service(enabled=False).evaluate(self.at)['status'], 'disabled')

    def test_non_operating_result_is_reused_without_repeating_preparation(self):
        service = self.service()
        service.evaluate(self.at)
        at = self.at + pd.Timedelta('1h')
        unavailable = pd.DataFrame([{'status': 'not_operating_or_insufficient_inputs'}], index=[at])
        with patch.object(service._runtime, 'predict', return_value=unavailable) as predict:
            first = service.evaluate(at)
            second = service.evaluate(at)
        self.assertEqual(first['status'], 'not_operating_or_insufficient_inputs')
        self.assertIs(first, second)
        self.assertEqual(predict.call_count, 1)
        self.assertTrue(service.last_performance['evaluation_cached'])

    def test_corrupted_package_is_rejected(self):
        path = self.root / 'version/model/feature_schema.csv'
        original = path.read_bytes()
        try:
            path.write_bytes(original + b'bad')
            result = self.service().evaluate(self.at)
            self.assertEqual(result['status'], 'error')
            self.assertIn('Изменён файл', result['reason'])
        finally:
            path.write_bytes(original)

    def test_each_boiler_selects_its_own_card_and_alarm_view(self):
        import json
        from fleet_config import load_fleet
        path = self.root / 'boilers.json'
        base = dict(tpp_id='t', tpp_name='ТЭЦ', data_path='hourly.parquet', model_dir='unchanged', view='mean::instant', history_days=None, window_hours=24, health_good=.5, health_zero=3, levels=[1, 2, 3])
        path.write_text(json.dumps({'defaults': base, 'boilers': [dict(ka_id='5', name='К-5', risk_display='lifetime', lifetime=dict(model_dir='version/model', unit='К-1'), alarm_view='top5::instant'), dict(ka_id='6', name='К-6')]}), encoding='utf-8')
        fleet = load_fleet(self.root, 'boilers.json', {}, {})
        self.assertEqual(fleet.boilers[0].risk_display, 'classifier')
        self.assertIsNone(fleet.boilers[0].lifetime)
        self.assertEqual(fleet.boilers[0].service.view_name, 'top5::instant')
        self.assertEqual(fleet.boilers[1].risk_display, 'classifier')
        self.assertEqual(fleet.boilers[1].service.model_root, self.root / 'unchanged')


if __name__ == '__main__':
    unittest.main()
