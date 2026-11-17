"""Repair snapshots must not run either model, even on a cold backend."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from operating_policy import assessment_paused


class OperatingPolicyTests(unittest.TestCase):
    def test_only_authoritative_nonoperating_states_pause_inference(self):
        for mode in ('repair', 'planned_no_penalty', 'cold_reserve'):
            self.assertTrue(assessment_paused(dict(operatingState=mode, operatingStateSource='repairs')))
        for mode in ('working', 'restricted', 'testing', 'unknown'):
            self.assertFalse(assessment_paused(dict(operatingState=mode, operatingStateSource='repairs')))
        self.assertFalse(assessment_paused(dict(operatingState='repair', operatingStateSource='telemetry')))

    def test_cold_repair_keeps_raw_parameters_without_loading_or_calling_models(self):
        import main
        from k2_model import K2Service
        from monitoring import DashboardPersistence
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'model'
            model.mkdir()
            (model / 'config.json').write_text(json.dumps(dict(
                run_col='load', trained_until='2026-11-01', views=[dict(name='mean::instant')]
            )), encoding='utf-8')
            (model / 'model.py').write_text('raise AssertionError("Weights must not be loaded")', encoding='utf-8')
            pd.DataFrame({'датчик': ['load', 'pressure', 'state_number', 'state_text'],
                          'роль': ['условие', 'проверяется', 'состояние механизма', 'состояние механизма']}).to_csv(
                model / 'sensors.csv', index=False, encoding='utf-8-sig')
            raw = pd.DataFrame({'TimeValue': pd.date_range('2026-01-01', periods=200, freq='h'),
                                'load': 0.0, 'pressure': 5.0, 'state_number': 2, 'state_text': 'Откл'})
            path = root / 'hourly.parquet'
            raw.to_parquet(path, index=False)
            service = K2Service(root, str(path), str(model), 'mean::instant', None, 24, .5, 3, (1, 2, 3))
            boiler = SimpleNamespace(key=('t', '1'), tpp=dict(id='t', name='ТЭЦ'),
                unit=dict(id='1', name='К-1', description=''), service=service,
                classifier=SimpleNamespace(evaluate=lambda at: self.fail('Classifier called')))
            repair = dict(operatingState='repair', operatingStateLabel='Аварийный ремонт',
                          operatingStateSource='repairs')
            store = SimpleNamespace(enabled=False)
            with patch.object(main, 'REPAIRS', SimpleNamespace(lookup=lambda *args: repair)), \
                 patch.object(main, 'PERSISTENCE', DashboardPersistence(store)), \
                 patch.object(main, 'get_bundle', side_effect=AssertionError('Detector called')), \
                 patch('k2_model.load_model', side_effect=AssertionError('Native weights loaded')):
                payload = main.compute_dashboard_snapshot(raw.TimeValue.iloc[-1], boiler)
            self.assertTrue(payload['unit']['dataAvailable'])
            self.assertEqual(payload['overview']['operatingState'], 'repair')
            self.assertIsNone(payload['overview']['healthScore'])
            self.assertIsNone(payload['classifier']['risk'])
            self.assertEqual(payload['classifier']['status'], 'not_applicable')
            self.assertTrue(payload['parameters'])
            self.assertTrue(payload['_timelines'])
            self.assertEqual(len(payload['summary']['states']), 2)
            self.assertFalse(payload['alerts'])
            self.assertTrue(service.last_performance['inference_skipped'])


if __name__ == '__main__':
    unittest.main()
