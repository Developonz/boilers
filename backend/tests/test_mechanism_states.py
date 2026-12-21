"""Modern exported states are displayed even with an empty legacy bools list."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from ml_service.regression.service import RegressorService
from ml_service.regression.types import M_RUN, LoadedModel


class MechanismStateTests(unittest.TestCase):
    def test_empty_bools_preserves_text_and_multiclass_numeric_states(self):
        import main
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'model'
            folder.mkdir()
            cfg = dict(run_col='load', trained_until='2025-01-01', causal_cleaning=True,
                       smooth_steps=6, startup_steps=0, title='AAKR', core='AAKR')
            (folder / 'config.json').write_text(json.dumps(cfg), encoding='utf-8')
            path = root / 'hourly.parquet'
            raw = pd.DataFrame({'TimeValue': pd.date_range('2026-01-01', periods=200, freq='h'),
                'load': 150.0, 'pressure': 5.0, 'state_text': 'Вкл',
                'state_number': [i % 3 for i in range(200)], 'unrelated_text': 'не вход модели'})
            raw.to_parquet(path, index=False)
            passed = []
            def score(frame):
                passed.append(frame.copy())
                index = frame.index
                hourly = pd.DataFrame({('mean::instant', 'отношение'): .25,
                                       ('mean::instant', 'тревога'): False}, index=index)
                expected = pd.DataFrame({('pressure', 'факт'): frame.pressure,
                    ('pressure', 'ожидание'): frame.pressure - .25,
                    ('pressure', 'разброс'): 1.0}, index=index)
                return SimpleNamespace(hourly=hourly, mode=pd.Series(M_RUN, index=index),
                    sensor_errors={'mean::instant': pd.DataFrame({'pressure': .25}, index=index)},
                    expected=expected, contrib_share={'mean::instant': pd.DataFrame({'pressure': 100.0}, index=index)},
                    alarms=pd.DataFrame(columns=['вид']), missing=[],
                    state_checks=pd.DataFrame([
                        dict(time=index[-2], state_sensor="state_text", current_sensor="current",
                             status="mismatch", alert=True),
                        dict(time=index[-1], state_sensor="state_text", current_sensor="current",
                             status="consistent", alert=False),
                    ]))
            lm = LoadedModel(folder, SimpleNamespace(score=score), SimpleNamespace(), cfg,
                dict(name='mean::instant', thr=1.0),
                dict(load='условие', pressure='проверяется', state_text='состояние механизма',
                     state_number='состояние механизма'), dict(pressure=1.0), [], ['load', 'pressure'])
            self.assertEqual(lm.state_columns, {'state_text', 'state_number'})
            service = RegressorService(root, str(path), str(folder), 'mean::instant', None, 24, .5, 3, (1, 2, 3))
            boiler = SimpleNamespace(service=service, tpp=dict(id='t', name='ТЭЦ'),
                                     unit=dict(id='1', name='К-1', description=''))
            with patch('ml_service.regression.service.load_model', return_value=lm), \
                 patch.object(main.runtime.presenter.sensors, 'equipment_of', return_value=[]):
                evaluation = service.evaluate(raw.TimeValue.iloc[-1])
                bundle = main.runtime.presenter.build_bundle(evaluation, boiler)
            self.assertEqual(evaluation.numeric, ['load', 'pressure'])
            self.assertEqual(set(evaluation.text), {'state_text', 'state_number'})
            states = {s['column']: s for s in bundle['summary']['states']}
            self.assertEqual(states['state_text']['current'], 'Вкл')
            self.assertEqual(states['state_text']['usualState'], 'Вкл')
            self.assertEqual(states['state_text']['usualStateSource'], 'history')
            self.assertEqual(states['state_text']['stateCheck'],
                             {'status': 'consistent', 'currentSensor': 'current'})
            self.assertEqual(states['state_number']['current'], '1')
            self.assertIsNone(states['state_number']['usualState'])
            self.assertFalse(states['state_number']['unusual'])
            self.assertEqual(set(states['state_number']['distribution']), {'0', '1', '2'})
            self.assertEqual(passed[0].state_number.iloc[-1], 1.0)
            self.assertEqual(passed[0].state_text.iloc[-1], 'Вкл')
            self.assertEqual(evaluation.ratio_now, .25)

    def test_typical_state_only_uses_prior_comparable_hours(self):
        from shared.telemetry.mechanism_states import historical_reference

        index = pd.date_range("2026-01-01", periods=31, freq="h")
        values = ["Нет"] * 18 + ["Скорость 1"] * 12 + ["Скорость 2"]
        modes = ["останов"] * 18 + [M_RUN] * 13
        ev = SimpleNamespace(at=index[-1], hist=pd.DataFrame({"state": values}, index=index),
                             mode=pd.Series(modes, index=index), mode_now=M_RUN)
        self.assertEqual(historical_reference(ev, "state"), "Скорость 1")
        ev.mode.iloc[-2] = "останов"
        self.assertIsNone(historical_reference(ev, "state"))

    def test_missing_current_state_does_not_borrow_a_previous_hour(self):
        import main
        evaluation = SimpleNamespace(window=pd.DataFrame({'state': ['Вкл', None]}))
        with patch.object(main.runtime.presenter.sensors, 'equipment_of', return_value=[]):
            result = main.runtime.presenter.sensors.state_parameter(evaluation, 'state', '', {})
        self.assertIsNone(result['current'])
        self.assertEqual(result['count'], 1)


if __name__ == '__main__':
    unittest.main()
