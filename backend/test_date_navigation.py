"""Date navigation works while all inference tasks are still pending."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
from fastapi.testclient import TestClient


class DateNavigationTests(unittest.TestCase):
    def test_date_range_reads_only_timestamps_without_queue_or_model(self):
        import main
        from fleet_config import Fleet
        from performance import read_telemetry
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'hourly.parquet'
            times = pd.date_range('2026-01-01', periods=200, freq='h')
            pd.DataFrame({'TimeValue': times, 'pressure': 5.0}).to_parquet(path, index=False)
            forbidden = Mock(side_effect=AssertionError('Inference or queue used for date navigation'))
            service = SimpleNamespace(hourly_path=path, model=forbidden, evaluate=forbidden)
            boiler = SimpleNamespace(key=('t', '1'), tpp=dict(id='t', name='ТЭЦ'),
                                     unit=dict(id='1', name='К-1'), service=service)
            previous = dict(main.app.dependency_overrides)
            main.app.dependency_overrides[main.require_authentication] = lambda: {'sub': 'reader'}
            try:
                with patch.object(main, 'FLEET', Fleet([boiler])), \
                     patch.object(main, 'CALCULATIONS', SimpleNamespace(begin=forbidden)), \
                     patch('performance.read_telemetry', wraps=read_telemetry) as reader:
                    client = TestClient(main.app)
                    response = client.get('/api/data-range?tpp_id=t&ka_id=1')
                    self.assertEqual(response.status_code, 200, response.text)
                    dates = response.json()['dataRange']
                    self.assertEqual(dates['start'], times[0].isoformat())
                    self.assertEqual(dates['end'], times[-1].isoformat())
                    self.assertEqual(dates['minAsOf'], times[96].isoformat())
                    self.assertEqual(reader.call_args.kwargs['columns'], ['TimeValue'])
                    forbidden.assert_not_called()
            finally:
                main.app.dependency_overrides.clear()
                main.app.dependency_overrides.update(previous)


if __name__ == '__main__':
    unittest.main()
