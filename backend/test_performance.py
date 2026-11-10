"""Safe reuse, file invalidation and independent boiler execution."""
import ast
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
import numpy as np

import performance


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        with performance._lock:
            performance._frames.clear()
            performance._bytes = 0

    def test_reuses_parquet_and_invalidates_changed_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'data.parquet'
            pd.DataFrame({'x': [1, 2]}).to_parquet(path)
            original = pd.read_parquet
            with patch.object(performance.pd, 'read_parquet', wraps=original) as read:
                a = performance.read_telemetry(path, ['x'])
                b = performance.read_telemetry(path, ['x'])
                self.assertIs(a, b)
                self.assertEqual(read.call_count, 1)
                pd.DataFrame({'x': [9, 10, 11]}).to_parquet(path)
                stat = path.stat()
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
                c = performance.read_telemetry(path, ['x'])
                self.assertEqual(c.x.tolist(), [9, 10, 11])
                self.assertEqual(read.call_count, 2)

    def test_cache_can_be_disabled_without_changing_results(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, TELEMETRY_CACHE_MB='0'):
            path = Path(temporary) / 'data.parquet'
            pd.DataFrame({'x': [1, 2]}).to_parquet(path)
            a = performance.read_telemetry(path)
            b = performance.read_telemetry(path)
            pd.testing.assert_frame_equal(a, b)
            self.assertEqual(performance._bytes, 0)

    def test_boilers_run_in_parallel_without_changing_order(self):
        source = ast.parse((Path(__file__).parent / 'main.py').read_text(encoding='utf-8'))
        node = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'fleet_bundles')
        barrier = threading.Barrier(2, timeout=3)
        calls = []
        def call(func, at, boiler):
            calls.append(boiler)
            barrier.wait()
            return {'id': boiler}
        scope = dict(ThreadPoolExecutor=ThreadPoolExecutor, os=os, FLEET=SimpleNamespace(boilers=[5, 6]), service_call=call, get_bundle=None, HTTPException=RuntimeError)
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'fleet_parallel', 'exec'), scope)
        with patch.dict(os.environ, DASHBOARD_WORKERS='2'):
            result = scope['fleet_bundles'](None)
        self.assertEqual([item[0] for item in result], [5, 6])
        self.assertEqual(set(calls), {5, 6})
        self.assertTrue(all(item[2] is None for item in result))

    def test_blas_budget_is_active(self):
        from threadpoolctl import threadpool_info
        performance.numerical_budget()
        expected = max(1, int(os.getenv('MODEL_BLAS_THREADS', '1')))
        for library in threadpool_info():
            if library['user_api'] == 'blas':
                self.assertEqual(library['num_threads'], expected)

    def test_fast_classifier_cleaning_preserves_frozen_masks_and_bounds(self):
        import sys
        sys.path.insert(0, str(next(parent / 'training' for parent in Path(__file__).resolve().parents if (parent / 'training/lib').is_dir())))
        from lib.preprocessing.cleaning import clean
        from window_acceleration import cleaned_inputs
        rng = np.random.default_rng(42)
        frame = pd.DataFrame(rng.normal(size=(500, 4)), columns=['a', 'b', 'c', 'd'], index=pd.date_range('2025-01-01', periods=500, freq='h'))
        frame.loc[frame.index[100:160], 'a'] = 4
        frame.loc[frame.index[20:30], 'b'] = np.nan
        frame.loc[frame.index[40], 'c'] = np.inf
        rules = {'defaults': {}, 'sensors': {'a': {'kind': 'continuous', 'mask_frozen': True}, 'b': {'min': -.5, 'max': .5}, 'c': {'kind': 'rare'}, 'd': {'kind': 'discrete'}}}
        expected, _, _ = clean(frame, list(frame), rules)
        actual, _, _ = cleaned_inputs(frame, list(frame), rules)
        pd.testing.assert_frame_equal(actual, expected)


if __name__ == '__main__':
    unittest.main()
