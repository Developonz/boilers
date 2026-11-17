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
            path = Path(temporary) / "data.parquet"
            pd.DataFrame({"x": [1, 2]}).to_parquet(path)
            original = pd.read_parquet
            with patch.object(performance.pd, "read_parquet", wraps=original) as read:
                a = performance.read_telemetry(path, ["x"])
                b = performance.read_telemetry(path, ["x"])
                self.assertIs(a, b)
                self.assertEqual(read.call_count, 1)
                pd.DataFrame({"x": [9, 10, 11]}).to_parquet(path)
                stat = path.stat()
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
                c = performance.read_telemetry(path, ["x"])
                self.assertEqual(c.x.tolist(), [9, 10, 11])
                self.assertEqual(read.call_count, 2)

    def test_cache_can_be_disabled_without_changing_results(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict(os.environ, TELEMETRY_CACHE_MB="0"),
        ):
            path = Path(temporary) / "data.parquet"
            pd.DataFrame({"x": [1, 2]}).to_parquet(path)
            a = performance.read_telemetry(path)
            b = performance.read_telemetry(path)
            pd.testing.assert_frame_equal(a, b)
            self.assertEqual(performance._bytes, 0)

    def test_classifier_projection_reuses_regressor_read_without_sharing_mutable_copy(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data.parquet"
            pd.DataFrame(
                {
                    "TimeValue": pd.date_range("2026-01-01", periods=3, freq="h"),
                    "x": [1.0, 2.0, 3.0],
                    "y": [4.0, 5.0, 6.0],
                }
            ).to_parquet(path)
            original = pd.read_parquet
            with patch.object(performance.pd, "read_parquet", wraps=original) as read:
                full = performance.read_telemetry(path)
                part = performance.read_telemetry(path, ["y", "TimeValue"])
                pd.testing.assert_frame_equal(part, full[["y", "TimeValue"]])
                self.assertEqual(read.call_count, 1)
                part.loc[0, "y"] = 100
                self.assertEqual(full.loc[0, "y"], 4)

    def test_concurrent_same_projection_is_read_once(self):
        from concurrent.futures import ThreadPoolExecutor

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data.parquet"
            pd.DataFrame({"x": [1, 2]}).to_parquet(path)
            start, release = threading.Event(), threading.Event()
            original = pd.read_parquet

            def read(*args, **kwargs):
                start.set()
                self.assertTrue(release.wait(3))
                return original(*args, **kwargs)

            with (
                patch.object(performance.pd, "read_parquet", side_effect=read) as mocked,
                ThreadPoolExecutor(max_workers=4) as pool,
            ):
                tasks = [pool.submit(performance.read_telemetry, path, ["x"]) for _ in range(4)]
                self.assertTrue(start.wait(1))
                release.set()
                frames = [task.result(2) for task in tasks]
                self.assertEqual(mocked.call_count, 1)
                self.assertTrue(all(frame is frames[0] for frame in frames))

    def test_json_metadata_reused_and_changed_file_immediately_invalidated(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            path.write_text('{"value": 1}', encoding="utf-8")
            with patch.object(performance.json, "loads", wraps=performance.json.loads) as parse:
                self.assertEqual(performance.read_json(path)["value"], 1)
                self.assertEqual(performance.read_json(path)["value"], 1)
                self.assertEqual(parse.call_count, 1)
                path.write_text('{"value": 22}', encoding="utf-8")
                self.assertEqual(performance.read_json(path)["value"], 22)
                self.assertEqual(parse.call_count, 2)
                path.write_text("broken", encoding="utf-8")
                with self.assertRaises(ValueError):
                    performance.read_json(path)

    def test_classifier_cache_keeps_more_than_four_packages_and_detects_changed_weights(self):
        from collections import OrderedDict
        import hashlib, json, sys
        import classifier_service

        runtime_source = """import json
class Model:
    def __init__(self, folder):
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    def predict(self, *args, **kwargs):
        return None
"""
        required = {
            "runtime/__init__.py": runtime_source,
            "classifier.cbm": "weights",
            "config.json": json.dumps({"options": {"threads": 8}}),
            **{
                f"runtime/{name}.py": ""
                for name in [
                    "inference",
                    "feature_functions",
                    "preparation",
                    "regime_evidence",
                    "input_grid",
                ]
            },
        }
        previous_modules = set(sys.modules)
        try:
            with (
                tempfile.TemporaryDirectory() as temporary,
                patch.object(classifier_service, "_models", OrderedDict()),
                patch.dict(
                    os.environ, CLASSIFIER_MODEL_CACHE_SIZE="16", CLASSIFIER_MODEL_CACHE_MB="128"
                ),
            ):
                folders = []
                for i in range(6):
                    folder = Path(temporary) / str(i)
                    manifest = {}
                    for name, text in required.items():
                        file = folder / name
                        file.parent.mkdir(parents=True, exist_ok=True)
                        file.write_text(text, encoding="utf-8")
                        manifest[name] = hashlib.sha256(file.read_bytes()).hexdigest()
                    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                    folders.append(folder)
                first = classifier_service._load(folders[0])
                for folder in folders[1:]:
                    classifier_service._load(folder)
                self.assertIs(classifier_service._load(folders[0]), first)
                (folders[0] / "classifier.cbm").write_bytes(b"corrupted weights")
                with self.assertRaisesRegex(ValueError, "Изменён файл"):
                    classifier_service._load(folders[0])
                with patch.dict(os.environ, CLASSIFIER_MODEL_CACHE_SIZE="1"):
                    (folders[0] / "classifier.cbm").write_bytes(b"weights")
                    classifier_service._load(folders[0])
                    self.assertEqual(len(classifier_service._models), 1)
        finally:
            for name in set(sys.modules) - previous_modules:
                if name.startswith("_dashboard_risk_"):
                    sys.modules.pop(name, None)

    def test_row_fingerprints_match_original_for_all_cutoffs_and_replacements(self):
        from monitoring import frame_identity, FrameFingerprints

        frame = pd.DataFrame(
            {
                "TimeValue": pd.date_range("2026-01-01", periods=12, freq="h"),
                "x": [0.0, 1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
                "state": [
                    "on",
                    "on",
                    None,
                    "off",
                    "on",
                    "on",
                    "off",
                    "off",
                    "on",
                    "on",
                    "on",
                    "on",
                ],
            }
        )
        fingerprints = FrameFingerprints()
        with patch.object(
            pd.util, "hash_pandas_object", wraps=pd.util.hash_pandas_object
        ) as hashed:
            for cutoff in frame.TimeValue:
                expected = frame_identity(frame, cutoff, "TimeValue")
                self.assertEqual(
                    fingerprints.identity(frame, cutoff, ("v1",), "TimeValue"), expected
                )
            self.assertEqual(hashed.call_count, len(frame) + 1)
        shuffled = frame.iloc[[4, 3, 3, 2, 1, 0, 6, 5, 7, 8, 9, 10, 11]]
        for cutoff in frame.TimeValue:
            self.assertEqual(
                fingerprints.identity(shuffled, cutoff, ("v2",), "TimeValue"),
                frame_identity(shuffled, cutoff, "TimeValue"),
            )
        changed = frame.copy()
        changed.loc[1, "x"] = 100
        cutoff = frame.TimeValue.iloc[5]
        self.assertNotEqual(
            fingerprints.identity(frame, cutoff, ("v1",), "TimeValue"),
            fingerprints.identity(changed, cutoff, ("v3",), "TimeValue"),
        )

    def test_sync_fleet_reuses_snapshot_jobs_in_configured_order(self):
        source = ast.parse((Path(__file__).parent / "main.py").read_text(encoding="utf-8"))
        node = next(
            n
            for n in source.body
            if isinstance(n, ast.FunctionDef) and n.name == "build_fleet_overview"
        )
        from calculation_queue import CalculationQueue, DashboardCalculations

        calls = []
        boilers = [SimpleNamespace(key=("t", str(i)), tpp={"id": "t"}) for i in (5, 6)]
        fleet = SimpleNamespace(boilers=boilers, select=lambda: boilers[0])

        def calculate(at, boiler):
            calls.append(boiler.key)
            return {"id": boiler.key}

        calculations = DashboardCalculations(fleet, calculate, None, CalculationQueue(workers=2))
        scope = dict(
            FLEET=fleet,
            CALCULATIONS=calculations,
            progressive_fleet=lambda run: [
                (b, run.jobs[b.key].future.result(), None) for b in boilers
            ],
        )
        exec(compile(ast.Module(body=[node], type_ignores=[]), "fleet_parallel", "exec"), scope)
        try:
            result = scope["build_fleet_overview"](None)
            scope["build_fleet_overview"](None)
            self.assertEqual([item[0].key for item in result], [b.key for b in boilers])
            self.assertEqual(calls, [b.key for b in boilers])
        finally:
            calculations.close()

    def test_blas_budget_is_active(self):
        from threadpoolctl import threadpool_info

        performance.numerical_budget()
        expected = max(1, int(os.getenv("MODEL_BLAS_THREADS", "1")))
        for library in threadpool_info():
            if library["user_api"] == "blas":
                self.assertEqual(library["num_threads"], expected)

    def test_fast_classifier_cleaning_preserves_frozen_masks_and_bounds(self):
        import sys

        sys.path.insert(
            0,
            str(
                next(
                    parent / "training"
                    for parent in Path(__file__).resolve().parents
                    if (parent / "training/lib").is_dir()
                )
            ),
        )
        from lib.preprocessing.cleaning import clean
        from window_acceleration import cleaned_inputs

        rng = np.random.default_rng(42)
        frame = pd.DataFrame(
            rng.normal(size=(500, 4)),
            columns=["a", "b", "c", "d"],
            index=pd.date_range("2025-01-01", periods=500, freq="h"),
        )
        frame.loc[frame.index[100:160], "a"] = 4
        frame.loc[frame.index[20:30], "b"] = np.nan
        frame.loc[frame.index[40], "c"] = np.inf
        rules = {
            "defaults": {},
            "sensors": {
                "a": {"kind": "continuous", "mask_frozen": True},
                "b": {"min": -0.5, "max": 0.5},
                "c": {"kind": "rare"},
                "d": {"kind": "discrete"},
            },
        }
        expected, _, _ = clean(frame, list(frame), rules)
        actual, _, _ = cleaned_inputs(frame, list(frame), rules)
        pd.testing.assert_frame_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
