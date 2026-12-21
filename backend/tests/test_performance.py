"""Safe reuse, file invalidation and independent boiler execution."""

import asyncio
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from shared.profiling import numerical_budget
from shared.telemetry import access


class PerformanceTests(unittest.TestCase):
    def test_history_evicts_idle_detector_but_never_an_active_one(self):
        from ml_service.jobs.resident_models import HistoryResidents

        evicted = []
        residents = HistoryResidents(1, lambda service: evicted.append(service.name))
        a = SimpleNamespace(name='a', release_inference_memory=lambda: True)
        b = SimpleNamespace(name='b', release_inference_memory=lambda: True)
        with residents.using(a):
            with residents.using(b):
                self.assertEqual(evicted, [])
            self.assertEqual(evicted, ['b'])
        with residents.using(b):
            self.assertEqual(evicted, ['b', 'a'])

    def test_shared_condition_views_do_not_require_their_own_native_model(self):
        from ml_service.regression.acceleration import cache_counters, install_acceleration

        monitor = SimpleNamespace(heads={"pressure": SimpleNamespace(target="pressure")})
        model = SimpleNamespace(state={"model": SimpleNamespace(), "condition_monitor": monitor})
        install_acceleration(model, SimpleNamespace())
        self.assertEqual(cache_counters(model)["rows_computed"], 0)

    def setUp(self):
        with access._lock:
            access._frames.clear()
            access._bytes = 0

    def test_reuses_parquet_and_invalidates_changed_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data.parquet"
            pd.DataFrame({"x": [1, 2]}).to_parquet(path)
            original = pd.read_parquet
            with patch.object(access.pd, "read_parquet", wraps=original) as read:
                a = access.read_telemetry(path, ["x"])
                b = access.read_telemetry(path, ["x"])
                self.assertIs(a, b)
                self.assertEqual(read.call_count, 1)
                pd.DataFrame({"x": [9, 10, 11]}).to_parquet(path)
                stat = path.stat()
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
                c = access.read_telemetry(path, ["x"])
                self.assertEqual(c.x.tolist(), [9, 10, 11])
                self.assertEqual(read.call_count, 2)

    def test_hashing_a_large_package_does_not_block_another_file(self):
        import hashlib

        with tempfile.TemporaryDirectory() as temporary, ThreadPoolExecutor(max_workers=3) as pool:
            slow, fast = Path(temporary) / "slow.model", Path(temporary) / "fast.model"
            slow.write_bytes(b"slow-package")
            fast.write_bytes(b"fast-package")
            started, release = threading.Event(), threading.Event()
            original = hashlib.file_digest
            slow_reads = []

            def digest_file(file, *args):
                if Path(file.name) == slow:
                    slow_reads.append(file.name)
                    started.set()
                    self.assertTrue(release.wait(3))
                return original(file, *args)

            cache = access.FileDigests(10)
            with patch.object(hashlib, "file_digest", side_effect=digest_file):
                first = pool.submit(cache.read, slow)
                try:
                    self.assertTrue(started.wait(1))
                    duplicate = pool.submit(cache.read, slow)
                    self.assertEqual(pool.submit(cache.read, fast).result(1), hashlib.sha256(b"fast-package").hexdigest())
                finally:
                    release.set()
                self.assertEqual(first.result(1), duplicate.result(1))
                self.assertEqual(len(slow_reads), 1)

    def test_cache_can_be_disabled_without_changing_results(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict(os.environ, TELEMETRY_CACHE_MB="0"),
        ):
            path = Path(temporary) / "data.parquet"
            pd.DataFrame({"x": [1, 2]}).to_parquet(path)
            a = access.read_telemetry(path)
            b = access.read_telemetry(path)
            pd.testing.assert_frame_equal(a, b)
            self.assertEqual(access._bytes, 0)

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
            with patch.object(access.pd, "read_parquet", wraps=original) as read:
                full = access.read_telemetry(path)
                part = access.read_telemetry(path, ["y", "TimeValue"])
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
                patch.object(access.pd, "read_parquet", side_effect=read) as mocked,
                ThreadPoolExecutor(max_workers=4) as pool,
            ):
                tasks = [pool.submit(access.read_telemetry, path, ["x"]) for _ in range(4)]
                self.assertTrue(start.wait(1))
                release.set()
                frames = [task.result(2) for task in tasks]
                self.assertEqual(mocked.call_count, 1)
                self.assertTrue(all(frame is frames[0] for frame in frames))

    def test_json_metadata_reused_and_changed_file_immediately_invalidated(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            path.write_text('{"value": 1}', encoding="utf-8")
            with patch.object(access.json, "loads", wraps=access.json.loads) as parse:
                self.assertEqual(access.read_json(path)["value"], 1)
                self.assertEqual(access.read_json(path)["value"], 1)
                self.assertEqual(parse.call_count, 1)
                path.write_text('{"value": 22}', encoding="utf-8")
                self.assertEqual(access.read_json(path)["value"], 22)
                self.assertEqual(parse.call_count, 2)
                path.write_text("broken", encoding="utf-8")
                with self.assertRaises(ValueError):
                    access.read_json(path)

    def test_cached_classifier_can_be_used_during_a_cold_load(self):
        from collections import OrderedDict

        from ml_service.risk import artifacts

        started, release = threading.Event(), threading.Event()
        warm, cold = Path("warm").resolve(), Path("cold").resolve()
        package = SimpleNamespace(_dashboard_cache_bytes=1)

        def load(folder, *_):
            if folder == cold:
                started.set()
                self.assertTrue(release.wait(3))
            return package

        stamp = lambda folder: ((str(folder), 1, 1, 1),)
        with (patch.object(artifacts, "_models", OrderedDict()),
              patch.object(artifacts, "package_stamp", side_effect=stamp),
              patch.object(artifacts, "_load_export", side_effect=load),
              ThreadPoolExecutor(max_workers=2) as pool):
            self.assertIs(artifacts.load_classifier(warm), package)
            loading = pool.submit(artifacts.load_classifier, cold)
            try:
                self.assertTrue(started.wait(1))
                self.assertIs(pool.submit(artifacts.load_classifier, warm).result(1), package)
            finally:
                release.set()
            self.assertIs(loading.result(1), package)

    def test_classifier_cache_keeps_more_than_four_packages_and_detects_changed_weights(self):
        import hashlib
        import json
        import sys
        from collections import OrderedDict

        from ml_service.risk import artifacts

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
                patch.object(artifacts, "_models", OrderedDict()),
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
                first = artifacts.load_classifier(folders[0])
                for folder in folders[1:]:
                    artifacts.load_classifier(folder)
                self.assertIs(artifacts.load_classifier(folders[0]), first)
                (folders[0] / "classifier.cbm").write_bytes(b"corrupted weights")
                with self.assertRaisesRegex(ValueError, "Изменён файл"):
                    artifacts.load_classifier(folders[0])
                with patch.dict(os.environ, CLASSIFIER_MODEL_CACHE_SIZE="1"):
                    (folders[0] / "classifier.cbm").write_bytes(b"weights")
                    artifacts.load_classifier(folders[0])
                    self.assertEqual(len(artifacts._models), 1)
        finally:
            for name in set(sys.modules) - previous_modules:
                if name.startswith("_dashboard_risk_"):
                    sys.modules.pop(name, None)

    def test_row_fingerprints_match_original_for_all_cutoffs_and_replacements(self):
        from shared.telemetry.fingerprints import FrameFingerprints, frame_identity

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

        indexed = frame.set_index("TimeValue")
        with patch.object(pd.util, "hash_pandas_object", wraps=pd.util.hash_pandas_object) as hashed:
            for start, end in zip(indexed.index, indexed.index[3:]):
                self.assertEqual(fingerprints.identity(indexed, end, ("indexed",), start=start),
                                 frame_identity(indexed.loc[start:end], end))
            self.assertEqual(hashed.call_count, len(indexed) - 3 + 1)

    def test_sync_fleet_reuses_snapshot_jobs_in_configured_order(self):
        import main
        from ml_service.jobs.queue import CalculationQueue, DashboardCalculations

        calls = []
        boilers = [SimpleNamespace(key=("t", str(i)), tpp={"id": "t"}) for i in (5, 6)]
        fleet = SimpleNamespace(boilers=boilers, select=lambda: boilers[0])

        def calculate(at, boiler):
            calls.append(boiler.key)
            return {"id": boiler.key}

        calculations = DashboardCalculations(fleet, calculate, None, CalculationQueue(workers=2))
        try:
            with (patch.object(main.runtime, "fleet", fleet), patch.object(main.runtime, "calculations", calculations),
                  patch.object(main.runtime.fleet_overview, "progressive_fleet", side_effect=lambda run: [
                      run.jobs[b.key].future.result()["id"] for b in boilers
                  ])):
                result = asyncio.run(main.runtime.build_fleet_overview(None))
                asyncio.run(main.runtime.build_fleet_overview(None))
                self.assertEqual(result, [b.key for b in boilers])
                self.assertEqual(calls, [b.key for b in boilers])
        finally:
            calculations.close()

    def test_blas_budget_is_active(self):
        from threadpoolctl import threadpool_info

        numerical_budget()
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

        from shared.telemetry.causal_cleaning import cleaned_inputs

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
