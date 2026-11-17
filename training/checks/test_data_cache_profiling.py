"""Prepared-data, shared recovery and observational resource contracts."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]

from lib.artifacts.training_cache import CacheIdentity, TrainingCache, semantic_code
from lib.performance import PerformanceRecorder
from lib.preprocessing.contracts import validate_prepared_unit, validate_unit_context
from lib.risk.cache import trim_direct_contexts
from lib.risk.lifetime.dataset import LifetimeDataset, calendar_bounds
from lib.risk.lifetime.models import predictions
from lib.risk.lifetime.training import TimeToFailureTrainer
from test_direct_risk import context
from test_lifetime import fixture


class DataCacheProfilingTests(unittest.TestCase):
    def test_schema_rejects_missing_fields_and_misaligned_measurements(self):
        c, _ = context(300, failures=[])
        self.assertIs(validate_prepared_unit(c), c)
        broken = dict(c, cleaned=c["cleaned"].iloc[1:])
        with self.assertRaisesRegex(ValueError, "cleaned.*индекс"):
            validate_prepared_unit(broken)
        broken = dict(c)
        broken.pop("features")
        with self.assertRaisesRegex(ValueError, "отсутствуют поля.*features"):
            validate_prepared_unit(broken)
        light = trim_direct_contexts({"К-1": c})
        self.assertIs(validate_unit_context(light["К-1"]), c)
        self.assertNotIn("features", c)
        with self.assertRaisesRegex(ValueError, "отсутствуют поля"):
            validate_prepared_unit(c)

    def test_cache_distinguishes_corruption_incompatibility_and_known_migration(self):
        with tempfile.TemporaryDirectory() as temp:
            store = TrainingCache(Path(temp) / "model.joblib")
            self.assertEqual(store.read().status, "missing")
            store.save(dict(fingerprint="old", model=123))
            self.assertEqual(store.read(identity=CacheIdentity("other")).status, "incompatible")
            restored = store.read(identity=CacheIdentity("new", ("old",)), required=("model",))
            self.assertTrue(restored.migrated)
            self.assertEqual(restored.package["fingerprint"], "old")
            store.save(dict(fingerprint="new", model=None))
            self.assertEqual(store.read(required=("model",)).status, "incomplete")
            store.path.write_bytes(b"damaged")
            self.assertEqual(store.read().status, "unreadable")

    def test_nested_stage_time_is_not_added_twice_and_memory_peak_is_propagated(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder = PerformanceRecorder(temp)
            child_recorder = PerformanceRecorder(Path(temp) / "child")
            with patch("lib.performance.resident_memory_mb", side_effect=[100, 110, 180, 175, 120]):
                with recorder.measure("parent", "training", background=False):
                    with child_recorder.measure("child", "preparation", background=False) as child:
                        child.sample()
            rows = pd.concat([pd.read_csv(recorder.path), pd.read_csv(child_recorder.path)])
            parent = rows.loc[rows.stage.eq("parent")].iloc[0]
            self.assertAlmostEqual(rows.exclusive_seconds.sum(), parent.elapsed_seconds, places=8)
            self.assertEqual(parent.peak_rss_mb, 180)
            self.assertEqual(set(rows.run_id), {recorder.run_id})
            self.assertEqual(set(rows.status), {"complete"})

    def test_resource_log_failure_never_masks_the_original_training_error(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder = PerformanceRecorder(temp)
            with patch.object(Path, "mkdir", side_effect=OSError("log is read only")):
                with self.assertRaisesRegex(ValueError, "original failure"):
                    with recorder.measure("fit", background=False):
                        raise ValueError("original failure")
            self.assertIn("read only", recorder.error)

    def test_algorithm_syntax_ignores_formatting_and_documentation_but_keeps_math(self):
        first = 'def f(x):\n    """Old docs."""\n    return x + 1\n'
        same = "def f(x):\n    # comment\n    return (x+1)\n"
        changed = same.replace("x+1", "x+2")
        self.assertEqual(semantic_code(first), semantic_code(same))
        self.assertNotEqual(semantic_code(first), semantic_code(changed))

    def test_known_lifetime_fingerprint_migrates_without_retraining(self):
        contexts, cfg, regressor, options = fixture()
        dataset = LifetimeDataset.prepare(contexts, cfg, options, regressor)
        bounds = calendar_bounds(dataset, options)
        trainer = TimeToFailureTrainer(options)
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            folder = Path(temp)
            package, *_ = trainer.fit(
                dataset.features,
                dataset.meta,
                dataset.schema,
                contexts,
                cfg,
                bounds,
                "Empirical",
                "sensors_regressor",
                folder,
                progress=lambda _: None,
            )
            batch = trainer.prepare(
                dataset.features,
                dataset.meta,
                dataset.schema,
                contexts,
                cfg,
                bounds,
                "Empirical",
                "sensors_regressor",
            )
            self.assertTrue(batch.identity.compatible)
            previous = predictions(
                package["model"], dataset.features[package["columns"]].iloc[:2], options
            )
            package["fingerprint"] = batch.identity.compatible[0]
            TrainingCache(folder / "trained.joblib").save(package)
            with patch.object(trainer, "_fit_model", side_effect=AssertionError("refit forbidden")):
                recovered, *_ = trainer.fit(
                    dataset.features,
                    dataset.meta,
                    dataset.schema,
                    contexts,
                    cfg,
                    bounds,
                    "Empirical",
                    "sensors_regressor",
                    folder,
                    progress=lambda _: None,
                )
            self.assertEqual(recovered["fingerprint"], batch.identity.fingerprint)
            self.assertEqual(recovered["available_at"], package["available_at"])
            self.assertEqual(recovered["deployment"]["status"], "ready")
            actual = predictions(
                recovered["model"], dataset.features[recovered["columns"]].iloc[:2], options
            )
            pd.testing.assert_frame_equal(actual, previous)


if __name__ == "__main__":
    unittest.main()
