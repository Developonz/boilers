"""Ownership, interruption and deployment contracts of the explicit training lifecycle."""

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]

from lib.artifacts.serialization import load_artifact
from lib.models import NormalModel, snapshot_model
from lib.models.calibration import fit_residual_calibration
from lib.risk.dataset import direct_dataset
from lib.risk.experiments import experiment_families
from lib.risk.export import classifier_export_ready
from lib.risk.options import direct_options
from lib.risk.training import DirectRiskClassifier
from lib.threads import numerical_threads
from lib.training.updates import update_candidate
from test_direct_risk import context
from test_target_training import sample


class ExecutionFlowTests(unittest.TestCase):
    def test_numeric_imports_do_not_load_notebook_presentation(self):
        code = """import sys
from lib.models.catboost import CatBoostModel
from lib.risk.features import SensorWindowFeatures
assert not any(n.startswith('lib.reporting') for n in sys.modules), sorted(sys.modules)
"""
        completed = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_group_training_never_silently_drops_a_missing_recipient(self):
        with self.assertRaisesRegex(ValueError, "не загружены"):
            experiment_families({"К-1": {}}, {"groups": {"test": ["К-1", "К-2"]}}, ["group"])

    def test_residual_calibration_does_not_modify_published_predictor(self):
        x, y, cfg = sample()
        with numerical_threads(1):
            model = NormalModel("CatBoost", cfg).fit_initial(x.iloc[:110], y.iloc[:110])
            before = model.floor.copy()
            expected = model.expected(x.iloc[130:], y.iloc[130:])
            fitted = fit_residual_calibration(model, x.iloc[130:], y.iloc[130:] + 100)
            np.testing.assert_array_equal(model.floor, before)
            for actual, original in zip(model.expected(x.iloc[130:], y.iloc[130:]), expected):
                pd.testing.assert_frame_equal(actual, original, check_exact=True)
            candidate = snapshot_model(model)
            fitted.apply(candidate)
            self.assertTrue(np.any(candidate.floor > before))
            np.testing.assert_array_equal(model.floor, before)

    def test_continuation_uses_one_safe_candidate_snapshot(self):
        x, y, cfg = sample()
        cfg["validate_candidate"] = False
        with numerical_threads(1):
            original = NormalModel("CatBoost", cfg).fit_initial(x.iloc[:110], y.iloc[:110])
            counts = original.counts.copy()
            with patch("lib.training.updates.snapshot_model", wraps=snapshot_model) as copy:
                updated, audit = update_candidate(
                    original, x.iloc[110:130], y.iloc[110:130], None, None
                )
            self.assertEqual(copy.call_count, 1)
            self.assertTrue(audit["accepted"])
            self.assertIsNot(updated, original)
            np.testing.assert_array_equal(original.counts, counts)
            self.assertTrue(np.all(updated.counts > counts))

    def test_interrupted_threshold_selection_resumes_weights_and_publishes_before_test(self):
        c, cfg = context(2600, failures=[500, 1200, 1900])
        options = direct_options(
            dict(
                horizon_hours=48,
                iterations=3,
                depth=2,
                threads=1,
                early_stopping_rounds=2,
                train_end=str(c["frame"].index[900]),
                validation_end=str(c["frame"].index[1700]),
            )
        )
        contexts = {"К-1": c}
        x, meta, schema, _ = direct_dataset(contexts, cfg, options)
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            folder = Path(temp)
            classifier = DirectRiskClassifier(options)
            with patch.object(classifier, "_calibrate", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    classifier.fit(x, meta, schema, folder, False, contexts, cfg)
            saved = load_artifact(folder / "classifier.joblib")
            self.assertIn("model", saved)
            self.assertNotIn("thresholds", saved)
            revision = saved["weights_revision"]

            def stop_after_publish(package, *args):
                self.assertEqual(package["weights_revision"], revision)
                deployment = package["deployment"]
                self.assertEqual(deployment["status"], "ready")
                self.assertTrue(
                    classifier_export_ready(folder / "model", deployment["export_fingerprint"])
                )
                raise KeyboardInterrupt

            with (
                patch.object(classifier, "_fit_model", side_effect=AssertionError("refit")),
                patch.object(classifier, "_evaluate", side_effect=stop_after_publish),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    classifier.fit(x, meta, schema, folder, False, contexts, cfg)


if __name__ == "__main__":
    unittest.main()
