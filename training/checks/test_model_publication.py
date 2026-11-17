"""Learned detector state survives interruption of optional reporting and scores."""

import hashlib
import io
import json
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
from lib.inference.loader import load_detector
from lib.preprocessing.catalog import load_sources
from lib.threads import numerical_threads
from lib.training.pipeline import run
from test_all_model_thresholds import sources
from test_runtime_performance import fixture


class ModelPublicationTests(unittest.TestCase):
    def test_related_report_failure_does_not_prevent_publication(self):
        original = pd.DataFrame.to_csv

        def write(frame, path=None, *args, **kwargs):
            if (
                path is not None
                and Path(path).name == "related_inputs.csv"
                and Path(path).parent.parent.name == "experiments"
            ):
                raise OSError("optional diagnostic table")
            return original(frame, path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            cfg = fixture(temp)
            cfg.update(models=["AAKR"], feature_sets=["related"])
            with patch.object(pd.DataFrame, "to_csv", new=write):
                result = run(cfg, train_classifiers=False)
            self.assertTrue(
                result["status"].status.eq("complete").all(), result["status"].to_string()
            )
            models = pd.read_csv(Path(cfg["output"]) / "models.csv")
            self.assertEqual(load_detector(models.iloc[0].model_dir).spec["variant"], "related")

    def test_corrupt_score_cache_is_recovered_without_fitting_models(self):
        from lib.models.base import NormalModel

        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            cfg = fixture(temp)
            cfg.update(models=["AAKR"])
            first = run(cfg, train_classifiers=False)
            cache = next(Path(cfg["output"]).glob("experiments/*/scored/*/*.joblib"))
            cache.write_bytes(b"corrupt cache")
            with (
                patch.object(NormalModel, "fit_initial", side_effect=AssertionError("refit")),
                patch.object(NormalModel, "update", side_effect=AssertionError("update")),
            ):
                recovered = run(cfg, train_classifiers=False)
            self.assertTrue(recovered["status"].status.eq("complete").all())
            pd.testing.assert_frame_equal(first["summary"], recovered["summary"])

    def test_every_pooled_recipient_is_exported_before_first_prediction(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            cfg = sources(temp)
            cfg.update(models=["AAKR"], feature_sets=["conditions"], scenarios=["pooled"])
            cfg["threshold_policy"]["methods"] = ["global"]
            with patch("lib.training.pipeline.score_month", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    run(cfg, train_classifiers=False)
            rows = pd.read_csv(Path(cfg["output"]) / "models.csv")
            self.assertEqual(set(rows.unit), {"К-1", "К-2"})
            self.assertTrue(rows.status.eq("ready").all())
            for folder in rows.model_dir:
                self.assertEqual(load_detector(folder).spec["scenario"], "pooled")

    def test_interrupting_feature_importance_still_publishes_trained_model(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            cfg = fixture(temp)
            cfg.update(models=["AAKR"])
            with patch(
                "lib.reporting.importance.write_regressor_importance", side_effect=KeyboardInterrupt
            ):
                with self.assertRaises(KeyboardInterrupt):
                    run(cfg, train_classifiers=False)
            rows = pd.read_csv(Path(cfg["output"]) / "models.csv")
            self.assertEqual(len(rows), 1)
            self.assertEqual(load_detector(rows.iloc[0].model_dir).spec["method"], "AAKR")

    def test_reporting_failure_keeps_training_and_private_runtimes_work(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            cfg = fixture(temp)
            cfg.update(models=["AAKR"])
            with patch(
                "lib.reporting.importance.write_regressor_importance",
                side_effect=ValueError("optional report"),
            ):
                result = run(cfg, train_classifiers=False)
            self.assertTrue(result["status"].status.eq("complete").all())
            rows = pd.read_csv(Path(cfg["output"]) / "models.csv")
            folder = Path(rows.iloc[0].model_dir)
            first = load_detector(folder)
            # A second runtime version must coexist with already imported models.
            source = folder / "lib/constants.py"
            source.write_text(
                source.read_text(encoding="utf-8") + "\nREVISION = 2\n", encoding="utf-8"
            )
            manifest_path = folder / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["lib/constants.py"] = hashlib.sha256(source.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            second = load_detector(folder)
            self.assertIsNot(type(first), type(second))
            self.assertNotEqual(type(first.state["model"]), type(second.state["model"]))
            self.assertTrue(type(first).__module__.startswith("_boiler_runtime_"))
            contexts, _ = load_sources(cfg)
            c = contexts["К-1"]
            features = c["features"].tail(12)
            actual = c["cleaned"].loc[features.index, first.state["model"].targets]
            with numerical_threads(1):
                for a, b in zip(
                    first.state["model"].expected(features, actual),
                    second.state["model"].expected(features, actual),
                ):
                    np.testing.assert_allclose(a, b, equal_nan=True, rtol=1e-12, atol=1e-12)
            # A failed rewrite happens in staging, leaving the ready history intact.
            history = sorted(Path(rows.iloc[0].history_dir).parent.glob("*/manifest.json"))[
                0
            ].parent
            before = (history / "manifest.json").read_bytes()

            def fail_export(*args, **kwargs):
                Path(args[4]).mkdir(parents=True, exist_ok=True)
                (Path(args[4]) / "partial.txt").write_text("partial")
                raise KeyboardInterrupt

            with (
                patch("lib.artifacts.detectors.export_ready", return_value=False),
                patch("lib.artifacts.detector_bundle.export", side_effect=fail_export),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    run(cfg, train_classifiers=False)
            self.assertEqual((history / "manifest.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
