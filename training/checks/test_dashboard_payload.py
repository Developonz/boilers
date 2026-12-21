"""Compact publication and independent zone episodes, without fitting."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.artifacts.bundles import read_bundle
from lib.artifacts.detector_bundle import inference_state
from lib.config import lifetime_options
from lib.inference.loader import load_lifetime
from lib.reporting.zone_periods import intervals
from lib.risk.lifetime.artifacts import ensure_export
from lib.risk.lifetime.models import EmpiricalModel


class DashboardPayloadTests(unittest.TestCase):
    def test_no_training_ledger_or_frozen_snapshot(self):
        original = {
            "audit": {
                "accepted": True,
                "calibration_by_unit": {},
                "mature_end": "2025-01-01",
            },
            "frozen": object(),
            "model": object(),
            "reference": object(),
            "reserved_kernel": {1},
            "ingested": {2},
        }
        result = inference_state(original)
        self.assertEqual(set(result), {"model", "reference", "audit"})
        self.assertIs(result["model"], original["model"])
        self.assertNotIn("calibration_by_unit", result["audit"])
        self.assertIn("calibration_by_unit", original["audit"])

    def test_independent_periods_and_gaps(self):
        ix = pd.date_range("2025-01-01", periods=8, freq="h").delete(5)
        frame = pd.DataFrame(
            {"a": [1, 1, 2, -1, 1, 1, 0], "b": [0, 2, 1, -1, 0, 1, 2]}, index=ix
        )
        result = intervals(frame, "К-1", "1h", {"a": "100 · A", "b": "101 · B"})
        yellow = result[result.zone == "yellow"]
        red = result[result.zone == "red"]
        self.assertEqual(yellow.hours.tolist(), [3, 1, 1])
        self.assertEqual(red.hours.tolist(), [2, 1])
        self.assertEqual(yellow.peak_count.tolist(), [1, 1, 2])
        self.assertEqual(yellow.iloc[0].sensors, "100 · A | 101 · B")
        self.assertEqual(red.iloc[-1].end_exclusive, ix[-1] + pd.Timedelta("1h"))
        self.assertTrue(intervals(frame * 0, "К-1", "1h", {}).empty)

    def test_lifetime_portable_curve(self):
        options = lifetime_options()
        model = EmpiricalModel(options)
        model.times = [2.0, 5.0]
        model.probabilities = [0.1, 0.3]
        package = {
            "options": options,
            "model": model,
            "schema": pd.DataFrame({"feature": ["x"]}),
            "fingerprint": "test",
            "available_at": "2025-01-01",
            "method": "Empirical",
            "units": ["К-1"],
            "feature_set": "sensors",
            "columns": ["x"],
            "categorical": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            result = ensure_export(package, Path(tmp) / "version")
            folder = Path(result["model_dir"])
            manifest = read_bundle(folder).manifest
            self.assertNotIn("lib/training/experiment.py", manifest)
            self.assertNotIn("lib/reporting/notebook.py", manifest)
            restored = load_lifetime(folder)
            values = restored.package["model"].cdf(pd.DataFrame({"x": [0]}), [0, 2, 5])
            np.testing.assert_allclose(values, [[0.0, 0.1, 0.3]])


if __name__ == "__main__":
    unittest.main()
