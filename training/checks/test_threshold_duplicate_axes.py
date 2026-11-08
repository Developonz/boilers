"""Threshold diagnostics must not reindex a non-unique score series by label."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lib.alarms.scoring import calibrate_threshold
from lib.alarms.thresholds import _fit_threshold_view, fit_thresholds
from lib.config import load


class DuplicateThresholdTests(unittest.TestCase):
    def sample(self):
        ix = pd.date_range("2026-01-01", periods=6, freq="h")
        score = pd.Series(np.arange(1.0, 9.0), index=ix[[0, 1, 1, 2, 3, 3, 4, 5]])
        data = pd.DataFrame(dict(score=score, smoothed=score, coverage=1.0))
        x = pd.DataFrame({"load": [100.0, 110.0, 120.0, 180.0, 190.0, 200.0]}, index=ix)
        cfg = load(
            overrides={"calibration_rows": 1, "threshold_policy": {"methods": ["global", "regime"]}}
        )
        return cfg, data, pd.Series("fit", index=data.index), x

    def test_profiles_preserve_duplicate_rows_without_label_reindex(self):
        cfg, data, parts, x = self.sample()
        flat, packs = _fit_threshold_view(
            "mean::instant", data, {"load": "load"}, cfg, parts, x, []
        )
        profile = packs["mean::instant"]["_profile"]
        self.assertEqual(sum(p["rows"] for p in profile), len(data))
        self.assertAlmostEqual(
            sum(p["score_mean"] * p["rows"] for p in profile), data.smoothed.sum()
        )
        self.assertTrue(np.isfinite(flat["mean::instant"]["1.0"]["threshold"]))

    def test_missing_context_does_not_reindex_duplicate_targets(self):
        cfg, data, parts, x = self.sample()
        x.iloc[1, 0] = np.nan
        flat, packs = _fit_threshold_view(
            "mean::instant", data, {"load": "load"}, cfg, parts, x, []
        )
        self.assertTrue(np.isfinite(flat["mean::instant"]["1.0"]["threshold"]))

    def test_global_needs_neither_context_nor_profiles_or_parts(self):
        cfg, data, _, _ = self.sample()
        cfg["threshold_policy"]["methods"] = ["global"]
        expected = calibrate_threshold(data.smoothed, cfg, 1.0)
        with patch(
            "lib.alarms.thresholds.context_features",
            side_effect=AssertionError("unused context"),
        ):
            flat, packs = fit_thresholds(
                {"mean::instant": data, "top5::instant": data.copy()}, None, cfg, None
            )
        self.assertEqual(packs, {})
        self.assertEqual(flat["mean::instant"]["1.0"], expected)
        self.assertEqual(flat["top5::instant"]["1.0"], expected)


if __name__ == "__main__":
    unittest.main()
