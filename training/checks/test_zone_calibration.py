"""No fitting. Exercise the real checkpoint reader, prediction and threshold code."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]
from lib.alarms.zone_thresholds import green_scale, thresholds
from lib.artifacts.checkpoints import signatures
from lib.artifacts.training_cache import TrainingCache
from lib.config import experiments
from lib.config.detectors import experiment_config
from lib.research.zone_comparison import ZoneComparison
from lib.training.zone_calibration import calibrated_month, held_out
from test_runtime_performance import fixture


class ConstantDetector:
    def expected(self, features, actual):
        return actual * 0.0, actual * 0.0 + 1.0


class CalibrationTests(unittest.TestCase):
    def test_yellow_neutral_red_fallback_and_limits(self):
        ix = pd.date_range("2025-01-01", periods=14, freq="h")
        score = pd.Series(
            [1.0, 1.0, 1.0, 8.0, 8.0, 1.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            index=ix,
        )
        colors = pd.Series([0, 0, 0, 1, 1, 0, 2, 2, 0, 0, 0, 0, 0, 0], index=ix)
        cfg = {
            "step": "1h",
            "calibration_rows": 1,
            "alarm_budgets": [1.0],
            "persist_hours": 2,
            "merge_hours": 0,
            "max_background_fraction": 0.1,
        }
        options = {
            "green_quantile": 0.99,
            "min_green_rows": 4,
            "min_red_episodes": 1,
            "max_green_fraction": 0.01,
        }
        best = thresholds(score, colors, cfg, options, "zone_optimized")[0]["1.0"]
        self.assertEqual(
            (best["detected_red"], best["yellow_rows"], best["mean_delay_h"]), (1, 2, 1)
        )
        self.assertEqual(best["alarm_fraction"], 0)
        self.assertEqual(best["alarm_rate"], 0)
        options["min_red_episodes"] = 2
        fallback = thresholds(score, colors, cfg, options, "zone_optimized")[0]["1.0"]
        self.assertEqual(fallback["fallback"], "few_red_episodes")
        options["min_green_rows"] = 20
        self.assertIsNone(thresholds(score, colors, cfg, options, "green_only")[0])

    def test_individual_green_scale(self):
        errors = pd.DataFrame({"a": [1.0, 1.0, 8.0, 9.0], "b": [10.0] * 4})
        labels = pd.DataFrame({"a": [0, 0, 1, 2], "b": [-1, -1, -1, -1]})
        scale, _ = green_scale(
            errors,
            labels,
            pd.Series({"a": 3.0, "b": 4.0}),
            {"min_green_rows": 2, "green_quantile": 0.99},
        )
        self.assertEqual(scale.to_dict(), {"a": 1.0, "b": 4.0})

    def test_saved_weights_and_time_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = fixture(tmp)
            cfg["threshold_policy"]["methods"] = ["global"]
            cfg.update(models=["AAKR"], alarm_budgets=[1.0], alarm_budget=1.0)
            rules = {
                "К-1": {
                    "1": {
                        "original": "temperature",
                        "norm": "300",
                        "green": "≤280",
                        "yellow": "280.001…290",
                        "red": ">290",
                    }
                }
            }
            with patch("lib.research.zone_comparison.read_limits", return_value=rules):
                pair = ZoneComparison.prepare(
                    cfg,
                    workbook=cfg["sensor_file"],
                    output=Path(tmp) / "zones",
                    calibration_methods=["baseline", "green_only", "zone_optimized"],
                    min_green_rows=24,
                )
            self.assertEqual(len(pair.configs), 9)
            unit = "К-1"
            c = pair.contexts[unit]
            ix = c["frame"].index
            cutoff = ix[1400]
            spec = next(experiments(cfg))
            base = experiment_config(pair.configs["hour"], spec)
            base_token, _ = signatures(pair.contexts, cutoff, base, spec)
            limits = {
                unit: {
                    "mean::instant": {
                        "1.0": {"threshold": 3.0, "status": "calibrated", "hours": 500}
                    }
                }
            }
            state = {
                "reserved_calibration": {(t, unit) for t in ix[10:800]}
                | {(ix[-1], unit)},
                "reserved_validation": {(ix[50], unit)},
                "reserved_kernel": {(ix[52], unit)},
                "ingested": {(ix[51], unit)},
                "model": ConstantDetector(),
                "scale": pd.Series(1.0, index=c["targets"]),
                "cutoff": cutoff,
                "weights_revision": "same",
                "event_sensors": [],
                "groups": {},
                "audit": {"status": "initial"},
                "thresholds": limits,
                "frozen": {"cutoff": cutoff},
            }
            sample = held_out(c, state, base)
            self.assertFalse(sample.isin(ix[50:53]).any())
            self.assertLess(
                sample.max(), cutoff - pd.Timedelta(days=base["admission_delay_days"])
            )
            filename = f"{cutoff:%Y-%m-%d}.joblib"
            path = (
                Path(base["output"]) / "experiments" / "demo" / "checkpoints" / filename
            )
            path.parent.mkdir(parents=True)
            TrainingCache(path).save({"fingerprint": base_token, "state": state})
            for method in ("green_only", "zone_optimized"):
                alt = experiment_config(pair.configs["hour__" + method], spec)
                dest = Path(alt["output"]) / "experiments" / "demo"
                runner = SimpleNamespace(
                    cfg=alt,
                    selected=pair.contexts,
                    spec=spec,
                    name="demo",
                    dest=dest,
                    state=None,
                )
                token, key = signatures(pair.contexts, cutoff, alt, spec)
                calibrated_month(runner, cutoff, token, key)
                self.assertEqual(runner.state["weights_revision"], "same")
                self.assertEqual(
                    runner.state["thresholds"][unit]["mean::instant"]["1.0"][
                        "requested"
                    ],
                    method,
                )
                self.assertTrue((dest / "checkpoints" / filename).exists())
            self.assertEqual(
                TrainingCache(path).read().package["state"]["thresholds"], limits
            )


if __name__ == "__main__":
    unittest.main()
