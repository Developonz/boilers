"""Check paired admission and scoring without fitting a model."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]

from lib.config import experiments
from lib.events.registry import empty_registry
from lib.preprocessing.catalog import prepared_sources_valid
from lib.preprocessing.zones import classify, training_view
from lib.reporting.zones import paired_views
from lib.research.zone_comparison import ZoneComparison
from lib.training.batches import MonthDataPlanner
from test_runtime_performance import fixture


class ZoneTests(unittest.TestCase):
    def test_boundaries(self):
        rule = {
            "norm": "0",
            "green": "≤0,5 мкСм/см",
            "yellow": "0,6…1,5 мкСм/см",
            "red": ">1,5 мкСм/см",
        }
        labels, overlap, gap = classify(
            pd.Series([0.5, 0.55, 0.6, 1.5, 1.51, np.nan]), rule
        )
        self.assertEqual(labels.tolist(), [0, -1, 1, 1, 2, -1])
        self.assertEqual((overlap, gap), (0, 1))
        rule.update(
            green="125…140 кгс/см²",
            yellow="120…124 или 141…145 кгс/см²",
            red=">142 кгс/см²",
        )
        self.assertEqual(
            classify(pd.Series([142, 143, 146]), rule)[0].tolist(), [1, -1, 2]
        )
        rule.update(
            green="≤60 °С", yellow="61…80 °С", red=">80 °С (эл.дв) / >70 °С (мех.)"
        )
        self.assertEqual(
            classify(pd.Series([60, 61, 70, 71, 80, 81]), rule)[0].tolist(),
            [0, 1, 1, -1, -1, 2],
        )
        with self.assertRaisesRegex(ValueError, "requires_mode"):
            classify(pd.Series([9]), dict(rule, norm="NH4-режим"))

    def test_preparation_and_normal_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = fixture(tmp)
            cfg.update(models=["AAKR"])
            cfg["threshold_policy"]["methods"] = ["global"]
            rules = {
                "К-1": {
                    "123": {
                        "original": "temperature",
                        "norm": "280",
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
                    output=Path(tmp) / "out",
                    calibration_methods=["baseline", "green_only", "zone_optimized"],
                )
            c = pair.contexts["К-1"]
            self.assertTrue(
                prepared_sources_valid(pair.contexts, pair.configs["sensor"])
            )
            original = c["cleaned"].copy()
            sensor = c["zones"].columns[0]
            spec = next(experiments(cfg))

            def history(branch, yellow=False):
                settings = pair.configs[branch]
                policy = dict(settings["zone_policy"], exclude_yellow=yellow)
                view = c if branch == "baseline" else training_view(c, policy, "1h")
                return (
                    MonthDataPlanner(settings)
                    .normal_history({"К-1": view}, spec, "2024-03-01")
                    .targets
                )

            base, masked, hours = [history(b) for b in ("baseline", "sensor", "hour")]
            colors = (
                c["zones"][sensor]
                .reindex(base.index.get_level_values("time"))
                .to_numpy()
            )
            self.assertTrue((colors == 2).any() and (colors == 1).any())
            self.assertTrue(masked.loc[base.index[colors == 2], sensor].isna().all())
            self.assertFalse(hours.index.isin(base.index[colors == 2]).any())
            self.assertTrue(hours.index.isin(base.index[colors == 1]).any())
            self.assertFalse(
                history("hour", True).index.isin(base.index[colors == 1]).any()
            )
            pd.testing.assert_frame_equal(original, c["cleaned"])

            from lib.training.experiment import experiment_name

            def fake_results(settings, contexts, train_classifiers):
                self.assertFalse(train_classifiers)
                root = Path(settings["output"])
                name = experiment_name(spec)
                folder = root / "experiments" / name / "К-1"
                folder.mkdir(parents=True)
                pd.DataFrame(
                    [{"experiment": name, "unit": "К-1", "status": "complete"}]
                ).to_csv(root / "status.csv", index=False)
                if "calibration" in settings["zone_policy"]:
                    method = settings["zone_policy"]["calibration"]["method"]
                    pd.DataFrame(
                        [
                            {
                                "requested": method,
                                "status": method,
                                "budget": settings["alarm_budget"],
                            }
                        ]
                    ).to_csv(folder.parent / "calibration_diagnostics.csv", index=False)
                original[[sensor]].to_parquet(
                    folder / "prequential_predictions.parquet"
                )
                view = pd.DataFrame(
                    {
                        "score": 1.0,
                        "ratio": 0.5,
                        "active": False,
                        "notification": False,
                        "eligible": c["eligible"],
                    },
                    index=original.index,
                )
                view.to_parquet(
                    folder / f"mean__instant__{settings['alarm_budget']}.parquet"
                )

            with patch(
                "lib.research.zone_comparison.run", side_effect=fake_results
            ) as runner:
                tables = pair.run()
                self.assertEqual(runner.call_count, 9)
                self.assertEqual(len(tables["journal"]), 9)
                self.assertEqual(len(tables["calibration"]), 6)
                self.assertEqual(tables["journal"]["common_rows"].nunique(), 1)
                self.assertEqual(set(tables["sensors"].mae), {0.0})

                partial = pair.report(baseline_sensor_only=True)
                self.assertEqual(set(partial["journal"].branch), {"baseline", "sensor"})
                self.assertTrue((pair.output / "baseline_sensor/comparison_journal.csv").exists())
                self.assertEqual(len(pd.read_csv(pair.output / "comparison_journal.csv")), 9)
                c["zones"].loc[:, sensor] = 2
                self.assertEqual(pair.summary().hour_remaining.iloc[0], 0)
                self.assertEqual(pair.blocking_sensors().red_pct.iloc[0], 100.0)
                with self.assertRaisesRegex(ValueError, "hour"):
                    pair.run()
                self.assertEqual(runner.call_count, 9)
                self.assertEqual((pair.output / "comparison.id").read_text(), pair.identity)

    def test_deep_windows_export(self):
        from lib.artifacts.publication import publish_export

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            while len(str(parent)) < 196:
                parent /= "К-5__aakr"
            staging = parent / "model_history" / ".export-12345678"
            staging.mkdir(parents=True)
            (staging / "condition_monitor.json").write_text("new")
            history = staging.parent / "2025-03"
            publish_export(staging, history, consume_source=True)
            current = parent / "model"
            current.mkdir()
            (current / "old").write_text("previous")
            publish_export(history, current)
            self.assertEqual((current / "condition_monitor.json").read_text(), "new")
            self.assertFalse((current / "old").exists())
            self.assertEqual(set(parent.iterdir()), {history.parent, current})

    def test_common_hours(self):
        from lib.config import load

        ix = pd.date_range("2025-03-01", periods=8, freq="h")
        context = {
            "frame": pd.DataFrame(index=ix),
            "eligible": pd.Series(True, index=ix),
            "zones": pd.DataFrame({"a": [0, 0, 1, 1, 2, 2, 0, 2]}, index=ix),
            "events": empty_registry(),
        }
        frames = {
            k: pd.DataFrame(
                {
                    "score": 1.0,
                    "ratio": 1.0,
                    "eligible": True,
                    "active": False,
                    "notification": False,
                },
                index=ix,
            )
            for k in ("baseline", "sensor", "hour")
        }
        frames["hour"].loc[ix[1], "score"] = np.nan
        frames["sensor"].loc[ix[5], "active"] = True
        frames["baseline"].loc[ix[7], "ratio"] = np.nan
        results = list(paired_views(frames, context, load()))
        self.assertEqual([s["common_rows"] for s, _ in results], [6, 6, 6])
        red = results[1][1][-1]
        self.assertEqual(
            (red["episodes"], red["observed"], red["detected"], red["median_delay_h"]),
            (2, 1, 1, 1.0),
        )


if __name__ == "__main__":
    unittest.main()
