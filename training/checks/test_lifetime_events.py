"""Independent-event errors, chronological replay, and portable rolling exports."""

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

from lib.config import lifetime_options
from lib.inference.loader import load_lifetime
from lib.reporting.lifetime import render_lifetime
from lib.risk.lifetime.dataset import LifetimeDataset, targets, temporal_split
from lib.risk.lifetime.evaluation import event_tables, plan_folds
from lib.risk.lifetime.training import TimeToFailureSuite, TimeToFailureTrainer
from test_lifetime import fixture


class EventErrorsTests(unittest.TestCase):
    def test_macro_mae_does_not_give_long_episode_more_weight(self):
        index = pd.MultiIndex.from_product(
            [pd.date_range("2025-01-01", periods=11, freq="6h"), ["К-1"]],
            names=["time", "unit"],
        )
        p = pd.DataFrame(
            dict(
                event_id=["a"] * 10 + ["b"],
                outcome=1,
                duration_hours=24.0,
                predicted_hours=[25.0] * 10 + [33.0],
                conditional_hours=26.0,
            ),
            index=index,
        )
        ledger = pd.DataFrame(
            [
                dict(
                    unit="К-1",
                    event_id=e,
                    event_time=pd.Timestamp("2025-02-01"),
                    physical_stop=True,
                )
                for e in ("a", "b", "missing")
            ]
        )
        events, examples, summary = event_tables(p, ledger, p, lifetime_options())
        result = summary.loc[summary.unit.eq("К-1")].iloc[0]
        self.assertEqual(result.mae_hours, 5.0)
        self.assertEqual(result.test_events, 2)
        self.assertEqual(result.registry_events, 3)
        self.assertEqual(
            events.loc[events.event_id.eq("missing"), "status"].iloc[0], "no_causal_samples"
        )
        self.assertEqual(set(examples.actual_hours), {24.0})

    def test_missing_median_is_not_replaced_by_conditional_time(self):
        index = pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2025-01-01"), "К-1")], names=["time", "unit"]
        )
        p = pd.DataFrame(
            dict(
                event_id="a",
                outcome=1,
                duration_hours=24.0,
                predicted_hours=np.nan,
                conditional_hours=26.0,
            ),
            index=index,
        )
        ledger = pd.DataFrame(
            [
                dict(
                    unit="К-1",
                    event_id="a",
                    event_time=pd.Timestamp("2025-01-02"),
                    physical_stop=True,
                )
            ]
        )
        events, _, summary = event_tables(p, ledger, p, lifetime_options())
        self.assertTrue(np.isnan(summary.mae_hours.iloc[0]))
        self.assertEqual(summary.conditional_mae_hours.iloc[0], 2.0)
        self.assertEqual(events.status.iloc[0], "no_median")
        self.assertEqual(summary.estimate_coverage.iloc[0], 0)

    def test_default_example_leads_fit_shorter_horizon(self):
        options = lifetime_options(dict(horizon_hours=24, horizons=[24], bin_hours=6))
        self.assertEqual(options["evaluation_leads_hours"], [6, 12, 24])

    def test_short_history_has_explicit_reason_instead_of_an_empty_plan(self):
        index = pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2025-01-01"), "К-1")], names=["time", "unit"]
        )
        meta = pd.DataFrame(dict(outcome_at=pd.Timestamp("2025-01-10")), index=index)
        plan = plan_folds(meta, lifetime_options(), ["К-1"])
        self.assertEqual(plan.status.iloc[0], "not_ready")
        self.assertEqual(plan.reason.iloc[0], "no_test_period_after_initial_history")


class RollingEventsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contexts, cls.cfg, cls.regressor, original = fixture()
        cls.options = lifetime_options(
            {
                **original,
                "models": ["Empirical", "SurvivalAFT", "CompetingRisk"],
                "feature_sets": ["sensors"],
                "trigger": "continuous",
                "evaluation": "rolling_events",
                "train_end": None,
                "validation_end": None,
                "validation_days": 35,
                "initial_train_events": 2,
                "initial_validation_events": 1,
                "test_months": 1,
                "max_validation_days": 180,
                "iterations": 2,
            }
        )
        cls.data = LifetimeDataset.prepare(
            cls.contexts, cls.cfg, cls.options, progress=lambda s: None
        )
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.suite = TimeToFailureSuite(cls.cfg, cls.options, cls.root)
        evaluate = TimeToFailureTrainer.evaluate

        def checked(trainer, package, *args, **kwargs):
            registry = pd.read_csv(cls.root / "lifetime_models.csv")
            current = registry.loc[
                registry.available_at.eq(package["available_at"])
                & registry.model.eq(package["method"])
            ]
            if set(current.unit) != set(cls.contexts):
                raise AssertionError("all group recipients must be exported before evaluation")
            return evaluate(trainer, package, *args, **kwargs)

        with (
            redirect_stdout(io.StringIO()),
            patch.object(TimeToFailureTrainer, "evaluate", new=checked),
        ):
            cls.index = cls.suite.run(cls.data, cls.contexts, progress=lambda s: None)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_all_models_and_temporal_versions_are_ready_and_distinct(self):
        self.assertTrue(self.index.status.eq("complete").all(), self.index.to_string())
        self.assertGreater(self.index.validation_end.nunique(), 1)
        registry = pd.read_csv(self.root / "lifetime_models.csv")
        self.assertEqual(len(registry), len(self.index) * len(self.contexts))
        self.assertTrue(registry.status.eq("ready").all())
        self.assertEqual(set(registry.model), set(self.options["models"]))
        self.assertEqual(registry.groupby("model_dir").unit.nunique().min(), 2)

    def test_test_contains_multiple_independent_accidents_and_all_units(self):
        summary = pd.read_csv(self.root / "event_metrics.csv")
        self.assertEqual(set(summary.unit), {"К-1", "К-2", "ALL"})
        first = summary.loc[summary.unit.eq("К-1")]
        self.assertTrue(first.test_events.ge(2).all(), summary.to_string())
        self.assertTrue(summary.loc[summary.unit.eq("К-2"), "all_test_rows"].gt(0).all())
        for folder in summary.report_folder.unique():
            p = pd.read_parquet(Path(folder) / "predictions.parquet")
            self.assertFalse(p.index.has_duplicates)
            self.assertTrue(
                (p.index.get_level_values("time") >= pd.to_datetime(p.available_at)).all()
            )
            cases = pd.read_csv(Path(folder) / "events.csv")
            self.assertEqual(len(cases), 8)
            self.assertTrue(
                cases.test_points.eq(0).any()
            )  # earliest events were needed for training

    def test_plan_only_counts_past_known_events_and_keeps_cycles_separate(self):
        plan = self.suite.plan(self.data, self.contexts)
        for row in plan.loc[plan.status.eq("ready")].to_dict("records"):
            bounds = {k: row[k] for k in ("train_end", "validation_end", "test_end")}
            masks = temporal_split(self.data.meta, bounds, self.options)
            sets = {name: set(self.data.meta.loc[mask, "cohort"]) for name, mask in masks.items()}
            self.assertFalse(sets["train"] & (sets["validation"] | sets["test"]))
            train = targets(self.data.meta.loc[masks["train"]], bounds["train_end"], self.options)
            self.assertTrue(
                train.loc[train.outcome.eq(1), "outcome_at"].le(bounds["train_end"]).all()
            )
        ready = plan.loc[plan.status.eq("ready")]
        changed = self.data.meta.copy()
        future = changed.index.get_level_values("time") >= ready.iloc[0].validation_end
        changed.loc[future, "outcome"] = 0
        changed.loc[future, "event_record"] = "{}"
        changed.loc[future, "physical_stop"] = False
        reference_end = max(
            pd.Timestamp(c["preparation_reference_end"]) for c in self.contexts.values()
        )
        again = plan_folds(
            changed, self.options, list(self.contexts), train_not_before=reference_end
        )
        self.assertEqual(
            ready.iloc[0].validation_end, again.loc[again.status.eq("ready")].iloc[0].validation_end
        )

    def test_saved_reports_and_runtime_work_without_training(self):
        captured = []
        with (
            patch("lib.reporting.lifetime.show_html", side_effect=captured.append),
            redirect_stdout(io.StringIO()),
        ):
            report = render_lifetime(self.root)
        self.assertFalse(report.empty)
        self.assertIn("Каждая авария", "".join(captured))
        row = self.index.loc[self.index.model.eq("SurvivalAFT")].iloc[0]
        runtime = load_lifetime(row.model_dir)
        at = pd.Timestamp(row.validation_end) + pd.Timedelta("12h")
        result = runtime.predict(self.contexts["К-1"]["frame"], "К-1", at)
        self.assertEqual(result.status.iloc[0], "predicted")
        config = json.loads((Path(row.model_dir) / "config.json").read_text(encoding="utf-8"))
        self.assertFalse(config["required_regressor"])

    def test_sensor_history_is_not_cut_at_the_first_detector_prediction(self):
        from lib.risk.lifetime.evaluation import variant_meta

        options = lifetime_options(
            {**self.options, "feature_sets": ["sensors", "sensors_regressor"]}
        )
        streams = {}
        for unit, stream in self.regressor.items():
            streams[unit] = {
                **stream,
                "scores": stream["scores"].iloc[4000:],
                "errors": stream["errors"].iloc[4000:],
            }
        data = LifetimeDataset.prepare(
            self.contexts, self.cfg, options, streams, progress=lambda s: None
        )
        sensor = variant_meta(data, list(self.contexts), "sensors", options)
        hybrid = variant_meta(data, list(self.contexts), "sensors_regressor", options)
        boundary = next(iter(streams.values()))["scores"].index.min()
        self.assertLess(sensor.index.get_level_values("time").min(), boundary)
        self.assertGreaterEqual(hybrid.index.get_level_values("time").min(), boundary)
        self.assertGreater(len(sensor), len(hybrid))


if __name__ == "__main__":
    unittest.main()
