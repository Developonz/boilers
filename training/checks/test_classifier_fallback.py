"""A missing test must not prevent a genuine, explicitly unevaluated export."""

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

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from lib.inference.loader import load_classifier
from lib.risk.cache import prepare_direct_cache
from lib.risk.deployment import _save_deployment_rows, train_missing_classifier_models
from lib.risk.export import export_direct_suite
from lib.risk.folds import adaptive_direct_fold
from lib.risk.options import direct_options
from lib.risk.training import DirectRiskClassifier
from test_direct_risk import context


class ClassifierFallbackTests(unittest.TestCase):
    def test_targeted_log_update_keeps_other_boilers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = dict(method="unit", name="К-1", horizon_hours=168, status="deployment_only")
            second = dict(method="unit", name="К-2", horizon_hours=168, status="deployment_only")
            _save_deployment_rows(root, [first])
            _save_deployment_rows(root, [second])
            _save_deployment_rows(root, [{**second, "status": "already_ready"}])
            data = pd.read_csv(root / "deployment_models.csv")
            self.assertEqual(set(data.name), {"К-1", "К-2"})
            self.assertEqual(len(data), 2)
            self.assertEqual(data.loc[data.name.eq("К-2"), "status"].iloc[0], "already_ready")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.c, self.cfg = context(1600, failures=[600])
        self.c["unit"] = "К-2"
        self.cfg["groups"] = {"test": ["К-2"]}
        self.options = direct_options(
            dict(
                horizon_hours=24,
                iterations=3,
                depth=2,
                threads=1,
                early_stopping_rounds=2,
                alarm_selection=True,
            )
        )
        self.contexts = {"К-2": self.c}

    def inputs(self):
        with redirect_stdout(io.StringIO()):
            self.cache, _ = prepare_direct_cache(
                self.contexts, self.cfg, self.options, self.root / "cache", progress=lambda _: None
            )

    def fit_missing(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return train_missing_classifier_models(
                self.contexts,
                self.cfg,
                self.options,
                self.cache,
                self.root,
                methods=["unit"],
                horizons=[24],
                progress=lambda _: None,
                **kwargs,
            )

    def test_one_event_trains_and_exports_without_validation_or_test(self):
        self.inputs()
        rows = self.fit_missing()
        row = rows.iloc[0]
        self.assertEqual(row.status, "deployment_only", rows.to_string())
        self.assertEqual(row.train_events, 1)
        folder = Path(row.model_dir)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["training_purpose"], "deployment_only")
        self.assertEqual(config["threshold"], 0.5)
        self.assertIn("no_independent_validation", config["threshold_status"])
        self.assertEqual(config["validation_selection"]["rows"], 0)
        self.assertFalse(config["thresholds"]["best_f2"]["available"])
        summary = pd.read_csv(folder.parent / "split_summary.csv").set_index("partition")
        self.assertEqual(summary.loc["validation", "rows"], 0)
        self.assertEqual(summary.loc["test", "rows"], 0)
        metrics = pd.read_csv(folder.parent / "metrics.csv")
        self.assertTrue(metrics.rows.eq(0).all())
        runtime = load_classifier(folder)
        frame = self.c["frame"].copy()
        at = pd.Timestamp(config["available_at"])
        frame.loc[at] = frame.iloc[-1]
        scored, _ = runtime.predict(frame, "К-2", at)
        self.assertTrue(np.isfinite(scored.loc[at, "score"]))
        with self.assertRaisesRegex(ValueError, "не была доступна"):
            runtime.predict(frame, "К-2", at - pd.Timedelta("1h"))
        exported = export_direct_suite(self.root, method="unit", horizons=[24])
        self.assertEqual(exported.iloc[0].status, "exported")
        self.assertTrue((Path(exported.iloc[0].model_dir) / "index.json").is_file())
        with patch.object(
            DirectRiskClassifier, "_fit_model", side_effect=AssertionError("Repeated fit")
        ):
            restored = self.fit_missing()
        self.assertEqual(restored.iloc[0].model_dir, row.model_dir)

    def test_no_events_does_not_produce_a_fake_no_risk_model(self):
        c, self.cfg = context(1600)
        c["unit"] = "К-2"
        self.contexts = {"К-2": c}
        self.inputs()
        row = self.fit_missing().iloc[0]
        self.assertEqual(row.status, "unavailable_single_class")
        self.assertEqual(row.train_positive, 0)
        self.assertGreater(row.train_negative, 0)
        self.assertFalse(list(self.root.rglob("classifier.cbm")))

    def test_group_includes_all_members_and_exports_negative_only_recipient(self):
        c, _ = context(1600)
        c["unit"] = "К-1"
        self.contexts["К-1"] = c
        self.cfg["groups"] = {"test": ["К-1", "К-2"]}
        self.inputs()
        with redirect_stdout(io.StringIO()):
            result = train_missing_classifier_models(
                self.contexts,
                self.cfg,
                self.options,
                self.cache,
                self.root,
                methods=["group"],
                horizons=[24],
                units=["К-1"],
                progress=lambda _: None,
            )
        self.assertEqual(result.iloc[0].status, "deployment_only", result.to_string())
        model = load_classifier(result.iloc[0].model_dir)
        self.assertEqual(set(model.config["units"]), {"К-1", "К-2"})
        frame = c["frame"].copy()
        at = pd.Timestamp(model.config["available_at"])
        frame.loc[at] = frame.iloc[-1]
        p, _ = model.predict(frame, "К-1", at)
        self.assertTrue(np.isfinite(p.loc[at, "score"]))

    def test_interrupted_optional_report_keeps_full_operational_package(self):
        self.inputs()
        with patch.object(DirectRiskClassifier, "_evaluate", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.fit_missing()
        registry = pd.read_csv(self.root / "classifier_models.csv")
        self.assertEqual(registry.iloc[0].status, "ready")
        load_classifier(registry.iloc[0].model_dir)
        with patch.object(
            DirectRiskClassifier, "_fit_model", side_effect=AssertionError("Repeated fit")
        ):
            self.assertEqual(self.fit_missing().iloc[0].status, "deployment_only")
        self.assertEqual(
            export_direct_suite(self.root, method="unit", horizons=[24]).iloc[0].status, "exported"
        )

    def test_shorter_validation_recovers_six_past_events_without_touching_test(self):
        c, cfg = context(24 * 240, failures=[24 * d for d in [30, 55, 80, 110, 140, 170]])
        from lib.risk.dataset import direct_dataset

        options = direct_options(dict(horizon_hours=24))
        _, meta, _, _ = direct_dataset({"К-1": c}, cfg, options)
        fold = dict(
            fold="fold_01",
            train_end="2024-01-10",
            validation_end="2024-07-19",
            test_end="2024-08-20",
        )
        plan = adaptive_direct_fold(meta, options, fold, dict(validation_days=191))
        self.assertEqual(plan["split_status"], "validation_shortened")
        self.assertGreaterEqual(plan["train_events"], 2)
        self.assertGreaterEqual(plan["validation_events"], 2)
        self.assertEqual(plan["past_positive_events"], 6)
        future = meta.index.get_level_values("time") >= pd.Timestamp(fold["validation_end"])
        altered = meta.copy()
        altered.loc[future, ["label", "label_group"]] = [1.0, "artificial_future_event"]
        self.assertEqual(
            plan, adaptive_direct_fold(altered, options, fold, dict(validation_days=191))
        )


if __name__ == "__main__":
    unittest.main()
