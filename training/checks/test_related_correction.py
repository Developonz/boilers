"""Self-free related correction: native fit/update, missing sensors and exports."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]
from catboost import CatBoost
from lib.reporting.conditions import diagnostics_for_model
from lib.config import experiments
from lib.inference.runtime import Model
from lib.models import (
    CORRECTION_BASES,
    AnalogCorrection,
    RelatedCorrectionModel,
    RelatedModel,
    snapshot_model,
)
from lib.preprocessing.catalog import load_sources
from lib.reporting.importance import regressor_importance
from lib.training.pipeline import calibration_errors, run
from lib.training.updates import update_candidate
from test_runtime_performance import fixture
from test_target_training import sample


class RelatedCorrectionTests(unittest.TestCase):
    def test_selecting_correction_expands_three_distinct_bases(self):
        x, y, cfg = sample()
        cfg.update(
            groups={"test": ["К-1"]},
            models=["CatBoostCorrection"],
            feature_sets=["conditions", "related", "forecast"],
        )
        specs = list(experiments(cfg))
        self.assertEqual(len(specs), 6)
        self.assertEqual(
            {(s["method"], s["variant"]) for s in specs},
            {
                (method, variant)
                for method in CORRECTION_BASES
                for variant in ("conditions", "related")
            },
        )
        self.assertEqual(len({json.dumps(s, sort_keys=True) for s in specs}), 6)

    def test_kernel_bases_conditions_predict_without_current_outputs(self):
        x, y, cfg = sample()
        cfg["memory_rows"] = 40
        cfg["cb_update_trees"] = 2
        for base in ("AAKR", "MSET"):
            with self.subTest(base=base):
                model = AnalogCorrection(cfg, base).fit_initial(x.iloc[:110], y.iloc[:110])
                before = model.expected(x.iloc[130:], y.iloc[130:])[0]
                self.assertTrue(np.isfinite(before).all().all())
                pd.testing.assert_frame_equal(
                    before, model.expected(x.iloc[130:], y.iloc[130:] + 10000)[0]
                )
                self.assertEqual(model.base.kernel.nb.size, 0)
                self.assertIsNone(model.base.kernel.lin)
                self.assertFalse(model.base.kernel.robust)
                candidate = snapshot_model(model).update(x.iloc[110:130], y.iloc[110:130])
                self.assertTrue(all(candidate.tree_counts()[c] > model.tree_counts()[c] for c in y))
                if base == "MSET":
                    self.assertEqual(model.base.kernel.local, 20)
                    self.assertEqual(model.base.kernel.lam, 1.0)

    def test_kernel_bases_related_exclude_self_and_are_serializable(self):
        x, y, cfg = sample()
        cfg["memory_rows"] = 40
        f = pd.concat([x, y.add_prefix("sensor::")], axis=1)
        for base in ("AAKR", "MSET"):
            with self.subTest(base=base):
                model = RelatedCorrectionModel(
                    cfg, {"temperature": ["pressure"], "pressure": []}, base
                ).fit_initial(f, y)
                before = model.expected(f, y)[0]
                self.assertTrue(np.isfinite(before).all().all())
                altered_f = f.copy()
                altered_f["sensor::temperature"] += 10000
                altered_y = y.copy()
                altered_y["temperature"] += 10000
                pd.testing.assert_series_equal(
                    before.temperature, model.expected(altered_f, altered_y)[0].temperature
                )
                for c, m in model.members.items():
                    self.assertNotIn("sensor::" + c, m.base.encoder.columns)
                    self.assertNotIn("sensor::" + c, m.correction.encoder.columns)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "model.joblib"
                    joblib.dump(model, path)
                    pd.testing.assert_frame_equal(before, joblib.load(path).expected(f, y)[0])

    def test_self_excluded_from_both_stages_and_holdout_is_later(self):
        x, y, cfg = sample()
        f = pd.concat([x, y.add_prefix("sensor::")], axis=1)
        model = RelatedCorrectionModel(
            cfg, {"temperature": ["pressure"], "pressure": []}
        ).fit_initial(f, y)
        member = model.members["temperature"]
        inputs = model._inputs(f, "temperature")
        self.assertNotIn("sensor::temperature", member.base.encoder.columns)
        self.assertNotIn("sensor::temperature", member.correction.encoder.columns)
        self.assertIn("sensor::pressure", member.base.encoder.columns)
        self.assertLess(
            pd.Timestamp(member.bootstrap_audit["base_last_time"]),
            pd.Timestamp(member.bootstrap_audit["correction_first_time"]),
        )
        self.assertGreaterEqual(
            pd.Timestamp(member.bootstrap_audit["correction_first_time"]), model.selection_end
        )
        before = model.expected(f, y)[0]
        changed_f = f.copy()
        changed_y = y.copy()
        changed_f["sensor::temperature"] += 10000
        changed_y["temperature"] += 10000
        pd.testing.assert_series_equal(
            before.temperature, model.expected(changed_f, changed_y)[0].temperature
        )
        self.assertEqual(list(inputs), member.base.encoder.columns)
        self.assertTrue(np.isfinite(before.to_numpy()).all())

    def test_later_values_do_not_change_automatic_links(self):
        x, y, cfg = sample()
        f = pd.concat([x, y.add_prefix("sensor::")], axis=1)
        model = RelatedCorrectionModel(cfg, {}).fit_initial(f, y)
        altered = y.copy()
        altered.loc[model.selection_end :, "pressure"] *= -1000
        changed_f = pd.concat([x, altered.add_prefix("sensor::")], axis=1)
        other = RelatedCorrectionModel(cfg, {}).fit_initial(changed_f, altered)
        self.assertEqual(model.related, other.related)

    def test_missing_target_can_start_later_and_roundtrip_survives(self):
        x, y, cfg = sample()
        cfg["cb_update_trees"] = 2
        y["late"] = np.nan
        f = pd.concat([x, y.add_prefix("sensor::")], axis=1)
        model = RelatedCorrectionModel(
            cfg, {"temperature": ["pressure"], "pressure": [], "late": []}
        ).fit_initial(f, y)
        self.assertIsNone(model.members["late"].base)
        self.assertTrue(model.expected(f, y)[0]["late"].isna().all())
        self.assertFalse(regressor_importance(model).empty)
        calibration_errors(model, f, y)
        with patch.object(
            CatBoost, "__deepcopy__", side_effect=AssertionError("Native deepcopy forbidden")
        ):
            candidate = snapshot_model(model)
        old_trees = model.tree_counts()
        base_before = model.members["temperature"].base.memory_y.copy()
        ix = pd.date_range(x.index[-1] + pd.Timedelta("1h"), periods=60, freq="h")
        new_f = f.iloc[:60].set_axis(ix)
        new_y = y.iloc[:60].set_axis(ix)
        new_y["late"] = new_f.load * 0.2
        new_y["pressure"] = np.nan
        new_f["sensor::late"] = new_y["late"]
        candidate.update(new_f, new_y)
        self.assertIsNotNone(candidate.members["late"].base)
        self.assertTrue(np.isfinite(candidate.expected(new_f, new_y)[0]["late"]).all())
        self.assertEqual(model.tree_counts(), old_trees)
        pd.testing.assert_frame_equal(candidate.members["temperature"].base.memory_y, base_before)
        self.assertEqual(model.related, candidate.related)
        self.assertEqual(candidate.tree_counts()["temperature"], old_trees["temperature"] + 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            joblib.dump(candidate, path)
            restored = joblib.load(path)
            pd.testing.assert_frame_equal(
                candidate.expected(new_f, new_y)[0], restored.expected(new_f, new_y)[0]
            )

    def test_pooled_same_hour_is_not_split_between_stages(self):
        x, y, cfg = sample()
        f = pd.concat([x, y.add_prefix("sensor::")], axis=1)
        pooled_f = pd.concat({"К-1": f, "К-2": f}, names=["unit", "time"]).swaplevel().sort_index()
        pooled_y = pd.concat({"К-1": y, "К-2": y}, names=["unit", "time"]).swaplevel().sort_index()
        model = RelatedCorrectionModel(cfg, {}).fit_initial(pooled_f, pooled_y)
        for m in model.members.values():
            self.assertLess(
                pd.Timestamp(m.bootstrap_audit["base_last_time"]),
                pd.Timestamp(m.bootstrap_audit["correction_first_time"]),
            )

    def test_all_missing_targets_and_empty_prediction_do_not_break_reports(self):
        x, y, cfg = sample()
        y[:] = np.nan
        f = pd.concat([x, y.add_prefix("sensor::")], axis=1)
        model = RelatedCorrectionModel(cfg, {}).fit_initial(f, y)
        self.assertTrue(model.expected(f, y)[0].isna().all().all())
        self.assertTrue(calibration_errors(model, f, y).isna().all().all())
        self.assertTrue(model.expected(f.iloc[:0], y.iloc[:0])[0].empty)
        self.assertEqual(len(regressor_importance(model)), len(y.columns))
        self.assertTrue(
            all(r["status"] == "waiting_for_measurements" for r in model.target_availability())
        )

    def test_existing_catboost_related_uses_the_same_member_type(self):
        x, y, cfg = sample()
        f = pd.concat([x, y.add_prefix("sensor::")], axis=1)
        model = RelatedModel(cfg, {}).fit_initial(f, y)
        self.assertTrue(all(m.method == "CatBoost" for m in model.members.values()))
        self.assertTrue(np.isfinite(model.expected(f, y)[0]).all().all())

    def test_candidate_validation_keeps_the_previous_native_models_unchanged(self):
        x, y, cfg = sample()
        f = pd.concat([x, y.add_prefix("sensor::")], axis=1)
        model = RelatedCorrectionModel(cfg, {}).fit_initial(f.iloc[:110], y.iloc[:110])
        before = model.expected(f.iloc[130:], y.iloc[130:])[0]
        trees = model.tree_counts()
        with patch.object(
            CatBoost, "__deepcopy__", side_effect=AssertionError("Native deepcopy forbidden")
        ):
            selected, audit = update_candidate(
                model, f.iloc[110:130], y.iloc[110:130], f.iloc[130:], y.iloc[130:]
            )
        self.assertIn("accepted", audit)
        self.assertEqual(model.tree_counts(), trees)
        pd.testing.assert_frame_equal(before, model.expected(f.iloc[130:], y.iloc[130:])[0])
        self.assertIsInstance(selected, RelatedCorrectionModel)

    def test_pipeline_conditions_related_export_and_saved_reports(self):
        import lib.reporting.detector_reports as reports

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            cfg = fixture(tmp)
            cfg.update(
                models=["CatBoostCorrection"],
                feature_sets=["conditions", "related"],
                validate_candidate=False,
                cb_initial_trees=3,
                cb_update_trees=2,
            )
            self.assertEqual(len(list(experiments(cfg))), 6)
            result = run(cfg, train_classifiers=False)
            self.assertTrue(
                result["status"].status.eq("complete").all(), result["status"].to_string()
            )
            contexts, issues = load_sources(cfg)
            self.assertFalse(issues)
            folders = list((Path(cfg["output"]) / "experiments").glob("*"))
            self.assertEqual(len(folders), 6)
            for folder in folders:
                spec = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
                variant = spec["variant"]
                export = folder / "К-1/model"
                loaded = Model(export)
                self.assertEqual(loaded.cfg["correction_base"], CORRECTION_BASES[spec["method"]])
                self.assertTrue((export / "manifest.json").is_file())
                self.assertTrue((folder / "К-1/prequential_predictions.parquet").is_file())
                if variant == "related":
                    self.assertIsInstance(loaded.state["model"], RelatedCorrectionModel)
                    self.assertTrue((diagnostics_for_model(export) / "target_availability.csv").is_file())
                    self.assertTrue((diagnostics_for_model(export) / "related_inputs.json").is_file())
                    self.assertFalse(pd.read_csv(folder / "feature_importance.csv").empty)
                frame = contexts["К-1"]["frame"]
                scored = loaded.score(frame)
                self.assertTrue(len(scored.hourly) > 0)
            with patch.object(reports, "show_html"):
                summary = reports.render_detector_results(
                    cfg, contexts, {"views": ["mean::instant"], "sensors": ["pressure"]}
                )
            self.assertEqual(set(summary.variant), {"conditions", "related"})
            self.assertEqual(set(summary.method), set(CORRECTION_BASES))
            with (
                patch.object(
                    RelatedCorrectionModel,
                    "fit_initial",
                    side_effect=AssertionError("must restore related checkpoint"),
                ),
                patch.object(
                    AnalogCorrection,
                    "fit_initial",
                    side_effect=AssertionError("must restore conditions checkpoint"),
                ),
            ):
                resumed = run(cfg, train_classifiers=False)
            self.assertTrue(
                resumed["status"].status.eq("complete").all(), resumed["status"].to_string()
            )


if __name__ == "__main__":
    unittest.main()
