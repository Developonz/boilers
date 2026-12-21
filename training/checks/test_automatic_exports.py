"""Every classifier fit publishes a portable bundle before optional evaluation."""

import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]
from lib.inference.loader import load_classifier as _load
from lib.risk import DirectRiskClassifier
from lib.risk.dataset import direct_dataset
from lib.risk.export import (
    classifier_export_ready,
    ensure_classifier_export,
    saved_classifier_exports,
)
from lib.risk.features import direct_native
from lib.risk.options import direct_options
from lib.risk.training import direct_fit
from test_direct_risk import context


class AutomaticExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.context, cls.cfg = context(2600, failures=[500, 1200, 1900])
        cls.options = direct_options(
            dict(
                horizon_hours=48,
                iterations=3,
                depth=2,
                threads=1,
                early_stopping_rounds=2,
                train_end=str(cls.context["frame"].index[900]),
                validation_end=str(cls.context["frame"].index[1700]),
            )
        )
        cls.x, cls.meta, cls.schema, _ = direct_dataset({"К-1": cls.context}, cls.cfg, cls.options)
        cls.detail = dict(method="unit", name="К-1", variant="numeric", fold="fold_01")
        cls.fit_folder = cls.root / "trained"
        with redirect_stdout(io.StringIO()):
            cls.package, *_ = direct_fit(
                cls.x,
                cls.meta,
                cls.schema,
                cls.options,
                cls.fit_folder,
                verbose=False,
                contexts={"К-1": cls.context},
                cfg=cls.cfg,
                experiment=cls.detail,
            )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def fit(self, folder):
        return direct_fit(
            self.x,
            self.meta,
            self.schema,
            self.options,
            folder,
            verbose=False,
            contexts={"К-1": self.context},
            cfg=self.cfg,
            experiment=self.detail,
        )

    def test_fit_creates_loadable_bundle_without_notebook_export(self):
        bundle = self.fit_folder / "model"
        status = self.package["deployment"]
        self.assertEqual(status["status"], "ready")
        self.assertTrue(classifier_export_ready(bundle, status["export_fingerprint"]))
        config = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(set(config["thresholds"]), set(self.package["thresholds"]))
        runtime = _load(bundle)
        at = self.context["frame"].index[2200]
        actual = runtime.predict(self.context["frame"], "К-1", at)[0].loc[at, "score"]
        from catboost import Pool

        expected = self.package["model"].predict_proba(
            Pool(
                direct_native(
                    self.x.loc[[(at, "К-1")]], self.package["columns"], self.package["categorical"]
                ),
                cat_features=self.package["categorical"],
            ),
            thread_count=1,
        )[0, 1]
        self.assertAlmostEqual(actual, expected, places=12)

    def test_identical_values_with_renamed_feature_do_not_reuse_old_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "fold"
            shutil.copytree(self.fit_folder, folder)
            old_name = self.package["columns"][0]
            new_name = old_name + "_renamed"
            features = self.x.rename(columns={old_name: new_name})
            schema = self.schema.copy()
            schema["feature"] = schema.feature.replace({old_name: new_name})
            with patch(
                "catboost.CatBoostClassifier.fit", side_effect=RuntimeError("schema changed")
            ):
                with self.assertRaisesRegex(RuntimeError, "schema changed"):
                    direct_fit(
                        features,
                        self.meta,
                        schema,
                        self.options,
                        folder,
                        verbose=False,
                        contexts={"К-1": self.context},
                        cfg=self.cfg,
                        experiment=self.detail,
                    )

    def test_dashboard_loads_shared_classifier_with_same_probabilities(self):
        sys.path.insert(0, str(ROOT.parent / "backend"))
        from ml_service.risk.artifacts import load_classifier as dashboard_load

        folder = self.fit_folder / "model"
        at = self.context["frame"].index[2200]
        expected = _load(folder).predict(self.context["frame"], "К-1", at)[0].loc[at, "score"]
        actual = dashboard_load(folder).predict(self.context["frame"], "К-1", at)[0].loc[at, "score"]
        self.assertAlmostEqual(expected, actual, places=12)

    def test_invalid_checkpoint_container_is_a_cache_miss(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            joblib.dump([], folder / "classifier.joblib")
            with patch("catboost.CatBoostClassifier.fit", side_effect=RuntimeError("fresh fit")):
                with self.assertRaisesRegex(RuntimeError, "fresh fit"):
                    self.fit(folder)

    def test_missing_native_export_is_repaired_without_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "fold"
            shutil.copytree(self.fit_folder, folder)
            (folder / "model/classifier.cbm").unlink()
            with (
                patch(
                    "catboost.CatBoostClassifier.fit", side_effect=AssertionError("must restore")
                ),
                redirect_stdout(io.StringIO()),
            ):
                package, *_ = self.fit(folder)
            self.assertTrue(
                classifier_export_ready(
                    folder / "model", package["deployment"]["export_fingerprint"]
                )
            )
            _load(folder / "model")

    def test_interrupted_evaluation_keeps_export_and_resume_never_fits(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            folder = Path(temporary) / "fold"
            with patch.object(DirectRiskClassifier, "_evaluate", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.fit(folder)
            partial = joblib.load(folder / "classifier.joblib")
            self.assertNotIn("metrics", partial)
            status = json.loads((folder / "deployment.json").read_text(encoding="utf-8"))
            self.assertTrue(classifier_export_ready(folder / "model", status["export_fingerprint"]))
            _load(folder / "model")
            with patch(
                "catboost.CatBoostClassifier.fit", side_effect=AssertionError("must not refit")
            ):
                complete, *_ = self.fit(folder)
            self.assertIn("metrics", complete)

    def test_registry_repairs_damaged_bundle_without_refitting(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "fold"
            shutil.copytree(self.fit_folder, folder)
            (folder / "model/classifier.cbm").unlink()
            with patch(
                "catboost.CatBoostClassifier.fit", side_effect=AssertionError("no training")
            ):
                rows = saved_classifier_exports(temporary)
            self.assertEqual(rows.iloc[0].status, "ready")
            _load(folder / "model")

    def test_registry_retries_previously_failed_export_without_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "fold"
            shutil.copytree(self.fit_folder, folder)
            (folder / "model/classifier.cbm").unlink()
            (folder / "deployment.json").write_text(json.dumps(dict(status="export_failed")))
            with patch(
                "catboost.CatBoostClassifier.fit", side_effect=AssertionError("no training")
            ):
                rows = saved_classifier_exports(temporary)
            self.assertEqual(rows.iloc[0].status, "ready")
            _load(folder / "model")

    def test_bad_checkpoint_does_not_hide_other_ready_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shutil.copytree(self.fit_folder, root / "good")
            bad = root / "bad"
            bad.mkdir()
            (bad / "classifier.joblib").write_bytes(b"corrupt")
            (bad / "deployment.json").write_text("[]", encoding="utf-8")
            rows = saved_classifier_exports(root)
            self.assertEqual(set(rows.status), {"ready", "export_failed"})

    def test_failed_export_preserves_previous_complete_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "fold"
            shutil.copytree(self.fit_folder, folder)
            before = (folder / "model/manifest.json").read_bytes()
            package = {**self.package, "threshold": 0.12345}
            with patch("lib.risk.export.export_classifier", side_effect=OSError("disk failure")):
                with self.assertRaises(OSError):
                    ensure_classifier_export(package, folder)
            self.assertEqual((folder / "model/manifest.json").read_bytes(), before)
            _load(folder / "model")

    def test_registry_uses_current_paths_after_directory_move(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "moved"
            shutil.copytree(self.fit_folder, folder)
            rows = saved_classifier_exports(temporary)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows.iloc[0].status, "ready")
            self.assertEqual(Path(rows.iloc[0].model_dir), folder / "model")
            self.assertTrue((Path(temporary) / "classifier_models.csv").is_file())

    def test_existing_training_gets_bundle_without_data_or_refitting(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "old_fit"
            shutil.copytree(self.fit_folder, folder)
            (folder / "deployment.json").unlink()
            (folder / "model/classifier.cbm").unlink()
            with patch(
                "catboost.CatBoostClassifier.fit", side_effect=AssertionError("no training")
            ):
                rows = saved_classifier_exports(temporary)
            self.assertEqual(rows.iloc[0].status, "ready")
            _load(folder / "model")

    def suite_inputs(self, folder):
        from lib.risk.cache import prepare_direct_cache

        contexts = {"К-1": self.context}
        cache, _ = prepare_direct_cache(
            contexts, self.cfg, self.options, folder / "cache", progress=lambda s: None
        )
        rolling = dict(
            folds=1,
            validation_days=20,
            test_days=20,
            min_train_events=1,
            min_validation_events=1,
            min_validation_negative_groups=1,
        )
        return contexts, cache, rolling

    def test_suite_lists_ready_models_even_when_evaluation_is_interrupted(self):
        from lib.risk.experiments import run_direct_suite

        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            folder = Path(temporary)
            contexts, cache, rolling = self.suite_inputs(folder)
            with patch.object(DirectRiskClassifier, "_evaluate", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    run_direct_suite(
                        contexts,
                        self.cfg,
                        self.options,
                        cache,
                        ["unit"],
                        ["numeric"],
                        [48],
                        rolling,
                        folder,
                        progress=lambda s: None,
                    )
            import pandas as pd

            rows = pd.read_csv(folder / "classifier_models.csv")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows.iloc[0].status, "ready")
            _load(rows.iloc[0].model_dir)

    def test_failed_variant_does_not_prevent_saving_next_variant(self):
        from lib.risk.experiments import run_direct_suite

        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            folder = Path(temporary)
            contexts, cache, rolling = self.suite_inputs(folder)
            calls = []

            def fail_once(*args, **kwargs):
                calls.append(1)
                if len(calls) == 1:
                    raise OSError("simulated export error")
                return direct_fit(*args, **kwargs)

            with patch("lib.risk.experiments.direct_fit", side_effect=fail_once):
                index, _ = run_direct_suite(
                    contexts,
                    self.cfg,
                    self.options,
                    cache,
                    ["unit"],
                    ["numeric", "full"],
                    [48],
                    rolling,
                    folder,
                    progress=lambda s: None,
                )
            self.assertEqual(set(index.status), {"failed", "complete"})
            self.assertTrue(
                Path(index.loc[index.status.eq("complete"), "model_dir"].iloc[0]).is_dir()
            )

    def test_missing_preparation_never_claims_dashboard_readiness(self):
        package = {k: v for k, v in self.package.items() if k != "deployment_preparation"}
        with tempfile.TemporaryDirectory() as temporary:
            status = ensure_classifier_export(package, temporary)
            self.assertEqual(status["status"], "unavailable")
            self.assertIsNone(status["model_dir"])
            self.assertFalse((Path(temporary) / "model").exists())

    def test_forced_fresh_training_replaces_the_export_revision(self):
        options = {**self.options, "restore": False}
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):

            def train():
                return direct_fit(
                    self.x,
                    self.meta,
                    self.schema,
                    options,
                    temporary,
                    verbose=False,
                    contexts={"К-1": self.context},
                    cfg=self.cfg,
                )[0]

            first = train()
            second = train()
            self.assertEqual(first["fingerprint"], second["fingerprint"])
            self.assertNotEqual(first["weights_revision"], second["weights_revision"])
            config = json.loads((Path(temporary) / "model/config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["weights_revision"], second["weights_revision"])


if __name__ == "__main__":
    unittest.main()
