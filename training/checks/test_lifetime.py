"""Time-to-failure: calendar leakage, censoring, all group recipients and exports."""

import io
import json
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
from lib.artifacts.bundles import load_runtime, read_bundle
from lib.config import lifetime_options
from lib.preprocessing.unit import prepare_unit
from lib.reporting.lifetime import render_lifetime
from lib.risk.lifetime.artifacts import export_ready
from lib.risk.lifetime.dataset import LifetimeDataset, outcomes, targets, temporal_split
from lib.risk.lifetime.models import EmpiricalModel, SurvivalAFTModel, predictions
from lib.risk.lifetime.regressor import (
    load_regressor,
    regressor_features,
    source_id,
    source_spec,
    validate_scores,
)
from lib.risk.lifetime.training import TimeToFailureSuite, TimeToFailureTrainer, preparation_table
from test_direct_risk import context


def fixture():
    c1, cfg = context(7000, [800, 1800, 3000, 4500, 6000])
    c2, _ = context(7000, [850, 1850, 3050])
    frame = c2["frame"].copy()
    frame.loc[frame.index[5600:5624], "load"] = 0.0
    frame.loc[frame.index[5600:5624], "Состояние"] = "Плановый ремонт"
    c2 = prepare_unit(frame, c2["roles"], "К-2", cfg, {}, threshold=50.0)
    cfg["groups"] = {"test": ["К-1", "К-2"]}
    contexts, aa = {"К-1": c1, "К-2": c2}, {}
    for unit, c in contexts.items():
        c.setdefault("declared_units", {})
        c.setdefault("aliases", {})
        ix = c["frame"].index
        scores = pd.DataFrame(
            dict(ratio=1.5, alarm=c["regime"]["mode"].eq("работа"), model_cutoff=ix.floor("D")),
            index=ix,
        )
        aa[unit] = dict(scores=scores, errors=(c["cleaned"][["temperature"]] - 100))
    options = lifetime_options(
        dict(
            methods=["group"],
            feature_sets=["sensors_regressor"],
            train_end=str(c1["frame"].index[2500]),
            validation_end=str(c1["frame"].index[4200]),
            test_end=str(c1["frame"].index[6800]),
            horizon_hours=240,
            bin_hours=12,
            horizons=[24, 72, 168, 240],
            iterations=8,
            depth=2,
            aft_scales=[1.0],
            threads=1,
            max_features=32,
            train_step_hours=24,
        )
    )
    options["regressor_root"] = str(Path(options["regressor_root"]).resolve())
    for unit, item in aa.items():
        item["source"] = {
            **source_spec(options),
            "unit": unit,
            "experiment": "fixture",
            "selection_id": source_id(options),
        }
        item["scores"].attrs["regressor_source"] = item["source"]
        item["errors"].attrs["regressor_source"] = item["source"]
    return contexts, cfg, aa, options


class LifetimeTests(unittest.TestCase):
    def test_recover_failed_reports_and_samples_without_any_fitting(self):
        import shutil

        from lib.artifacts.bundles import file_digest

        original = Path(self.index.loc[self.index.model.eq("SurvivalAFT")].iloc[0].folder)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "experiments" / "recovered" / "versions" / "one"
            folder.mkdir(parents=True)
            checkpoint = folder / "trained.joblib"
            shutil.copyfile(original / "trained.joblib", checkpoint)
            before = file_digest(checkpoint)
            evaluate = TimeToFailureTrainer.evaluate

            def checked_evaluate(trainer, *args, **kwargs):
                registry = pd.read_csv(root / "lifetime_models.csv")
                self.assertEqual(set(registry.unit), set(self.contexts))
                self.assertTrue(registry.status.eq("ready").all())
                return evaluate(trainer, *args, **kwargs)

            with (
                patch(
                    "lib.models.registry.ModelFactory.create_lifetime",
                    side_effect=AssertionError("no fit"),
                ),
                patch("catboost.CatBoostRegressor.fit", side_effect=AssertionError("no fit")),
                patch("catboost.CatBoostClassifier.fit", side_effect=AssertionError("no fit")),
                patch.object(TimeToFailureTrainer, "evaluate", new=checked_evaluate),
            ):
                restored = TimeToFailureSuite(self.cfg, self.o, root).restore_reports(
                    self.data, self.contexts, progress=lambda s: None
                )
            self.assertTrue(restored.status.eq("complete").all(), restored.to_string())
            self.assertEqual(before, file_digest(checkpoint))
            self.assertTrue((folder / "predictions.parquet").exists())
            samples = pd.read_csv(folder / "samples.csv")
            self.assertEqual(set(samples.partition), {"train", "validation", "test"})
            self.assertIn("candidate_rows", samples)
            registry = pd.read_csv(root / "lifetime_models.csv")
            self.assertEqual(set(registry.unit), set(self.contexts))
            self.assertTrue(registry.status.eq("ready").all())

    def test_lifetime_publication_renames_without_an_extra_long_path_copy(self):
        from lib.artifacts.serialization import load_artifact
        from lib.risk.lifetime.artifacts import ensure_export

        package = load_artifact(Path(self.index.iloc[0].folder) / "trained.joblib")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / ("x" * max(1, 180 - len(str(root))))
            with patch("shutil.copytree", side_effect=AssertionError("no second copy")):
                metadata = ensure_export(package, folder)
            self.assertEqual(metadata["status"], "ready")
            self.assertTrue(export_ready(folder / "model", metadata["export_fingerprint"]))

    def test_plots_explain_missing_median_and_break_gaps_with_fixed_colors(self):
        import matplotlib.pyplot as plt
        from lib.reporting.lifetime import _plot

        times = pd.to_datetime(["2026-01-01", "2026-01-01 06:00", "2026-01-03"], format="mixed")
        ix = pd.MultiIndex.from_product([times, ["К-1"]], names=["time", "unit"])
        part = pd.DataFrame(
            dict(
                cohort="one",
                predicted_hours=np.nan,
                conditional_hours=36.0,
                lower_hours=np.nan,
                upper_hours=np.nan,
                outcome=0,
                outcome_at=times,
                duration_hours=48.0,
                risk_24h=0.1,
                risk_720h=0.3,
            ),
            index=ix,
        )
        figures = []
        with patch(
            "lib.reporting.lifetime.figure_html",
            side_effect=lambda fig, path: figures.append(fig) or "image",
        ):
            _plot(part, "К-1", "unused.png")
        try:
            fig = figures[0]
            self.assertTrue(any("Медиана не достигнута" in t.get_text() for t in fig.axes[1].texts))
            lines = [line for line in fig.axes[2].lines if line.get_marker() == "o"]
            self.assertEqual(len(lines), 4)
            self.assertEqual(lines[0].get_color(), lines[2].get_color())
            self.assertEqual(lines[1].get_color(), lines[3].get_color())
            for line in lines:
                dates = pd.DatetimeIndex(line.get_xdata())
                self.assertTrue((dates.to_series().diff().dropna() <= pd.Timedelta("6h")).all())
        finally:
            plt.close(figures[0])

    @classmethod
    def setUpClass(cls):
        cls.contexts, cls.cfg, cls.aa, cls.o = fixture()
        cls.data = LifetimeDataset.prepare(
            cls.contexts, cls.cfg, cls.o, cls.aa, progress=lambda s: None
        )
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        with redirect_stdout(io.StringIO()):
            cls.index = TimeToFailureSuite(cls.cfg, cls.o, cls.root).run(
                cls.data, cls.contexts, progress=lambda s: None
            )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_all_models_complete_and_every_group_member_is_reported(self):
        self.assertTrue(self.index.status.eq("complete").all(), self.index.to_string())
        registry = pd.read_csv(self.root / "lifetime_models.csv")
        self.assertEqual(len(registry), 6)
        self.assertEqual(set(registry.unit), set(self.contexts))
        for row in self.index.itertuples():
            report = pd.read_csv(Path(row.folder) / "metrics.csv")
            test = report.loc[report.partition.eq("test") & report["sample"].eq("all")]
            self.assertEqual(set(test.unit), {"К-1", "К-2", "ALL"})
            unit2 = test.loc[test.unit.eq("К-2")].iloc[0]
            self.assertEqual(unit2.failure_events, 0)
            self.assertGreater(unit2.rows, 0)

    def test_catboost_source_has_separate_models_and_rejects_aakr_at_inference(self):
        from lib.inference.loader import load_lifetime
        from lib.threads import numerical_threads

        o = {**self.o, "regressor_method": "CatBoost", "models": ["SurvivalAFT"], "iterations": 3}
        streams = {}
        for unit, item in self.aa.items():
            identity = {
                **source_spec(o),
                "unit": unit,
                "experiment": "fixture_catboost",
                "selection_id": source_id(o),
            }
            stream = dict(
                source=identity, scores=item["scores"].copy(), errors=item["errors"].copy()
            )
            stream["scores"].attrs["regressor_source"] = identity
            stream["errors"].attrs["regressor_source"] = identity
            streams[unit] = stream
        data = LifetimeDataset.prepare(self.contexts, self.cfg, o, streams, progress=lambda s: None)
        with redirect_stdout(io.StringIO()):
            index = TimeToFailureSuite(self.cfg, o, self.root).run(
                data, self.contexts, progress=lambda s: None
            )
        self.assertEqual(len(index), 4)
        self.assertTrue(index.status.eq("complete").all(), index.to_string())
        self.assertEqual(set(index.regressor_method), {"AAKR", "CatBoost"})
        row = index.loc[index.regressor_method.eq("CatBoost")].iloc[0]
        package = json.loads((Path(row.model_dir) / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(package["regressor_source"]["method"], "CatBoost")
        runtime = load_lifetime(row.model_dir)
        at = data.features.loc[
            (data.features.index.get_level_values("time") >= pd.Timestamp(o["validation_end"]))
            & (data.features.index.get_level_values("unit") == "К-2")
        ].index[4][0]
        with numerical_threads(1):
            result = runtime.predict(
                self.contexts["К-2"]["frame"],
                "К-2",
                at,
                streams["К-2"]["scores"],
                streams["К-2"]["errors"],
            )
            self.assertEqual(result.status.iloc[0], "predicted")
            with self.assertRaisesRegex(ValueError, "не совпадает"):
                runtime.predict(
                    self.contexts["К-2"]["frame"],
                    "К-2",
                    at,
                    self.aa["К-2"]["scores"],
                    self.aa["К-2"]["errors"],
                )

    def test_group_calendar_and_cycle_isolation(self):
        table, bounds = preparation_table(self.data, self.o)
        masks = temporal_split(self.data.meta, bounds, self.o)
        cohorts = {k: set(self.data.meta.loc[v, "cohort"]) for k, v in masks.items()}
        self.assertFalse(cohorts["train"] & cohorts["validation"])
        self.assertFalse(cohorts["train"] & cohorts["test"])
        self.assertFalse(cohorts["validation"] & cohorts["test"])
        for phase in masks:
            self.assertEqual(
                set(table.loc[table.partition.eq(phase), "unit"]), {"К-1", "К-2", "ALL"}
            )

    def test_followup_never_uses_future_event_labels(self):
        m = self.data.meta.loc[self.data.meta.outcome.eq(1)].head(1)
        time = m.index.get_level_values("time")[0]
        before = time + pd.Timedelta("2h")
        y = targets(m, before, self.o)
        self.assertEqual(y.outcome.iloc[0], 0)
        self.assertLessEqual(y.duration_hours.iloc[0], 2)

    def test_planned_stop_is_competitor_and_does_not_count_through_restart(self):
        c = self.contexts["К-2"]
        at = c["frame"].index[5500]
        y = outcomes(c, pd.DatetimeIndex([at])).iloc[0]
        self.assertEqual(y.outcome, 2)
        self.assertEqual(y.duration_hours, 100.0)

    def test_regressor_rejects_future_model_and_is_causal(self):
        score = self.aa["К-1"]["scores"].copy()
        end = score.index[900]
        before = regressor_features(score, self.aa["К-1"]["errors"], score.index)[0].loc[:end]
        score.loc[score.index > end, "ratio"] = 99.0
        after = regressor_features(score, self.aa["К-1"]["errors"], score.index)[0].loc[:end]
        pd.testing.assert_frame_equal(before, after)
        score.loc[end, "model_cutoff"] = end + pd.Timedelta("1h")
        with self.assertRaisesRegex(ValueError, "будущей"):
            validate_scores(score)

    def test_aft_raw_output_really_is_log_hours(self):
        from lib.threads import numerical_threads

        o = {**self.o, "iterations": 100, "learning_rate": 0.2}
        ix = pd.MultiIndex.from_arrays(
            [pd.date_range("2024-01-01", periods=50, freq="h"), ["К-1"] * 50],
            names=["time", "unit"],
        )
        x = pd.DataFrame(dict(value=np.arange(50) % 3), index=ix)
        m = pd.DataFrame(
            dict(duration_hours=100.0 + np.arange(50) % 3, outcome=1, cohort=np.arange(50)),
            index=ix,
        )
        with numerical_threads(1):
            model = SurvivalAFTModel(o).fit(x, m, [])
            cdf = model.cdf(x.iloc[:1], np.array([50.0, 100.0, 200.0]))[0]
        self.assertAlmostEqual(cdf[1], 0.5, delta=0.02)
        self.assertLess(cdf[0], cdf[1])
        self.assertLess(cdf[1], cdf[2])

    def test_export_and_predictions_survive_interrupted_reporting_without_refit(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            o = {**self.o, "models": ["SurvivalAFT"]}
            suite = TimeToFailureSuite(self.cfg, o, temp)
            with patch.object(TimeToFailureTrainer, "evaluate", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    suite.run(self.data, self.contexts, progress=lambda s: None)
            rows = pd.read_csv(Path(temp) / "lifetime_models.csv")
            self.assertEqual(set(rows.unit), set(self.contexts))
            for row in rows.itertuples():
                self.assertTrue(export_ready(row.model_dir, row.export_fingerprint))
            with patch("catboost.CatBoostRegressor.fit", side_effect=AssertionError("refit")):
                result = suite.run(self.data, self.contexts, progress=lambda s: None)
            self.assertTrue(result.status.eq("complete").all(), result.to_string())

    def test_native_export_matches_raw_inference_for_both_group_members(self):
        from lib.artifacts.serialization import load_artifact
        from lib.threads import numerical_threads

        for row in self.index.itertuples():
            package = load_artifact(Path(row.folder) / "trained.joblib")
            runtime = load_runtime(
                read_bundle(row.model_dir, capture=True), "lib", ".risk.lifetime.portable"
            )
            for unit in self.contexts:
                available = self.data.features.loc[
                    self.data.features.index.get_level_values("unit") == unit
                ]
                at = available.loc[
                    available.index.get_level_values("time")
                    >= pd.Timestamp(self.o["validation_end"])
                ].index[4][0]
                with numerical_threads(1):
                    actual = runtime.predict(
                        self.contexts[unit]["frame"],
                        unit,
                        at,
                        self.aa[unit]["scores"],
                        self.aa[unit]["errors"],
                    )
                    expected = predictions(
                        package["model"], available.loc[[(at, unit)], package["columns"]], self.o
                    )
                for c in ["predicted_hours", "conditional_hours", "risk_168h"]:
                    np.testing.assert_allclose(
                        actual[c].to_numpy(), expected[c].to_numpy(), equal_nan=True, atol=1e-10
                    )

    def test_standalone_export_loads_without_project_on_path(self):
        with tempfile.TemporaryDirectory() as temp:
            row = self.index.loc[self.index.model.eq("SurvivalAFT")].iloc[0]
            raw = Path(temp) / "raw.parquet"
            score = Path(temp) / "regressor.parquet"
            error = Path(temp) / "errors.parquet"
            self.contexts["К-2"]["frame"].to_parquet(raw)
            self.aa["К-2"]["scores"].to_parquet(score)
            self.aa["К-2"]["errors"].to_parquet(error)
            at = str(self.contexts["К-2"]["frame"].index[5000])
            code = """import sys,importlib.util,pandas as pd
from pathlib import Path
p=Path(sys.argv[1]); spec=importlib.util.spec_from_file_location('export',p/'model.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
model=m.load()
r=model.predict(pd.read_parquet(sys.argv[2]),'К-2',sys.argv[5],pd.read_parquet(sys.argv[3]),pd.read_parquet(sys.argv[4]))
assert r.status.iloc[0]=='predicted'
assert 'lib' not in sys.modules
print('portable ok')
"""
            completed = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-c",
                    code,
                    row.model_dir,
                    str(raw),
                    str(score),
                    str(error),
                    at,
                ],
                cwd=temp,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_report_embeds_pngs_and_never_fits(self):
        with (
            patch("catboost.CatBoostRegressor.fit", side_effect=AssertionError("fit")),
            patch("lib.reporting.lifetime.show_html") as show,
        ):
            summary = render_lifetime(self.root, self.aa)
        self.assertFalse(summary.empty)
        self.assertTrue(
            any("data:image/png;base64," in call.args[0] for call in show.call_args_list)
        )

    def test_median_not_invented_when_failure_probability_low(self):
        x = pd.DataFrame(dict(value=[0, 1]))
        meta = pd.DataFrame(dict(duration_hours=[50.0, 100.0], outcome=[2, 0], cohort=["a", "b"]))
        model = EmpiricalModel(self.o).fit(x, meta, [])
        p = predictions(model, x, self.o)
        self.assertTrue(p.predicted_hours.isna().all())
        self.assertTrue(p.probability_within_horizon.eq(0).all())

    def test_model_names_come_from_factory_and_options_are_validated(self):
        with self.assertRaises(ValueError):
            lifetime_options(dict(models=["unknown"]))
        with self.assertRaises(ValueError):
            lifetime_options(dict(embargo_hours=0))

    def test_training_sampler_keeps_calendar_days_for_microsecond_indexes(self):
        _, bounds = preparation_table(self.data, self.o)
        masks = temporal_split(self.data.meta, bounds, self.o)
        count = self.data.meta.loc[masks["train"]].groupby(level="unit").size()
        self.assertTrue(count.gt(30).all(), count.to_string())

    def test_missing_export_repairs_from_weights_without_telemetry(self):
        import shutil

        from lib.risk.lifetime.artifacts import saved_lifetime_exports

        row = self.index.loc[self.index.model.eq("SurvivalAFT")].iloc[0]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "version"
            shutil.copytree(row.folder, folder)
            (folder / "model/model.py").unlink()
            with patch("catboost.CatBoostRegressor.fit", side_effect=AssertionError("no refit")):
                records = saved_lifetime_exports(temp)
            self.assertEqual(set(records.unit), {"К-1", "К-2"})
            self.assertTrue(records.status.eq("ready").all(), records.to_string())

    def test_past_known_event_review_is_used_at_the_right_boundary(self):
        m = self.data.meta.loc[self.data.meta.outcome.eq(1)].head(1).copy()
        end = m.outcome_at.iloc[0]
        record = json.loads(m.event_record.iloc[0])
        record["documents"] = json.dumps([dict(type="Авария", start=str(end))])
        record["reviews"] = json.dumps(
            [dict(type="План", available_at=str(end + pd.Timedelta("20D")))]
        )
        m["event_record"] = json.dumps(record)
        m["label_known_at"] = end + pd.Timedelta("20D")
        m["outcome"] = 2
        o = {**self.o, "horizon_hours": 2000}
        y = targets(m, end + pd.Timedelta("1D"), o)
        self.assertEqual(y.outcome.iloc[0], 1)
        y = targets(m, end + pd.Timedelta("21D"), o)
        self.assertEqual(y.outcome.iloc[0], 2)

    def test_notebook_has_calls_and_settings_without_copied_implementation(self):
        import ast

        import nbformat

        notebook = nbformat.read(ROOT / "04_Время_до_аварии.ipynb", as_version=4)
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            tree = ast.parse(cell.source)
            self.assertFalse(
                any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in ast.walk(tree))
            )

    def test_unit_and_group_and_both_feature_variants_finish(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            o = {
                **self.o,
                "methods": ["unit", "group"],
                "models": ["CompetingRisk"],
                "feature_sets": ["sensors", "sensors_regressor"],
                "iterations": 3,
            }
            index = TimeToFailureSuite(self.cfg, o, temp).run(
                self.data, self.contexts, progress=lambda s: None
            )
            self.assertEqual(len(index), 6)
            self.assertTrue(index.status.eq("complete").all(), index.to_string())
            rows = pd.read_csv(Path(temp) / "classifier_models.csv")
            self.assertEqual(len(rows), 8)

    def test_incomplete_training_group_is_not_silently_reduced(self):
        from dataclasses import replace

        time = self.data.meta.index.get_level_values("time")
        units = self.data.meta.index.get_level_values("unit")
        take = (units != "К-2") | (time >= pd.Timestamp(self.o["validation_end"]))
        data = replace(
            self.data, features=self.data.features.loc[take], meta=self.data.meta.loc[take]
        )
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("catboost.CatBoostRegressor.fit", side_effect=AssertionError("must not fit")),
        ):
            o = {**self.o, "models": ["SurvivalAFT"]}
            result = TimeToFailureSuite(self.cfg, o, temp).run(
                data, self.contexts, progress=lambda s: None
            )
            self.assertEqual(result.status.iloc[0], "failed")
            self.assertIn("Не все котлы", result.reason.iloc[0])

    def test_actual_regressor_cache_and_final_timeline_are_both_supported(self):
        from lib.alarms.scoring import alarm_stream
        from lib.preprocessing.catalog import load_sources
        from lib.training.pipeline import run
        from test_runtime_performance import fixture as detector_fixture

        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            cfg = detector_fixture(temp)
            cfg.update(models=["AAKR", "CatBoost"], feature_sets=["related"])
            cfg["threshold_policy"]["methods"] = ["global"]
            result = run(cfg, train_classifiers=False)
            self.assertTrue(result["status"].status.eq("complete").all())
            contexts, _ = load_sources(cfg)
            for method in ("AAKR", "CatBoost"):
                o = {**self.o, "regressor_root": cfg["output"], "regressor_method": method}
                first, audit = load_regressor(contexts, o)
                self.assertEqual(audit.status.iloc[0], "ready")
                scores = first["К-1"]["scores"]
                self.assertEqual(scores.attrs["regressor_source"]["method"], method)
                expected = alarm_stream(scores.ratio.where(scores.eligible), cfg)[0].active
                np.testing.assert_array_equal(scores.alarm, expected)
                experiment = Path(audit.directory.iloc[0])
                original = experiment / "scored"
                backup = experiment / "scored_backup"
                self.assertEqual(original.resolve().parent, backup.resolve().parent)
                original.rename(backup)
                second, audit = load_regressor(contexts, o)
                self.assertEqual(audit.status.iloc[0], "ready")
                pd.testing.assert_series_equal(
                    second["К-1"]["scores"].ratio.dropna(), scores.ratio.dropna(), check_freq=False
                )

    def test_memory_limit_fails_explicitly_and_baseline_still_finishes(self):
        from lib.artifacts.serialization import load_artifact
        from lib.risk.lifetime.models import CompetingRiskModel

        row = self.index.loc[self.index.model.eq("CompetingRisk")].iloc[0]
        package = load_artifact(Path(row.folder) / "trained.joblib")
        model = CompetingRiskModel({**self.o, "max_matrix_mb": 0.00001})
        model.model, model.categorical = package["model"].model, package["model"].categorical
        x = self.data.features.iloc[:2][package["columns"]]
        with self.assertRaisesRegex(MemoryError, "лимит памяти"):
            model.cdf(x, np.arange(12, 241, 12))
        with tempfile.TemporaryDirectory() as temp:
            o = {**self.o, "models": ["CompetingRisk", "Empirical"], "max_expanded_rows": 1}
            index = TimeToFailureSuite(self.cfg, o, temp).run(
                self.data, self.contexts, progress=lambda s: None
            )
            self.assertEqual(index.loc[index.model.eq("CompetingRisk"), "status"].iloc[0], "failed")
            self.assertEqual(index.loc[index.model.eq("Empirical"), "status"].iloc[0], "complete")

    def test_previous_aakr_weight_names_load_without_refitting(self):
        from lib.artifacts.serialization import load_artifact
        from lib.risk.lifetime.artifacts import ensure_export
        from lib.threads import numerical_threads

        row = self.index.loc[self.index.model.eq("SurvivalAFT")].iloc[0]
        package = load_artifact(Path(row.folder) / "trained.joblib")
        rename = lambda c: c.replace("regressor::", "aakr::", 1)
        package["columns"] = [rename(c) for c in package["columns"]]
        package["schema"]["feature"] = package["schema"].feature.map(rename)
        package["model"].model.set_feature_names(package["columns"])
        old = {
            k.replace("regressor_", "aakr_", 1) if k.startswith("regressor_") else k: v
            for k, v in package["options"].items()
            if k not in {"regressor_method", "regressor_horizon"}
        }
        old["trigger"] = "aakr"
        old["feature_sets"] = ["sensors_aakr"]
        package["options"], package["feature_set"] = old, "sensors_aakr"
        package["aakr_history_start"] = package.pop("regressor_history_start")
        for key in ("regressor_source", "regressor_sources", "source_id"):
            package.pop(key, None)
        package["deployment_preparation"].pop("regressor_sources", None)
        at = self.data.features.loc[
            self.data.features.index.get_level_values("time")
            >= pd.Timestamp(self.o["validation_end"])
        ].index[4][0]
        legacy_scores = self.aa["К-1"]["scores"].copy()
        legacy_scores.attrs = {}
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("catboost.CatBoostRegressor.fit", side_effect=AssertionError("refit")),
            numerical_threads(1),
        ):
            status = ensure_export(package, temp)
            runtime = load_runtime(
                read_bundle(status["model_dir"], capture=True), "lib", ".risk.lifetime.portable"
            )
            actual = runtime.predict(
                self.contexts["К-1"]["frame"],
                "К-1",
                at,
                aakr_scores=legacy_scores,
                aakr_errors=self.aa["К-1"]["errors"],
            )
            x = self.data.features.loc[[(at, "К-1")]].rename(columns=rename)[package["columns"]]
            expected = predictions(package["model"], x, self.o)
            np.testing.assert_allclose(actual.risk_168h, expected.risk_168h, atol=1e-10)

    def test_registered_source_needs_no_builder_in_portable_inference(self):
        from lib.inference.loader import load_lifetime
        from lib.models.registry import ModelFactory
        from lib.threads import numerical_threads

        name = "ExternalDetector"
        o = {**self.o, "regressor_method": name, "models": ["SurvivalAFT"], "iterations": 3}
        streams = {}
        for unit, item in self.aa.items():
            identity = {
                **source_spec(o),
                "unit": unit,
                "experiment": "registered_source",
                "selection_id": source_id(o),
            }
            streams[unit] = dict(
                source=identity, scores=item["scores"].copy(), errors=item["errors"].copy()
            )
            for key in ("scores", "errors"):
                streams[unit][key].attrs["regressor_source"] = identity
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            with patch.dict(ModelFactory._extensions, clear=True):
                ModelFactory.register(name, lambda spec, cfg: None, variant="related")
                data = LifetimeDataset.prepare(
                    self.contexts, self.cfg, o, streams, progress=lambda s: None
                )
                index = TimeToFailureSuite(self.cfg, o, temp).run(
                    data, self.contexts, progress=lambda s: None
                )
            self.assertNotIn(name, ModelFactory.known_methods())
            self.assertTrue(index.status.eq("complete").all(), index.to_string())
            runtime = load_lifetime(index.model_dir.iloc[0])
            at = data.features.loc[
                (data.features.index.get_level_values("unit") == "К-1")
                & (
                    data.features.index.get_level_values("time")
                    >= pd.Timestamp(o["validation_end"])
                )
            ].index[3][0]
            with numerical_threads(1):
                result = runtime.predict(
                    self.contexts["К-1"]["frame"],
                    "К-1",
                    at,
                    streams["К-1"]["scores"],
                    streams["К-1"]["errors"],
                )
            self.assertEqual(result.status.iloc[0], "predicted")


if __name__ == "__main__":
    unittest.main()
