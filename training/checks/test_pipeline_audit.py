"""Regression checks for causal ordering, bounded concurrency and avoided work."""

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks"), str(ROOT / "data_tools")]
from lib.alarms.thresholds import _known, _regime_keys, _shape, apply_thresholds, fit_thresholds
from lib.artifacts.publication import newer_export, record_export
from lib.config import load
from lib.preprocessing.catalog import load_sources, prepared_sources_valid
from lib.reporting.importance import write_regressor_importance
from test_runtime_performance import fixture
from test_threshold_policy import prepared


class PipelineAuditTests(unittest.TestCase):
    def test_prepared_sources_reuse_requires_unchanged_files_and_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load(overrides=fixture(tmp))
            contexts, _ = load_sources(cfg)
            self.assertTrue(prepared_sources_valid(contexts, cfg))
            changed = copy.deepcopy(cfg)
            changed["threshold_policy"]["workers"] = 1
            self.assertTrue(prepared_sources_valid(contexts, changed))
            changed["run_thresholds"]["К-1"] = 999
            self.assertFalse(prepared_sources_valid(contexts, changed))
            shortened = {
                u: {k: v for k, v in c.items() if k != "quality"} for u, c in contexts.items()
            }
            self.assertFalse(prepared_sources_valid(shortened, cfg))
            roles = Path(cfg["sensor_file"])
            old = roles.read_bytes()
            roles.write_bytes(old + b" ")
            self.assertFalse(prepared_sources_valid(contexts, cfg))
            roles.write_bytes(old)
            source = Path(contexts["К-1"]["path"])
            stat = source.stat()
            os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
            self.assertFalse(prepared_sources_valid(contexts, cfg))

    def test_parallel_thresholds_match_serial_and_predict_once_per_query(self):
        from catboost import CatBoostRegressor

        c, cfg, data, parts, state = prepared()
        cfg["alarm_budgets"] = [30.0, 60.0]
        cfg["threads"] = 2
        views = {"mean::instant": data, "max::instant": data.copy()}
        cfg["threshold_policy"]["workers"] = 1
        serial, serial_packs = fit_thresholds(views, c, cfg, parts)
        original = CatBoostRegressor.predict
        calls = []

        def predict(model, *args, **kwargs):
            calls.append((id(model), len(args[0])))
            return original(model, *args, **kwargs)

        cfg["threshold_policy"]["workers"] = 2
        with patch.object(CatBoostRegressor, "predict", predict):
            flat, packs = fit_thresholds(views, c, cfg, parts)
        self.assertEqual(len(calls), 4)  # Two views, each independent conformal and budget query.
        self.assertEqual(list(flat), list(serial))
        for view in flat:
            for budget in flat[view]:
                self.assertEqual(flat[view][budget]["status"], serial[view][budget]["status"])
                self.assertAlmostEqual(
                    flat[view][budget]["threshold"], serial[view][budget]["threshold"], places=6
                )
        state = dict(thresholds={"К-1": flat}, adaptive_thresholds={"К-1": packs})
        calls.clear()
        with patch.object(CatBoostRegressor, "predict", predict):
            expanded, _ = apply_thresholds(
                views, {v: pd.DataFrame(index=data.index) for v in views}, state, c, cfg
            )
        self.assertEqual(len(calls), 2)  # Shared quantile model across methods and budgets.
        self.assertEqual(len(expanded), 8)
        self.assertTrue(all(p["quantile"]["threads"] == 1 for p in packs.values()))

    def test_conformal_offset_is_added_to_same_clipped_base_as_calibration(self):
        x = pd.DataFrame({"load": [100.0]})
        model = SimpleNamespace(predict=lambda *a, **k: np.array([-2.0]))
        pack = dict(method="conformal", model=model, columns=["load"], threads=1, offset=0.7)
        self.assertAlmostEqual(_shape(pack, x).iloc[0], 0.700000001)

    def test_unseen_combination_of_known_states_falls_back(self):
        x = pd.DataFrame({"load": [100.0, 100.0], "a": ["on", "off"], "b": ["off", "on"]})
        pack = dict(
            load="load",
            edges=[100.0],
            categorical=["a", "b"],
            regime_categories=["a", "b"],
            support={"load": [100.0, 100.0], "a": ["on", "off"], "b": ["on", "off"]},
        )
        pack["supported_regimes"] = list(_regime_keys(x, pack))
        query = x.iloc[:1].copy()
        query["b"] = "on"
        self.assertFalse(_known(query, pack).iloc[0])

    def test_unchanged_weights_reuse_importance_but_new_weights_do_not(self):
        table = pd.DataFrame(
            [
                dict(
                    target="sensor",
                    feature="load",
                    importance_percent=100.0,
                    status="available",
                    method="PredictionValuesChange",
                    problem="",
                )
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "01"
            second = Path(tmp) / "02"
            third = Path(tmp) / "03"
            with patch(
                "lib.reporting.importance.regressor_importance", return_value=table
            ) as native:
                write_regressor_importance(None, first, "a", weights_token="weights-a")
                write_regressor_importance(
                    None, second, "b", previous=first, weights_token="weights-a"
                )
                self.assertEqual(native.call_count, 1)
                delta = pd.read_csv(second / "feature_importance_delta.csv")
                self.assertTrue(delta.delta_percentage_points.eq(0).all())
                write_regressor_importance(
                    None, third, "c", previous=second, weights_token="weights-b"
                )
                self.assertEqual(native.call_count, 2)

    def test_initial_reference_uses_same_single_calibration_prediction(self):
        from lib.threads import numerical_threads
        from lib.training import pipeline

        with tempfile.TemporaryDirectory() as tmp:
            cfg = load(overrides={**fixture(tmp), "threshold_policy": dict(methods=["global"])})
            contexts, _ = load_sources(cfg)
            spec = next(pipeline.experiments(cfg))
            from lib.models import calibration

            original = calibration.fit_residual_calibration
            with (
                numerical_threads(1),
                patch.object(calibration, "fit_residual_calibration", wraps=original) as prediction,
            ):
                state, audit = pipeline.update_at(contexts, spec, pd.Timestamp("2024-04-01"), cfg)
            self.assertIsNotNone(state, audit)
            self.assertEqual(prediction.call_count, 1)
            np.testing.assert_array_equal(state["model"].floor, state["reference"].floor)
            self.assertIsNot(state["model"], state["reference"])
            with (
                patch.object(
                    __import__("lib.models.sampling", fromlist=["balanced_rows"]),
                    "balanced_rows",
                    side_effect=AssertionError("No sampling during recalibration"),
                ),
                numerical_threads(1),
            ):
                refreshed, audit = pipeline.update_at(
                    contexts, spec, pd.Timestamp("2024-04-01"), cfg, state, recalibrate_only=True
                )
            self.assertEqual(refreshed["weights_revision"], state["weights_revision"])

    def test_live_end_limits_metrics_and_risk_table_does_not_replace_them(self):
        import lib.reporting.detector_reports as DR
        from lib.reporting.live import LiveTrainingReport

        c, cfg, data, parts, state = prepared()
        cfg["first_test"] = str(data.index[0])
        end = data.index[400]
        views, _ = apply_thresholds(
            {"mean::instant": data},
            {"mean::instant": pd.DataFrame(index=data.index)},
            state,
            c,
            cfg,
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg["output"] = tmp
            report = LiveTrainingReport(cfg, dict(show_risk=False, end=str(end)))
            progress = SimpleNamespace(view=None, detail="", set_detail=lambda value: None)
            spec = dict(
                method="CatBoost",
                variant="conditions",
                scenario="local",
                recipients=["К-1"],
                sources=["К-1"],
                horizon=0,
            )
            report.start("experiment", spec, {"К-1": c}, [data.index[0]], progress)
            panel = report.panels[("experiment", "К-1")]
            panel.table = Mock()
            panel.directory.mkdir(parents=True)
            pd.DataFrame([{"head": "risk_168h", "precision": 0.5}]).to_csv(
                panel.directory / "risk_metrics.csv", index=False
            )
            with patch(
                "lib.alarms.evaluation.hourly_examples", wraps=DR.hourly_examples
            ) as examples:
                report.month(
                    "experiment",
                    spec,
                    1,
                    {"К-1": {v: [frame] for v, frame in views.items()}},
                    {"К-1": c},
                    progress,
                )
            self.assertEqual(examples.call_count, 4)
            self.assertTrue(
                all(
                    call.kwargs["end"] == end + pd.Timedelta(cfg["step"])
                    for call in examples.call_args_list
                )
            )
            html = panel.table.update.call_args.args[0].data
            metrics = html.split("Метрики всех способов порога</summary>", 1)[1]
            self.assertIn("quantile::mean::instant", metrics)
            self.assertNotIn("risk_168h", metrics)

    def test_historical_replay_preserves_latest_export_and_index(self):
        from synthetic_data import detector_manifest_fixture

        with tempfile.TemporaryDirectory() as tmp:
            current = Path(tmp) / "model"
            detector_manifest_fixture(current)
            self.assertTrue(newer_export(current, "2025-05-01"))
            self.assertFalse(newer_export(current, "2025-06-01"))
            spec = dict(method="CatBoost", scenario="local", variant="conditions")
            record_export(
                tmp,
                "experiment",
                "К-1",
                spec,
                {"cutoff": "2025-05-01"},
                "2025-05-01",
                current,
                Path(tmp) / "model_history" / "2025-05",
            )
            row = pd.read_csv(Path(tmp) / "models.csv").iloc[0]
            self.assertEqual(pd.Timestamp(row.model_cutoff), pd.Timestamp("2025-06-01"))
            self.assertEqual(Path(row.history_dir).name, "2025-06")

    def test_notebook_reuses_preparation_and_passes_live_options(self):
        import ast

        book = json.loads((ROOT / "02_Регрессоры.ipynb").read_text(encoding="utf-8"))
        calls = []
        for cell in book["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            compile(source, "<02>", "exec")
            if "LF.run(" in source:
                calls.extend(
                    n
                    for n in ast.walk(ast.parse(source))
                    if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "run"
                    and isinstance(n.func.value, ast.Name)
                    and n.func.value.id == "LF"
                )
        self.assertTrue(calls)
        for call in calls:
            arguments = {k.arg: k.value for k in call.keywords}
            self.assertIn("live_options", arguments)
            self.assertEqual(ast.unparse(arguments["contexts"]), "CONTEXTS")

    def test_vectorized_weekly_interval_matches_original_sampling(self):
        from lib.training.comparison import _weekly_rate_interval

        blocks = pd.DataFrame({"notification": [0, 1, 4, 3, 0], "valid": [168, 130, 160, 140, 80]})
        rng = np.random.default_rng(42)
        original = []
        for _ in range(300):
            sample = blocks.iloc[rng.integers(0, len(blocks), len(blocks))]
            original.append(float(sample.notification.sum() * 720 / (sample.valid.sum() * 0.5)))
        np.testing.assert_allclose(
            _weekly_rate_interval(blocks, 0.5, 42),
            np.quantile(original, [0.025, 0.975]),
            rtol=0,
            atol=0,
        )

    def test_comparison_ignores_failed_and_unselected_old_outputs(self):
        from lib.training.comparison import common_comparison

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, unit in [("failed", "К-1"), ("not_selected", "К-2")]:
                path = root / "experiments" / name / unit
                path.mkdir(parents=True)
                (path.parent / "experiment.json").write_text(
                    json.dumps(
                        dict(recipients=[unit], sources=[unit], group="test", scenario="local")
                    )
                )
                # Any attempt to read a stale timeline would fail the check.
                (path / "mean__instant__1.0.parquet").write_bytes(b"stale")
            pd.DataFrame([dict(experiment="failed", unit="К-1", status="failed")]).to_csv(
                root / "status.csv", index=False
            )
            cfg = load()
            result = common_comparison(root, {"К-1": {}}, cfg)
            self.assertTrue(result.empty)

    def test_detector_matrix_initial_fit_calibration_and_score(self):
        from lib.config import experiments
        from lib.threads import numerical_threads
        from lib.training.pipeline import score_month, update_at

        with tempfile.TemporaryDirectory() as tmp:
            cfg = load(
                overrides={
                    **fixture(tmp),
                    "models": ["AAKR", "MSET", "CatBoostMulti", "CatBoostCorrection"],
                    "feature_sets": ["conditions", "related"],
                    "threads": 2,
                    "validate_candidate": False,
                    "threshold_policy": dict(
                        min_fit_rows=24,
                        min_conformal_rows=24,
                        min_budget_rows=24,
                        min_regime_rows=6,
                        iterations=3,
                        quantile=0.9,
                    ),
                }
            )
            contexts, _ = load_sources(cfg)
            specs = list(experiments(cfg))
            self.assertEqual(len(specs), 11)
            with numerical_threads(2):
                for spec in specs:
                    with self.subTest(method=spec["method"], variant=spec["variant"]):
                        cutoff = pd.Timestamp("2024-04-01")
                        state, audit = update_at(contexts, spec, cutoff, cfg)
                        self.assertIsNotNone(state, audit)
                        month = score_month(
                            state,
                            contexts["К-1"],
                            spec,
                            cfg,
                            cutoff,
                            pd.Timestamp("2024-05-01"),
                            with_features=False,
                        )
                        self.assertTrue(month["views"]["mean::instant"].score.notna().any())
                        self.assertIn("quantile::mean::instant", month["views"])
                        pd.testing.assert_series_equal(
                            month["views"]["mean::instant"].smoothed,
                            month["views"]["quantile::mean::instant"].smoothed,
                        )


if __name__ == "__main__":
    unittest.main()
