"""Conditional thresholds: temporal isolation, safety, plots and native export."""

import copy
import io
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
import lib.reporting.detector_reports as DR
from lib.alarms.scoring import alarm_stream
from lib.alarms.thresholds import (
    apply_thresholds,
    calibration_parts,
    fit_thresholds,
    threshold_series,
)
from lib.config import load
from lib.inference.runtime import Model
from lib.models import NormalModel
from lib.preprocessing.catalog import load_sources
from lib.reporting.live import LiveTrainingReport
from lib.training.pipeline import calibration_errors, run, update_at
from lib.training.scoring import score_context
from lib.training.specifications import experiments
from test_direct_risk import context
from test_runtime_performance import fixture


def prepared():
    c, cfg = context(1600)
    rng = np.random.default_rng(37)
    ix = c["frame"].index
    values = 100 + 100 * (np.arange(len(ix)) % 100) / 99
    c["frame"]["load"] = values
    c["cleaned"]["load"] = values
    cfg = load(
        overrides={
            **cfg,
            "calibration_rows": 40,
            "persist_hours": 1,
            "merge_hours": 0,
            "alarm_budgets": [60.0],
            "alarm_budget": 60.0,
            "max_background_fraction": 0.2,
            "threshold_policy": dict(
                quantile=0.9,
                min_fit_rows=60,
                min_conformal_rows=40,
                min_budget_rows=40,
                min_regime_rows=8,
                iterations=20,
                load_bins=2,
            ),
        }
    )
    score = pd.Series((0.3 + values[:1200] / 100) * rng.uniform(0.5, 1.5, 1200), index=ix[:1200])
    data = pd.DataFrame(
        dict(score=score, smoothed=score.rolling(3, min_periods=1).mean(), coverage=1.0)
    )
    parts = calibration_parts(data.index, cfg)
    flat, packs = fit_thresholds({"mean::instant": data}, c, cfg, parts)
    state = dict(thresholds={"К-1": flat}, adaptive_thresholds={"К-1": packs})
    return c, cfg, data, parts, state


class ThresholdPolicyTests(unittest.TestCase):
    def test_all_methods_are_separate_and_thresholds_depend_on_context(self):
        c, cfg, data, parts, state = prepared()
        self.assertEqual(
            set(state["thresholds"]["К-1"]),
            {
                "mean::instant",
                "regime::mean::instant",
                "quantile::mean::instant",
                "conformal::mean::instant",
            },
        )
        for name in state["thresholds"]["К-1"]:
            threshold, status = threshold_series(state, c, name, 60.0, cfg)
            self.assertTrue(np.isfinite(threshold).all())
            self.assertTrue(threshold.gt(0).all())
            if name.startswith("quantile"):
                self.assertIn("quantile", set(status))
                self.assertGreater(threshold.nunique(), 1)
        self.assertLess(data.index[parts.eq("fit")].max(), data.index[parts.eq("conformal")].min())
        self.assertLess(
            data.index[parts.eq("conformal")].max(), data.index[parts.eq("budget")].min()
        )

    def test_unseen_regimes_use_explicit_global_fallback_and_future_does_not_change_past(self):
        c, cfg, data, parts, state = prepared()
        before, status = threshold_series(state, c, "quantile::mean::instant", 60.0, cfg)
        changed = copy.deepcopy(c)
        changed["cleaned"].loc[changed["cleaned"].index[1200] :, "load"] = 10000
        after, status = threshold_series(state, changed, "quantile::mean::instant", 60.0, cfg)
        pd.testing.assert_series_equal(before.iloc[:1200], after.iloc[:1200])
        self.assertTrue(status.iloc[1200:].eq("fallback_unseen_or_missing_context").all())
        self.assertTrue(
            after.iloc[1200:]
            .eq(state["thresholds"]["К-1"]["mean::instant"]["60.0"]["threshold"])
            .all()
        )
        changed["cleaned"]["temperature"] += 100000
        pd.testing.assert_series_equal(
            after, threshold_series(state, changed, "quantile::mean::instant", 60.0, cfg)[0]
        )

    def test_short_history_never_discards_the_global_result(self):
        c, cfg, data, parts, state = prepared()
        small = data.iloc[:50]
        labels = calibration_parts(small.index, cfg)
        flat, packs = fit_thresholds({"mean::instant": small}, c, cfg, labels)
        self.assertEqual(len(flat), 4)
        self.assertTrue(np.isfinite(flat["mean::instant"]["60.0"]["threshold"]))
        for name in ("regime", "quantile", "conformal"):
            self.assertFalse(packs["mean::instant"][name]["available"])
            self.assertIn("insufficient", flat[name + "::mean::instant"]["60.0"]["status"])

    def test_budget_is_checked_after_clipping_and_all_methods_share_the_score(self):
        c, cfg, data, parts, state = prepared()
        expanded, _ = apply_thresholds(
            {"mean::instant": data},
            {"mean::instant": pd.DataFrame(index=data.index)},
            state,
            c,
            cfg,
        )
        for name, frame in expanded.items():
            pd.testing.assert_series_equal(frame.smoothed, data.smoothed)
            if name == "mean::instant":
                continue
            method = name.split("::", 1)[0]
            pack = state["adaptive_thresholds"]["К-1"]["mean::instant"][method]
            meta = pack["budgets"]["60.0"]
            if meta["status"] != "calibrated":
                continue
            ratio = frame.loc[parts.eq("budget"), "ratio"]
            stream, _ = alarm_stream(ratio, cfg)
            hours = ratio.notna().sum() * pd.Timedelta(cfg["step"]) / pd.Timedelta("1h")
            self.assertLessEqual(stream.notification.sum() * 720 / hours, 60.0 + 1e-9)
            self.assertLessEqual(stream.active.mean(), cfg["max_background_fraction"] + 1e-9)

    def test_transfer_uses_donor_policy_without_recipient_labels(self):
        c, cfg, data, parts, state = prepared()
        recipient = copy.deepcopy(c)
        recipient["unit"] = "К-2"
        source = threshold_series(state, c, "quantile::mean::instant", 60.0, cfg)[0]
        transferred, status = threshold_series(
            state, recipient, "quantile::mean::instant", 60.0, cfg
        )
        pd.testing.assert_series_equal(source, transferred)
        self.assertTrue(status.str.startswith("donor:").all())
        recipient["frame"]["Состояние"] = "Аварийный ремонт"
        pd.testing.assert_series_equal(
            transferred, threshold_series(state, recipient, "quantile::mean::instant", 60.0, cfg)[0]
        )

    def test_calibration_floor_uses_only_the_early_partition(self):
        from test_target_training import sample

        x, y, cfg = sample()
        model = NormalModel("CatBoost", cfg).fit_initial(x.iloc[:70], y.iloc[:70])
        future = y.iloc[70:].copy()
        future.iloc[30:] += 10000
        calibration_errors(model, x.iloc[70:], future, fit_index=x.iloc[70:100].index)
        self.assertTrue(np.max(model.floor) < 100)

    def test_live_block_writes_four_graphs_and_four_metric_rows(self):
        from types import SimpleNamespace

        c, cfg, data, parts, state = prepared()
        cfg["first_test"] = str(data.index[0])
        views, _ = apply_thresholds(
            {"mean::instant": data},
            {"mean::instant": pd.DataFrame(index=data.index)},
            state,
            c,
            cfg,
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg["output"] = tmp
            report = LiveTrainingReport(cfg, dict(show_risk=False, view="mean::instant"))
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
            report.month(
                "experiment",
                spec,
                1,
                {"К-1": {v: [frame] for v, frame in views.items()}},
                {"К-1": c},
                progress,
            )
            panel = report.panels[("experiment", "К-1")]
            self.assertEqual(len(panel.timelines), 4)
            self.assertEqual(len(list(panel.directory.glob("training_plot*.png"))), 4)
            self.assertEqual(len(pd.read_csv(panel.directory / "live_threshold_metrics.csv")), 4)

    def test_pipeline_exports_all_methods_and_changes_policy_without_retraining(self):
        import matplotlib

        matplotlib.use("Agg")
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            cfg = fixture(tmp)
            cfg.update(
                feature_sets=["conditions"],
                validate_candidate=False,
                threshold_policy=dict(methods=["global"]),
            )
            contexts, _ = load_sources(load(overrides=cfg))
            with patch(
                "lib.training.pipeline.load_sources",
                side_effect=AssertionError("Duplicate preparation forbidden"),
            ):
                first = run(cfg, train_classifiers=False, contexts=contexts)
            self.assertTrue(first["status"].status.eq("complete").all())
            cfg["threshold_policy"] = dict(
                min_fit_rows=24,
                min_conformal_rows=24,
                min_budget_rows=24,
                min_regime_rows=6,
                iterations=10,
                quantile=0.9,
            )
            with (
                patch.object(
                    NormalModel,
                    "fit_initial",
                    side_effect=AssertionError("Regressor refit forbidden"),
                ),
                patch.object(
                    NormalModel,
                    "candidate",
                    side_effect=AssertionError("Regressor continuation forbidden"),
                ),
                patch(
                    "lib.training.pipeline.load_sources",
                    side_effect=AssertionError("Duplicate preparation forbidden"),
                ),
            ):
                result = run(
                    cfg,
                    train_classifiers=False,
                    contexts=contexts,
                    live_options={"show_risk": False, "update_every_months": 2},
                )
            self.assertTrue(
                result["status"].status.eq("complete").all(), result["status"].to_string()
            )
            self.assertTrue(result["live_report"].panels)
            self.assertFalse(result["live_report"].warnings)
            directory = next((Path(cfg["output"]) / "experiments").glob("*")) / "К-1"
            self.assertTrue((directory / "quantile__mean__instant__1.0.parquet").is_file())
            self.assertEqual(len(list(directory.glob("training_plot*.png"))), 4)
            model = Model(directory / "model")
            contexts, _ = load_sources(cfg)
            with (
                patch(
                    "lib.risk.residual_dataset.alarm_features",
                    side_effect=AssertionError("No risk head; no risk features"),
                ),
                patch.object(
                    model.state["reference"],
                    "errors",
                    side_effect=AssertionError("Unneeded reference prediction"),
                ),
            ):
                output = model.score(
                    contexts["К-1"]["frame"], period_start=contexts["К-1"]["frame"].index[-100]
                )
            self.assertIn(("quantile::mean::instant", "порог"), output.hourly.columns)
            with patch.object(DR, "show_html"):
                summary = DR.render_detector_results(
                    cfg,
                    contexts,
                    {"views": ["mean::instant"], "budgets": [1.0], "sensors": ["pressure"]},
                )
            self.assertTrue(summary.view.str.startswith("quantile::").any())
            self.assertTrue(list((directory / "notebook_report").rglob("timeline.png")))

    def test_related_correction_and_adaptive_thresholds_share_the_full_calibration_path(self):
        from lib.threads import numerical_threads

        with tempfile.TemporaryDirectory() as tmp:
            cfg = fixture(tmp)
            cfg = load(
                overrides={
                    **cfg,
                    "models": ["CatBoostCorrection"],
                    "feature_sets": ["related"],
                    "threshold_policy": dict(
                        min_fit_rows=24,
                        min_conformal_rows=24,
                        min_budget_rows=24,
                        min_regime_rows=6,
                        iterations=10,
                        quantile=0.9,
                    ),
                }
            )
            contexts, _ = load_sources(cfg)
            spec = next(s for s in experiments(cfg) if s["method"] == "MSET+CatBoostCorrection")
            with numerical_threads(1):
                state, audit = update_at(contexts, spec, pd.Timestamp("2024-04-01"), cfg)
                self.assertIsNotNone(state, audit)
                views, _, _, _ = score_context(
                    state, contexts["К-1"], spec, cfg, with_features=False
                )
            self.assertIn("quantile::mean::instant", views)
            self.assertTrue(views["mean::instant"].score.notna().any())
            pd.testing.assert_series_equal(
                views["mean::instant"].smoothed, views["quantile::mean::instant"].smoothed
            )


if __name__ == "__main__":
    unittest.main()
