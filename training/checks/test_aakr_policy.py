"""Seasonal dictionaries, independent tuning, robust faults and portable inference."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]
from lib.reporting.conditions import diagnostics_for_model
from lib.config import load
from lib.models.aakr_memory import memory_table, select_memory
from lib.models.aakr_policy import options
from lib.models.registry import ModelFactory
from lib.models.sampling import balanced_rows
from lib.models.snapshots import snapshot_model
from lib.threads import numerical_threads
from lib.training.aakr import reserve_tuning
from lib.training.partitioning import partition_history
from lib.training.updates import update_candidate
from test_runtime_performance import fixture
from test_target_training import sample


class AAKRPolicyTests(unittest.TestCase):
    def test_fault_probe_is_bounded_and_freezes_each_units_own_value(self):
        from types import SimpleNamespace

        from lib.models.aakr_runtime import fault_probe

        ix = pd.MultiIndex.from_product(
            [pd.date_range("2024-01-01", periods=96, freq="h"), ["A", "B"]],
            names=["time", "unit"],
        )
        f = pd.DataFrame({"load": 150.0}, index=ix)
        values = np.repeat(np.arange(96), 2) + np.tile([0, 1000], 96)
        y = pd.DataFrame(
            {"first": values, "middle": values * 2, "last": values * 3}, index=ix, dtype=float
        )
        captured = []

        def expected(features, actual):
            captured.append(actual.copy())
            return actual.copy(), actual.copy()

        model = SimpleNamespace(expected=expected, target_kinds={})
        result = fault_probe(model, f, y, y, pd.Series(1.0, index=y.columns))
        self.assertEqual(len(captured), 1)
        injected = captured[0]
        self.assertEqual(len(injected), 48)
        ranks = pd.DatetimeIndex(injected.index.get_level_values("time")).unique()
        for j, c in enumerate(y):
            freeze_time = ranks[3 * j + 2]
            self.assertEqual(injected.loc[(freeze_time, "A"), c], y.loc[(ix[0][0], "A"), c])
            self.assertEqual(injected.loc[(freeze_time, "B"), c], y.loc[(ix[0][0], "B"), c])
            self.assertGreater(injected.loc[(ranks[3 * j], "A"), c], y.loc[(ranks[3 * j], "A"), c])
        self.assertTrue(all(np.isfinite(s).all() for s in result))

    def test_identical_contexts_are_neighbors_and_pooled_tuning_counts_moments(self):
        x, y, cfg = sample()
        x["load"] = 150.0
        x["state"] = "on"
        cfg = load(overrides={**cfg, "aakr_policy": {"bandwidth": "adaptive"}})
        m = ModelFactory.create(dict(method="AAKR", variant="related"), cfg).fit_initial(x, y)
        self.assertIsNotNone(m.aakr_density_reference)
        self.assertLess(m.aakr_support_limit, 1e-4)
        future = pd.date_range(x.index.max() + pd.Timedelta("25h"), periods=12, freq="h")
        ix = pd.MultiIndex.from_product([future, ["A", "B"]], names=["time", "unit"])
        f = pd.DataFrame({"load": 150.0, "state": "on"}, index=ix)
        targets = pd.DataFrame(1.0, index=ix, columns=y.columns)
        m.tune_bandwidth(f, targets)
        self.assertEqual(m.aakr_tuning, [])

    def test_sparse_updates_keep_fresh_norm_instead_of_spending_it_on_tuning(self):
        cfg = load(overrides={"min_train_rows": 10, "min_sensor_rows": 10})
        for new_hours in (24, 48, 72, 120):
            ix = pd.MultiIndex.from_product(
                [pd.date_range("2024-01-01", periods=100 + new_hours, freq="h"), ["A"]],
                names=["time", "unit"],
            )
            f = pd.DataFrame({"load": 150.0}, index=ix)
            fit, tuning, _ = reserve_tuning(
                f, np.ones(len(f), bool), cfg, {"ingested": set(ix[:100])}
            )
            self.assertGreaterEqual(int(fit[100:].sum()), new_hours // 2)
            self.assertFalse((fit & tuning).any())
            if new_hours <= 72:
                self.assertFalse(tuning.any())

    def test_memory_uses_output_geometry_and_spreads_constant_ties(self):
        ix = pd.date_range("2024-01-01", periods=200, freq="h")
        f = pd.DataFrame({"load": 150.0}, index=ix)
        y = pd.DataFrame(np.zeros((200, 40)), index=ix)
        y.iloc[90:110, -1] = 100.0
        o = options({"memory_rows": 12, "diversity_candidates": 200})
        positions = select_memory(f, o, y)
        self.assertTrue(((positions >= 90) & (positions < 110)).any())
        constant = select_memory(f, o)
        self.assertTrue(((constant > 50) & (constant < 150)).any())
        self.assertEqual(len(np.unique(positions)), 12)

    def test_missing_context_rare_modes_and_exact_copies_remain_finite(self):
        from lib.models.aakr_runtime import context_distance, query_context

        x, y, cfg = sample()
        cfg = load(
            overrides={
                **cfg,
                "aakr_policy": {"bandwidth": "adaptive", "memory_rows": 150, "regime_gate": True},
            }
        )
        x["state"] = "common"
        x.iloc[-2:, x.columns.get_loc("state")] = "rare"
        m = ModelFactory.create(dict(method="AAKR", variant="conditions"), cfg).fit_initial(x, y)
        # A missing condition in one historic row must not poison all distances.
        numeric = m.aakr_context_columns[0]
        m.memory_f.iloc[0, m.memory_f.columns.get_loc(numeric)] = np.nan
        distance, allowed = context_distance(m, x.iloc[-2:])
        self.assertFalse(np.isnan(distance).any())
        offset, h, diagnostics = query_context(m, x.iloc[-2:])
        self.assertTrue(np.isfinite(h).all())
        self.assertTrue(diagnostics.aakr_supported.all())
        self.assertTrue(np.isfinite(offset).any(axis=1).all())
        self.assertEqual(int(allowed.sum(axis=1).min()), 2)
        p, _ = m.expected(x.iloc[-2:], y.iloc[-2:])
        self.assertTrue(np.isfinite(p).all().all())

    def test_tuning_coverage_cannot_hide_unpredicted_hours(self):
        from unittest.mock import patch

        x, y, cfg = sample()
        cfg = load(overrides={**cfg, "aakr_policy": {"h_grid": [0.7]}})
        m = ModelFactory.create(dict(method="AAKR", variant="conditions"), cfg).fit_initial(
            x.iloc[:75], y.iloc[:75]
        )
        original = m.expected

        def partial(f, actual, **kwargs):
            p, s = original(f, actual, **kwargs)
            p.iloc[: int(len(p) * 0.4)] = np.nan
            return p, s

        with patch.object(m, "expected", side_effect=partial):
            m.tune_bandwidth(x.iloc[125:], y.iloc[125:])
        self.assertLess(m.aakr_tuning[0]["coverage"], 0.7)
        self.assertEqual(m.aakr_tuning_status, "retained_insufficient_support")
        ix = pd.MultiIndex.from_product([x.index[125:], ["A", "B"]], names=["time", "unit"])
        f = pd.DataFrame(np.repeat(x.iloc[125:].to_numpy(), 2, axis=0), index=ix, columns=x.columns)
        f["load"] = f["load"].astype(float)
        actual = pd.DataFrame(
            np.repeat(y.iloc[125:].to_numpy(), 2, axis=0), index=ix, columns=y.columns
        )

        def missing_unit(features, targets, **kwargs):
            p, s = original(features, targets, **kwargs)
            p.loc[p.index.get_level_values("unit") == "B"] = np.nan
            return p, s

        with patch.object(m, "expected", side_effect=missing_unit):
            m.tune_bandwidth(f, actual)
        self.assertEqual(m.aakr_tuning[0]["coverage"], 0.0)

    def test_incomplete_related_vectors_keep_support_schema(self):
        x, y, cfg = sample()
        m = ModelFactory.create(dict(method="AAKRRobust", variant="related"), cfg).fit_initial(x, y)
        actual = y.iloc[:4].copy()
        actual.iloc[:, 0] = np.nan
        p, _ = m.expected(x.iloc[:4], actual)
        diagnostics = pd.DataFrame(p.attrs["aakr_support"])
        self.assertEqual(len(diagnostics), 4)
        self.assertFalse(diagnostics.aakr_supported.any())
        self.assertTrue(p.isna().all().all())

    def test_candidate_refreshes_full_history_once_and_keeps_tuning_separate(self):
        from unittest.mock import patch

        from lib.models.kernel import KernelPredictor

        x, y, cfg = sample()
        cfg = load(
            overrides={
                **cfg,
                "validate_candidate": False,
                "aakr_policy": {"memory_rows": 40, "h_grid": [0.7]},
            }
        )
        for variant in ["conditions", "related"]:
            original = ModelFactory.create(
                dict(method="AAKRRobust", variant=variant), cfg
            ).fit_initial(x.iloc[:75], y.iloc[:75])
            refresh = KernelPredictor.refresh_memory
            with patch.object(
                KernelPredictor, "refresh_memory", autospec=True, side_effect=refresh
            ) as calls:
                updated, audit = update_candidate(
                    original,
                    x.iloc[75:100],
                    y.iloc[75:100],
                    None,
                    None,
                    memory_history=(x.iloc[:100], y.iloc[:100]),
                    tuning_data=(x.iloc[125:], y.iloc[125:]),
                )
                self.assertEqual(calls.call_count, 1)
            self.assertTrue(audit["accepted"])
            self.assertEqual(updated.updates, 1)
            self.assertEqual(original.updates, 0)
            self.assertEqual(len(updated.memory_f), 40)
            self.assertFalse(set(updated.memory_f.index) & updated.aakr_tuning_indices)

    def test_aakr_policy_does_not_invalidate_other_model_semantics(self):
        from lib.artifacts.checkpoints import semantic_config

        old = load()
        del old["aakr_policy"]
        new = load(overrides={"aakr_policy": {"memory_rows": 2000}})
        self.assertEqual(
            semantic_config(old, method="CatBoost"), semantic_config(new, method="CatBoost")
        )
        self.assertNotEqual(
            semantic_config(old, method="AAKR"), semantic_config(new, method="AAKR")
        )

    def test_saved_report_displays_memory_and_support_without_fitting(self):
        from unittest.mock import patch

        from lib.artifacts.serialization import load_artifact
        from lib.inference.loader import load_detector
        from lib.models.kernel import KernelPredictor
        from lib.preprocessing.catalog import load_sources
        from lib.reporting import detectors
        from lib.training.pipeline import run

        with (
            tempfile.TemporaryDirectory() as folder,
            redirect_stdout(io.StringIO()),
            numerical_threads(1),
        ):
            cfg = fixture(folder)
            cfg = load(
                overrides={
                    **cfg,
                    "models": ["AAKRRobust"],
                    "feature_sets": ["related"],
                    "validate_candidate": False,
                    "threshold_policy": {"methods": ["global"]},
                    "aakr_policy": {
                        "memory_rows": 40,
                        "bandwidth": "fixed",
                        "tuning_rows": 24,
                        "min_tuning_rows": 12,
                        "h_grid": [0.7],
                    },
                }
            )
            contexts, issues = load_sources(cfg)
            self.assertFalse(issues)
            result = run(cfg, contexts=contexts, train_classifiers=False)
            self.assertTrue(
                result["status"].status.eq("complete").all(), result["status"].to_string()
            )
            registry = pd.read_csv(Path(cfg["output"]) / "models.csv")
            for directory in registry.model_dir:
                from lib.reporting.conditions import diagnostics_for_model

                audit = diagnostics_for_model(directory)
                table = pd.read_csv(audit / "aakr_bandwidth.csv")
                self.assertTrue(table.empty)
                self.assertIn("coverage", table.columns)
                metadata = json.loads((audit / "aakr.json").read_text(encoding="utf-8"))
                self.assertEqual(
                    metadata["categorical_distance"]["metric"], "mean_original_feature_mismatch"
                )
                restored = load_detector(directory)
                core = restored.state["model"]
                self.assertTrue(hasattr(core.kernel, "distance_columns"))
                self.assertEqual(core.aakr_settings["categorical_weight"], 1.0)
                f, y = core.memory_f.iloc[:4], core.memory_y.iloc[:4]
                original = load_artifact(Path(directory) / "state.joblib")["state"]["model"]
                before, _ = original.expected(f, y)
                after, _ = core.expected(f, y)
                np.testing.assert_allclose(before, after)
            html = []
            with (
                patch.object(detectors, "show_html", side_effect=html.append),
                patch.object(
                    KernelPredictor,
                    "expected",
                    side_effect=AssertionError("report must use saved predictions"),
                ),
            ):
                summary = detectors.render_detector_results(cfg, contexts)
            self.assertFalse(summary.empty)
            self.assertIn("AAKR · поддержка нормой", "".join(html))
            self.assertTrue(
                list((Path(cfg["output"]) / "notebook_report").rglob("aakr_support.png"))
            )

    def test_2500_vectors_and_226_targets_predict_with_bounded_dictionary(self):
        t = np.arange(5000)
        ix = pd.date_range("2024-01-01", periods=len(t), freq="h")
        x = pd.DataFrame(
            {"load": 150 + 30 * np.sin(t / 50), "state": np.where(t % 100 < 50, "A", "B")}, index=ix
        )
        x.attrs["load_column"] = "load"
        y = pd.DataFrame(
            {
                "sensor_" + str(j): (j + 1) * 0.01 * x.load + np.sin(t / (j + 11)) * 0.01
                for j in range(226)
            },
            index=ix,
        )
        cfg = load(
            overrides={"aakr_policy": {"memory_rows": 2500, "bandwidth": "fixed"}, "threads": 1}
        )
        with numerical_threads(1):
            m = ModelFactory.create(dict(method="AAKRRobust", variant="related"), cfg).fit_initial(
                x, y
            )
            p, _ = m.expected(x.iloc[-8:], y.iloc[-8:])
        self.assertEqual(m.kernel.Mx.shape, (2500, 226))
        self.assertEqual(m.kernel.Mx.nbytes, 2500 * 226 * 4)
        self.assertTrue(np.isfinite(p).all().all())

    def test_empty_history_and_small_history_do_not_gate_initial_fit_for_tuning(self):
        cfg = load(
            overrides={
                "min_train_rows": 1,
                "min_sensor_rows": 1,
                "aakr_policy": {"tuning_rows": 32, "min_tuning_rows": 24},
            }
        )
        empty = pd.DataFrame(index=pd.MultiIndex.from_arrays([[], []], names=["time", "unit"]))
        train, tuning, _ = reserve_tuning(empty, np.zeros(0, bool), cfg)
        self.assertFalse(train.any())
        self.assertFalse(tuning.any())
        ix = pd.MultiIndex.from_product(
            [pd.date_range("2024-01-01", periods=12, freq="h"), ["A"]], names=["time", "unit"]
        )
        f = pd.DataFrame({"load": 150.0}, index=ix)
        train, tuning, _ = reserve_tuning(f, np.ones(len(f), bool), cfg)
        self.assertTrue(train.all())
        self.assertFalse(tuning.any())

    def test_adaptive_width_uses_conditions_not_current_target_errors(self):
        x, y, cfg = sample()
        cfg = load(overrides={**cfg, "aakr_policy": {"bandwidth": "adaptive", "memory_rows": 50}})
        m = ModelFactory.create(dict(method="AAKRRobust", variant="related"), cfg).fit_initial(x, y)
        f = x.iloc[:8]
        p, _ = m.expected(f, y.iloc[:8])
        damaged = y.iloc[:8].copy()
        damaged.iloc[:, 0] += 1000
        q, _ = m.expected(f, damaged)
        a, b = pd.DataFrame(p.attrs["aakr_support"]), pd.DataFrame(q.attrs["aakr_support"])
        np.testing.assert_allclose(a.aakr_bandwidth, b.aakr_bandwidth)
        self.assertTrue(a.aakr_bandwidth.between(m.kernel.h * 0.5, m.kernel.h * 2).all())

    def test_soft_penalty_limits_spillover_without_removing_fault_measurement(self):
        from copy import deepcopy

        from lib.models.kernels.aakr import AAKR

        latent = np.linspace(-3, 3, 400)
        memory = np.column_stack(
            [latent, latent + 0.02 * np.sin(latent), latent - 0.02 * np.sin(latent)]
        )
        empty = np.empty((len(memory), 0))
        plain = AAKR(memory=400, mode="all", linear=False, robust=False, h=0.7).fit(
            memory, empty, empty
        )
        robust = deepcopy(plain)
        robust.soft_penalty = True
        robust.penalty_threshold = 3.0
        robust.penalty_power = 4.0
        robust.max_penalty_fraction = 0.2
        damaged = np.array([[12.0, 0.0, 0.0]])
        before = damaged.copy()
        a, _ = plain.predict(damaged, np.empty((1, 0)), np.empty((1, 0)))
        b, _ = robust.predict(damaged, np.empty((1, 0)), np.empty((1, 0)))
        self.assertLess(np.abs(b[0, 1:]).mean(), np.abs(a[0, 1:]).mean())
        self.assertGreater(abs(damaged[0, 0] - b[0, 0]), abs(damaged[0, 0] - a[0, 0]))
        np.testing.assert_array_equal(damaged, before)
        for fault in [np.array([[12.0, 12.0, 0.0]]), np.array([[0.0, 0.0, 0.0]])]:
            self.assertTrue(
                np.isfinite(robust.predict(fault, np.empty((1, 0)), np.empty((1, 0)))[0]).all()
            )

    def test_legacy_state_without_aakr_policy_retains_predictions(self):
        import joblib
        from lib.artifacts.serialization import load_artifact

        x, y, cfg = sample()
        cfg["aakr_policy"]["enabled"] = False
        m = ModelFactory.create(dict(method="AAKR", variant="related"), cfg).fit_initial(x, y)
        del m.cfg["aakr_policy"]
        before = m.expected(x.iloc[:10], y.iloc[:10])[0]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.joblib"
            joblib.dump(m, path)
            restored = load_artifact(path)
            pd.testing.assert_frame_equal(before, restored.expected(x.iloc[:10], y.iloc[:10])[0])

    def test_fixed_sampler_covers_both_ends_in_every_regime(self):
        f = pd.DataFrame(
            {"mode": np.tile(list("ABCD"), 100)},
            index=pd.date_range("2025-01-01", periods=400, freq="h"),
        )
        selected = f.iloc[balanced_rows(f, 40)]
        self.assertEqual(len(selected), 40)
        for mode in "ABCD":
            group = selected.loc[selected["mode"].eq(mode)]
            self.assertLess(group.index.min(), f.index[4])
            self.assertGreater(group.index.max(), f.index[-5])

    def test_default_budget_and_explicit_historical_override(self):
        self.assertEqual(load()["aakr_policy"]["memory_rows"], 2500)
        self.assertEqual(load(overrides={"memory_rows": 30})["aakr_policy"]["memory_rows"], 30)
        self.assertEqual(
            load(overrides={"memory_rows": 30, "aakr_policy": {"memory_rows": 80}})["aakr_policy"][
                "memory_rows"
            ],
            80,
        )
        for bad in (
            {"h": 0},
            {"h_grid": [0.4, float("nan")]},
            {"regime_gate": 1},
            {"min_tuning_rows": 1000},
        ):
            with self.assertRaises(ValueError):
                options(bad)

    def test_seasons_units_latest_norm_and_actual_rows_are_preserved(self):
        t = pd.date_range("2024-01-01", periods=366 * 4, freq="6h")
        index = pd.MultiIndex.from_product([t, ["A", "B"]], names=["time", "unit"])
        f = pd.DataFrame(
            {
                "load": np.tile([100.0, 200.0], len(t)),
                "fuel": "coal",
                "condition": np.sin(np.arange(len(index)) / 20),
            },
            index=index,
        )
        f.attrs["load_column"] = "load"
        o = options({"memory_rows": 120, "diversity_candidates": 80})
        selected = f.iloc[select_memory(f, o)]
        self.assertEqual(len(selected), 120)
        self.assertTrue(selected.index.is_unique)
        summary = memory_table(selected, o)
        self.assertEqual(summary.groupby("unit").rows.sum().to_dict(), {"A": 60, "B": 60})
        self.assertEqual(summary.groupby("unit").season.nunique().to_dict(), {"A": 4, "B": 4})
        for unit in ["A", "B"]:
            self.assertIn((t[-1], unit), selected.index)

    def test_tuning_does_not_consume_calibration_or_fitted_hours(self):
        cfg = load(
            overrides={
                "min_train_rows": 40,
                "min_sensor_rows": 20,
                "calibration_rows": 24,
                "aakr_policy": {"tuning_rows": 32, "min_tuning_rows": 24},
            }
        )
        ix = pd.MultiIndex.from_product(
            [pd.date_range("2024-01-01", periods=900, freq="h"), ["A", "B"]], names=["time", "unit"]
        )
        f = pd.DataFrame({"load": 150.0}, index=ix)
        train, val, cal, rc, rv, _ = partition_history(f, cfg)
        fitting, tuning, reserved = reserve_tuning(f, train, cfg)
        self.assertTrue(tuning.any())
        self.assertFalse((fitting & tuning).any())
        self.assertFalse((tuning & (val | cal)).any())
        self.assertLess(
            f.index[fitting].get_level_values("time").max(),
            f.index[tuning].get_level_values("time").min() - pd.Timedelta("24h"),
        )
        previous = dict(
            ingested=set(f.index[fitting]),
            reserved_kernel=reserved,
            reserved_calibration=rc,
            reserved_validation=rv,
        )
        again = partition_history(f, cfg, previous)
        for mask in again[:3]:
            self.assertFalse(set(f.index[mask]) & reserved)

    def test_plain_and_robust_both_inputs_tune_and_preserve_schema(self):
        x, y, cfg = sample()
        cfg = load(
            overrides={
                **cfg,
                "aakr_policy": {
                    "memory_rows": 50,
                    "bandwidth": "auto",
                    "tuning_rows": 32,
                    "min_tuning_rows": 24,
                },
            }
        )
        with numerical_threads(1):
            for method in ["AAKR", "AAKRRobust"]:
                for variant in ["conditions", "related"]:
                    m = ModelFactory.create(dict(method=method, variant=variant), cfg).fit_initial(
                        x.iloc[:75], y.iloc[:75]
                    )
                    m.tune_bandwidth(x.iloc[110:], y.iloc[110:])
                    self.assertEqual(m.aakr_tuning_status, "selected")
                    self.assertEqual(len(m.memory_f), 50)
                    p, _ = m.expected(x.iloc[110:], y.iloc[110:])
                    self.assertTrue(np.isfinite(p).all().all())
                    self.assertIn("aakr_supported", pd.DataFrame(p.attrs["aakr_support"]))
                    with self.assertRaises(ValueError):
                        m.tune_bandwidth(x.iloc[:40], y.iloc[:40])
                    changed = snapshot_model(m)
                    changed.kernel.h = 2.0
                    self.assertNotEqual(m.kernel.h, changed.kernel.h)

    def test_unseen_regime_is_not_invented_as_normal(self):
        x, y, cfg = sample()
        cfg = load(overrides={**cfg, "aakr_policy": {"regime_gate": True}})
        m = ModelFactory.create(dict(method="AAKR", variant="related"), cfg).fit_initial(x, y)
        unknown = x.iloc[:3].copy()
        unknown["state"] = "unknown"
        p, _ = m.expected(unknown, y.iloc[:3])
        self.assertTrue(p.isna().all().all())
        self.assertFalse(pd.DataFrame(p.attrs["aakr_support"]).aakr_supported.any())

    def test_kernelreg_reference(self):
        from lib.research.aakr_validation import kernelreg_reference

        result = kernelreg_reference()
        self.assertTrue(result.equivalent.iloc[0], result.to_string())

    def test_monthly_group_and_local_publish_every_recipient_and_load(self):
        from lib.inference.loader import load_detector
        from lib.training.pipeline import run

        with (
            tempfile.TemporaryDirectory() as folder,
            redirect_stdout(io.StringIO()),
            numerical_threads(1),
        ):
            cfg = fixture(folder)
            root = Path(cfg["data_root"])
            raw = pd.read_parquet(root / "К-1/hourly.parquet")
            (root / "К-2").mkdir()
            raw.to_parquet(root / "К-2/hourly.parquet", index=False)
            import openpyxl

            book = openpyxl.load_workbook(cfg["sensor_file"])
            copy = book.copy_worksheet(book["К-1"])
            copy.title = "К-2"
            book.save(cfg["sensor_file"])
            book.close()
            cfg = load(
                overrides={
                    **cfg,
                    "groups": {"test": ["К-1", "К-2"]},
                    "models": ["AAKR", "AAKRRobust"],
                    "feature_sets": ["conditions", "related"],
                    "scenarios": ["local", "pooled"],
                    "validate_candidate": False,
                    "threshold_policy": {"methods": ["global"]},
                    "aakr_policy": {
                        "memory_rows": 50,
                        "tuning_rows": 24,
                        "min_tuning_rows": 12,
                        "h_grid": [0.4, 0.7],
                    },
                }
            )
            result = run(cfg, train_classifiers=False)
            self.assertTrue(
                result["status"].status.eq("complete").all(), result["status"].to_string()
            )
            registry = pd.read_csv(Path(cfg["output"]) / "models.csv")
            self.assertEqual(len(registry), 16)
            for row in registry.itertuples():
                path = Path(row.model_dir)
                self.assertTrue((diagnostics_for_model(path) / "aakr.json").is_file())
                self.assertTrue((diagnostics_for_model(path) / "aakr_memory.csv").is_file())
                exported = json.loads((path / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(exported["aakr_contract"], 1)
                loaded = load_detector(path)
                scored = loaded.score(
                    raw.assign(TimeValue=pd.to_datetime(raw.TimeValue)).set_index("TimeValue"),
                    period_start="2024-04-01",
                )
                self.assertTrue(scored.hourly.notna().any().any())
                metadata = json.loads((diagnostics_for_model(path) / "aakr.json").read_text(encoding="utf-8"))
                self.assertLessEqual(metadata["memory_rows"], 50)
                self.assertTrue(any(c[1] == "aakr_supported" for c in scored.hourly))


if __name__ == "__main__":
    unittest.main()
