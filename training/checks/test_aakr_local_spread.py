"""Input isolation, weighted local uncertainty and mandatory portable AAKR exports."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]
from lib.reporting.conditions import diagnostics_for_model
from lib.artifacts.checkpoints import legacy_compatible, semantic_config
from lib.artifacts.serialization import load_artifact
from lib.config import experiments, load
from lib.models.aakr import AAKRModel
from lib.models.aakr_policy import options
from lib.models.calibration import fit_residual_calibration
from lib.models.kernels.aakr import AAKR
from lib.models.registry import ModelFactory
from lib.threads import numerical_threads
from test_target_training import sample


class LocalSpreadTests(unittest.TestCase):
    def model(self, variant="conditions", mode="local", method="AAKR"):
        x, y, cfg = sample()
        cfg = load(
            overrides={
                **cfg,
                "aakr_policy": {
                    "spread_mode": mode,
                    "bandwidth": "fixed",
                    "memory_rows": 150,
                    "season_weight": 0,
                    "h": 1.5,
                },
            }
        )
        m = ModelFactory.create(dict(method=method, variant=variant), cfg)
        with numerical_threads(1):
            m.fit_initial(x, y)
        return m, x, y

    def test_both_inputs_are_selected_via_registry(self):
        cfg = load(
            overrides={
                "models": ["AAKR", "AAKRRobust", "CatBoost", "MSET"],
                "feature_sets": ["conditions", "conditions_neighbors"],
            }
        )
        pairs = {(s["method"], s["variant"]) for s in experiments(cfg)}
        self.assertIn(("AAKR", "conditions_neighbors"), pairs)
        self.assertIn(("AAKRRobust", "conditions_neighbors"), pairs)
        self.assertNotIn(("CatBoost", "conditions_neighbors"), pairs)
        self.assertNotIn(("MSET", "conditions_neighbors"), pairs)
        for bad in [
            {"spread_mode": "typo"},
            {"spread_min_effective": 1},
            {"spread_min_effective": float("nan")},
            {"spread_floor_fraction": -1},
            {"spread_mode": "local", "enabled": False},
        ]:
            with self.assertRaises(ValueError):
                options(bad)

    def test_conditions_mean_and_spread_do_not_use_current_targets(self):
        for method in ("AAKR", "AAKRRobust"):
            m, x, y = self.model(method=method)
            before = m.expected(x.iloc[:16], y.iloc[:16])
            damaged = y.iloc[:16] * 1000 + 1e6
            after = m.expected(x.iloc[:16], damaged)
            for a, b in zip(before, after):
                np.testing.assert_allclose(a, b, equal_nan=True, rtol=0, atol=0)
            self.assertTrue(np.isfinite(before[1]).all().all())
            self.assertEqual(m.kernel.mode, "conditions_only")
            self.assertEqual(m.kernel.nb.shape[1], 0)

    def test_neighbors_preserve_legacy_mean_and_loaded_objects(self):
        m, x, y = self.model("conditions_neighbors", "statistical")
        y["pressure"] = 0.05 * x.load + 10 * (y.temperature - 0.3 * x.load)
        with numerical_threads(1):
            m.fit_initial(x, y)
            old = AAKRModel(m.cfg).fit_initial(x, y)
        # Historical payloads lack these newly introduced attributes entirely.
        del old.uses_local_spread
        del old.kernel.spread_mode
        del old.kernel.spread_min_effective
        del old.instrument_floor
        del old.aakr_distance_contract
        del old.aakr_distance_excluded_columns
        for key in list(old.aakr_settings):
            if key.startswith("spread_"):
                del old.aakr_settings[key]
        before = m.expected(x.iloc[:16], y.iloc[:16])
        np.testing.assert_allclose(before[0], old.expected(x.iloc[:16], y.iloc[:16])[0])
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "old.joblib"
            joblib.dump(old, file)
            restored = load_artifact(file)
            self.assertFalse(hasattr(restored, "sensor_input_mode"))
            np.testing.assert_allclose(before[0], restored.expected(x.iloc[:16], y.iloc[:16])[0])
        bad = y.iloc[:16].copy()
        self.assertTrue((m.kernel.nb >= 0).any())
        bad.pressure += 0.5
        self.assertGreater(abs(m.expected(x.iloc[:16], bad)[0] - before[0]).max().max(), 1e-4)
        self.assertFalse(
            legacy_compatible(
                {"state": {"model": old}},
                {},
                None,
                m.cfg,
                dict(method="AAKR", variant="conditions"),
            )
        )
        old_cfg = {
            **m.cfg,
            "aakr_policy": {
                k: v for k, v in m.cfg["aakr_policy"].items() if not k.startswith("spread_")
            },
        }
        self.assertEqual(semantic_config(old_cfg), semantic_config(m.cfg))

    def test_weighted_std_matches_manual_formula_in_original_units(self):
        C = np.r_[np.zeros(8), np.full(8, 10.0)][:, None]
        X = np.r_[np.tile([-1.0, 1.0], 4), np.tile([-10.0, 10.0], 4)][:, None]
        k = AAKR(memory=16, mode="conditions_only", linear=False, robust=False, h=0.15)
        k.fit(X, C, np.empty((16, 0)), nb=np.empty((1, 0), int))
        k.spread_mode = "local"
        queries = np.array([[0.0], [10.0]])
        mean, spread = k.predict(np.zeros((2, 1)), queries, np.empty((2, 0)))
        d2 = (k._cond(queries, np.empty((2, 0)))[:, None] - k.Mc[None]) ** 2
        d2 = d2.sum(-1)
        weights = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / k.h**2)
        memory = k.Mx * k.xs + k.xm
        expected = weights @ memory / weights.sum(axis=1, keepdims=True)
        std = np.sqrt(
            (weights[:, :, None] * (memory[None] - expected[:, None]) ** 2).sum(1)
            / weights.sum(axis=1, keepdims=True)
        )
        np.testing.assert_allclose(mean, expected, atol=1e-6)
        np.testing.assert_allclose(spread, std, rtol=1e-5)
        self.assertGreater(spread[1, 0], spread[0, 0] * 5)
        k.spread_min_effective = 100
        self.assertTrue(np.isnan(k.predict(np.zeros((2, 1)), queries, np.empty((2, 0)))[1]).all())

    def test_spread_switch_preserves_mean_and_calibration_preserves_local_floor(self):
        for variant in ("conditions", "conditions_neighbors", "related"):
            for method in ("AAKR", "AAKRRobust"):
                with self.subTest(variant=variant, method=method), numerical_threads(1):
                    m, x, y = self.model(variant, method=method)
                    p, s = m.expected(x.iloc[:20], y.iloc[:20])
                    m.kernel.spread_mode = "statistical"
                    old_p, _ = m.expected(x.iloc[:20], y.iloc[:20])
                    np.testing.assert_allclose(p, old_p, equal_nan=True, rtol=0, atol=0)
                    m.kernel.spread_mode = "local"
                    floor = m.floor.copy()
                    fit = fit_residual_calibration(m, x.iloc[:20], y.iloc[:20] + 100)
                    np.testing.assert_array_equal(fit.floor, floor)
                    self.assertTrue(np.isfinite(s).any().any())
                    if variant == "related":
                        missing = y.iloc[:20].copy()
                        missing.iloc[0, 0] = np.nan
                        pp, ss = m.expected(x.iloc[:20], missing)
                        self.assertTrue(ss.iloc[0].isna().all())
                        self.assertEqual(
                            pd.DataFrame(pp.attrs["aakr_support"]).aakr_local_scale_coverage.iloc[
                                0
                            ],
                            0,
                        )

    def test_unknown_regime_is_not_given_a_small_scale(self):
        m, x, y = self.model()
        m.aakr_settings["regime_gate"] = True
        m.aakr_regimes = ["state"]
        f = x.iloc[:4].copy()
        f["state"] = "unseen"
        _, s = m.expected(f, y.iloc[:4])
        self.assertTrue(s.isna().all().all())

    def test_growing_clocks_do_not_collapse_analog_weights(self):
        from lib.models.aakr_runtime import query_context

        x, y, cfg = sample()
        x["regime::since_stop_hours"] = np.nan
        x["regime::observed_run_hours"] = np.arange(len(x))
        x["mechanism::held_hours"] = np.arange(len(x))
        cfg = load(overrides={**cfg, "aakr_policy": {"spread_mode": "local", "bandwidth": "fixed"}})
        with numerical_threads(1):
            m = ModelFactory.create(dict(method="AAKR", variant="conditions"), cfg).fit_initial(
                x, y
            )
            f = x.iloc[:8].copy()
            f["regime::since_stop_hours"] = 10000.0
            f["regime::observed_run_hours"] = 10000.0
            f["mechanism::held_hours"] = 10000.0
            off, h, _ = query_context(m, f)
            # Check the nonlinear analog search separately from the linear baseline.
            c = m._numeric_features(f)
            _, s = m.kernel.predict(
                y.iloc[:8].to_numpy(), c, np.empty((8, 0)), distance_offset=off, h=h
            )
            self.assertTrue(np.isfinite(s).all())
            self.assertIn("regime::since_stop_hours", m.aakr_distance_excluded_columns)

    def test_all_variants_publish_portable_packages_before_reporting(self):
        from lib.inference.loader import load_detector
        from lib.inference.runtime import Model
        from lib.training.pipeline import run
        from test_runtime_performance import fixture

        with (
            tempfile.TemporaryDirectory() as tmp,
            numerical_threads(1),
            redirect_stdout(io.StringIO()),
        ):
            cfg = fixture(tmp)
            cfg = load(
                overrides={
                    **cfg,
                    "models": ["AAKR", "AAKRRobust"],
                    "feature_sets": ["conditions", "conditions_neighbors", "related"],
                    "validate_candidate": False,
                    "threshold_policy": {"methods": ["global", "regime", "quantile", "conformal"]},
                    "aakr_policy": {
                        "memory_rows": 60,
                        "bandwidth": "fixed",
                        "spread_mode": "local",
                        "spread_min_effective": 2,
                    },
                }
            )
            result = run(cfg, train_classifiers=False)
            self.assertTrue(
                result["status"].status.eq("complete").all(), result["status"].to_string()
            )
            models = pd.read_csv(Path(cfg["output"]) / "models.csv")
            self.assertEqual(len(models), 6)
            raw = pd.read_parquet(Path(cfg["data_root"]) / "К-1/hourly.parquet")
            raw = raw.assign(TimeValue=pd.to_datetime(raw.TimeValue)).set_index("TimeValue")
            for row in models.itertuples():
                folder = Path(row.model_dir)
                metadata = json.loads((diagnostics_for_model(folder) / "aakr.json").read_text(encoding="utf-8"))
                self.assertEqual(metadata["spread_mode"], "local")
                self.assertTrue((folder / "runtime_ref.json").is_file())
                frozen, native = load_detector(folder), Model(folder)
                a, b = (
                    frozen.score(raw, period_start="2024-04-01"),
                    native.score(raw, period_start="2024-04-01"),
                )
                np.testing.assert_allclose(a.expected, b.expected, equal_nan=True)
                pd.testing.assert_frame_equal(a.hourly, b.hourly, rtol=1e-7, atol=1e-9)
                self.assertTrue(a.expected.xs("разброс", axis=1, level=1).notna().any().any())
                self.assertTrue(any(c[0].startswith("quantile::") for c in a.hourly))


if __name__ == "__main__":
    unittest.main()
