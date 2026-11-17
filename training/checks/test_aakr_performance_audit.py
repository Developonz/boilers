"""Numerical contracts for grouped solves and shared masked AAKR queries."""

import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.alarms.scoring import score_views
from lib.config import load
from lib.models.kernels.conditional import ConditionalQueries
from lib.models.registry import ModelFactory
from lib.models.shared_conditions import ConditionView, SharedConditionMonitor
from lib.models.statistics import LinearStats
from lib.threads import numerical_threads


class AAKRPerformanceAuditTests(unittest.TestCase):
    def test_grouped_sufficient_statistics_match_per_target_reference(self):
        rng = np.random.default_rng(193)
        f = np.column_stack([np.ones(400), rng.normal(size=(400, 12))])
        y = rng.normal(size=(400, 40))
        y[::3, :8] = np.nan
        y[::7, 8:10] = np.nan
        y[:, -1] = np.nan
        f[99, 3] = np.nan
        fitted = LinearStats(f.shape[1], y.shape[1])
        xx, xy, count = fitted.xx.copy(), fitted.xy.copy(), fitted.count.copy()
        with numerical_threads(1):
            for rows in (slice(0, 250), slice(250, 400)):
                a, b = f[rows], y[rows]
                for j in range(b.shape[1]):
                    valid = np.isfinite(b[:, j]) & np.isfinite(a).all(1)
                    x = a[valid]
                    xx[j] += x.T @ x
                    xy[:, j] += x.T @ b[valid, j]
                    count[j] += valid.sum()
                reg = np.eye(f.shape[1])
                reg[0, 0] = 1e-9
                expected = np.column_stack(
                    [np.linalg.solve(xx[j] + reg, xy[:, j]) for j in range(y.shape[1])]
                )
                actual = fitted.update(a, b)
                np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(fitted.xx, xx, rtol=1e-12, atol=1e-12)
                np.testing.assert_array_equal(fitted.count, count)

    def test_score_views_never_copies_heavy_attrs_and_preserves_nullable_values(self):
        class Diagnostic:
            def __deepcopy__(self, memo):
                raise AssertionError("Report metadata was copied into a numeric score")

        ix = pd.date_range("2024-01-01", periods=12, freq="h")
        values = pd.DataFrame(
            {
                "a": pd.array([1.0, None, 2.0, 3.0] * 3, dtype="Float64"),
                "b": pd.array([2.0, 1.0, 0.0, None] * 3, dtype="Float64"),
            },
            index=ix,
        )
        cfg = load()
        scale = pd.Series(1.0, index=values.columns)
        before = score_views(values, scale, cfg)
        values.attrs["diagnostics"] = Diagnostic()
        after = score_views(values, scale, cfg)
        for a, b in zip(before, after):
            for key in a:
                pd.testing.assert_frame_equal(a[key], b[key])
        self.assertIn("diagnostics", values.attrs)

    def test_shared_masks_match_manual_kernel_moments_without_self_leakage(self):
        rng = np.random.default_rng(83)
        ix = pd.date_range("2024-01-01", periods=120, freq="h")
        f = pd.DataFrame(
            {
                "load": rng.uniform(100, 200, len(ix)),
                "a": rng.normal(50, 2, len(ix)),
                "b": rng.normal(20, 3, len(ix)),
            },
            index=ix,
        )
        y = pd.DataFrame({"out": f.load + rng.normal(size=len(ix))}, index=ix)
        cfg = load(
            overrides={
                "min_sensor_rows": 10,
                "aakr_policy": {
                    "bandwidth": "fixed",
                    "memory_rows": 120,
                    "spread_mode": "local",
                    "season_weight": 0,
                    "spread_min_effective": 2,
                },
            }
        )
        with numerical_threads(1):
            model = ModelFactory.create(dict(method="AAKR", variant="conditions"), cfg).fit_initial(
                f, y
            )
            views = {
                "a": ConditionView("a", ["load", "b"], [], support_limit=np.inf),
                "b": ConditionView("b", ["load", "a"], [], support_limit=np.inf),
            }
            q = f.iloc[-8:].copy()
            query = ConditionalQueries(model, views)
            med, spread = query.predict(q, y.iloc[-8:])
            encoded = model.kernel._cond(model._numeric_features(q), np.empty((len(q), 0))).astype(
                np.float32
            )
            positions = [0, 4]  # load and b in the frozen numeric+missing encoding
            d = (
                np.square(encoded[:, None, positions] - model.kernel.Mc[None, :, positions]).sum(
                    -1, dtype=float
                )
                / 2
            )
            weights = np.exp(-(d - d.min(axis=1, keepdims=True)) / model.kernel.h**2)
            x = model.memory_f.a.to_numpy()
            expected = weights @ x / weights.sum(1)
            std = np.sqrt(
                (weights * np.square(x[None] - expected[:, None])).sum(1) / weights.sum(1)
            )
            np.testing.assert_allclose(med[:, 0], expected, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(spread[:, 0], std, rtol=1e-6, atol=1e-6)
            q.a += 1e9
            changed = query.predict(q, y.iloc[-8:])
            np.testing.assert_allclose(changed[0][:, 0], med[:, 0], rtol=0, atol=0)
            np.testing.assert_allclose(changed[1][:, 0], spread[:, 0], rtol=0, atol=0)
            monitor = SharedConditionMonitor(heads=views)
            import io

            payload = io.BytesIO()
            joblib.dump(monitor, payload)
            self.assertLess(len(payload.getvalue()), 10000)
            self.assertFalse(any(hasattr(h, "model") for h in monitor.heads.values()))


if __name__ == "__main__":
    unittest.main()
