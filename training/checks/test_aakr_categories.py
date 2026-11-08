"""Categorical penalties are independent of frequency and one-hot cardinality."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from lib.config import load
from lib.models.aakr_runtime import categorical_distance, context_distance
from lib.models.kernels.aakr import AAKR
from lib.models.registry import ModelFactory


class AAKRCategoriesTests(unittest.TestCase):
    def model(self, values, *, numeric_state=False, weight=1.0, variant="related"):
        ix = pd.date_range("2024-01-01", periods=len(values), freq="h")
        x = pd.DataFrame({"load": 150.0, "state": values}, index=ix)
        if numeric_state:
            x.attrs["state_columns"] = ["state"]
        y = pd.DataFrame({"sensor": np.sin(np.arange(len(x)) / 10)}, index=ix)
        cfg = load(
            overrides={
                "min_sensor_rows": 1,
                "aakr_policy": {
                    "bandwidth": "fixed",
                    "memory_rows": 200,
                    "season_weight": 0,
                    "categorical_weight": weight,
                },
            }
        )
        return (
            ModelFactory.create(dict(method="AAKR", variant=variant), cfg).fit_initial(x, y),
            x,
            y,
        )

    def test_three_categories_have_equal_mismatch_despite_rare_values(self):
        for values in (["A"] * 88 + ["B", "C"], ["A", "B", "C"] * 30):
            m, x, _ = self.model(values)
            for label in ("A", "B", "C", "new"):
                query = x.iloc[:1].copy()
                query["state"] = label
                actual = categorical_distance(m, query)[0]
                expected = np.asarray(values) != label
                np.testing.assert_array_equal(actual, expected)

    def test_numeric_declared_states_do_not_have_ordinal_distances(self):
        m, x, _ = self.model([0, 1, 10] * 30, numeric_state=True, variant="conditions")
        query = x.iloc[:1].copy()
        query["state"] = 0.0
        distance, allowed = context_distance(m, query)
        np.testing.assert_array_equal(distance[0], np.asarray(x.state) != 0)
        self.assertTrue(allowed.all())
        self.assertNotIn("state", m.aakr_context_columns)

    def test_original_categories_contribute_once_and_unit_id_is_excluded(self):
        m, x, _ = self.model(["A", "B", "C"] * 30)
        # The fitted pipeline can contain several categorical input columns.
        m.aakr_category_columns.append("fuel")
        m.memory_f["fuel"] = "coal"
        query = x.iloc[:1].copy()
        query["fuel"] = "oil"
        query["state"] = "A"
        actual = categorical_distance(m, query)[0]
        expected = (1 + (np.asarray(x.state) != "A")) / 2
        np.testing.assert_array_equal(actual, expected)
        self.assertNotIn("unit", m.aakr_category_columns)

    def test_soft_categories_default_allows_predictions_in_new_modes(self):
        m, x, y = self.model(["A", "B", "C"] * 30)
        self.assertFalse(m.aakr_settings["regime_gate"])
        query = x.iloc[:3].copy()
        query["state"] = "new"
        p, _ = m.expected(query, y.iloc[:3])
        self.assertTrue(np.isfinite(p).all().all())
        self.assertFalse(pd.DataFrame(p.attrs["aakr_support"]).aakr_supported.any())

    def test_kernel_weight_ratio_is_not_diluted_by_dummy_column_count(self):
        for mode in ("all", "per_sensor"):
            outputs = np.array([[0.0], [10.0]])
            empty = np.empty((2, 0))
            predictions = []
            for width in (2, 20):
                inputs = np.zeros((2, width))
                inputs[0, 0], inputs[1, 1] = 1, 1
                m = AAKR(memory=2, mode=mode, linear=False, robust=False).fit(
                    outputs, inputs, empty
                )
                m.distance_columns = np.array([], dtype=int)
                query = inputs[:1]
                pred, _ = m.predict(
                    np.array([[np.nan]]),
                    query,
                    np.empty((1, 0)),
                    distance_offset=np.array([[0.0, 1.0]]),
                )
                wanted = 10 * np.exp(-1 / m.h**2) / (1 + np.exp(-1 / m.h**2))
                np.testing.assert_allclose(pred[0, 0], wanted, rtol=1e-5)
                predictions.append(pred)
            np.testing.assert_allclose(*predictions)

    def test_zero_weight_disables_penalty_and_invalid_weights_fail_early(self):
        m, x, _ = self.model(["A", "B", "C"] * 30, weight=0)
        self.assertFalse(categorical_distance(m, x.iloc[:1]).any())
        for bad in (-1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                load(overrides={"aakr_policy": {"categorical_weight": bad}})

    def test_missing_categories_are_not_a_confirmed_match(self):
        m, x, _ = self.model(["A", "B", None] * 30)
        query = x.iloc[:1].copy()
        query["state"] = None
        self.assertTrue((categorical_distance(m, query) == 1).all())


if __name__ == "__main__":
    unittest.main()
