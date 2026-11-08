"""Sparse-response CatBoost failures recover once without losing warm starts."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]
from catboost import CatBoostError
from lib.alarms.thresholds import calibration_parts, fit_thresholds
from lib.models.continuation import fit_continued
from test_threshold_policy import prepared


class SamplingRecoveryTests(unittest.TestCase):
    def test_retry_preserves_warm_start_and_other_fit_arguments(self):
        attempts = []

        class Regressor:
            def __init__(self, **params):
                self.params = params

            def get_params(self):
                return dict(self.params)

            def fit(self, x, y, init_model=None, **kwargs):
                attempts.append((self.params, init_model, kwargs))
                if self.params.get("bootstrap_type") != "No":
                    raise CatBoostError(
                        "Too few sampling units (subsample=0.8, bootstrap_type=MVS)"
                    )
                self.assert_previous = Path(init_model).read_bytes()
                return self

        class Previous:
            def save_model(self, path, format):
                Path(path).write_bytes(b"unchanged ensemble")

        initial = Regressor(iterations=2, bootstrap_type="MVS", subsample=0.8, mvs_reg=1)
        weights = [1.0, 2.0]
        result = fit_continued(initial, [[1], [2]], [0, 1], Previous(), sample_weight=weights)
        self.assertIsNot(result, initial)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(result.assert_previous, b"unchanged ensemble")
        self.assertEqual(attempts[0][1], attempts[1][1])
        self.assertIs(attempts[1][2]["sample_weight"], weights)
        self.assertEqual(initial.params["bootstrap_type"], "MVS")
        self.assertNotIn("subsample", result.params)
        self.assertNotIn("mvs_reg", result.params)

    def test_other_errors_are_not_hidden_and_retry_is_bounded(self):
        class Regressor:
            error = "different training error"
            calls = 0

            def __init__(self, **params):
                self.params = params

            def get_params(self):
                return self.params

            def fit(self, *args, **kwargs):
                type(self).calls += 1
                raise CatBoostError(type(self).error)

        with self.assertRaisesRegex(CatBoostError, "different training error"):
            fit_continued(Regressor(), [[1]], [1])
        self.assertEqual(Regressor.calls, 1)
        Regressor.calls = 0
        Regressor.error = "Too few sampling units (bootstrap_type=MVS)"
        with self.assertRaises(CatBoostError):
            fit_continued(Regressor(), [[1]], [1])
        self.assertEqual(Regressor.calls, 2)

    def test_constant_score_uses_constant_quantile_and_event_hours_follow_step(self):
        c, cfg, data, parts, state = prepared()
        data = data.copy()
        data["score"] = 0.0
        data["smoothed"] = 0.0
        cfg["step"] = "30min"
        with patch(
            "catboost.CatBoostRegressor.fit",
            side_effect=AssertionError("Constant score does not need a tree"),
        ):
            flat, packs = fit_thresholds(
                {"fraction::instant": data, "rare_changes::event": data}, c, cfg, parts
            )
        for method in ("quantile", "conformal"):
            pack = packs["fraction::instant"][method]
            self.assertTrue(pack["available"])
            self.assertIn("constant", pack)
            self.assertNotIn("model", pack)
        self.assertEqual(flat["rare_changes::event"]["60.0"]["hours"], len(data) / 2)

    def test_policy_subsets_and_reversed_order_preserve_every_selected_policy(self):
        import itertools

        c, cfg, data, _, _ = prepared()
        for flags in itertools.product((False, True), repeat=3):
            methods = ["global"] + [
                m for m, on in zip(("regime", "quantile", "conformal"), flags) if on
            ]
            for selected in (methods, list(reversed(methods))):
                with self.subTest(methods=selected):
                    cfg["threshold_policy"]["methods"] = selected
                    flat, packs = fit_thresholds(
                        {"mean::instant": data}, c, cfg, calibration_parts(data.index, cfg)
                    )
                    self.assertEqual(
                        set(flat),
                        {
                            "mean::instant" if m == "global" else m + "::mean::instant"
                            for m in selected
                        },
                    )
                    if selected == ["global"]:
                        self.assertEqual(packs, {})
                    else:
                        for pack in packs["mean::instant"].values():
                            if isinstance(pack, dict):
                                self.assertNotIn("problem", pack)


if __name__ == "__main__":
    unittest.main()
