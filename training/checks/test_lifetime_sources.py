"""Generic detector selection, forecast disambiguation and source provenance."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]
from lib.artifacts.storage import atomic_dump
from lib.config import lifetime_options
from lib.models.registry import ModelFactory
from lib.risk.lifetime.dataset import LifetimeDataset
from lib.risk.lifetime.regressor import (
    load_regressor,
    regressor_features,
    source_id,
    source_spec,
    validate_scores,
)
from test_lifetime import fixture


def cache(root, method, variant="conditions", horizon=0, scenario="local", value=2.0, unit="К-1"):
    name = f"test__{scenario}__{unit}__{method}__{variant}__{horizon}"
    folder = root / "experiments" / name
    ix = pd.date_range("2025-01-01", periods=48, freq="h")
    scores = pd.DataFrame(dict(ratio=value, eligible=True, model_cutoff=ix[0]), index=ix)
    atomic_dump(
        dict(
            month=dict(
                views={"mean::instant": scores}, errors=pd.DataFrame(dict(sensor=value), index=ix)
            ),
            report_config=dict(step="1h", persist_hours=3, merge_hours=12),
        ),
        folder / "scored" / "2025-01-01" / (unit + ".detector.joblib"),
    )
    return dict(
        experiment=name,
        unit=unit,
        method=method,
        variant=variant,
        scenario=scenario,
        model_dir=str(folder / unit / "model"),
    )


class LifetimeSourceTests(unittest.TestCase):
    def test_every_registered_builtin_input_combination_loads(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cases = []
            for method in sorted(ModelFactory.known_methods()):
                for variant in ("conditions", "related", "forecast"):
                    if ModelFactory.supports(method, variant):
                        horizon = 6 if variant == "forecast" else 0
                        cases.append((method, variant, horizon))
            pd.DataFrame([cache(root, *case) for case in cases]).to_csv(
                root / "models.csv", index=False
            )
            for method, variant, horizon in cases:
                with self.subTest(method=method, variant=variant):
                    options = lifetime_options(
                        dict(
                            regressor_root=str(root),
                            regressor_method=method,
                            regressor_variant=variant,
                            regressor_horizon=horizon,
                        )
                    )
                    streams, audit = load_regressor({"К-1": None}, options)
                    self.assertEqual(audit.status.iloc[0], "ready")
                    self.assertEqual(streams["К-1"]["source"]["method"], method)
                    self.assertFalse(streams["К-1"]["scores"].alarm.iloc[0])
                    self.assertTrue(streams["К-1"]["scores"].alarm.iloc[2])

    def test_forecast_horizon_is_not_confused_with_lifetime_horizon(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [cache(root, "CatBoost", "forecast", h, value=h) for h in (6, 24)]
            pd.DataFrame(rows).to_csv(root / "models.csv", index=False)
            o = lifetime_options(
                dict(
                    regressor_root=str(root),
                    regressor_method="CatBoost",
                    regressor_variant="forecast",
                    regressor_horizon=24,
                )
            )
            streams, _ = load_regressor({"К-1": None}, o)
            self.assertEqual(streams["К-1"]["scores"].ratio.iloc[0], 24)
            self.assertEqual(o["horizon_hours"], 720)

    def test_explicit_directory_cannot_select_a_different_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            row = cache(root, "AAKR")
            pd.DataFrame([row]).to_csv(root / "models.csv", index=False)
            o = lifetime_options(
                dict(
                    regressor_root=str(root),
                    regressor_method="CatBoost",
                    regressor_variant="conditions",
                    regressor_experiments={"К-1": str(root / "experiments" / row["experiment"])},
                )
            )
            with self.assertRaisesRegex(ValueError, "другой эксперимент"):
                load_regressor({"К-1": None}, o)

    def test_factory_extension_passes_options_and_source_selection(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(ModelFactory._extensions, clear=True),
        ):
            root = Path(temp)
            ModelFactory.register(
                "ExtensionRegressor", lambda spec, cfg: None, variant="conditions"
            )
            pd.DataFrame([cache(root, "ExtensionRegressor")]).to_csv(
                root / "models.csv", index=False
            )
            o = lifetime_options(
                dict(
                    regressor_root=str(root),
                    regressor_method="ExtensionRegressor",
                    regressor_variant="conditions",
                )
            )
            streams, _ = load_regressor({"К-1": None}, o)
            self.assertEqual(streams["К-1"]["source"]["method"], "ExtensionRegressor")

    def test_legacy_option_names_are_normalized_and_conflicts_rejected(self):
        o = lifetime_options(dict(aakr_root="old", trigger="aakr", feature_sets=["sensors_aakr"]))
        self.assertEqual(o["regressor_root"], "old")
        self.assertEqual(o["trigger"], "regressor")
        self.assertEqual(o["feature_sets"], ["sensors_regressor"])
        self.assertNotIn("aakr_root", o)
        with self.assertRaises(ValueError):
            lifetime_options(dict(aakr_root="old", regressor_root="new"))

    def test_sensor_only_mode_needs_no_regressor_files(self):
        contexts, cfg, _, base = fixture()
        o = lifetime_options(
            {
                **base,
                "trigger": "continuous",
                "feature_sets": ["sensors"],
                "regressor_root": "does-not-exist",
            }
        )
        streams, audit = load_regressor(contexts, o)
        self.assertFalse(streams)
        self.assertTrue(audit.status.eq("not_required").all())
        data = LifetimeDataset.prepare(contexts, cfg, o, progress=lambda s: None)
        self.assertGreater(len(data.meta), 0)
        self.assertFalse(any(c.startswith("regressor::") for c in data.features))
        self.assertEqual(source_id(o), "raw")

    def test_inputs_from_another_method_or_threshold_are_rejected(self):
        _, _, streams, o = fixture()
        scores = streams["К-1"]["scores"]
        for key, value in (
            ("method", "CatBoost"),
            ("view", "quantile::mean::instant"),
            ("variant", "conditions"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "не совпадает"):
                validate_scores(scores, {**source_spec(o), key: value}, require_source=True)

    def test_source_keys_separate_methods_views_and_runs(self):
        o = lifetime_options()
        identities = [
            source_id(o),
            source_id({**o, "regressor_method": "CatBoost"}),
            source_id({**o, "regressor_view": "quantile::mean::instant"}),
            source_id({**o, "regressor_root": "different_run"}),
        ]
        self.assertEqual(len(set(identities)), 4)

    def test_error_matrix_from_another_boiler_is_rejected(self):
        _, _, streams, _ = fixture()
        one, two = streams["К-1"], streams["К-2"]
        with self.assertRaisesRegex(ValueError, "не совпадает"):
            regressor_features(one["scores"], two["errors"], one["scores"].index)


if __name__ == "__main__":
    unittest.main()
