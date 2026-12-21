"""Representative normal memory and isolated Cartesian detector experiments."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]

from lib.reporting.conditions import diagnostics_for_model
from lib.artifacts.checkpoints import semantic_config
from lib.config import experiments, load
from lib.config.detectors import experiment_config
from lib.models.aakr_memory import select_memory
from lib.models.aakr_policy import options
from lib.models.registry import ModelFactory
from lib.risk.monthly import family_key
from lib.threads import numerical_threads
from lib.training.experiment import experiment_name


class MemorySelectionTests(unittest.TestCase):
    def population(self, rows=6000):
        ix = pd.date_range("2024-01-01", periods=rows, freq="h")
        f = pd.DataFrame(
            {"load": 150.0, "state": np.where(np.arange(rows) < rows * 0.9, "usual", "rare")},
            index=ix,
        )
        f.attrs.update(load_column="load", state_columns=["state"])
        return f

    def test_representative_preserves_occupancy_and_ignores_outputs(self):
        f = self.population()
        policy = options(
            dict(memory_selection="representative", memory_rows=400, memory_block_hours=1)
        )
        y = pd.DataFrame({"x": np.arange(len(f), dtype=float)}, index=f.index)
        a = select_memory(f, policy, y)
        b = select_memory(f, policy, y * -1000)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(a), 400)
        share = f.iloc[a].state.eq("rare").mean()
        self.assertGreater(share, 0.05)
        self.assertLess(share, 0.2)
        self.assertTrue(np.all(np.diff(a) > 0))

    def test_blocks_are_thinned_even_when_dictionary_budget_is_large(self):
        f = self.population(48)
        f["state"] = "usual"
        policy = options(
            dict(memory_selection="representative", memory_rows=100, memory_block_hours=6)
        )
        keep = select_memory(f, policy)
        self.assertEqual(len(keep), 8)
        buckets = f.index.as_unit("ns").asi8[keep] // pd.Timedelta("6h").value
        self.assertEqual(len(np.unique(buckets)), len(keep))
        np.testing.assert_array_equal(keep, select_memory(f, policy))

    def test_sampling_retains_distribution_instead_of_extremes(self):
        rng = np.random.default_rng(13)
        f = self.population()
        f["state"] = "usual"
        y = pd.DataFrame({"noise": rng.normal(size=len(f))}, index=f.index)
        policy = options(
            dict(memory_selection="representative", memory_rows=1000, memory_block_hours=1)
        )
        keep = select_memory(f, policy, y)
        self.assertLess(abs(y.iloc[keep].noise.mean()), 0.12)
        self.assertLess(abs(y.iloc[keep].noise.std() - 1), 0.12)

    def test_units_budget_empty_and_scarce_independent_hours(self):
        f = self.population(72)
        f = pd.concat({"A": f, "B": f}, names=["unit", "time"]).swaplevel().sort_index()
        policy = options(dict(memory_selection="representative", memory_rows=20))
        chosen = f.iloc[select_memory(f, policy)]
        self.assertEqual(
            chosen.index.get_level_values("unit").value_counts().to_dict(), {"A": 10, "B": 10}
        )
        self.assertEqual(len(select_memory(f.iloc[:0], policy)), 0)
        with self.assertRaisesRegex(ValueError, "every selected unit"):
            select_memory(f, {**policy, "memory_rows": 1})

    def test_cartesian_axes_do_not_change_other_models_or_shared_config(self):
        cfg = load(
            overrides=dict(
                groups={"test": ["A"]},
                models=["AAKR", "CatBoost"],
                aakr_policy=dict(
                    spread_modes=["local", "statistical"],
                    memory_selections=["diverse", "representative"],
                ),
            )
        )
        before = deepcopy(cfg)
        specs = list(experiments(cfg))
        self.assertEqual(len(specs), 5)
        self.assertEqual(len({experiment_name(s) for s in specs}), 5)
        self.assertEqual(len({family_key(s) for s in specs}), 5)
        for spec in specs:
            effective = experiment_config(cfg, spec)
            if spec["method"] == "AAKR":
                self.assertEqual(
                    effective["aakr_policy"]["spread_mode"], spec["aakr_policy"]["spread_mode"]
                )
                self.assertEqual(
                    effective["aakr_policy"]["memory_selection"],
                    spec["aakr_policy"]["memory_selection"],
                )
            else:
                self.assertNotIn("aakr_policy", spec)
        self.assertEqual(cfg, before)
        for spec in specs:
            resolved = experiment_config(cfg, spec)
            self.assertNotIn("spread_modes", resolved["aakr_policy"])
            self.assertNotIn("memory_selections", resolved["aakr_policy"])
            self.assertIsInstance(resolved["aakr_policy"]["spread_mode"], str)
            self.assertIsInstance(resolved["aakr_policy"]["memory_selection"], str)
            self.assertNotIn("aakr_experiments", resolved)

    def test_previous_separate_settings_migrate_to_the_single_policy(self):
        axes = dict(
            spread_modes=["local", "statistical"], memory_selections=["diverse", "representative"]
        )
        nested = load(overrides={"aakr_policy": axes})
        previous = load(overrides={"aakr_experiments": axes})
        self.assertEqual(nested, previous)
        self.assertNotIn("aakr_experiments", previous)
        self.assertEqual(list(experiments(nested)), list(experiments(previous)))
        empty_previous = load(
            overrides={
                "aakr_policy": axes,
                "aakr_experiments": {"spread_modes": [], "memory_selections": []},
            }
        )
        self.assertEqual(nested, empty_previous)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            load(
                overrides={
                    "aakr_policy": {"spread_modes": ["local"]},
                    "aakr_experiments": {"spread_modes": ["statistical"]},
                }
            )

    def test_validation_and_legacy_scalar_semantics(self):
        for values in (
            {"memory_selection": "unique"},
            {"memory_block_hours": 0},
            {"memory_seed": True},
            {"memory_min_per_regime": 1.5},
            {"memory_coverage_fraction": 1},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                options(values)
        for axes in (
            [],
            {"spread_modes": "local"},
            {"memory_selections": ["unknown"]},
            {"extra": []},
        ):
            with self.subTest(axes=axes), self.assertRaises(ValueError):
                load(overrides={"aakr_policy": axes})
        cfg = load()
        old = deepcopy(cfg)
        old["aakr_policy"].pop("spread_modes", None)
        for key in list(old["aakr_policy"]):
            if key.startswith("memory_") and key != "memory_rows":
                old["aakr_policy"].pop(key)
        self.assertEqual(semantic_config(cfg), semantic_config(old))
        self.assertNotIn("aakr_policy", list(experiments(load(overrides={"models": ["AAKR"]})))[0])

    def test_canonical_choices_have_no_duplicate_parameters(self):
        canonical = load(
            overrides={
                "aakr_policy": {
                    "spread_mode": ["local", "statistical"],
                    "memory_selection": ["diverse", "representative"],
                }
            }
        )
        legacy = load(
            overrides={
                "aakr_policy": {
                    "spread_modes": ["local", "statistical"],
                    "memory_selections": ["diverse", "representative"],
                }
            }
        )
        self.assertEqual(canonical, legacy)
        self.assertNotIn("spread_modes", canonical["aakr_policy"])
        self.assertNotIn("memory_min_per_regime", canonical["aakr_policy"])

    def test_block_thinning_does_not_fill_stable_mode_deficit_with_rare_switches(self):
        f = self.population()
        f["state"] = "usual"
        f.iloc[5400:, f.columns.get_loc("state")] = ["rare_" + str(i % 20) for i in range(600)]
        policy = options(
            dict(memory_selection="representative", memory_rows=2500, memory_block_hours=6)
        )
        selected = f.iloc[select_memory(f, policy)]
        self.assertLess(selected.state.ne("usual").mean(), 0.3)
        self.assertLess(len(selected), 1500)

    def test_legacy_forecast_registry_survives_added_horizon_column(self):
        from lib.risk.lifetime.regressor import _row_horizon

        row = dict(
            variant="forecast", experiment="test__local__A__CatBoost__forecast__6", horizon=np.nan
        )
        self.assertEqual(_row_horizon(row), 6.0)

    def test_new_policy_roundtrip_and_old_state_keep_numerical_predictions(self):
        from test_target_training import sample

        f, y, cfg = sample()
        with numerical_threads(1):
            for memory in ("diverse", "representative"):
                selected = load(
                    overrides={
                        **cfg,
                        "aakr_policy": dict(
                            memory_selection=memory, bandwidth="fixed", memory_block_hours=1
                        ),
                    }
                )
                m = ModelFactory.create(
                    dict(method="AAKR", variant="conditions"), selected
                ).fit_initial(f, y)
                expected = m.expected(f.iloc[-8:], y.iloc[-8:])
                if memory == "diverse":
                    for key in list(m.aakr_settings):
                        if key.startswith("memory_") and key != "memory_rows":
                            m.aakr_settings.pop(key)
                            m.cfg["aakr_policy"].pop(key)
                stream = io.BytesIO()
                joblib.dump(m, stream)
                stream.seek(0)
                restored = joblib.load(stream)
                for a, b in zip(expected, restored.expected(f.iloc[-8:], y.iloc[-8:])):
                    np.testing.assert_allclose(a, b, equal_nan=True)

    def test_monthly_memory_refresh_uses_only_supplied_training_history(self):
        from test_target_training import sample

        f, y, cfg = sample()
        cfg = load(
            overrides={
                **cfg,
                "aakr_policy": dict(
                    memory_selection="representative",
                    memory_rows=20,
                    memory_block_hours=1,
                    bandwidth="fixed",
                ),
            }
        )
        with numerical_threads(1):
            model = ModelFactory.create(dict(method="AAKR", variant="conditions"), cfg).fit_initial(
                f.iloc[:80], y.iloc[:80]
            )
            model.update(
                f.iloc[80:120], y.iloc[80:120], memory_history=(f.iloc[:120], y.iloc[:120])
            )
        self.assertEqual(len(model.memory_f), 20)
        self.assertTrue(model.memory_f.index.isin(f.index[:120]).all())
        self.assertTrue(model.memory_f.index.isin(f.index[80:120]).any())
        self.assertFalse(model.memory_f.index.isin(f.index[120:]).any())
        np.testing.assert_array_equal(model.memory_y, y.reindex(model.memory_f.index))


class MemoryPublicationTests(unittest.TestCase):
    def test_four_combinations_publish_and_restore_independent_packages(self):
        from lib.inference.loader import load_detector
        from lib.inference.runtime import Model
        from lib.training.pipeline import run
        from test_runtime_performance import fixture

        with (
            tempfile.TemporaryDirectory() as temporary,
            numerical_threads(1),
            redirect_stdout(io.StringIO()),
        ):
            cfg = fixture(temporary)
            cfg = load(
                overrides={
                    **cfg,
                    "models": ["AAKR"],
                    "validate_candidate": False,
                    "history_policy": {**cfg["history_policy"], "bootstrap": False},
                    "aakr_policy": {
                        "memory_rows": 60,
                        "bandwidth": "fixed",
                        "spread_min_effective": 2,
                        "spread_modes": ["local", "statistical"],
                        "memory_selections": ["diverse", "representative"],
                    },
                }
            )
            path = Path(cfg["data_root"]) / "К-1/hourly.parquet"
            raw = pd.read_parquet(path).iloc[:1500]
            raw.to_parquet(path, index=False)
            with patch(
                "lib.training.experiment.ExperimentRunner._score",
                side_effect=RuntimeError("interrupted after publication"),
            ):
                interrupted = run(cfg, train_classifiers=False)
            self.assertTrue(interrupted["status"].status.eq("failed").all())
            published = pd.read_csv(Path(cfg["output"]) / "models.csv")
            self.assertEqual(len(published), 4)
            self.assertTrue(published.status.eq("ready").all())
            with patch(
                "lib.training.trainer.train_month",
                side_effect=AssertionError("completed checkpoints must not retrain"),
            ):
                result = run(cfg, train_classifiers=False)
            self.assertTrue(
                result["status"].status.eq("complete").all(), result["status"].to_string()
            )
            registry = pd.read_csv(Path(cfg["output"]) / "models.csv")
            self.assertEqual(len(registry), 4)
            self.assertEqual(
                len(set(zip(registry.aakr_spread_mode, registry.aakr_memory_selection))), 4
            )
            raw = raw.assign(TimeValue=pd.to_datetime(raw.TimeValue)).set_index("TimeValue")
            tokens = set()
            for row in registry.itertuples():
                folder = Path(row.model_dir)
                meta = json.loads((diagnostics_for_model(folder) / "aakr.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["policy"]["memory_selection"], row.aakr_memory_selection)
                self.assertEqual(meta["spread_mode"], row.aakr_spread_mode)
                config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
                tokens.add(config["checkpoint_fingerprint"])
                frozen, native = load_detector(folder), Model(folder)
                a, b = frozen.score(raw), native.score(raw)
                np.testing.assert_allclose(a.expected, b.expected, equal_nan=True)
                pd.testing.assert_frame_equal(a.hourly, b.hourly, rtol=1e-7, atol=1e-9)
            self.assertEqual(len(tokens), 4)


if __name__ == "__main__":
    unittest.main()
