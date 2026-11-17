"""Self-free condition heads, honest state checks and complete monthly exports."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]
from lib.config import load
from lib.models.conditions import snapshot_monitor
from lib.models.state_consistency import StateConsistencyMonitor
from lib.preprocessing.catalog import load_sources
from lib.preprocessing.condition_inputs import inputs, monitored_conditions, safe_columns
from lib.reporting.conditions import condition_report
from lib.threads import numerical_threads
from lib.training.pipeline import run
from test_runtime_performance import fixture


def sources(folder, models=None, variants=None):
    cfg = fixture(folder)
    path = Path(cfg["data_root"]) / "К-1/hourly.parquet"
    data = pd.read_parquet(path)
    rng = np.random.default_rng(5)
    data["давление мазута"] = 0.04 * data.load + rng.normal(0, 0.1, len(data))
    data["motor_current"] = np.where(
        data.mechanism.eq("on"), 0.05 * data.load + rng.normal(0, 0.1, len(data)), 0.0
    )
    data.to_parquet(path, index=False)
    book = openpyxl.load_workbook(cfg["sensor_file"])
    book.active.append(["давление мазута", "условие", "давление мазута", "МПа"])
    book.active.append(["motor_current", "условие", "motor_current", "А"])
    book.save(cfg["sensor_file"])
    book.close()
    cfg = load(
        overrides={
            **cfg,
            "models": models or ["AAKR"],
            "feature_sets": variants or ["conditions"],
            "validate_candidate": False,
            "threshold_policy": {"methods": ["global"]},
            "aakr_policy": {
                "memory_rows": 60,
                "bandwidth": "fixed",
                "spread_mode": "local",
                "spread_min_effective": 2,
            },
            "condition_monitor": {
                "state_pairs": {"К-1": [{"state": "mechanism", "current": "motor_current"}]}
            },
        }
    )
    return cfg, data


class ConditionMonitorTests(unittest.TestCase):
    def test_settings_and_load_components(self):
        cfg = load()
        self.assertTrue(cfg["condition_monitor"]["enabled"])
        for bad in (
            {"inputs": ["x", "x"]},
            {"state_min_agreement": 0.4},
            {"state_persist_hours": 0},
            {"state_pairs": {"u": [1]}},
        ):
            with self.assertRaises(ValueError):
                load(overrides={"condition_monitor": bad})
        c = {
            "roles": {"total": "load", "A": "condition", "B": "condition", "current": "condition"},
            "load_definition": {"sources": ["A", "B"]},
        }
        self.assertEqual(
            monitored_conditions({"u": c}, {"sources": ["u"]}, cfg["condition_monitor"]),
            ["current"],
        )

    def test_no_self_or_regime_derived_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _ = sources(tmp)
            contexts, _ = load_sources(cfg)
            c = contexts["К-1"]
            target = "motor_current"
            cols = safe_columns(c, target)
            self.assertNotIn(target, cols)
            self.assertNotIn(target + "::delta_1h", cols)
            self.assertFalse(any(col.startswith("regime::") for col in cols))
            before = inputs(c, target, cols)
            c["features"][target] = 1e10
            c["features"][target + "::delta_1h"] = 1e10
            for col in c["features"]:
                if col.startswith("regime::"):
                    c["features"][col] = "leaked"
            pd.testing.assert_frame_equal(before, inputs(c, target, cols))

    def test_states_multi_category_missing_and_persistence(self):
        ix = pd.date_range("2024-01-01", periods=600, freq="h")
        labels = np.tile(np.repeat(["working", "reserve", "maintenance"], 40), 5)
        current = np.where(labels == "working", 10.0, 0.0)
        c = dict(
            unit="u",
            roles={"state": "state", "current": "condition"},
            cleaned=pd.DataFrame(dict(state=labels, current=current), index=ix),
            eligible=pd.Series(True, index=ix),
        )
        cfg = load(
            overrides={
                "min_sensor_rows": 10,
                "condition_monitor": {
                    "state_pairs": {"u": [dict(state="state", current="current")]}
                },
            }
        )
        monitor = StateConsistencyMonitor.fit({"u": c}, ["u"], ix[:360], ix[360:480], cfg)
        self.assertEqual(monitor.rules[0]["status"], "ready")
        self.assertEqual(
            monitor.rules[0]["mapping"], {"maintenance": 0, "reserve": 0, "working": 1}
        )
        self.assertFalse(monitor.evaluate(c).alert.any())
        c["cleaned"].loc[ix[490:500], "current"] = 0
        c["cleaned"].loc[ix[510:515], "current"] = np.nan
        c["cleaned"].loc[ix[515:520], "state"] = "new_mode"
        check = monitor.evaluate(c).set_index("time")
        self.assertFalse(check.loc[ix[490:492], "alert"].any())
        self.assertTrue(check.loc[ix[492:500], "alert"].all())
        self.assertFalse(check.loc[ix[510:520], "comparable"].any())

    def test_monthly_heads_export_runtime_and_expert_coverage(self):
        from lib.inference.loader import load_detector
        from lib.inference.runtime import Model

        with (
            tempfile.TemporaryDirectory() as tmp,
            numerical_threads(1),
            redirect_stdout(io.StringIO()),
        ):
            cfg, raw = sources(
                tmp, models=["AAKR", "CatBoost"], variants=["conditions", "conditions_neighbors"]
            )
            contexts, issues = load_sources(cfg)
            self.assertFalse(issues)
            result = run(cfg, train_classifiers=False)
            self.assertTrue(
                result["status"].status.eq("complete").all(), result["status"].to_string()
            )
            registry = pd.read_csv(Path(cfg["output"]) / "models.csv")
            self.assertEqual(len(registry), 3)
            frame = raw.assign(TimeValue=pd.to_datetime(raw.TimeValue)).set_index("TimeValue")
            for row in registry.itertuples():
                folder = Path(row.model_dir)
                exported = json.loads(
                    (folder / "condition_monitor.json").read_text(encoding="utf-8")
                )
                self.assertEqual(set(exported["heads"]), {"давление мазута", "motor_current"})
                m = load_detector(folder)
                self.assertTrue(set(exported["heads"]).issubset(m.cols))
                for sensor, info in exported["heads"].items():
                    self.assertNotIn(sensor, info["inputs"])
                    self.assertNotIn(sensor, info["neighbors"])
                    self.assertFalse(any(c.startswith("regime::") for c in info["features"]))
                    if m.spec["variant"] == "conditions":
                        self.assertFalse(info["neighbors"])
                    else:
                        self.assertTrue(info["neighbors"])
                a, b = (
                    m.score(frame, period_start="2024-04-01"),
                    Model(folder).score(frame, period_start="2024-04-01"),
                )
                np.testing.assert_allclose(a.expected, b.expected, equal_nan=True)
                pd.testing.assert_frame_equal(a.hourly, b.hourly)
                pd.testing.assert_frame_equal(a.state_checks, b.state_checks)
                for sensor in exported["heads"]:
                    self.assertTrue(a.expected[sensor]["разброс"].notna().any())
                roles = pd.read_csv(folder / "sensors.csv").set_index("датчик")
                self.assertEqual(roles.loc["motor_current", "роль"], "проверяется")
                self.assertEqual(roles.loc["motor_current", "входная роль"], "condition")
                directory = folder.parent
                self.assertTrue((directory / "state_checks.parquet").exists())
                item = dict(directory=directory, method=m.spec["method"], unit="К-1", spec=m.spec)
                html = condition_report(item, cfg, contexts["К-1"])
                self.assertIn("motor_current", html)
                self.assertIn("состояний", html)
                cloned = snapshot_monitor(m.state["condition_monitor"])
                cloned.heads["motor_current"].columns.clear()
                self.assertTrue(m.state["condition_monitor"].heads["motor_current"].columns)
                if m.spec["method"] == "AAKR":
                    self.assertTrue(cloned.shared_memory)
                    self.assertFalse(any(hasattr(h, "model") for h in cloned.heads.values()))
                with patch(
                    "lib.training.conditions.update_candidate",
                    side_effect=AssertionError("Unexpected refit"),
                ):
                    # A completed run must reuse checkpoints and its mandatory exports.
                    again = run(cfg, train_classifiers=False)
                    self.assertTrue(again["status"].status.eq("complete").all())

    def test_other_regressors_and_related_keep_condition_exports(self):
        from lib.inference.loader import load_detector

        with (
            tempfile.TemporaryDirectory() as tmp,
            numerical_threads(1),
            redirect_stdout(io.StringIO()),
        ):
            cfg, raw = sources(
                tmp,
                models=[
                    "AAKRRobust",
                    "MSET",
                    "analogs",
                    "CatBoostMulti",
                    "HistGradientBoosting",
                    "CatBoostCorrection",
                ],
                variants=["conditions", "conditions_neighbors", "related"],
            )
            result = run(cfg, train_classifiers=False)
            self.assertTrue(
                result["status"].status.eq("complete").all(), result["status"].to_string()
            )
            rows = pd.read_csv(Path(cfg["output"]) / "models.csv")
            self.assertEqual(len(rows), 14)
            raw = raw.assign(TimeValue=pd.to_datetime(raw.TimeValue)).set_index("TimeValue")
            for row in rows.itertuples():
                model = load_detector(row.model_dir)
                self.assertEqual(
                    set(model.state["condition_monitor"].heads),
                    {"motor_current", "давление мазута"},
                )
                scored = model.score(raw, period_start="2024-04-01")
                self.assertTrue(
                    scored.expected["давление мазута"]["разброс"].notna().any(), str(row.model_dir)
                )
                self.assertTrue((Path(row.model_dir) / "condition_monitor.json").is_file())

    def test_pooled_heads_and_rules_are_saved_for_every_unit(self):
        from lib.inference.loader import load_detector

        with (
            tempfile.TemporaryDirectory() as tmp,
            numerical_threads(1),
            redirect_stdout(io.StringIO()),
        ):
            cfg, raw = sources(tmp, variants=["conditions_neighbors"])
            root = Path(cfg["data_root"])
            (root / "К-2").mkdir()
            raw.to_parquet(root / "К-2/hourly.parquet", index=False)
            book = openpyxl.load_workbook(cfg["sensor_file"])
            copied = book.copy_worksheet(book.active)
            copied.title = "К-2"
            book.save(cfg["sensor_file"])
            book.close()
            cfg = load(
                overrides={
                    **cfg,
                    "groups": {"test": ["К-1", "К-2"]},
                    "scenarios": ["pooled"],
                    "condition_monitor": {
                        **cfg["condition_monitor"],
                        "state_pairs": {
                            u: [{"state": "mechanism", "current": "motor_current"}]
                            for u in ["К-1", "К-2"]
                        },
                    },
                }
            )
            result = run(cfg, train_classifiers=False)
            self.assertTrue(
                result["status"].status.eq("complete").all(), result["status"].to_string()
            )
            rows = pd.read_csv(Path(cfg["output"]) / "models.csv")
            self.assertEqual(set(rows.unit), {"К-1", "К-2"})
            raw = raw.assign(TimeValue=pd.to_datetime(raw.TimeValue)).set_index("TimeValue")
            for row in rows.itertuples():
                model = load_detector(row.model_dir)
                self.assertTrue(model.state["condition_monitor"].shared_memory)
                self.assertEqual(
                    {k[1] for k in model.state["model"].memory_f.index}, {"К-1", "К-2"}
                )
                self.assertEqual(
                    {r["unit"] for r in model.state["condition_monitor"].states.rules},
                    {"К-1", "К-2"},
                )
                scored = model.score(raw, period_start="2024-04-01")
                self.assertEqual(set(scored.state_checks.unit), {row.unit})
                self.assertTrue(scored.expected["motor_current"]["разброс"].notna().any())

    def test_uncalibrated_condition_is_not_a_zero_error_and_native_copy_is_safe(self):
        from catboost import CatBoost
        from lib.config import experiments
        from lib.models.snapshots import snapshot_model
        from lib.training.conditions import calibration_errors
        from lib.training.pipeline import update_at

        with (
            tempfile.TemporaryDirectory() as tmp,
            numerical_threads(1),
            redirect_stdout(io.StringIO()),
        ):
            cfg, _ = sources(tmp, models=["CatBoost"])
            contexts, _ = load_sources(cfg)
            spec = next(experiments(cfg))
            with patch(
                "lib.training.conditions.calibration_errors", wraps=calibration_errors
            ) as calibrated:
                state, _ = update_at(contexts, spec, pd.Timestamp(cfg["first_test"]), cfg)
                self.assertEqual(
                    calibrated.call_count, 1
                )  # initial reference reuses the same residuals
            monitor = state["condition_monitor"]
            self.assertTrue(monitor.heads["motor_current"].calibrated)
            original = set(monitor.heads["motor_current"].ingested)
            with patch.object(
                CatBoost, "__deepcopy__", side_effect=AssertionError("Native deepcopy")
            ):
                clone = snapshot_monitor(monitor)
                snapshot_model(state["model"])
            clone.heads["motor_current"].ingested.clear()
            self.assertEqual(monitor.heads["motor_current"].ingested, original)
            ix = pd.MultiIndex.from_product(
                [contexts["К-1"]["frame"].index[-4:], ["К-1"]], names=["time", "unit"]
            )
            errors = calibration_errors(clone, contexts, spec, ix, ix)
            self.assertFalse(clone.heads["motor_current"].calibrated)
            self.assertTrue(errors.motor_current.isna().all())
            _, spread, _ = clone.expected(contexts["К-1"])
            self.assertTrue(spread.motor_current.isna().all())

    def test_robust_neighbor_head_never_uses_its_own_current_value(self):
        from lib.config import experiments
        from lib.preprocessing.condition_inputs import target_values
        from lib.training.pipeline import update_at

        with (
            tempfile.TemporaryDirectory() as tmp,
            numerical_threads(1),
            redirect_stdout(io.StringIO()),
        ):
            cfg, _ = sources(tmp, models=["AAKRRobust"], variants=["conditions_neighbors"])
            contexts, _ = load_sources(cfg)
            state, _ = update_at(
                contexts, next(experiments(cfg)), pd.Timestamp(cfg["first_test"]), cfg
            )
            head = state["condition_monitor"].heads["давление мазута"]
            self.assertTrue(state["condition_monitor"].shared_memory)
            self.assertTrue(head.neighbors)
            c = contexts["К-1"]
            small = {
                k: v.iloc[-16:].copy()
                if isinstance(v, (pd.Series, pd.DataFrame)) and v.index.equals(c["frame"].index)
                else v
                for k, v in c.items()
            }
            from lib.preprocessing.datasets import dataset

            monitor = state["condition_monitor"]
            f = dataset(small, "conditions_neighbors", 0, cfg, method="AAKRRobust")[0]
            before = monitor.expected(small, state["model"], f)
            small["cleaned"][head.target] += 1e6
            small["features"][head.target] += 1e6
            f = dataset(small, "conditions_neighbors", 0, cfg, method="AAKRRobust")[0]
            after = monitor.expected(small, state["model"], f)
            for a, b in zip(before[:2], after[:2]):
                np.testing.assert_allclose(
                    a[head.target], b[head.target], rtol=0, atol=0, equal_nan=True
                )
            eligible = small["eligible"].copy()
            small["eligible"][:] = True
            small["eligible"].iloc[0] = False
            values = target_values(small, [head.target], 3)
            self.assertTrue(values.iloc[:4].isna().all().all())
            self.assertTrue(values.iloc[4:].notna().all().all())
            small["eligible"] = eligible

    def test_all_thresholds_expert_colours_and_repair_without_training(self):
        from lib.artifacts.detector_results import saved_experiments
        from lib.artifacts.publication import export_ready
        from lib.config.expert_review import expert_review_options
        from lib.inference.loader import load_detector
        from lib.research.expert_review import prepare_variant

        with (
            tempfile.TemporaryDirectory() as tmp,
            numerical_threads(1),
            redirect_stdout(io.StringIO()),
        ):
            cfg, raw = sources(tmp)
            cfg = load(
                overrides={
                    **cfg,
                    "threshold_policy": {"methods": ["global", "regime", "quantile", "conformal"]},
                }
            )
            result = run(cfg, train_classifiers=False)
            self.assertTrue(
                result["status"].status.eq("complete").all(), result["status"].to_string()
            )
            contexts, _ = load_sources(cfg)
            item = saved_experiments(cfg)[0]
            review = prepare_variant(
                cfg, contexts["К-1"], item, expert_review_options(cfg), "Проверка"
            )
            self.assertTrue(review.deviations.motor_current.notna().any())
            self.assertTrue(review.deviations["давление мазута"].notna().any())
            self.assertIn("motor_current", review.metadata["targets"])
            folder = Path(item["directory"]) / "model"
            model = load_detector(folder)
            data = raw.assign(TimeValue=pd.to_datetime(raw.TimeValue)).set_index("TimeValue")
            values = model.score(data, period_start="2024-04-01")
            names = set(values.hourly.columns.get_level_values(0))
            for method in ("regime", "quantile", "conformal"):
                self.assertTrue(any(name.startswith(method + "::") for name in names))
            clone = snapshot_monitor(model.state["condition_monitor"])
            self.assertEqual(set(clone.heads), {"motor_current", "давление мазута"})
            # Even a self-consistent manifest cannot claim readiness without
            # the mandatory condition-monitor contract file.
            manifest_path = folder / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.pop("condition_monitor.json")
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            (folder / "condition_monitor.json").unlink()
            self.assertFalse(export_ready(folder, model.cfg["checkpoint_fingerprint"]))
            with patch(
                "lib.models.kernel.KernelPredictor._fit_backend",
                side_effect=AssertionError("Refit forbidden"),
            ):
                again = run(cfg, train_classifiers=False)
            self.assertTrue(
                again["status"].status.eq("complete").all(), again["status"].to_string()
            )
            self.assertTrue(export_ready(folder, model.cfg["checkpoint_fingerprint"]))


if __name__ == "__main__":
    unittest.main()
