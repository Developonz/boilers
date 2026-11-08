"""Compact universal 02: configuration preservation, model lifecycle and saved reports."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]
import lib.reporting.detectors as C
from lib.events.journal import background_mask, options
from lib.models import NormalModel, RelatedKernelModel
from lib.preprocessing.catalog import load_sources, prepared_sources_valid
from lib.preprocessing.history import healthy
from lib.threads import numerical_threads
from lib.training.pipeline import run, update_at
from lib.training.profile import configure
from lib.training.scoring import score_context
from lib.training.specifications import experiments
from test_aakr_journal import paired_sources
from test_runtime_performance import fixture


class Clean02Tests(unittest.TestCase):
    def test_sparse_correction_waits_for_two_train_rows_and_previous_model_keeps_scoring(self):
        with tempfile.TemporaryDirectory() as folder:
            base = fixture(folder)
            base.update(models=["CatBoostCorrection"], feature_sets=["conditions"])
            cfg = configure(base)
            contexts, _ = load_sources(cfg)
            c = contexts["К-1"]
            spec = next(experiments(cfg))
            c["frame"]["Состояние"] = "Нет данных"
            c["frame"].iloc[100:102, c["frame"].columns.get_loc("Состояние")] = "Работа"
            with numerical_threads(1):
                state, audit = update_at(contexts, spec, pd.Timestamp("2024-03-01"), cfg)
                self.assertIsNone(state)
                self.assertEqual(audit["required_train"], 2)
                c["frame"].iloc[102, c["frame"].columns.get_loc("Состояние")] = "Работа"
                state, audit = update_at(contexts, spec, pd.Timestamp("2024-03-01"), cfg)
                self.assertIsNotNone(state, audit)
                c["frame"]["Состояние"] = "Нет данных"
                retained, audit = update_at(contexts, spec, pd.Timestamp("2024-04-01"), cfg, state)
                self.assertEqual(audit["status"], "using_previous_model")
                self.assertIs(retained["model"], state["model"])
                views, _, _, _ = score_context(retained, c, spec, cfg, with_features=False)
                self.assertTrue(views["mean::instant"].score.notna().any())

    def test_config_keeps_paths_models_dates_and_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as folder:
            base = fixture(folder)
            base["models"] = ["AAKR", "CatBoostMulti"]
            base["feature_sets"] = ["conditions", "related"]
            original = json.dumps(base, sort_keys=True)
            cfg = configure(base)
            for key in (
                "data_root",
                "data_paths",
                "groups",
                "models",
                "feature_sets",
                "sensor_file",
                "sensor_rules",
                "output",
                "first_test",
            ):
                self.assertEqual(cfg[key], base[key])
            self.assertIsNone(options(cfg)["start"])
            self.assertEqual(cfg["threshold_policy"]["methods"], ["global"])
            self.assertFalse(cfg["history_policy"]["bootstrap"])
            self.assertEqual(configure(base, {"enabled": False}), base)
            self.assertEqual(original, json.dumps(base, sort_keys=True))
            contexts, _ = load_sources(cfg)
            self.assertLess(contexts["К-1"]["frame"].index[0], pd.Timestamp("2025-07-01"))
            self.assertTrue(prepared_sources_valid(contexts, cfg))

    def test_journal_filter_and_background_match_06(self):
        with tempfile.TemporaryDirectory() as folder:
            base, new = paired_sources(folder)
            base["data_root"] = str(new)
            old = configure(base, {"use_journal": False})
            journal = configure(base, {"use_journal": True})
            a, _ = load_sources(old)
            b, _ = load_sources(journal)
            x = healthy(a["К-1"], "2025-10-01", old)
            y = healthy(b["К-1"], "2025-10-01", journal)
            self.assertEqual(x.sum() - y.sum(), 22)
            self.assertNotIn("Ж_Состояние", b["К-1"]["features"])
            anchor = pd.Timestamp("2025-07-01") + pd.Timedelta(hours=2300)
            window = pd.date_range(
                anchor - pd.Timedelta("5h"), anchor + pd.Timedelta("5h"), freq="h"
            )
            self.assertTrue(background_mask(a["К-1"], old).reindex(window).all())
            self.assertFalse(background_mask(b["К-1"], journal).reindex(window).any())

    def test_all_model_variants_initial_update_and_prediction(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            base = fixture(folder)
            base.update(
                models=[
                    "AAKR",
                    "MSET",
                    "CatBoost",
                    "CatBoostMulti",
                    "CatBoostCorrection",
                    "HistGradientBoosting",
                    "analogs",
                ],
                feature_sets=["conditions", "related", "forecast"],
                horizons=[1],
            )
            cfg = configure(base)
            contexts, _ = load_sources(cfg)
            seen = []
            with numerical_threads(1):
                for spec in experiments(cfg):
                    first, audit = update_at(contexts, spec, pd.Timestamp("2024-03-01"), cfg)
                    self.assertIsNotNone(first, (spec, audit))
                    updated, audit = update_at(
                        contexts, spec, pd.Timestamp("2024-04-01"), cfg, first
                    )
                    self.assertIsNotNone(updated, (spec, audit))
                    c = contexts["К-1"]
                    take = c["frame"].index >= pd.Timestamp("2024-04-01")
                    c = {
                        k: (
                            v.loc[take]
                            if isinstance(v, (pd.DataFrame, pd.Series))
                            and v.index.equals(c["frame"].index)
                            else v
                        )
                        for k, v in c.items()
                    }
                    views, _, _, _ = score_context(updated, c, spec, cfg, with_features=False)
                    self.assertTrue(views["mean::instant"].score.notna().any(), spec)
                    self.assertTrue(views["top5::instant"].score.notna().any(), spec)
                    seen.append((spec["method"], spec["variant"]))
            self.assertIn(("AAKR", "related"), seen)
            self.assertIn(("MSET", "related"), seen)
            self.assertIn(("CatBoost", "forecast"), seen)
            for base in (
                "CatBoostCorrection",
                "AAKR+CatBoostCorrection",
                "MSET+CatBoostCorrection",
            ):
                self.assertIn((base, "related"), seen)

    def test_notebook_is_executable_and_has_a_single_settings_source(self):
        book = json.loads((ROOT / "02_Регрессоры.ipynb").read_text(encoding="utf-8"))
        settings = []
        for cell in book["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            compile(source, "<02>", "exec")
            if source.startswith("SETTINGS ="):
                settings.append(source)
            self.assertNotIn("monitoring_v3", source)
            self.assertNotIn("import *", source)
        self.assertEqual(len(settings), 1)
        self.assertIn("SENSOR_RULES", "".join("".join(c["source"]) for c in book["cells"]))

    def test_compact_reports_read_models_without_training_or_prediction(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            base = fixture(folder)
            base.update(models=["AAKR", "CatBoost"], feature_sets=["conditions", "related"])
            cfg = configure(base)
            contexts, _ = load_sources(cfg)
            result = run(cfg, contexts=contexts, train_classifiers=False)
            self.assertTrue(
                result["status"].status.eq("complete").all(), result["status"].to_string()
            )
            contexts["К-1"]["frame"].loc["2024-04-07":"2024-04-08", "Состояние"] = (
                "Аварийный ремонт"
            )
            with (
                patch.object(NormalModel, "fit_initial", side_effect=AssertionError("fit")),
                patch.object(NormalModel, "expected", side_effect=AssertionError("prediction")),
                patch.object(
                    RelatedKernelModel, "expected", side_effect=AssertionError("prediction")
                ),
                patch.object(C, "show_html") as display,
            ):
                metrics = C.render_detector_results(cfg, contexts, {})
            self.assertEqual(len(metrics), 8)
            self.assertTrue(metrics.positive_support.gt(0).all(), metrics.to_string())
            html = "".join(str(call.args[0]) for call in display.call_args_list)
            self.assertEqual(
                len(list((Path(cfg["output"]) / "notebook_report").rglob("confusion_matrix.png"))),
                8,
            )
            self.assertIn("data:image/png;base64,", html)
            for forbidden in (
                "Все метрики и границы периодов",
                "Оценочный реестр:",
                "Помесячное покрытие:",
                "Парное сравнение —",
            ):
                self.assertNotIn(forbidden, html)
            self.assertEqual(set(metrics.method), {"AAKR", "CatBoost"})
            self.assertTrue((Path(cfg["output"]) / "notebook_report" / "all_metrics.csv").exists())


if __name__ == "__main__":
    unittest.main()
