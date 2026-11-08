"""Four public notebooks; comparison retains the shared detector/export lifecycle."""

import ast
import io
import json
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
from lib.config import saved_settings
from lib.inference.loader import load_detector
from lib.models import NormalModel
from lib.research.detector_comparison import DetectorComparison
from lib.research.journal_comparison import prepare_pair
from lib.threads import numerical_threads
from lib.training.pipeline import update_at
from lib.training.specifications import experiments
from test_aakr_journal import paired_sources


class NotebookRouteTests(unittest.TestCase):
    def test_four_routes_compile_and_sources_exist(self):
        expected = {
            "01_EDA.ipynb",
            "02_Регрессоры.ipynb",
            "03_Классификатор.ipynb",
            "04_Время_до_аварии.ipynb",
        }
        self.assertEqual({p.name for p in ROOT.glob("*.ipynb")}, expected)
        for name in expected:
            book = json.loads((ROOT / name).read_text(encoding="utf-8"))
            for cell in book["cells"]:
                if cell["cell_type"] != "code":
                    continue
                tree = ast.parse("".join(cell["source"]))
                self.assertFalse(
                    any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in ast.walk(tree))
                )
                for n in tree.body:
                    if isinstance(n, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == "SOURCE_NOTEBOOK" for t in n.targets
                    ):
                        # Lifetime uses TRAINING_DIR / literal; others use the literal itself.
                        value = n.value.right if isinstance(n.value, ast.BinOp) else n.value
                        if isinstance(value, ast.Constant) and value.value:
                            self.assertTrue((ROOT / value.value).is_file(), name)
        values = saved_settings(
            ROOT / "02_Регрессоры.ipynb", names=("RUN_MODE", "SETTINGS", "PROFILE")
        )
        self.assertEqual(values["RUN_MODE"], "single")
        self.assertEqual(values["SETTINGS"]["models"], ["CatBoost"])
        self.assertTrue(values["PROFILE"]["enabled"])

    def test_comparison_preserves_selection_and_rejects_different_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, new_root = paired_sources(tmp)
            cfg.update(
                models=["AAKR", "CatBoost"],
                feature_sets=["conditions", "related", "forecast"],
                horizons=[6],
            )
            settings = dict(
                old_root=cfg["data_root"], new_root=str(new_root), output=str(Path(tmp) / "pair")
            )
            with patch.object(
                NormalModel, "fit_initial", side_effect=AssertionError("fit during preparation")
            ):
                pair = DetectorComparison.prepare(cfg, comparison=settings)
            for branch in pair.configs.values():
                for key in ("models", "feature_sets", "horizons", "scenarios", "groups"):
                    self.assertEqual(branch[key], cfg[key])
                specs = list(experiments(branch))
                self.assertIn(
                    ("CatBoost", "forecast", 6),
                    [(s["method"], s["variant"], s["horizon"]) for s in specs],
                )
            data = new_root / "К-1/hourly.parquet"
            raw = pd.read_parquet(data)
            raw.loc[400, "pressure"] += 1
            raw.to_parquet(data, index=False)
            with self.assertRaisesRegex(ValueError, "physical measurements"):
                DetectorComparison.prepare(cfg, comparison=settings)

    def test_aakr_numerics_match_previous_paired_workflow(self):
        with tempfile.TemporaryDirectory() as tmp, numerical_threads(1):
            cfg, new_root = paired_sources(tmp)
            cfg.update(models=["AAKR"], feature_sets=["related"], scenarios=["local"])
            previous = prepare_pair(
                cfg, old_root=cfg["data_root"], new_root=new_root, output=str(Path(tmp) / "before")
            )
            current = DetectorComparison.prepare(
                cfg,
                comparison=dict(
                    old_root=cfg["data_root"],
                    new_root=str(new_root),
                    output=str(Path(tmp) / "after"),
                ),
            )
            for branch in ("old", "journal"):
                old_cfg, new_cfg = previous["configs"][branch], current.configs[branch]
                old, _ = update_at(
                    previous["contexts"][branch],
                    next(experiments(old_cfg)),
                    pd.Timestamp(cfg["first_test"]),
                    old_cfg,
                )
                new, _ = update_at(
                    current.contexts[branch],
                    next(experiments(new_cfg)),
                    pd.Timestamp(cfg["first_test"]),
                    new_cfg,
                )
                self.assertIsNotNone(old)
                self.assertIsNotNone(new)
                from lib.training.scoring import score_context

                old_views, _, old_errors, _ = score_context(
                    old, previous["contexts"][branch]["К-1"], next(experiments(old_cfg)), old_cfg
                )
                new_views, _, new_errors, _ = score_context(
                    new, current.contexts[branch]["К-1"], next(experiments(new_cfg)), new_cfg
                )
                np.testing.assert_allclose(old_errors, new_errors, equal_nan=True)
                pd.testing.assert_frame_equal(
                    old_views["mean::instant"], new_views["mean::instant"]
                )

    def test_new_comparison_publishes_loadable_packages_before_readonly_reports(self):
        from lib.reporting import detectors as reports

        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            numerical_threads(1),
        ):
            cfg, new_root = paired_sources(tmp)
            cfg.update(models=["AAKR", "CatBoost"], feature_sets=["conditions"])
            pair = DetectorComparison.prepare(
                cfg,
                comparison=dict(
                    old_root=cfg["data_root"],
                    new_root=str(new_root),
                    output=str(Path(tmp) / "pair"),
                ),
            )
            result = pair.run()
            for branch in result:
                self.assertTrue(result[branch]["status"].status.eq("complete").all())
                registry = pd.read_csv(Path(pair.configs[branch]["output"]) / "models.csv")
                self.assertEqual(len(registry), 2)
                for row in registry.itertuples():
                    model = load_detector(row.model_dir)
                    context = pair.contexts[branch]["К-1"]
                    scored = model.score(context["frame"], period_start="2025-11-01")
                    self.assertTrue(scored.hourly.notna().any().any())
            with (
                patch.object(reports, "show_html"),
                patch.object(
                    NormalModel, "fit_initial", side_effect=AssertionError("report fitting")
                ),
                patch.object(
                    NormalModel, "expected", side_effect=AssertionError("report prediction")
                ),
            ):
                summary = reports.comparison_results(pair, {"views": ["mean::instant"]})
            self.assertEqual(set(summary.branch), {"old", "journal"})
            self.assertEqual(set(summary.method), {"AAKR", "CatBoost"})


if __name__ == "__main__":
    unittest.main()
