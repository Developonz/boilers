"""Corrected physical loads survive group alignment, training and frozen inference."""

import io
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]

from lib.config import detector_config
from lib.inference.loader import load_detector
from lib.preprocessing.catalog import load_sources
from lib.preprocessing.load import load_from_components
from lib.preprocessing.schema import SensorSchema, align_load_roles, map_frame
from lib.risk.export import freeze_preparation
from lib.risk.features import direct_features
from lib.risk.options import direct_options
from lib.risk.portable import Model as WindowModel
from lib.training.pipeline import run
from test_runtime_performance import fixture


class CompositeLoadTests(unittest.TestCase):
    def test_repository_roles_have_correct_physical_loads(self):
        schema = SensorSchema(ROOT / "sensor_roles.xlsx")
        for unit in ["К-3", "К-5", "К-6", "К-7", "К-8"]:
            rows = schema.read(unit)
            loads = [r for r in rows if r["role"] == "load"]
            self.assertEqual(len(loads), 1 if unit == "К-3" else 2)
            self.assertTrue(any("нитка Б" in r["original"] for r in loads))
            self.assertFalse(any("пароперегревателя" in r["original"] for r in loads))

    def test_component_sum_preserves_missing_and_supports_decimal_commas(self):
        frame = pd.DataFrame({"a": ["100,5", None, "0", "inf"], "b": ["99,5", "90", "0", "10"]})
        result = load_from_components(frame, dict(column="total", sources=["a", "b"]))
        np.testing.assert_allclose(result.total, [200, np.nan, 0, np.nan], equal_nan=True)

    def test_mixed_single_and_composite_steam_loads_align_to_one_group_key(self):
        def row(original, key, role="load"):
            return dict(original=original, key=key, role=role, units="т/ч")
        roles = {"К-1": [row("F пара", "расход пара")],
                 "К-2": [row("F пара нитка А", "расход пара нитка а"),
                          row("F пара нитка Б", "расход пара нитка б")]}
        aligned, changed = align_load_roles(roles)
        self.assertTrue(changed)
        for rows in aligned.values():
            self.assertEqual([r["key"] for r in rows if r["role"] == "load"], ["нагрузка котла"])
        raw = pd.DataFrame({"F пара нитка А": [160.0], "F пара нитка Б": [140.0], "Состояние": "Работа"})
        mapped, _, *_ = map_frame(raw, aligned["К-2"], "К-2")
        self.assertEqual(mapped["нагрузка котла"].iloc[0], 300)

    def test_training_classifier_features_and_dashboard_keep_the_same_sum(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            cfg = fixture(temporary)
            source = Path(cfg["data_root"]) / "К-1/hourly.parquet"
            raw = pd.read_parquet(source)
            a, b = "КА-1 F пара нитка А", "КА-1 F пара нитка Б"
            original = raw.pop("load")
            raw[a], raw[b] = original * .45, original * .55
            raw.loc[2300, b] = np.nan
            raw.to_parquet(source, index=False)
            wb = openpyxl.load_workbook(cfg["sensor_file"])
            sheet = wb.active
            sheet.cell(2, 1, a)
            sheet.cell(2, 3, "расход пара нитка а")
            sheet.append([b, "нагрузка", "расход пара нитка б", "т/ч"])
            wb.save(cfg["sensor_file"])
            wb.close()
            cfg.update(models=["AAKR"], feature_sets=["conditions"],
                       threshold_policy={"methods": ["global"]})
            cfg = detector_config(cfg)
            contexts, issues = load_sources(cfg)
            self.assertFalse(issues)
            context = contexts["К-1"]
            self.assertEqual(context["load"], "нагрузка котла")
            self.assertTrue(pd.isna(context["frame"][context["load"]].iloc[2300]))
            np.testing.assert_allclose(context["frame"][context["load"]].iloc[:2300], original.iloc[:2300])
            run(cfg)
            model_folder = next(Path(cfg["output"]).glob("experiments/*/*/model"))
            runtime = load_detector(model_folder)
            physical = runtime.normalize_input(raw)
            expected, actual = runtime.score(context["frame"]), runtime.score(physical)
            pd.testing.assert_frame_equal(expected.hourly, actual.hourly)
            # The direct classifier and lifetime model use this same preparation.
            options = direct_options(dict(horizon_hours=48))
            at = physical.index[-1]
            expected_features = direct_features(context, cfg, options, start=at)[0]
            frozen = freeze_preparation(contexts, cfg)
            portable = SimpleNamespace(config=dict(units=frozen["units"], preparation=frozen["preparation"],
                                                  sensor_rules=frozen["sensor_rules"], options=options,
                                                  available_at=str(physical.index[0]),
                                                  columns=list(expected_features)))
            features, _, missing = WindowModel.features(portable, physical, "К-1", at)
            self.assertNotIn(context["load"], missing)
            pd.testing.assert_frame_equal(features, expected_features)
            sys.path.insert(0, str(ROOT.parent / "backend"))
            from ml_service.regression.service import RegressorService
            from shared.telemetry.steam_load import steam_load
            from shared.telemetry.causal_cleaning import install_window_acceleration

            with patch.dict(WindowModel.features.__globals__, {}):
                self.assertTrue(install_window_acceleration(SimpleNamespace(features=WindowModel.features)))
                fast_features, _, _ = WindowModel.features(portable, physical, "К-1", at)
                pd.testing.assert_frame_equal(features, fast_features)

            service = RegressorService(Path(temporary), str(source), str(model_folder), "mean::instant", None,
                                24, .5, 3, (1, 2, 3))
            lm = service.model()
            frame, _, _ = service.data()
            self.assertAlmostEqual(frame.at[at, lm.run_col], original.iloc[-1])
            self.assertAlmostEqual(steam_load(frame, at, lm)["value"], original.iloc[-1])


if __name__ == "__main__":
    unittest.main()
