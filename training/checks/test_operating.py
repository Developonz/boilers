"""Training and frozen inference checks for the mode-aware experiment."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent), str(ROOT / "checks")]
from lib.config import load
from lib.models.aakr_memory import labels, operating_counts
from lib.models.registry import ModelFactory
from lib.preprocessing.zones import training_view
from lib.research.operating import balance_candidates, mill_channels
from test_target_training import sample


class OperatingTests(unittest.TestCase):
    def test_counts_and_swaps(self):
        x = pd.DataFrame(
            {
                "дв-а состояние": ["Включён", "откл", "1"],
                "дв-б состояние": ["Отключен", "Вкл", "выкл"],
            },
            index=pd.date_range("2025", periods=3, freq="h"),
        )
        x.attrs["state_columns"] = list(x)
        count = operating_counts(x, list(x))["дв"]
        self.assertEqual(count.iloc[:2].tolist(), [1, 1])
        self.assertTrue(pd.isna(count.iloc[2]))
        modes = labels(x, {"regime_inputs": [], "operating_counts": True})
        self.assertEqual(modes.regime.iloc[0], modes.regime.iloc[1])

    def test_hours_outside_support(self):
        x, y, cfg = sample()
        x.attrs["load_column"] = "load"
        cfg = load(
            overrides={
                **cfg,
                "aakr_policy": {
                    "stable_context": True,
                    "operating_counts": True,
                    "bandwidth": "fixed",
                    "h": 0.02,
                },
            }
        )
        model = ModelFactory.create({"method": "AAKR", "variant": "conditions"}, cfg)
        model.fit_initial(x, y)
        query = x.iloc[:3].copy()
        query["load"] = [500, 1000, 3000]
        med, spread = model.expected(query, y.iloc[:3])
        self.assertTrue(np.isfinite(med).all().all())
        self.assertTrue(spread.gt(0).all().all())
        self.assertTrue((med.ge(y.min()) & med.le(y.max())).all().all())
        self.assertFalse(model._aakr_query_support.aakr_supported.any())
        self.assertTrue(
            model._aakr_query_support.aakr_effective_context_analogs.gt(1).all()
        )

    def test_binding(self):
        names = [
            "КА-1 Стартовый небаланс при включении в параллель",
            "КА-1 Небаланс пар/вода средний 10 мин (Fpv-Fpp-Frnp-Nст)",
            "КА-1 Ток двигателя ММТ-1А",
            "КА-1 Ток двигателя ПСУ 1А",
            "КА-1 Т аэросмеси ММТ-1А горелка №1",
            "КА-1 Т аэросмеси ММТ-1Б горелка №3",
            "КА-1 Выходной ток на управление ПСУ-1А",
        ]
        self.assertEqual(balance_candidates(names, "К-1"), [names[1]])
        self.assertEqual(list(mill_channels(names, 1)), [("а", *names[2:5])])
        self.assertFalse(list(mill_channels(names, 2)))

    def test_rule_and_zone_masks(self):
        ix = pd.date_range("2025", periods=3, freq="h")
        raw = pd.DataFrame({"load": [100] * 3, "x": [10, 20, 30]}, index=ix)
        c = {
            "unit": "К-1",
            "roles": {"x": "target", "load": "load"},
            "cleaned": raw,
            "features": raw,
            "regime": pd.DataFrame(
                {"since_start_hours": 2, "load_missing": False}, index=ix
            ),
            "zones": pd.DataFrame({"x": [1, 2, 0]}, index=ix),
            "eligible": pd.Series(True, index=ix),
            "rule_rejected": pd.Series([False, False, True], index=ix),
        }
        v = training_view(
            c, {"branch": "sensor", "rule_screen": True, "exclude_yellow": False}, "1h"
        )
        self.assertEqual(v["eligible"].tolist(), [True, True, False])
        self.assertEqual(v["cleaned"].x.notna().tolist(), [True, False, False])
        self.assertTrue(raw.notna().all().all())
        self.assertTrue(c["eligible"].all())
