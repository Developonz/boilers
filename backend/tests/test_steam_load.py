"""Steam follows the load contract, never a similar-named superheater sensor."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from ml_service.dashboard import views as dashboard_views
from shared.telemetry.steam_load import add_model_load, steam_load


class SteamLoadTests(unittest.TestCase):
    def model(self, column, definition=None):
        return SimpleNamespace(run_col=column, cfg={"load_definition": definition})

    def test_only_the_declared_channel_is_selected(self):
        at = pd.Timestamp("2026-01-01")
        frame = pd.DataFrame({"load": [300.0], "Расход пара на пароперегреватель": [777.0]}, index=[at])
        self.assertEqual(steam_load(frame, at, self.model("load"))["value"], 300)
        frame.loc[at, "load"] = np.nan
        self.assertIsNone(steam_load(frame, at, self.model("load"))["value"])

    def test_identified_k3_uses_line_b_instead_of_superheater(self):
        at = pd.Timestamp("2026-01-01")
        old = "KA-3 Расход острого пара на 4 ст. пароперегревателя"
        correct = "КА-3 Расход острого пара за котлом нитка Б"
        frame = pd.DataFrame({old: [777], correct: [320]}, index=[at])
        result = steam_load(frame, at, self.model(old))
        self.assertEqual(result["value"], 320)
        self.assertEqual(result["sources"], [correct])

    def test_k5_to_k8_sum_both_lines_and_require_both_measurements(self):
        at = pd.Timestamp("2026-01-01")
        for unit in range(5, 9):
            a, b = [f"КА-{unit} F перегретого пара нитка {line}" for line in ("А", "Б")]
            frame = pd.DataFrame({a: ["150,5"], b: ["149,5"]}, index=[at])
            self.assertEqual(steam_load(frame, at, self.model(a))["value"], 300)
            frame.loc[at, b] = "0"
            self.assertEqual(steam_load(frame, at, self.model(a))["value"], 150.5)
            frame.loc[at, b] = None
            self.assertIsNone(steam_load(frame, at, self.model(a))["value"])
            self.assertIsNone(steam_load(frame.drop(columns=b), at, self.model(a))["value"])

    def test_explicit_sources_and_exported_composition_take_precedence(self):
        at = pd.Timestamp("2026-01-01")
        frame = pd.DataFrame({"A": [160], "B": [140], "other": [777]}, index=[at])
        definition = dict(column="sum", sources=["a", "b"], raw_sources=["A", "B"])
        model = self.model("sum", definition)
        self.assertEqual(steam_load(frame, at, model)["value"], 300)
        self.assertEqual(steam_load(frame, at, model, ["B"])["value"], 140)
        materialized = add_model_load(frame, model)
        self.assertEqual(materialized.at[at, "sum"], 300)
        self.assertNotIn("sum", frame)

    def test_overview_and_unit_card_use_the_same_load(self):

        at = pd.Timestamp("2026-01-01")
        frame = pd.DataFrame({"load": [300], "Расход острого пара за котлом": [777]}, index=[at])
        model = self.model("load")
        ev = SimpleNamespace(hist=frame, at=at, lm=model, window=frame)
        bundle = dict(ev=ev, state=dict(operatingMode="running", operatingModeLabel="В работе",
                                      technicalStatus="normal", technicalStatusLabel="Норма"),
                      unit=dict(id="1", name="К-1", description=""),
                      tpp=dict(id="t", name="ТЭЦ"),
                      service=SimpleNamespace(data_range=lambda:{}), parameters={}, kpis=[], alerts=[])
        with patch.object(dashboard_views, "model_brief", return_value={}), patch.object(dashboard_views, "health_series", return_value=[]):
            overview = dashboard_views.overview_of(bundle)
            card = dashboard_views.unit_card(bundle)
        self.assertEqual(overview["steamOutputTph"], 300)
        self.assertEqual(card["steamOutputTph"], 300)
        self.assertEqual(overview["steamLoadSources"], card["steamLoadSources"])

    def test_frontend_never_overrides_load_with_parameter_name_search(self):
        src = Path(__file__).resolve().parents[2] / "frontend/src"
        app = (src / "App.jsx").read_text(encoding="utf-8")
        cards = (src / "dashboard" / "boilerCards.js").read_text(encoding="utf-8")
        self.assertNotIn("load?.current ?? overview?.steamOutputTph", app + cards)
        self.assertIn('"steamOutputTph" in overview', cards)

    def test_classifier_projection_keeps_physical_components_of_derived_load(self):
        from ml_service.risk.classifier import ClassifierService
        from shared.telemetry.access import file_version

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "hourly.parquet"
            pd.DataFrame({"TimeValue": [pd.Timestamp("2026-01-01")], "A": [160], "B": [140],
                          "unneeded": [777]}).to_parquet(path, index=False)
            service = ClassifierService(root, str(path), {"model_dir": "unused"})
            config = dict(units={"К-1": dict(roles={"total": "load"}, aliases={"A": "a", "B": "b"},
                                             load_definition=dict(column="total", sources=["a", "b"]))})
            frame = service._raw(config, "К-1", file_version(path))
            self.assertEqual(list(frame), ["TimeValue", "A", "B"])


if __name__ == "__main__":
    unittest.main()
