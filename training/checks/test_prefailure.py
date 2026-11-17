"""Model-free EDA must separate regime effects, rare changes and missing evidence."""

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
sys.path.insert(0, str(ROOT))

from lib.config.prefailure import prefailure_options
from lib.events.registry import empty_registry
from lib.reporting.prefailure import prefailure_report
from lib.research.prefailure import RegimeMatchedComparison, _slopes, analyze_pre_failures


def fixture(unit="К-1"):
    index = pd.date_range("2025-01-01", periods=70 * 24, freq="1h")
    anchor = index[60 * 24]
    hour = np.arange(len(index))
    load = np.where(hour % 24 < 12, 100.0, 200.0)
    load[(index >= anchor - pd.Timedelta("168h")) & (index < anchor)] = 200.0
    state = (hour // 72 % 3).astype(int)  # Not a binary-only state.
    running = np.ones(len(index), dtype=bool)
    running[(index >= anchor) & (index < anchor + pd.Timedelta("24h"))] = False
    noise = np.sin(hour * 0.71)
    changed = (index >= anchor - pd.Timedelta("24h")) & (index < anchor)
    frame = pd.DataFrame(
        dict(
            load=load,
            state=state,
            load_only=2 * load,
            state_only=state * 50.0 + noise,
            shift=20.0 + noise + changed * 10,
            rare=100.0 + changed * 10,
        ),
        index=index,
    )
    frame.loc[~running, "load"] = 0.0
    frame["Состояние"] = np.where(running, "Работа", "Аварийный ремонт")
    cleaned = frame.copy()
    cleaned["rare"] = np.nan  # A previous frozen policy must not erase this EDA signal.
    regime = pd.DataFrame(
        dict(mode=np.where(running, "работа", "стоит"), eligible=running), index=index
    )
    events = empty_registry()
    events.loc[0, ["event_id", "start", "stop", "end", "type", "source"]] = [
        "failure-1",
        anchor,
        anchor,
        anchor + pd.Timedelta("24h"),
        "Авария",
        "synthetic",
    ]
    roles = {c: "target" for c in ("load_only", "state_only", "shift", "rare")}
    roles.update(load="load", state="state", **{"Состояние": "exclude"})
    context = dict(
        unit=unit,
        frame=frame,
        cleaned=cleaned,
        regime=regime,
        eligible=regime.eligible,
        roles=roles,
        load="load",
        threshold=50.0,
        events=events,
        preparation_rules={},
        preparation_config={"step": "1h"},
    )
    return context, dict(step="1h", post_repair_hours=48), anchor


class PrefailureTests(unittest.TestCase):
    def test_removes_load_and_multicategory_regime_effects_retains_true_and_rare_change(self):
        context, cfg, anchor = fixture()
        result = analyze_pre_failures({"К-1": context}, cfg, {"background_windows": 3})
        rows = result.changes.loc[result.changes.window_hours.eq(24)].set_index("sensor")
        self.assertTrue(rows.status.eq("ready").all())
        self.assertGreater(rows.loc["load_only", "raw_difference"], 90.0)
        self.assertEqual(rows.loc["load_only", "matched_difference"], 0.0)
        self.assertLess(abs(rows.loc["state_only", "effect"]), 0.5)
        self.assertGreater(rows.loc["shift", "matched_difference"], 9.0)
        self.assertEqual(rows.loc["rare", "matched_difference"], 10.0)
        self.assertTrue(np.isfinite(rows.loc["rare", "effect"]))
        self.assertGreater(rows.loc["rare", "background_windows"], 0)
        self.assertEqual(rows.loc["rare", "background_exceedance"], 0.0)
        self.assertTrue((result.matches.reference_time < anchor - pd.Timedelta("168h")).all())
        self.assertFalse(
            any(result.matches.reference_time.isin(context["frame"].index[~context["eligible"]]))
        )
        for time, group in result.matches.groupby("time"):
            self.assertGreaterEqual(group.reference_time.dt.normalize().nunique(), 3)
            self.assertLessEqual(group.reference_time.dt.normalize().value_counts().max(), 4)
            self.assertTrue(
                context["frame"]
                .loc[group.reference_time, "state"]
                .eq(context["frame"].loc[time, "state"])
                .all()
            )
        self.assertTrue(context["cleaned"].rare.isna().all())

    def test_truncates_at_stop_and_time_gap_instead_of_joining_different_runs(self):
        context, cfg, anchor = fixture()
        gap = anchor - pd.Timedelta("12h")
        context["eligible"].loc[gap] = False
        context["regime"].loc[gap, "mode"] = "стоит"
        engine = RegimeMatchedComparison(
            context, cfg, prefailure_options({"background_windows": 0})
        )
        trace, summaries, _, _ = engine.compare(anchor, "test")
        self.assertGreater(trace.observed.index.min(), gap)
        self.assertEqual(
            next(r for r in summaries if r["window_hours"] == 168)["status"],
            "insufficient_comparable_history",
        )
        context, cfg, anchor = fixture()
        gap = anchor - pd.Timedelta("10h")
        for key in ("frame", "cleaned", "regime", "eligible"):
            context[key] = context[key].drop(index=gap)
        engine = RegimeMatchedComparison(
            context, cfg, prefailure_options({"background_windows": 0})
        )
        trace, _, _, _ = engine.compare(anchor, "test")
        self.assertGreater(trace.observed.index.min(), gap)

    def test_missing_regime_and_missing_history_are_not_no_change(self):
        context, cfg, _ = fixture()
        context["cleaned"]["state"] = pd.NA
        result = analyze_pre_failures({"К-1": context}, cfg, {"background_windows": 0})
        self.assertFalse(result.events.status.eq("ready").any())
        self.assertEqual(len(result.matches), 0)
        context, cfg, anchor = fixture()
        for key in ("frame", "cleaned", "regime", "eligible"):
            context[key] = context[key].loc[anchor - pd.Timedelta("168h") :]
        result = analyze_pre_failures({"К-1": context}, cfg, {"background_windows": 0})
        self.assertFalse(result.events.status.eq("ready").any())
        self.assertTrue(result.changes.effect.isna().all())

    def test_journal_anomalies_and_unknown_stops_excluded_only_from_reference(self):
        context, cfg, anchor = fixture()
        frame = context["frame"]
        frame["Ж_аномалия"] = 0
        marked = frame.index[500]
        frame.loc[[marked, anchor - pd.Timedelta("2h")], "Ж_аномалия"] = 1
        context["events"].loc[1, ["event_id", "start", "stop", "end", "type"]] = [
            "unknown",
            frame.index[800],
            frame.index[800],
            frame.index[805],
            "Неизвестно",
        ]
        engine = RegimeMatchedComparison(
            context, cfg, prefailure_options({"background_windows": 0})
        )
        self.assertFalse(
            engine.normal.loc[marked - pd.Timedelta("5h") : marked + pd.Timedelta("5h")].any()
        )
        self.assertFalse(engine.normal.iloc[800 - 168 : 805 + 48].any())
        trace, _, _, _ = engine.compare(anchor, "test")
        self.assertIn(anchor - pd.Timedelta("2h"), trace.observed.index)
        result = analyze_pre_failures({"К-1": context}, cfg, {"background_windows": 0})
        self.assertEqual(result.units.failure_events.iloc[0], 1)

    def test_all_boilers_and_duplicate_failure_anchors_inline_figures_no_fit(self):
        import matplotlib

        matplotlib.use("Agg")
        context, cfg, _ = fixture()
        context["events"].loc[1] = context["events"].iloc[0]
        second, _, _ = fixture("К-2")
        second["events"] = empty_registry()
        second["frame"]["Состояние"] = "Работа"
        third, _, _ = fixture("К-3")
        third["cleaned"]["state"] = pd.NA
        cfg["groups"] = {"group": ["К-1", "К-2", "К-3", "К-4"]}
        with tempfile.TemporaryDirectory() as temp:
            html = []
            with (
                patch("lib.reporting.prefailure.show_html", side_effect=html.append),
                redirect_stdout(io.StringIO()),
            ):
                result = prefailure_report(
                    {"К-1": context, "К-2": second, "К-3": third},
                    cfg,
                    temp,
                    {"background_windows": 0, "top_sensors": 2},
                )
            self.assertEqual(result.units.failure_events.iloc[:3].tolist(), [1, 0, 1])
            self.assertEqual(result.units.iloc[3].status, "source_not_loaded")
            self.assertTrue(pd.isna(result.units.iloc[3].failure_events))
            self.assertIn("data:image/png;base64,", "".join(html))
            self.assertIn("К-2", "".join(html))
            self.assertIn("показана только исходная динамика", "".join(html))
            self.assertTrue((Path(temp) / "К-3/event_001.png").exists())
            self.assertTrue((Path(temp) / "changes.csv").exists())
            self.assertTrue((Path(temp) / "report.html").exists())
            self.assertFalse(list(Path(temp).rglob("*.joblib")))
            self.assertEqual(
                json.loads((Path(temp) / "settings.json").read_text(encoding="utf-8"))[
                    "background_windows"
                ],
                0,
            )

    def test_validates_options_and_compiles_notebook(self):
        for bad in (
            {"windows_hours": []},
            {"min_controls": 30},
            {"background_windows": -1},
            {"state_sensor": []},
        ):
            with self.assertRaises(ValueError):
                prefailure_options(bad)
        notebook = json.loads((ROOT / "01_EDA.ipynb").read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"cell-{i}", "exec")
        self.assertEqual(
            sum(
                "PRE_FAILURE_ANALYSIS =" in "".join(c.get("source", [])) for c in notebook["cells"]
            ),
            1,
        )

    def test_dispersion_and_trend_are_detected_and_floors_are_controllable(self):
        context, cfg, anchor = fixture()
        hour = np.arange(len(context["frame"]))
        changed = (context["frame"].index >= anchor - pd.Timedelta("24h")) & (
            context["frame"].index < anchor
        )
        context["frame"]["dispersion"] = np.where(changed, 8.0, 0.5) * np.sin(hour * 1.6)
        context["roles"]["dispersion"] = "target"
        context["frame"]["ramp"] = 10.0
        context["frame"].loc[changed, "ramp"] += np.arange(changed.sum()) * 0.5
        context["roles"]["ramp"] = "target"
        result = analyze_pre_failures(
            {"К-1": context}, cfg, {"background_windows": 0, "scale_floors": {"rare": 20.0}}
        )
        rows = result.changes.loc[result.changes.window_hours.eq(24)].set_index("sensor")
        self.assertGreater(rows.loc["dispersion", "dispersion_ratio"], 4.0)
        self.assertGreater(rows.loc["ramp", "trend_effect"], 4.0)
        self.assertAlmostEqual(rows.loc["rare", "effect"], 0.5)
        self.assertEqual(rows.loc["load_only", "finding"], "raw_shift_reduced")
        self.assertEqual(rows.loc["shift", "finding"], "persists_after_matching")

    def test_numeric_comparison_cannot_use_only_two_observed_reference_days(self):
        context, cfg, anchor = fixture()
        # Plenty of nominal matching hours, but only two days of sensor readings.
        reference_end = anchor - pd.Timedelta("168h")
        keep = (
            context["frame"]
            .index.normalize()
            .isin(
                [
                    (reference_end - pd.Timedelta(days=3)).normalize(),
                    (reference_end - pd.Timedelta(days=6)).normalize(),
                ]
            )
        )
        context["frame"].loc[~keep & (context["frame"].index < reference_end), "rare"] = np.nan
        result = analyze_pre_failures({"К-1": context}, cfg, {"background_windows": 0})
        rare = result.changes.loc[result.changes.sensor.eq("rare")]
        self.assertFalse(rare.status.eq("ready").any())

    def test_trend_uses_real_time_and_individual_missing_masks(self):
        index = pd.DatetimeIndex(
            ["2025-01-01 00:00", "2025-01-01 01:00", "2025-01-01 06:00", "2025-01-02 00:00"]
        )
        hours = np.array([0.0, 1.0, 6.0, 24.0])
        values = np.column_stack((2.0 + 3.0 * hours, 10.0 - 0.2 * hours, np.ones(4)))
        values[1, 1] = np.nan
        values[:3, 2] = np.nan
        np.testing.assert_allclose(
            _slopes(values, index), [3.0, -0.2, np.nan], atol=1e-12, equal_nan=True
        )

    def test_nullable_measurements_physical_bounds_and_quality_flags(self):
        context, cfg, anchor = fixture()
        context["frame"]["shift"] = context["frame"]["shift"].astype("Float64")
        context["frame"].loc[anchor - pd.Timedelta("4h"), "shift"] = pd.NA
        context["preparation_rules"] = {"sensors": {"shift": {"max": 25.0}}}
        context["input_quality"] = pd.DataFrame(
            True,
            index=context["frame"].index,
            columns=pd.MultiIndex.from_tuples([("rare", "masked"), ("rare", "frozen")]),
        )
        result = analyze_pre_failures({"К-1": context}, cfg, {"background_windows": 0})
        rows = result.changes.loc[result.changes.window_hours.eq(24)].set_index("sensor")
        self.assertEqual(rows.loc["shift", "observed_rows"], 0)
        self.assertEqual(rows.loc["rare", "matched_difference"], 10.0)
        self.assertEqual(rows.loc["rare", "masked_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
