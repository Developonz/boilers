"""Paired label experiment: causal masks, identical telemetry and monthly exports."""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lib.research.journal_comparison as JC
from lib.alarms.prediction import score_context
from lib.alarms.scoring import alarm_stream, evaluate
from lib.config import experiments
from lib.events.journal import background_mask, training_masks
from lib.inference.runtime import Model
from lib.models import RelatedKernelModel
from lib.preprocessing.catalog import load_sources, prepared_sources_valid
from lib.threads import numerical_threads
from lib.training.pipeline import score_month, update_at
from test_runtime_performance import fixture


def paired_sources(root):
    cfg = fixture(root)
    source = Path(cfg["data_root"]) / "К-1" / "hourly.parquet"
    raw = pd.read_parquet(source)
    more = raw.iloc[:1000].copy()
    raw = pd.concat([raw, more], ignore_index=True)
    raw["TimeValue"] = pd.date_range("2025-07-01", periods=len(raw), freq="h")
    raw["constant_contact"] = 0.0
    raw["empty_contact"] = np.nan
    raw.to_parquet(source, index=False)
    import openpyxl

    book = openpyxl.load_workbook(cfg["sensor_file"])
    for name in ["constant_contact", "empty_contact"]:
        book.active.append([name, "проверять", name, ""])
    book.save(cfg["sensor_file"])
    book.close()
    new = Path(root) / "new" / "К-1"
    new.mkdir(parents=True)
    enriched = raw.copy()
    enriched["Ж_Состояние"] = np.where(enriched["Состояние"].eq("Работа"), "Работа", "Останов")
    enriched["Ж_аномалия"] = 0
    enriched.loc[[300, 700, 2300], "Ж_аномалия"] = 1
    enriched.to_parquet(new / "hourly.parquet", index=False)
    cfg["threshold_policy"]["methods"] = ["global"]
    cfg["first_test"] = "2025-10-01"
    return cfg, new.parent


class JournalTests(unittest.TestCase):
    def test_operating_log_masks_are_used_for_training_and_evaluation(self):
        from lib.events.registry import empty_registry
        from lib.preprocessing.history import healthy
        from lib.preprocessing.policy import SourcePreparationPolicy

        ix = pd.date_range("2026-01-01", periods=7, freq="h")
        grid = pd.DataFrame({
            "Состояние": "Работа",
            "load": 100.0,
            "Event_Coverage": [0, 1, 2, 2, 2, 2, None],
            "Event_FlagStrict": [0, 0, 1, 0, 0, None, 0],
            "Event_Flag": [0, 0, 1, 1, 0, 0, 0],
        }, index=ix)
        cfg = {
            "first_test": "2026-02-01",
            "detector_policy": {"use_event_journal": True},
            "admission_delay_days": 0,
            "minimum_coverage": 1,
        }
        mapped = grid[["Состояние", "load"]]
        selected = SourcePreparationPolicy(cfg).apply(
            mapped, grid, {"load": "load"}, {}, {}, []
        )
        self.assertEqual(selected.roles, {"load": "load"})
        self.assertNotIn("Event_Flag", selected.frame)
        context = {
            "frame": selected.frame,
            "cleaned": selected.frame,
            "roles": selected.roles,
            "eligible": pd.Series(True, index=ix),
            "events": empty_registry(),
        }
        self.assertEqual(list(np.flatnonzero(healthy(context, ix[4], cfg))), [0, 1, 3])
        self.assertEqual(list(np.flatnonzero(background_mask(context, cfg))), [0, 1, 3, 4, 5, 6])

        fallback = grid.drop(columns="Event_FlagStrict").assign(
            Event_MaskStrict=[0, 0, 1, 0, 2, None, 0]
        )
        self.assertEqual(list(np.flatnonzero(background_mask({"frame": fallback}, cfg))), [0, 1, 3, 5, 6])
        pd.testing.assert_series_equal(
            background_mask({"frame": fallback.drop(columns="Event_Coverage")}, cfg),
            background_mask({"frame": fallback}, cfg),
        )
        with self.assertRaisesRegex(ValueError, "Event_FlagStrict"):
            background_mask({"frame": fallback.drop(columns="Event_MaskStrict")}, cfg)

    def test_anomaly_tolerance_inclusive_five_hours_applies_only_to_second(self):
        import lib.reporting.detector_reports as DR
        from lib.events.registry import empty_registry

        ix = pd.date_range("2026-01-01", periods=48, freq="h")
        frame = pd.DataFrame(
            {"Состояние": "Работа", "Ж_Состояние": "Работа", "Ж_аномалия": 0}, index=ix
        )
        frame.loc[ix[12], "Ж_аномалия"] = 1
        cfg = dict(
            step="1h",
            first_test="2026-01-01",
            pre_window_days=0.1,
            min_lead_hours=0,
            neutral_days=0,
            persist_hours=1,
            merge_hours=0,
            journal_comparison={"use_journal": True},
        )
        second = background_mask({"frame": frame}, cfg)
        first = background_mask(
            {"frame": frame}, {**cfg, "journal_comparison": {"use_journal": False}}
        )
        self.assertTrue(first.all())
        self.assertEqual(list(np.flatnonzero(~second)), list(range(7, 18)))
        for pos in (6, 7, 12, 17, 18):
            ratio = pd.Series(0.5, index=ix)
            ratio.iloc[pos] = 2.0
            d, _ = alarm_stream(ratio, cfg)
            d["score"] = ratio
            d["load_observed"] = True
            d["background_eligible"] = first
            old, _ = evaluate(d, empty_registry(), cfg)
            d["background_eligible"] = second
            new, _ = evaluate(d, empty_registry(), cfg)
            self.assertEqual(old["background_notifications"], 1)
            self.assertEqual(new["background_notifications"], int(pos not in range(7, 18)))
        # Neutral background is not a change to the positive event class.
        event = pd.DataFrame([dict(event_id="one", type="Авария", stop=ix[16], start=ix[16])])
        d["background_eligible"] = first
        y_old, _, _ = DR.hourly_examples(d, event, cfg, ix[0])
        d["background_eligible"] = second
        y_new, _, _ = DR.hourly_examples(d, event, cfg, ix[0])
        self.assertEqual(y_old.sum(), y_new.sum())
        self.assertEqual(y_old.sum(), 2)

    def test_unanchored_old_failure_and_journal_failure_create_positive_hours(self):
        import lib.reporting.detector_reports as DR
        from lib.events.registry import empty_registry

        ix = pd.date_range("2026-01-01", periods=31 * 24, freq="h")
        cfg = __import__("lib.config", fromlist=["load"]).load(
            overrides={"first_test": "2026-01-01"}
        )
        frame = pd.DataFrame(
            {"Состояние": "Работа", "Ж_Состояние": "Работа", "Ж_аномалия": 0}, index=ix
        )
        start = pd.Timestamp("2026-01-20")
        end = start + pd.Timedelta("2D")
        frame.loc[(ix >= start) & (ix < end), "Состояние"] = "Аварийный ремонт"
        events = empty_registry()
        events.loc[0, ["event_id", "start", "stop", "end", "type", "source", "verified"]] = [
            "old",
            start,
            pd.NaT,
            end,
            "Авария",
            "Состояние",
            False,
        ]
        context = dict(
            frame=frame,
            events=events,
            unit="К-1",
            load="load",
            roles={"load": "load", "sensor": "target"},
            targets=["sensor"],
            cleaned=pd.DataFrame({"load": 180.0, "sensor": 1.0}, index=ix),
            features=pd.DataFrame({"load": 180.0}, index=ix),
            eligible=pd.Series(True, index=ix),
        )
        d = pd.DataFrame(
            dict(score=0.5, ratio=0.5, active=False, notification=False, background_eligible=True),
            index=ix,
        )
        original_y, _, _ = DR.hourly_examples(d, events, cfg, ix[0], ix[-1])
        self.assertEqual(original_y.sum(), 0)
        truth = JC.evaluation_events(context, cfg)
        y, _, _ = DR.hourly_examples(d, truth, cfg, ix[0], ix[-1])
        self.assertEqual(y.sum(), 165)
        self.assertEqual(
            truth.loc[truth.type.eq("Авария"), "anchor_source"].iloc[0], "repair_label_start"
        )
        self.assertTrue(pd.isna(events.loc[0, "stop"]))  # No training labels changed.
        # A journal-only emergency is also assessment truth.
        frame.loc[(ix >= pd.Timestamp("2026-01-28")), "Ж_Состояние"] = "Авария"
        truth = JC.evaluation_events(context, cfg)
        self.assertEqual(truth.type.eq("Авария").sum(), 2)
        self.assertIn("journal_label_start", set(truth.anchor_source))
        # A missing score from the other model must not erase own support.
        common = pd.Series(False, index=ix)
        audit = JC.pre_event_hours(context, truth, cfg, d, common, "mean::instant", "old", {})
        old = audit.loc[audit.event_id.eq("old")].iloc[0]
        self.assertEqual(old.own_report_hours, 165)
        self.assertEqual(old.common_report_hours, 0)
        self.assertEqual(old.excluded_by_other_model, 165)
        self.assertIn("другая модель", old.cause)

    def test_repair_and_journal_are_not_double_counted_and_physical_date_is_kept(self):
        from lib.events.registry import empty_registry

        ix = pd.date_range("2026-01-01", periods=31 * 24, freq="h")
        start = pd.Timestamp("2026-01-20")
        stop = start - pd.Timedelta("1h")
        end = start + pd.Timedelta("2D")
        f = pd.DataFrame({"Состояние": "Работа", "Ж_Состояние": "Работа"}, index=ix)
        f.loc[(ix >= start) & (ix < end), ["Состояние", "Ж_Состояние"]] = [
            "Аварийный ремонт",
            "Авария",
        ]
        events = empty_registry()
        events.loc[0, ["event_id", "start", "stop", "end", "type", "source", "verified"]] = [
            "one",
            start,
            stop,
            end,
            "Авария",
            "load+Состояние",
            False,
        ]
        truth = JC.evaluation_events({"frame": f, "events": events, "unit": "К-1"}, {"step": "1h"})
        self.assertEqual(truth.type.eq("Авария").sum(), 1)
        self.assertEqual(truth.iloc[0].stop, stop)
        self.assertEqual(truth.iloc[0].anchor_source, "physical_stop")

    def test_only_global_thresholds_and_saved_global_reuse(self):
        from types import SimpleNamespace

        from lib.alarms.thresholds import signature
        from lib.training.policies import reuse_global_thresholds

        with tempfile.TemporaryDirectory() as folder:
            cfg, new = paired_sources(folder)
            cfg["threshold_policy"]["methods"] = ["global", "regime", "quantile", "conformal"]
            pair = JC.prepare_pair(cfg, cfg["data_root"], new, Path(folder) / "global")
            self.assertEqual(
                cfg["threshold_policy"]["methods"], ["global", "regime", "quantile", "conformal"]
            )
            current = pair["configs"]["old"]
            self.assertEqual(current["threshold_policy"]["methods"], ["global"])
            self.assertEqual(
                JC._views(cfg, ["mean::instant", "top5::instant"]),
                ["mean::instant", "top5::instant"],
            )
            model = SimpleNamespace(cfg=cfg)
            saved = dict(
                model=model,
                thresholds={
                    "К-1": {
                        "mean::instant": {"1.0": {"threshold": 2.0}},
                        "quantile::mean::instant": {},
                    }
                },
                adaptive_thresholds={"old": "pack"},
                threshold_policy_signature=signature(cfg),
            )
            saved["frozen"] = {**saved}
            reused = reuse_global_thresholds(saved, current)
            self.assertIs(reused["model"], model)
            self.assertEqual(
                reused["thresholds"]["К-1"], {"mean::instant": {"1.0": {"threshold": 2.0}}}
            )
            self.assertEqual(reused["adaptive_thresholds"], {})
            self.assertIn("quantile::mean::instant", saved["thresholds"]["К-1"])

    def test_retracted_or_insufficient_history_keeps_previous_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg, new = paired_sources(folder)
            pair = JC.prepare_pair(cfg, cfg["data_root"], new, Path(folder) / "retained")
            cfg = pair["configs"]["journal"]
            contexts = pair["contexts"]["journal"]
            spec = next(experiments(cfg))
            with numerical_threads(1):
                initial, _ = update_at(contexts, spec, pd.Timestamp("2025-10-01"), cfg)
                with patch.object(
                    RelatedKernelModel, "fit_initial", side_effect=AssertionError("refit")
                ):
                    fallback, reason = update_at(
                        contexts,
                        spec,
                        pd.Timestamp("2025-11-01"),
                        {**cfg, "calibration_rows": 100000},
                        initial,
                    )
                self.assertIs(fallback["model"], initial["model"])
                self.assertEqual(reason["status"], "using_previous_model")
                self.assertIn("calibration", reason["update_unavailable_reason"])
                # Later annotations retract all old training hours. A rebuild
                # cannot be fitted, but this experiment must still show scores.
                contexts["К-1"]["frame"]["Ж_Состояние"] = "Останов"
                with patch.object(
                    RelatedKernelModel, "fit_initial", side_effect=AssertionError("refit")
                ):
                    retained, audit = update_at(
                        contexts, spec, pd.Timestamp("2025-11-01"), cfg, initial
                    )
                self.assertEqual(audit["status"], "using_previous_model")
                self.assertTrue(retained["unsafe_normal"])
                self.assertIs(retained["model"], initial["model"])
                self.assertEqual(retained["thresholds"], initial["thresholds"])
                month = score_month(
                    retained,
                    contexts["К-1"],
                    spec,
                    cfg,
                    pd.Timestamp("2025-11-01"),
                    pd.Timestamp("2025-12-01"),
                    with_features=False,
                )
            d = month["views"]["mean::instant"]
            self.assertTrue(d.score.notna().any())
            self.assertTrue(d.previous_model_used.all())
            self.assertTrue(d.retracted_training_history.all())

    def test_plots_cover_unscored_tail_and_use_each_dataset_labels(self):
        import matplotlib.pyplot as plt

        ix = pd.date_range("2026-01-01", periods=100, freq="h")
        d = pd.DataFrame(
            dict(
                score=np.nan,
                smoothed=np.nan,
                ratio=np.nan,
                threshold=1.0,
                notification=False,
                active=False,
            ),
            index=ix,
        )
        d.loc[ix[:10], ["score", "smoothed", "ratio"]] = 0.5
        frame = pd.DataFrame(
            {"Состояние": "Плановый ремонт", "Ж_Состояние": "Пуск/растопка", "Ж_аномалия": 0},
            index=ix,
        )
        frame.loc[ix[70], "Ж_аномалия"] = 1
        context = {"frame": frame}
        cfg = {"step": "1h"}
        for branch, wanted, absent in [
            ("old", "Плановый ремонт", "Пуск/растопка"),
            ("journal", "Пуск/растопка", "Плановый ремонт"),
        ]:
            fig = JC.timeline_figure(d, context, cfg, branch, "test", ix[0], ix[-1], 1.0)
            labels = [x.get_text() for x in fig.axes[-1].get_legend().get_texts()]
            self.assertIn(wanted, labels)
            self.assertNotIn(absent, labels)
            if branch == "journal":
                self.assertIn("Ж_аномалия = 1", labels)
            self.assertGreaterEqual(
                fig.axes[-1].get_xlim()[1], __import__("matplotlib").dates.date2num(ix[-1])
            )
            self.assertEqual(len(fig.axes[0].collections), 1)  # Notifications only; no alarm fill.
            plt.close(fig)
        old, new, valid = JC.common_timelines(d.iloc[:30], d.iloc[:50], ix[0], index=ix)
        self.assertEqual(len(old), 100)
        self.assertEqual(valid.sum(), 10)

    def test_forty_two_rows_fit_and_late_norm_starts_in_november(self):
        import lib.reporting.detector_reports as DR

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            cfg, new = paired_sources(folder)
            paths = [
                Path(cfg["data_root"]) / "К-1" / "hourly.parquet",
                new / "К-1" / "hourly.parquet",
            ]
            for path in paths:
                raw = pd.read_parquet(path)
                raw.loc[raw.TimeValue.lt("2025-10-01"), "Состояние"] = "Нет данных"
                raw.loc[100:141, "Состояние"] = "Работа"
                if "Ж_Состояние" in raw:
                    raw["Ж_Состояние"] = "Работа"
                raw.to_parquet(path, index=False)
            pair = JC.prepare_pair(cfg, cfg["data_root"], new, Path(folder) / "sparse")
            self.assertTrue(pair["audit"].ready.all())
            self.assertTrue(pair["audit"].train.lt(42).all())
            self.assertTrue(pair["audit"].calibration.gt(0).all())
            with numerical_threads(1):
                branch = pair["configs"]["old"]
                contexts = pair["contexts"]["old"]
                state, audit = update_at(
                    contexts, next(experiments(branch)), pd.Timestamp("2025-10-01"), branch
                )
            self.assertIsNotNone(state, audit)
            for path in paths:
                raw = pd.read_parquet(path)
                raw.loc[raw.TimeValue.lt("2025-10-01"), "Состояние"] = "Нет данных"
                raw.to_parquet(path, index=False)
            late = JC.prepare_pair(cfg, cfg["data_root"], new, Path(folder) / "late")
            self.assertFalse(late["audit"].ready.any())
            JC.run_pair(late)
            for branch in JC.TITLES:
                item = DR.saved_experiments(late["configs"][branch])[0]
                parent = Path(item["directory"]).parent
                updates = json.loads((parent / "updates.json").read_text(encoding="utf-8"))
                self.assertEqual(updates[0]["status"], "waiting_for_normal_history_month")
                self.assertEqual(updates[1]["status"], "initial")
                self.assertEqual(
                    [p.stem for p in (parent / "checkpoints").glob("*.joblib")], ["2025-11-01"]
                )

    def test_inclusive_buffer_and_no_future_annotations(self):
        ix = pd.date_range("2025-07-01", periods=40, freq="h")
        frame = pd.DataFrame({"Ж_Состояние": "Работа", "Ж_аномалия": 0}, index=ix)
        frame.loc[ix[[10, 22]], "Ж_аномалия"] = 1
        cfg = {"first_test": "2025-10-01", "journal_comparison": {"use_journal": True}}
        work, guard = training_masks(frame, cfg, ix[20])
        self.assertTrue(work.all())
        self.assertEqual(list(np.flatnonzero(guard)), list(range(5, 16)))
        _, guard = training_masks(frame, cfg, ix[30])
        self.assertEqual(list(np.flatnonzero(guard)), list(range(5, 16)) + list(range(17, 28)))
        cfg["journal_comparison"]["use_journal"] = False
        work, guard = training_masks(frame.drop(columns=["Ж_Состояние", "Ж_аномалия"]), cfg, ix[30])
        self.assertTrue(work.all())
        self.assertFalse(guard.any())

    def test_neutral_anomaly_is_not_a_false_alarm_or_automatic_true_alarm(self):
        ix = pd.date_range("2025-10-01", periods=30, freq="h")
        frame = pd.DataFrame({"Состояние": "Работа", "Ж_аномалия": 0}, index=ix)
        frame.loc[ix[5], "Ж_аномалия"] = 1
        cfg = dict(
            step="1h",
            first_test="2025-10-01",
            pre_window_days=0.1,
            min_lead_hours=0,
            neutral_days=0,
            persist_hours=1,
            merge_hours=0,
            journal_comparison={"use_journal": True},
        )
        ratio = pd.Series(0.5, index=ix)
        ratio.iloc[5] = 2.0
        timeline, _ = alarm_stream(ratio, cfg)
        timeline["score"] = ratio
        timeline["load_observed"] = True
        timeline["background_eligible"] = background_mask({"frame": frame}, cfg)
        from lib.events.registry import empty_registry

        result, _ = evaluate(timeline, empty_registry(), cfg)
        self.assertEqual(result["background_notifications"], 0)
        self.assertEqual(result["precision_true_notifications"], 0)
        self.assertEqual(result["precision_excluded_notifications"], 1)
        # Runtime does not require journal columns as predictor inputs.
        self.assertTrue(background_mask({"frame": frame[["Состояние"]]}, cfg).all())

    def test_preparation_crop_empty_channels_and_unchanged_ordinary_run(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg, new = paired_sources(folder)
            ordinary, _ = load_sources(cfg)
            self.assertIn("empty_contact", ordinary["К-1"]["targets"])
            pair = JC.prepare_pair(cfg, cfg["data_root"], new, Path(folder) / "paired")
            old = pair["contexts"]["old"]["К-1"]
            journal = pair["contexts"]["journal"]["К-1"]
            self.assertEqual(old["frame"].index[0], pd.Timestamp("2025-07-01"))
            self.assertNotIn("empty_contact", old["targets"])
            self.assertIn("constant_contact", old["targets"])
            self.assertNotIn("Ж_Состояние", journal["features"])
            self.assertNotIn("Ж_аномалия", journal["targets"])
            self.assertEqual(journal["comparison_exclusions"], ["empty_contact"])
            self.assertTrue(pair["audit"].ready.all())
            self.assertEqual(
                pair["audit"].set_index("branch").loc["old", "normal_hours"]
                - pair["audit"].set_index("branch").loc["journal", "normal_hours"],
                22,
            )
            self.assertTrue(
                prepared_sources_valid(pair["contexts"]["journal"], pair["configs"]["journal"])
            )
            changed = {
                **pair["configs"]["journal"],
                "journal_comparison": {
                    **pair["configs"]["journal"]["journal_comparison"],
                    "anomaly_buffer_hours": 6,
                },
            }
            self.assertFalse(prepared_sources_valid(pair["contexts"]["journal"], changed))

    def test_different_measurements_fail_before_training(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg, new = paired_sources(folder)
            path = new / "К-1" / "hourly.parquet"
            frame = pd.read_parquet(path)
            frame.loc[100, "temperature"] += 1
            frame.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "physical measurements"):
                JC.prepare_pair(cfg, cfg["data_root"], new, Path(folder) / "paired")

    def test_conditions_and_related_keep_all_four_thresholds(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg, new = paired_sources(folder)
            cfg["threshold_policy"].update(
                methods=["global", "regime", "quantile", "conformal"],
                iterations=4,
                min_fit_rows=24,
                min_conformal_rows=24,
                min_budget_rows=24,
            )
            for variant in ("conditions", "related"):
                pair = JC.prepare_pair(
                    cfg,
                    cfg["data_root"],
                    new,
                    Path(folder) / variant,
                    variant=variant,
                    threshold_methods=["global", "regime", "quantile", "conformal"],
                )
                branch = pair["configs"]["journal"]
                contexts = pair["contexts"]["journal"]
                spec = next(experiments(branch))
                with numerical_threads(1):
                    state, _ = update_at(contexts, spec, pd.Timestamp("2025-10-01"), branch)
                    views, _, _, _ = score_context(
                        state, contexts["К-1"], spec, branch, with_features=False
                    )
                self.assertIsNotNone(state)
                anchor = pd.Timestamp("2025-07-01") + pd.Timedelta(hours=2300)
                for prefix in ("", "regime::", "quantile::", "conformal::"):
                    view = views[prefix + "mean::instant"]
                    self.assertTrue(np.isfinite(view.loc[anchor, "score"]))
                    self.assertFalse(view.loc[anchor, "background_eligible"])

    def test_monthly_lifecycle_saved_reports_and_runtime_without_labels(self):
        import lib.reporting.detector_reports as DR

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            cfg, new = paired_sources(folder)
            pair = JC.prepare_pair(cfg, cfg["data_root"], new, Path(folder) / "paired")
            results = JC.run_pair(pair)
            for branch in JC.TITLES:
                self.assertTrue(
                    results[branch]["status"].status.eq("complete").all(),
                    results[branch]["status"].to_string(),
                )
                item = DR.saved_experiments(pair["configs"][branch])[0]
                dest = Path(item["directory"])
                self.assertEqual(
                    [p.stem for p in sorted((dest.parent / "checkpoints").glob("*.joblib"))],
                    ["2025-10-01", "2025-11-01"],
                )
                audit = json.loads((dest.parent / "updates.json").read_text(encoding="utf-8"))
                self.assertEqual(audit[0]["status"], "initial")
                self.assertGreater(audit[1]["new_rows"], 0)
                d, _ = DR.load_timeline(
                    item,
                    "mean::instant",
                    cfg["alarm_budget"],
                    pair["configs"][branch],
                    pair["contexts"][branch]["К-1"],
                )
                anchor = pd.Timestamp("2025-07-01") + pd.Timedelta(hours=2300)
                self.assertTrue(np.isfinite(d.loc[anchor, "score"]))
                self.assertEqual(bool(d.loc[anchor, "background_eligible"]), branch == "old")
                runtime = Model(dest / "model")
                raw = pd.read_parquet(Path(cfg["data_root"]) / "К-1" / "hourly.parquet").iloc[-80:]
                scored = runtime.score(raw)
                self.assertTrue(len(scored.hourly))
            # No native fit or prediction can be used merely to display results.
            with (
                patch.object(
                    RelatedKernelModel, "fit_initial", side_effect=AssertionError("refit")
                ),
                patch.object(
                    RelatedKernelModel, "expected", side_effect=AssertionError("prediction")
                ),
                patch.object(DR, "show_html"),
            ):
                metrics = JC.render_results(pair, base_views=["mean::instant"])
            self.assertEqual(len(metrics), 2)
            self.assertEqual(metrics.common_hours.nunique(), 1)
            self.assertTrue((Path(pair["output"]) / "comparison" / "К-1.html").is_file())
            # The historical register has no physical stop for this added
            # repair label. Reports must still collect pre-failure hours.
            annotated = {
                **pair,
                "contexts": {
                    b: {u: {**c, "frame": c["frame"].copy()} for u, c in units.items()}
                    for b, units in pair["contexts"].items()
                },
            }
            for units in annotated["contexts"].values():
                f = units["К-1"]["frame"]
                f.loc["2025-11-10":"2025-11-11", "Состояние"] = "Аварийный ремонт"
            with (
                patch.object(
                    RelatedKernelModel, "fit_initial", side_effect=AssertionError("refit")
                ),
                patch.object(
                    RelatedKernelModel, "expected", side_effect=AssertionError("prediction")
                ),
                patch.object(DR, "show_html"),
            ):
                rich = JC.render_results(annotated, base_views=["mean::instant"])
            self.assertTrue(rich.own_positive_support.eq(165).all(), rich.to_string())
            self.assertTrue(rich.common_positive_support.eq(165).all(), rich.to_string())
            # An interrupted run has monthly score caches but no final timeline.
            for branch in JC.TITLES:
                item = DR.saved_experiments(pair["configs"][branch])[0]
                for path in Path(item["directory"]).glob("mean__instant__*.parquet"):
                    path.unlink()
            with (
                patch.object(
                    RelatedKernelModel, "fit_initial", side_effect=AssertionError("refit")
                ),
                patch.object(
                    RelatedKernelModel, "expected", side_effect=AssertionError("prediction")
                ),
                patch.object(DR, "show_html"),
            ):
                partial = JC.render_results(pair, base_views=["mean::instant"])
            self.assertTrue(partial.partial.all())
            self.assertEqual(list(partial.common_hours), list(metrics.common_hours))


if __name__ == "__main__":
    unittest.main()
