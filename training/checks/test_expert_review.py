"""Expert exports preserve causal versions, raw measurements and entered reviews."""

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

from lib.config import detector_config
from lib.config.expert_review import expert_review_options
from lib.models import ModelFactory
from lib.preprocessing.catalog import load_sources
from lib.reporting.expert_review import COLORS, HEADERS, ExpertWorkbookWriter
from lib.research.expert_review import (
    ReviewVariant,
    _read_calibration,
    export_expert_review,
    prepare_variant,
    review_events,
    review_periods,
)
from lib.training.pipeline import run
from test_runtime_performance import fixture


class ExpertReviewTests(unittest.TestCase):
    def test_date_only_end_includes_last_hour(self):
        cfg = {"output": "runs/test", "alarm_budget": 1}
        options = expert_review_options(cfg, {"end": "2025-10-31"})
        self.assertGreater(options["end"], pd.Timestamp("2025-10-31 23:00"))
        for invalid in ({"units": "К-5"}, {"budget": float("nan")}, {"overwrite": "false"}):
            with self.assertRaises(ValueError):
                expert_review_options(cfg, invalid)

    def test_each_accident_ends_its_period_after_previous_repair_or_reserve(self):
        ix = pd.date_range("2025-07-01", periods=24, freq="h")
        events = pd.DataFrame([
            dict(start=ix[2], stop=ix[2], end=ix[5], type="Резерв"),
            dict(start=ix[9], stop=ix[9], end=ix[12], type="Авария"),
            dict(start=ix[14], stop=ix[14], end=ix[17], type="План"),
            dict(start=ix[20], stop=ix[20], end=ix[23], type="Авария"),
        ])
        parts = list(review_periods(ix, events))
        self.assertEqual([list(p) for p in parts], [list(ix[5:10]), list(ix[17:21])])
        # Duplicate events (e.g. two comparison branches) never duplicate files.
        doubled = pd.concat([events, events], ignore_index=True)
        self.assertEqual(len(list(review_periods(ix, doubled))), 2)
        # Excel-size splitting preserves all hours, including the accident hour.
        chunks = list(review_periods(ix, events, max_rows=3))
        self.assertEqual(list(np.concatenate(chunks)), list(np.concatenate(parts)))
        # The previous event may be outside the selected export date range.
        clipped = list(review_periods(ix[6:22], events))
        self.assertEqual([list(p) for p in clipped], [list(ix[6:10]), list(ix[17:21])])
        self.assertEqual(list(review_periods(ix[:8], events)), [])
        self.assertEqual(list(review_periods(ix, events.iloc[:1])), [])

    def test_first_accident_and_previous_accident_end_without_other_events(self):
        ix = pd.date_range("2025-07-01", periods=12, freq="h")
        events = pd.DataFrame([
            dict(start=ix[3], stop=ix[3], end=ix[6], type="Авария"),
            dict(start=ix[9], stop=ix[9], end=ix[11], type="Авария"),
        ])
        parts = list(review_periods(ix, events))
        self.assertEqual([list(p) for p in parts], [list(ix[:4]), list(ix[6:10])])
        # A missing accident hour must not be replaced with its preceding hour.
        missing = list(review_periods(ix.delete(3), events))
        self.assertEqual([list(p) for p in missing], [list(ix[6:10])])

    def test_raw_reserve_and_journal_repair_are_not_lost_in_merged_registry(self):
        from lib.events.registry import empty_registry

        ix = pd.date_range("2025-07-01", periods=20, freq="h")
        frame = pd.DataFrame({"Состояние": "Работа", "Ж_Состояние": "Работа"}, index=ix)
        frame.loc[ix[3:6], "Состояние"] = "Резерв"
        frame.loc[ix[9:11], "Ж_Состояние"] = "Плановый ремонт"
        frame.loc[ix[15:18], "Состояние"] = "Аварийный ремонт"
        context = dict(unit="К-5", frame=frame, events=empty_registry())
        cfg = dict(step="1h", first_test="2025-07-02")
        old = list(review_periods(ix, review_events(context, cfg)))
        self.assertEqual([list(p) for p in old], [list(ix[6:16])])
        cfg["detector_policy"] = dict(use_journal=True)
        journal = list(review_periods(ix, review_events(context, cfg)))
        self.assertEqual([list(p) for p in journal], [list(ix[11:16])])

    def test_physical_accident_anchor_is_not_shifted_to_late_document(self):
        ix = pd.date_range("2025-07-01", periods=18, freq="h")
        frame = pd.DataFrame({"Состояние": "Работа"}, index=ix)
        frame.loc[ix[12:15], "Состояние"] = "Аварийный ремонт"
        context = dict(unit="К-5", frame=frame, events=pd.DataFrame([
            dict(start=ix[12], stop=ix[10], end=ix[15], type="Авария")
        ]))
        parts = list(review_periods(ix, review_events(context, dict(step="1h"))))
        self.assertEqual([list(p) for p in parts], [list(ix[:11])])

    def test_no_accidents_returns_empty_file_index_with_explicit_reason(self):
        ix = pd.date_range("2025-07-01", periods=12, freq="h")
        frame = pd.DataFrame({"T": 100.0, "Состояние": "Работа"}, index=ix)
        context = dict(unit="К-5", frame=frame, events=pd.DataFrame())
        item = dict(unit="К-5", experiment="saved", spec={"scenario": "local"})
        variant = ReviewVariant("Вариант 1", frame[["T"]], frame[["T"]],
                                pd.Series("Норма", index=ix), {"T": "T"}, {}, [])
        with tempfile.TemporaryDirectory() as folder, patch(
            "lib.research.expert_review.select_experiments", return_value=[item]
        ), patch("lib.research.expert_review.prepare_variant", return_value=variant):
            cfg = dict(output=folder, alarm_budget=1, step="1h")
            result = export_expert_review(cfg, {"К-5": context})
            self.assertTrue(result.empty)
            self.assertIn("файл", result.columns)
            self.assertIn("Нет аварий", result.attrs["skipped"][0]["причина"])
            self.assertEqual(list(Path(folder).rglob("*.xlsx")), [])

    def test_typed_measurements_colours_input_channels_and_formula_safety(self):
        with tempfile.TemporaryDirectory() as folder:
            ix = pd.date_range("2025-07-01", periods=5, freq="h")
            raw = pd.DataFrame(
                {
                    "T": [100.1234, 200, 300, 400, 500],
                    "load": [140, 140, 0, 140, 140],
                    "state": ["=1+1", "on", "off", "on", "on"],
                },
                index=ix,
            )
            dev = pd.DataFrame(
                {"T": [1.5, 2.1, np.nan, 3.5, 0.8], "load": np.nan, "state": np.nan}, index=ix
            )
            status = pd.Series(["Норма", "Аномалия", "Нет оценки", "Аномалия", "Норма"], index=ix)
            variant = ReviewVariant(
                "Вариант 1",
                raw,
                dev,
                status,
                {"T": "Температура [°C]", "load": "Нагрузка [т/ч]", "state": "Состояние"},
                {"experiment": "CatBoost__conditions__secret"},
                [],
            )
            path = Path(folder) / "К-5" / "period.xlsx"
            metadata = Path(folder) / "_internal" / "period.json"
            writer = ExpertWorkbookWriter()
            writer.write(path, metadata, "К-5", [variant], ix)
            wb = openpyxl.load_workbook(path)
            ws = wb["Вариант 1"]
            self.assertEqual(ws.freeze_panes, "F2")
            self.assertEqual(ws.auto_filter.ref, "A1:H6")
            self.assertEqual([c.value for c in ws[1]][:5], HEADERS)
            self.assertEqual(ws.max_row, len(ix) + 1)
            self.assertEqual(ws["F2"].value, 100.1234)
            self.assertEqual(ws["A2"].value, ix[0].to_pydatetime())
            self.assertEqual(ws["A2"].number_format, "dd.mm.yyyy hh:mm")
            for cell, colour in [
                ("F2", "yellow"),
                ("F3", "orange"),
                ("F4", "none"),
                ("F5", "red"),
                ("G2", "none"),
            ]:
                self.assertEqual(ws[cell].fill.fgColor.rgb[-6:], COLORS[colour])
            self.assertEqual(ws["B2"].value, "Норма")  # A coloured sensor is not the global alarm.
            self.assertIn("Температура", ws["C2"].value)
            self.assertEqual(ws["H2"].value, "=1+1")
            self.assertEqual(ws["H2"].data_type, "s")
            self.assertEqual(len(ws.data_validations.dataValidation), 1)
            self.assertFalse(any("CatBoost" in str(c.value) for row in ws for c in row))
            ws["D2"] = "Проблема подтверждена"
            ws["E2"] = "Проверено экспертом"
            wb.save(path)
            wb.close()
            before = path.read_bytes()
            self.assertIn("существующий", writer.write(path, metadata, "К-5", [variant], ix))
            self.assertEqual(before, path.read_bytes())

    def test_missing_scale_never_borrows_a_future_or_current_package(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            current = directory / "model"
            current.mkdir()
            (current / "sensors.csv").write_text(
                "датчик,роль,обычная ошибка: mean::instant\nT,проверяется,999\n", encoding="utf-8"
            )
            self.assertIsNone(_read_calibration(directory, pd.Timestamp("2025-07-01")))
            history = directory / "model_history" / "2025-07"
            history.mkdir(parents=True)
            (history / "sensors.csv").write_bytes((current / "sensors.csv").read_bytes())
            (history / "config.json").write_text(
                json.dumps({"available_at": "2025-08-01"}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "временной версии"):
                _read_calibration(directory, pd.Timestamp("2025-07-01"))

    def test_read_existing_partial_months_without_fit_and_do_not_drop_unscored_hours(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            cfg = fixture(folder)
            cfg.update(
                models=["AAKR"],
                feature_sets=["conditions"],
                threshold_policy={"methods": ["global"]},
            )
            cfg = detector_config(cfg)
            source = Path(cfg["data_root"]) / "К-1" / "hourly.parquet"
            frame = pd.read_parquet(source)
            frame.loc[1900:1920, "Состояние"] = "Аварийный ремонт"
            frame.loc[1900:1920, "load"] = 0
            frame.loc[2000:2010, "Состояние"] = "Резерв"
            frame.loc[2000:2010, "load"] = 0
            frame.loc[2250:2260, "Состояние"] = "Аварийный ремонт"
            frame.loc[2250:2260, "load"] = 0
            frame["backup_load"] = frame["load"] * 2
            frame.to_parquet(source, index=False)
            run(cfg)
            contexts, issues = load_sources(cfg)
            self.assertFalse(issues)
            from lib.artifacts.detector_results import saved_experiments, scored_months

            item = saved_experiments(cfg)[0]
            months = list(scored_months(item, cfg, contexts["К-1"]))
            self.assertGreaterEqual(len(months), 2)
            options = expert_review_options(cfg, {"output": str(Path(folder) / "expert")})
            with patch.object(
                ModelFactory, "create", side_effect=AssertionError("Must not construct a model")
            ):
                complete = prepare_variant(cfg, contexts["К-1"], item, options, "Вариант 1")
                self.assertTrue(complete.status.ne("Нет оценки").any())
                for when, month in months:
                    calibration = _read_calibration(Path(item["directory"]), when)
                    sensors = calibration[0].set_index("датчик")
                    target = month["errors"].columns[0]
                    scale = sensors.loc[target, "обычная ошибка: mean::instant"]
                    expected = (month["errors"][target] / scale).abs()
                    actual = complete.deviations[target].reindex(expected.index)
                    valid = actual.notna()
                    self.assertTrue(valid.any())
                    np.testing.assert_allclose(actual[valid], expected[valid])
                # The updated workbook switches the load, but this is an export
                # of the old run. Restore its frozen schema instead of using
                # the new load/roles to judge old predictions and sensor colours.
                book = openpyxl.load_workbook(cfg["sensor_file"])
                sheet = book.active
                sheet.cell(2, 2, "условие")
                sheet.append(["backup_load", "нагрузка", "backup_load", "т/ч"])
                book.save(cfg["sensor_file"])
                book.close()
                changed, problems = load_sources(cfg)
                self.assertFalse(problems)
                self.assertEqual(list(scored_months(item, cfg, changed["К-1"])), [])
                from lib.research import expert_sources
                original_loader = expert_sources.load_detector

                def read_only_model(folder):
                    model = original_loader(folder)

                    def forbidden(*args, **kwargs):
                        raise AssertionError("No predictions or fitting")

                    model.score = forbidden
                    model.state["model"].expected = forbidden
                    model.state["model"].fit = forbidden
                    return model

                with patch.object(expert_sources, "load_detector", side_effect=read_only_model):
                    archived = prepare_variant({**cfg, "persist_hours": cfg["persist_hours"] + 1},
                                               changed["К-1"], item, options, "Вариант 1")
                pd.testing.assert_frame_equal(complete.readings, archived.readings)
                pd.testing.assert_frame_equal(complete.deviations, archived.deviations)
                pd.testing.assert_series_equal(complete.status, archived.status)
                self.assertTrue(any("исходная подготовка" in note for note in archived.warnings))
                source_bytes = source.read_bytes()
                altered = pd.read_parquet(source)
                altered.loc[0, "temperature"] += 100
                altered.to_parquet(source, index=False)
                try:
                    edited_contexts, problems = load_sources(cfg)
                    self.assertFalse(problems)
                    with self.assertRaisesRegex(ValueError, "Не совпали данные"):
                        prepare_variant(cfg, edited_contexts["К-1"], item, options, "Вариант 1")
                finally:
                    source.write_bytes(source_bytes)
                # Modern score files contain their own identity/configuration;
                # training checkpoints are not prerequisites of a report.
                for checkpoint in (Path(item["directory"]).parent / "checkpoints").glob("*.joblib"):
                    checkpoint.unlink()
                self.assertEqual(len(list(scored_months(item, cfg, contexts["К-1"]))), len(months))
                contexts = changed
                # Simulate interruption after March: the April cache is absent.
                cache = Path(item["directory"]).parent / "scored" / "2024-04-01"
                for path in cache.glob("*.joblib"):
                    path.unlink()
                result = export_expert_review(cfg, contexts, options)
                self.assertEqual(len(result), 2)  # One file per accident; no repair/tail files.
                total = int(result["часов"].sum())
                self.assertEqual(total, 1901 - 1440 + 2251 - 2011)
                self.assertEqual(list(result["начало"]), [
                    pd.Timestamp("2024-03-01"), pd.Timestamp(frame.loc[2011, "TimeValue"])
                ])
                self.assertEqual(list(result["конец"]), [
                    pd.Timestamp(frame.loc[1900, "TimeValue"]),
                    pd.Timestamp(frame.loc[2250, "TimeValue"]),
                ])
                for filename in result["файл"]:
                    self.assertTrue(Path(filename).name.startswith("Перед_аварией__"))
                    wb = openpyxl.load_workbook(filename, read_only=True)
                    values = list(wb["Вариант 1"].iter_rows(min_row=2, values_only=True))
                    self.assertIn(pd.Timestamp(values[-1][0]), result["конец"].tolist())
                    for row in values:
                        if row[0] >= pd.Timestamp("2024-04-01"):
                            self.assertEqual(row[1], "Нет оценки")
                    wb.close()
                from types import SimpleNamespace

                pair = SimpleNamespace(
                    configs={"old": cfg, "journal": cfg},
                    contexts={"old": contexts, "journal": contexts},
                )
                paired = export_expert_review(
                    cfg, {}, {"output": str(Path(folder) / "paired")}, comparison=pair
                )
                self.assertTrue(paired["вариантов"].eq(2).all())
                wb = openpyxl.load_workbook(paired.iloc[0]["файл"], read_only=True)
                self.assertEqual(wb.sheetnames, ["Вариант 1", "Вариант 2"])
                wb.close()


if __name__ == "__main__":
    unittest.main()
