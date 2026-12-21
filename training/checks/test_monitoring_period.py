"""Causal model selection, batched inference and complete two-file period exports."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import openpyxl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.inference.history import ModelHistory
from lib.reporting.monitoring import MonitoringWorkbookWriter
from lib.reporting.monitoring_details import (
    GROUPED_HEADERS,
    SHEETS,
    DetailedWorkbookWriter,
    read_sheet,
)
from lib.research.monitoring_export import COLUMNS, export_monitoring


class MonitoringPeriodTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = pd.DataFrame(
            {"TimeValue": pd.date_range("2026-01-31", "2026-04-01", freq="h"), "a": 1.0}
        )
        self.data = self.root / "hourly.parquet"
        self.raw.to_parquet(self.data, index=False)
        self.mapping = self.root / "equipment.csv"
        pd.DataFrame({"sensor_name": ["a"], "equipment_name": ["Motor"]}).to_csv(
            self.mapping, index=False
        )
        self.detector_root = self.root / "detectors"
        self.old = self.package("detectors/model_history/2026-02", "2026-02-01", 0.0)
        self.new = self.package("detectors/model_history/2026-04", "2026-04-01", 2.0)
        self.package("detectors/model", "2026-04-01", 2.0)
        self.classifier_root = self.root / "classifiers"
        c1 = self.package("classifiers/v1", "2026-02-02", 0.2)
        c2 = self.package("classifiers/v2", "2026-03-15", 0.9)
        (self.classifier_root / "index.json").write_text(
            json.dumps(
                [
                    {"folder": p.name, "available_at": self.config(p)["available_at"]}
                    for p in [c1, c2]
                ]
            ),
            encoding="utf-8",
        )
        self.row = dict(
            station="Station",
            unit="К-5",
            data_path=str(self.data),
            regressor_dir=str(self.detector_root),
            classifier_dir=str(self.classifier_root),
        )
        self.calls = []

    @staticmethod
    def config(folder):
        return json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))

    def package(self, folder, available, value):
        path = self.root / folder
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(
            json.dumps(
                dict(
                    available_at=available,
                    value=value,
                    smooth_steps=1,
                    threshold=0.5,
                    options=dict(horizon_hours=168),
                )
            ),
            encoding="utf-8",
        )
        return path

    def detector(self, folder):
        config = self.config(folder)

        def score(frame, period_start=None):
            self.calls.append(
                ("regressor", Path(folder), frame.index.max(), period_start)
            )
            ix = frame.loc[period_start:].index
            return SimpleNamespace(
                mode=pd.Series("работа", index=ix),
                hourly=pd.DataFrame({("mean::instant", "отношение"): 1.0}, index=ix),
                expected=pd.DataFrame(),
                sensor_errors={
                    "mean::instant": pd.DataFrame({"a": config["value"]}, index=ix)
                },
            )

        return SimpleNamespace(
            unit="К-5",
            normalize_input=lambda raw: raw.set_index("TimeValue"),
            score=score,
        )

    def classifier(self, folder):
        config = self.config(folder)

        def predict(raw, unit, at, start=None, aliases=None):
            self.assertEqual(unit, "К-5")
            self.assertLessEqual(raw.TimeValue.max(), at)
            self.assertGreaterEqual(start, pd.Timestamp(config["available_at"]))
            self.calls.append(("classifier", Path(folder), at, start))
            return pd.DataFrame(
                {"score": config["value"]}, index=pd.date_range(start, at, freq="h")
            ), []

        return SimpleNamespace(config=config, predict=predict)

    def run_period(self, **kwargs):
        boilers = kwargs.pop("boilers", [self.row])
        with (
            patch(
                "lib.research.monitoring_period.load_detector",
                side_effect=self.detector,
            ),
            patch(
                "lib.research.monitoring_period.load_classifier",
                side_effect=self.classifier,
            ),
        ):
            return export_monitoring(
                boilers,
                equipment_file=self.mapping,
                period=True,
                output=self.root / "out",
                **kwargs,
            )

    def test_month_switch_missing_month_and_independent_classifier_versions(self):
        result = self.run_period(start="2026-01-31", end="2026-04-01 00:00")
        table = result.table.set_index("timestamp")
        self.assertEqual(len(table), len(self.raw))
        self.assertTrue(pd.isna(table.loc["2026-01-31 23:00", "risk"]))
        self.assertIsNone(table.loc["2026-01-31 23:00", "equipment_names"])
        self.assertEqual(table.loc["2026-02-01 00:00", "equipment_names"], [])
        self.assertTrue(pd.isna(table.loc["2026-02-01 23:00", "risk"]))
        self.assertFalse(table.loc["2026-03-14 23:00", "risk"])
        self.assertTrue(table.loc["2026-03-15 00:00", "risk"])
        self.assertEqual(table.loc["2026-03-31 23:00", "equipment_names"], [])
        self.assertEqual(table.loc["2026-04-01 00:00", "equipment_names"], ["Motor"])
        self.assertEqual(
            [c[1].name for c in self.calls if c[0] == "regressor"],
            ["2026-02", "2026-02", "2026-04"],
        )
        self.assertEqual(len([c for c in self.calls if c[0] == "classifier"]), 4)
        self.assertFalse(result.versions.status.ne("ok").any())
        self.assertEqual(len(result.files), 2)
        self.assertEqual(result.normalized_rows, len(table))
        self.assertEqual(table.loc["2026-04-01 00:00", "boiler_kts"], 50)
        self.assertEqual(table.loc["2026-04-01 00:00", "sensor_kts"], {"Motor": 25})
        self.assertTrue(pd.isna(table.loc["2026-01-31 23:00", "boiler_kts"]))

    @staticmethod
    def values(path, sheet, header):
        workbook = openpyxl.load_workbook(path, read_only=True)
        try:
            return list(read_sheet(workbook, sheet, header))
        finally:
            workbook.close()

    def detailed_mapping(self):
        pd.DataFrame(
            {
                "sensor_name": ["a"],
                "equipment_name": ["Motor"],
                "OPC_ID": ["0007"],
                "equipment_id": ["0012"],
            }
        ).to_csv(self.mapping, index=False)
        self.row.update(station_id="01", boiler_id="005")

    def test_detailed_layout_includes_normal_unknown_and_deviating_hours(self):
        self.detailed_mapping()
        fleet = self.root / "boilers.json"
        fleet.write_text(
            json.dumps(
                {
                    "boilers": [
                        {
                            "name": "К-5",
                            "tpp_name": "Station",
                            "tpp_id": "01",
                            "ka_id": "005",
                            "description": "Boiler",
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        self.row.pop("station_id")
        self.row.pop("boiler_id")
        for package in (self.old, self.new):
            config = {**self.config(package), "checked_sensors": ["a"]}
            (package / "config.json").write_text(json.dumps(config), encoding="utf-8")
            pd.DataFrame(
                {"датчик": ["a"], "обычная ошибка: mean::instant": [2.0]}
            ).to_csv(
                package / "sensors.csv",
                index=False,
            )
        original = self.detector

        def detector(folder):
            model = original(folder)
            score = model.score

            def with_corridor(*args, **kwargs):
                result = score(*args, **kwargs)
                result.expected = pd.DataFrame(
                    {
                        ("a", "факт"): 1.0,
                        ("a", "ожидание"): 0.75,
                        ("a", "разброс"): 0.25,
                    },
                    index=result.hourly.index,
                )
                return result

            model.score = with_corridor
            return model

        self.detector = detector
        with patch.object(DetailedWorkbookWriter, "max_data_rows", 40):
            result = self.run_period(
                layout="detailed",
                fleet_file=fleet,
                start="2026-01-31 23:00",
                end="2026-04-01 00:00",
            )
        normal, grouped = result.files
        self.assertEqual(self.values(normal, "ТЭЦ", SHEETS["ТЭЦ"]), [("01", "Station")])
        self.assertEqual(
            self.values(normal, "Котлы", SHEETS["Котлы"]),
            [("01", "005", "К-5", "Boiler")],
        )
        self.assertEqual(
            self.values(normal, "Привязки", SHEETS["Привязки"]),
            [("01", "005", "0007", "0012")],
        )
        sensors = self.values(normal, "Датчики", SHEETS["Датчики"])
        self.assertEqual(len(sensors), len(result.table))
        self.assertEqual(
            sensors[0][1:],
            ("01", "005", "0007", "a", 1, None, None, None, None, "Нет оценки"),
        )
        self.assertEqual(
            sensors[-1][1:], ("01", "005", "0007", "a", 1, 0.75, 0.25, 1.25, 2, "Да")
        )
        equipment = self.values(normal, "Оборудование", SHEETS["Оборудование"])
        self.assertEqual(equipment[0][3:], ("0012", "Motor", "Нет оценки"))
        self.assertEqual(equipment[1][3:], ("0012", "Motor", "Нет"))
        self.assertEqual(equipment[-1][3:], ("0012", "Motor", "Да"))
        boiler = self.values(normal, "Оценки котлов", SHEETS["Оценки котлов"])
        self.assertEqual(boiler[0][3:], (None, None, "Нет оценки", "Нет оценки"))
        self.assertEqual(boiler[-1][3:], (50, 1, "Нет", "Да"))
        flat = self.values(grouped, "Мониторинг", GROUPED_HEADERS)
        self.assertEqual(len(flat), len(result.table))
        self.assertEqual(flat[-1][-1], "0012 · Motor")
        self.assertEqual(len(result.details_preview["Датчики"]), 50)

    def test_detailed_updates_preserve_preexisting_risk_and_detail_rows(self):
        self.detailed_mapping()
        normal, grouped = self.old_workbooks()
        history = self.row["regressor_dir"]
        risk_history = self.row.pop("classifier_dir")
        initial = self.run_period(mode="regressor_only", base_file=grouped)
        self.assertEqual(initial.updated_rows, 2)
        self.assertEqual(initial.table.risk.tolist(), [False, False, False])
        self.assertEqual(
            initial.table.equipment_names.tolist(),
            [[], ["0012 · Motor"], ["Other boiler device"]],
        )
        sensors = self.values(normal, "Датчики", SHEETS["Датчики"])
        equipment = self.values(normal, "Оборудование", SHEETS["Оборудование"])
        self.assertEqual(len(sensors), 2)
        self.assertEqual(equipment[0][-2:], ("Other boiler device", "Да"))

        self.row.pop("regressor_dir")
        self.row["classifier_dir"] = str(
            self.package("replacement", "2026-04-01", 0.99)
        )
        self.calls.clear()
        risk = self.run_period(layout="detailed", mode="overwrite", base_file=grouped)
        self.assertEqual(risk.updated_rows, 1)
        self.assertEqual(risk.table.risk.tolist(), [False, True, False])
        self.assertEqual([call[0] for call in self.calls], ["classifier"])
        self.assertEqual(self.values(normal, "Датчики", SHEETS["Датчики"]), sensors)
        self.assertEqual(
            self.values(normal, "Оборудование", SHEETS["Оборудование"]), equipment
        )

        self.row["regressor_dir"] = history
        self.row["classifier_dir"] = risk_history
        self.row["rejected_sensors"] = ["a"]
        self.calls.clear()
        kts = self.run_period(layout="detailed", mode="kts_only", base_file=grouped)
        self.assertEqual(kts.table.risk.tolist(), [False, True, False])
        self.assertEqual({call[0] for call in self.calls}, {"regressor"})
        self.assertEqual(
            self.values(normal, "Оборудование", SHEETS["Оборудование"]), equipment
        )
        refreshed = self.run_period(
            mode="regressor_only", base_file=grouped, start="2026-04-01"
        )
        self.assertEqual(refreshed.table.risk.tolist(), [False, True, False])
        self.assertEqual(
            refreshed.table.equipment_names.tolist(), [[], [], ["Other boiler device"]]
        )
        self.assertCountEqual(
            self.values(normal, "Датчики", SHEETS["Датчики"]), sensors
        )

    def test_detailed_resume_after_interruption_between_boilers_or_during_excel(self):
        self.detailed_mapping()
        other = {**self.row, "station": "Second station", "station_id": "02"}
        settings = {
            "boilers": [self.row, other],
            "layout": "detailed",
            "start": "2026-04-01 00:00",
            "end": "2026-04-01 00:00",
        }

        def interrupt(message):
            if "результаты сохранены" in message:
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.run_period(**settings, progress=interrupt)
        destination = self.root / "out"
        self.assertEqual(len(list(destination.glob("*__parts/*/boiler.parquet"))), 1)
        self.assertFalse(list(destination.glob("*.xlsx")))

        self.calls.clear()
        messages = []
        with patch.object(DetailedWorkbookWriter, "save", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                self.run_period(**settings, progress=messages.append)
        self.assertEqual([call[0] for call in self.calls], ["regressor", "classifier"])
        self.assertTrue(any("взяты сохранённые результаты" in msg for msg in messages))
        self.assertEqual(len(list(destination.glob("*__parts/*/boiler.parquet"))), 2)

        self.calls.clear()
        with patch.object(DetailedWorkbookWriter, "progress_rows", 1):
            result = self.run_period(**settings, progress=messages.append)
        self.assertEqual(self.calls, [])
        self.assertEqual(result.table.station_id.tolist(), ["02", "01"])
        self.assertEqual(result.table.risk.tolist(), [True, True])
        detail = self.values(result.files[0], "Датчики", SHEETS["Датчики"])
        self.assertEqual([row[1] for row in detail], ["01", "02"])
        self.assertTrue(any("Датчики · 2 строк" in msg for msg in messages))

        self.row["classifier_threshold"] = 0.95
        changed = self.run_period(**settings)
        self.assertEqual(changed.table.risk.tolist(), [True, False])
        self.assertEqual([call[0] for call in self.calls], ["regressor", "classifier"])

    def old_workbooks(self):
        table = pd.DataFrame(
            [
                ["2026-03-31 23:00", "Station", "К-5", False, ["Motor"]],
                [
                    "2026-04-01 00:00",
                    "Station",
                    "К-5",
                    False,
                    ["Motor", "Existing equipment"],
                ],
                ["2026-04-01 00:00", "Station", "К-6", False, ["Other boiler device"]],
            ],
            columns=COLUMNS,
        )
        table["timestamp"] = pd.to_datetime(table["timestamp"])
        return MonitoringWorkbookWriter().save(
            table, self.root / "out", "monitoring_previous"
        )[0]

    def test_update_legacy_ktc_preserves_risk_equipment_and_other_boilers(self):
        normal, grouped = self.old_workbooks()
        self.row.pop("classifier_dir")
        with patch(
            "lib.research.monitoring_period.load_classifier",
            side_effect=AssertionError("Classifier opened in KTS-only update"),
        ) as classifier:
            # Use the actual function with only regressor instrumentation.
            with patch(
                "lib.research.monitoring_period.load_detector",
                side_effect=self.detector,
            ):
                result = export_monitoring(
                    [self.row],
                    equipment_file=self.mapping,
                    output=self.root / "out",
                    mode="kts_only",
                )
        classifier.assert_not_called()
        self.assertEqual(result.files, [normal, grouped])
        self.assertEqual(result.updated_rows, 2)
        self.assertEqual(result.matched_rows, 2)
        rows = list(result.table.itertuples(index=False))
        self.assertEqual([row.risk for row in rows], [False, False, False])
        self.assertEqual(
            [row.equipment_names for row in rows],
            [["Motor"], ["Motor", "Existing equipment"], ["Other boiler device"]],
        )
        self.assertEqual(rows[0].sensor_kts, {"Motor": 100})
        self.assertEqual(rows[1].sensor_kts, {"Motor": 25})
        self.assertTrue(pd.isna(rows[2].boiler_kts))
        for path, expected in (
            (normal, [100, 25, None, None]),
            (grouped, ["100", "25\n—", "—"]),
        ):
            book = openpyxl.load_workbook(path, read_only=True)
            try:
                values = list(book.active.values)
                self.assertEqual(values[0][-2:], ("КТС котла", "КТС датчика"))
                self.assertEqual([row[6] for row in values[1:]], expected)
            finally:
                book.close()

    def test_overwrite_changes_only_selected_risk_and_respects_availability(self):
        normal, grouped = self.old_workbooks()
        first = self.run_period(mode="kts_only", base_file=grouped)
        final = self.package("replacement", "2026-04-01", 0.99)
        self.row["classifier_dir"] = str(final)
        self.row.pop("regressor_dir")
        with (
            patch("lib.research.monitoring_period.load_detector") as detector,
            patch(
                "lib.research.monitoring_period.load_classifier",
                side_effect=self.classifier,
            ),
        ):
            result = export_monitoring([self.row], base_file=grouped, mode="overwrite")
        detector.assert_not_called()
        self.assertEqual(result.files, [normal, grouped])
        self.assertEqual(result.updated_rows, 1)
        self.assertEqual(result.matched_rows, 2)
        self.assertEqual(list(result.table.risk), [False, True, False])
        pd.testing.assert_frame_equal(
            first.table.drop(columns="risk"), result.table.drop(columns="risk")
        )

    def test_missing_version_never_erases_previous_workbooks(self):
        files = self.old_workbooks()
        before = [Path(path).read_bytes() for path in files]
        self.row["classifier_dir"] = str(self.package("new", "2026-05-01", 0.8))
        with self.assertRaisesRegex(ValueError, "Excel остались прежними"):
            self.run_period(base_file=files[1], mode="overwrite")
        self.assertEqual(before, [Path(path).read_bytes() for path in files])

    def test_locked_grouped_file_restores_original_normalized_file(self):
        files = self.old_workbooks()
        before = [Path(path).read_bytes() for path in files]
        replace = os.replace

        def block_grouped(source, target):
            if str(target) == files[1]:
                raise PermissionError("Workbook is open")
            return replace(source, target)

        with patch("lib.reporting.monitoring.os.replace", side_effect=block_grouped):
            with self.assertRaises(PermissionError):
                self.run_period(base_file=files[1], mode="kts_only")
        self.assertEqual(before, [Path(path).read_bytes() for path in files])

    def test_date_only_end_includes_whole_day_and_causal_raw_prefix(self):
        result = self.run_period(start="2026-02-03", end="2026-02-03")
        self.assertEqual(len(result.table), 24)
        self.assertEqual(result.table.timestamp.max(), pd.Timestamp("2026-02-03 23:00"))
        self.assertTrue(
            all(c[2] == pd.Timestamp("2026-02-03 23:00") for c in self.calls)
        )

    def test_missing_actual_hour_remains_unknown_even_if_model_fills_it(self):
        missing = pd.Timestamp("2026-03-01 12:00")
        self.raw.loc[self.raw.TimeValue.ne(missing)].to_parquet(self.data, index=False)
        result = self.run_period(start="2026-03-01", end="2026-03-01")
        row = result.table.set_index("timestamp").loc[missing]
        self.assertTrue(pd.isna(row.risk))
        self.assertIsNone(row.equipment_names)
        self.assertEqual(len(result.table), 24)

    def test_explicit_single_package_is_not_backdated(self):
        self.row["regressor_dir"] = str(self.new)
        result = self.run_period(start="2026-03-31 23:00", end="2026-04-01 00:00")
        self.assertIsNone(result.table.iloc[0].equipment_names)
        self.assertEqual(result.table.iloc[1].equipment_names, ["Motor"])

    def test_no_hidden_shift_for_reversed_bounds(self):
        with self.assertRaisesRegex(ValueError, "Начало периода"):
            self.run_period(start="2026-04-01", end="2026-03-01")

    def test_final_does_not_override_explicit_history_at_same_availability(self):
        history = ModelHistory(self.detector_root)
        self.assertEqual(history.select("2026-02-15").folder, self.old)
        self.assertEqual(history.select("2026-04-15").folder, self.new)
        self.assertIsNone(history.select("2026-01-15"))

    def test_month_directory_blocks_backdated_final_copy(self):
        february = self.package("backdated/model_history/2026-02", "2026-01-01", 1)
        march = self.package("backdated/model_history/2026-03", "2026-01-01", 2)
        self.package("backdated/model", "2026-01-01", 2)
        history = ModelHistory(february.parent.parent)
        self.assertIsNone(history.select("2026-01-20"))
        self.assertEqual(history.select("2026-02-20").folder, february)
        self.assertEqual(history.select("2026-03-20").folder, march)

    def test_index_tie_last_publication_wins_and_path_escape_rejected(self):
        duplicate = self.package("classifiers/replacement", "2026-02-02", 0.8)
        path = self.classifier_root / "index.json"
        records = json.loads(path.read_text(encoding="utf-8"))
        records.append({"folder": duplicate.name})
        path.write_text(json.dumps(records), encoding="utf-8")
        self.assertEqual(
            ModelHistory(self.classifier_root).select("2026-02-20").folder, duplicate
        )
        path.write_text(
            json.dumps([{"folder": "../detectors/model"}]), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "пределы"):
            ModelHistory(self.classifier_root)

    def test_model_only_parent_and_history_only_paths(self):
        model = self.package("only/model", "2026-02-01", 1)
        self.assertEqual(ModelHistory(model.parent).select("2026-02-20").folder, model)
        self.assertEqual(
            ModelHistory(self.old.parent).select("2026-03-20").folder, self.old
        )

    def test_files_split_into_sheets_without_truncating_preview_or_rows(self):
        table = pd.DataFrame(
            [
                [pd.Timestamp("2026-01-01"), "Station", "К-5", True, ["=A", "B", "C"]],
                [pd.Timestamp("2026-01-02"), "Station", "К-6", pd.NA, None],
                [pd.Timestamp("2026-01-03"), "Station", "К-7", False, []],
            ],
            columns=COLUMNS,
        )
        with (
            patch.object(MonitoringWorkbookWriter, "max_data_rows", 2),
            patch.object(MonitoringWorkbookWriter, "preview_rows", 2),
        ):
            files, preview = MonitoringWorkbookWriter().save(
                table, self.root / "sheets", "test"
            )
        self.assertEqual(len(preview), 2)
        for path, expected_rows, expected_sheets in zip(files, (5, 3), (3, 2)):
            workbook = openpyxl.load_workbook(path)
            try:
                self.assertEqual(len(workbook.sheetnames), expected_sheets)
                self.assertEqual(
                    sum(sheet.max_row - 1 for sheet in workbook), expected_rows
                )
                self.assertEqual(workbook.worksheets[0]["E2"].data_type, "s")
                self.assertEqual(
                    workbook.worksheets[0]["A2"].number_format, "dd.mm.yyyy hh:mm"
                )
                for sheet in workbook:
                    self.assertEqual(sheet.freeze_panes, "A2")
                    self.assertEqual(sheet.auto_filter.ref, f"A1:E{sheet.max_row}")
            finally:
                workbook.close()

    def test_real_exported_aakr_and_catboost_batch_matches_single_hour_results(self):
        import io
        from contextlib import redirect_stdout

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from lib.risk.dataset import direct_dataset
        from lib.risk.options import direct_options
        from lib.risk.training import direct_fit
        from lib.training.pipeline import run
        from test_direct_risk import context
        from test_runtime_performance import fixture

        native = self.root / "native"
        native.mkdir()
        cfg = fixture(native)
        cfg["models"] = ["AAKR"]
        cfg["threshold_policy"]["methods"] = ["global"]
        cfg["aakr_policy"].update(memory_rows=60, bandwidth="fixed")
        with redirect_stdout(io.StringIO()):
            run(cfg)
        registry = pd.read_csv(native / "out/models.csv")
        detector_parent = Path(registry.iloc[-1].model_dir).parent
        ctx, risk_cfg = context(2600, failures=[500, 1200, 1900])
        options = direct_options(
            dict(
                horizon_hours=168,
                iterations=3,
                depth=2,
                threads=1,
                early_stopping_rounds=2,
                train_end=str(ctx["frame"].index[900]),
                validation_end=str(ctx["frame"].index[1700]),
            )
        )
        x, meta, schema, _ = direct_dataset({"К-1": ctx}, risk_cfg, options)
        with redirect_stdout(io.StringIO()):
            direct_fit(
                x,
                meta,
                schema,
                options,
                native / "risk",
                verbose=False,
                contexts={"К-1": ctx},
                cfg=risk_cfg,
                experiment=dict(
                    method="unit", name="К-1", variant="numeric", fold="fold_01"
                ),
            )
        mapping = native / "mapping.csv"
        pd.DataFrame(
            dict(
                sensor_name=["pressure", "temperature"],
                equipment_name=["Boiler", "Boiler"],
            )
        ).to_csv(mapping, index=False)
        row = dict(
            station="Station",
            unit="К-1",
            data_path=str(native / "source/К-1/hourly.parquet"),
            regressor_dir=str(detector_parent),
            classifier_dir=str(native / "risk/model"),
            aliases={"mechanism": "state"},
        )
        result = export_monitoring(
            [row],
            equipment_file=mapping,
            period=True,
            start="2024-03-25",
            end="2024-04-03",
            output=native / "period",
        )
        self.assertFalse(result.versions.empty)
        self.assertEqual(set(result.versions.status), {"ok"}, result.issues.to_string())
        self.assertTrue(result.table.risk.notna().all(), result.issues.to_string())
        self.assertTrue(
            result.table.equipment_names.notna().all(), result.issues.to_string()
        )
        table = result.table.set_index("timestamp")
        for hour in (
            "2024-03-25 00:00",
            "2024-03-31 23:00",
            "2024-04-01 00:00",
            "2024-04-03 23:00",
        ):
            single = export_monitoring(
                [row], equipment_file=mapping, at=hour, output=native / "single"
            )
            self.assertTrue(single.issues.empty, single.issues.to_string())
            self.assertEqual(
                table.loc[hour, "equipment_names"], single.table.iloc[0].equipment_names
            )
            self.assertEqual(table.loc[hour, "risk"], single.table.iloc[0].risk)

        detailed = export_monitoring(
            [row],
            equipment_file=mapping,
            layout="detailed",
            start="2024-04-01 00:00",
            end="2024-04-01 06:00",
            output=native / "detailed",
        )
        self.assertEqual(
            set(detailed.versions.status), {"ok"}, detailed.issues.to_string()
        )
        sensor_rows = detailed.details_preview["Датчики"]
        self.assertTrue(sensor_rows["Факт"].notna().all())
        self.assertTrue(sensor_rows["Ожидаемое значение"].notna().any())
        self.assertTrue(sensor_rows["Нормированное отклонение"].notna().any())
        self.assertTrue(sensor_rows["Нижняя граница нормы"].notna().any())


if __name__ == "__main__":
    unittest.main()
