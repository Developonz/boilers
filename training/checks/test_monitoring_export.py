"""Two dated Excel views, causal inputs and explicit unknown risk."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import openpyxl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.research.monitoring_export import export_monitoring


class MonitoringExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.at = pd.Timestamp("2026-09-01 12:00")
        times = pd.date_range(self.at - pd.Timedelta("8h"), periods=12, freq="h")
        self.raw = pd.DataFrame(dict(TimeValue=times, a=range(12), b=range(12)))
        self.path = self.root / "hourly.parquet"
        self.raw.to_parquet(self.path, index=False)
        self.mapping = self.root / "equipment.csv"
        pd.DataFrame(dict(sensor_name=["a", "b"], equipment_name=["Motor", "Motor"])).to_csv(
            self.mapping, index=False
        )
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text(
            json.dumps(dict(available_at="2026-01-01", smooth_steps=6)), encoding="utf-8"
        )
        self.boiler = dict(
            station="Station",
            unit="К-5",
            data_path=str(self.path),
            regressor_dir=str(self.model),
            classifier_dir=str(self.root / "classifier"),
        )

    def detector(self):
        def score(frame, period_start=None):
            self.assertLessEqual(frame.index.max(), self.at)
            ix = frame.index
            expected = pd.DataFrame(
                {
                    (c, k): np.ones(len(ix))
                    for c in ["a", "b"]
                    for k in ["факт", "ожидание", "разброс"]
                },
                index=ix,
            )
            return SimpleNamespace(
                mode=pd.Series("работа", index=ix),
                hourly=pd.DataFrame({("mean::instant", "отношение"): np.ones(len(ix))}, index=ix),
                expected=expected,
                sensor_errors={"mean::instant": pd.DataFrame(dict(a=2.0, b=3.0), index=ix)},
            )

        return SimpleNamespace(
            unit="К-5", normalize_input=lambda raw: raw.set_index("TimeValue"), score=score
        )

    def classifier(self):
        def predict(raw, unit, at, aliases=None):
            self.assertLessEqual(raw.TimeValue.max(), self.at)
            return pd.DataFrame(dict(score=[0.7]), index=[at]), []

        return SimpleNamespace(
            config=dict(options=dict(horizon_hours=168), threshold=0.5), predict=predict
        )

    def read_workbook(self, path):
        workbook = openpyxl.load_workbook(path, read_only=True)
        try:
            sheet = workbook["Мониторинг"]
            return list(sheet.values)
        finally:
            workbook.close()

    def test_two_excel_files_include_typed_dates_and_deduplicate_equipment(self):
        with (
            patch("lib.research.monitoring_export.load_detector", return_value=self.detector()),
            patch("lib.research.monitoring_export.load_classifier", return_value=self.classifier()),
        ):
            result = export_monitoring(
                [self.boiler], equipment_file=self.mapping, at=self.at, output=self.root / "out"
            )
        self.assertEqual(
            list(result.table),
            ["timestamp", "station_name", "boiler_name", "risk", "equipment_names"],
        )
        self.assertEqual(result.table.iloc[0].equipment_names, ["Motor"])
        self.assertTrue(result.table.iloc[0].risk)
        self.assertEqual(len(result.files), 2)
        for filename in result.files:
            self.assertEqual(Path(filename).suffix, ".xlsx")
            data = self.read_workbook(filename)
            self.assertEqual(
                data[0], ("Дата и время", "ТЭЦ", "Котёл", "Риск аварии", "Оборудование")
            )
            self.assertEqual(data[1], (self.at.to_pydatetime(), "Station", "К-5", "Да", "Motor"))
        self.assertTrue(result.issues.empty)

    def test_normalized_has_one_equipment_per_row_and_grouped_has_one_boiler_per_row(self):
        pd.DataFrame(dict(sensor_name=["a", "b"], equipment_name=["Motor A", "Motor B"])).to_csv(
            self.mapping, index=False
        )
        with (
            patch("lib.research.monitoring_export.load_detector", return_value=self.detector()),
            patch("lib.research.monitoring_export.load_classifier", return_value=self.classifier()),
        ):
            result = export_monitoring(
                [self.boiler], equipment_file=self.mapping, at=self.at, output=self.root / "out"
            )
        normal = self.read_workbook(result.files[0])
        grouped = self.read_workbook(result.files[1])
        self.assertEqual(len(normal), 3)
        self.assertEqual(len(grouped), 2)
        self.assertEqual([r[4] for r in normal[1:]], ["Motor A", "Motor B"])
        self.assertEqual(grouped[1][4], "Motor A\nMotor B")
        self.assertTrue(all(r[0] == self.at.to_pydatetime() for r in normal[1:]))

    def test_refuted_sensors_are_excluded_but_unreviewed_sensors_are_included(self):
        row = {**self.boiler, "rejected_sensors": ["a", "b"]}
        with (
            patch("lib.research.monitoring_export.load_detector", return_value=self.detector()),
            patch("lib.research.monitoring_export.load_classifier", return_value=self.classifier()),
        ):
            result = export_monitoring(
                [row], equipment_file=self.mapping, at=self.at, output=self.root / "out"
            )
        self.assertEqual(result.table.iloc[0].equipment_names, [])
        self.assertEqual(len(self.read_workbook(result.files[0])), 2)
        self.assertIsNone(self.read_workbook(result.files[0])[1][4])

    def test_missing_classifier_is_null_and_does_not_erase_regressor_equipment(self):
        with (
            patch("lib.research.monitoring_export.load_detector", return_value=self.detector()),
            patch(
                "lib.research.monitoring_export.load_classifier",
                side_effect=ImportError("catboost missing"),
            ),
        ):
            result = export_monitoring(
                [self.boiler], equipment_file=self.mapping, at=self.at, output=self.root / "out"
            )
        self.assertTrue(pd.isna(result.table.iloc[0].risk))
        self.assertEqual(result.table.iloc[0].equipment_names, ["Motor"])
        self.assertEqual(self.read_workbook(result.files[0])[1][3], "Нет оценки")
        self.assertEqual(result.issues.iloc[0].stage, "classifier")

    def test_missing_mapping_does_not_invent_a_mechanism_name_from_sensor_name(self):
        pd.DataFrame(dict(sensor_name=["other"], equipment_name=["Another motor"])).to_csv(
            self.mapping, index=False
        )
        with (
            patch("lib.research.monitoring_export.load_detector", return_value=self.detector()),
            patch("lib.research.monitoring_export.load_classifier", return_value=self.classifier()),
        ):
            result = export_monitoring(
                [self.boiler], equipment_file=self.mapping, at=self.at, output=self.root / "out"
            )
        self.assertIsNone(result.table.iloc[0].equipment_names)
        self.assertEqual(result.issues.iloc[0].stage, "equipment_mapping")

    def test_mixed_known_empty_and_unknown_equipment_keep_every_boiler(self):
        from lib.reporting.monitoring import MonitoringWorkbookWriter

        table = pd.DataFrame(
            [
                [self.at, "Station", "К-5", True, ["Motor A", "Motor B"]],
                [self.at, "Station", "К-6", False, []],
                [self.at, "Station", "К-7", pd.NA, None],
            ],
            columns=["timestamp", "station_name", "boiler_name", "risk", "equipment_names"],
        )
        table["risk"] = table.risk.astype("boolean")
        files, _ = MonitoringWorkbookWriter().save(table, self.root / "mixed", "monitoring")
        normal = self.read_workbook(files[0])
        grouped = self.read_workbook(files[1])
        self.assertEqual(len(normal), 5)
        self.assertEqual(len(grouped), 4)
        self.assertIsNone(normal[-1][4])
        self.assertIsNone(normal[-2][4])
        self.assertEqual(normal[-1][3], "Нет оценки")
        self.assertEqual(normal[-2][3], "Нет")


if __name__ == "__main__":
    unittest.main()
