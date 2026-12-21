import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import pandas as pd
from telemetry.discrete import build, fill_labels, load_dictionary
from telemetry.warehouse import OpcWarehouse


class TestDiscrete(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "labels.json"
        for number, label in [(1, "Открыт"), (2, "Включен")]:
            folder = self.root / f"К-{number}"
            folder.mkdir()
            (folder / "sensors_list.csv").write_text(
                "kod;type\n42;2\n44;1\n", encoding="utf8"
            )
            pd.DataFrame(
                {
                    "s": [192, 192, 0],
                    "v": [1.0, 0.0, 1.0],
                    "txt": [label, None, "Ошибка"],
                }
            ).to_parquet(folder / "42.parquet")
        self.path.write_text(json.dumps(build(self.root, "1")), encoding="utf8")

    def test_scope_and_quality(self):
        data = load_dictionary(self.path, "1")
        self.assertEqual(data["К-1"]["42"], {"1": "Открыт"})
        self.assertEqual(data["К-2"]["42"], {"1": "Включен"})
        with self.assertRaises(ValueError):
            load_dictionary(self.path, "2")

    def test_conflicting_labels(self):
        pd.DataFrame({"v": [1, 1], "txt": ["А", "Б"]}).to_parquet(
            self.root / "К-1" / "42.parquet"
        )
        with self.assertRaisesRegex(ValueError, "разные подписи"):
            build(self.root, "1")

    def test_source_text_and_unknown(self):
        data = load_dictionary(self.path, "1")
        frame = pd.DataFrame({"v": [1.0, 0.0, 1.0], "txt": ["КХД", None, None]})
        with self.assertLogs("telemetry.discrete", level="WARNING"):
            fill_labels(frame, data, "К-2", "42")
        self.assertEqual(frame.txt[0], "КХД")
        self.assertTrue(pd.isna(frame.txt[1]))
        self.assertEqual(frame.txt[2], "Включен")

    def test_aggregate_without_dictionary_table(self):
        db = MagicMock()
        settings = SimpleNamespace(
            timezone="UTC",
            schema="dw_gen",
            station="1",
            discrete_file=self.path,
            discrete_table="diskret_status",
            carry_hours=24,
        )
        with patch(
            "telemetry.warehouse.column_names",
            side_effect=[
                {"koditemopc": "kod_itemopc"},
                {
                    key: key
                    for key in ("koditemopc", "currvalue", "currstatus", "timevalue")
                },
            ],
        ):
            source = OpcWarehouse(db, settings)
        start = pd.Timestamp("2026-01-01", tz="UTC")
        end = start + pd.Timedelta(hours=1)
        cursor = db.cursor.return_value.__enter__.return_value
        cursor.__iter__.return_value = [
            ("42", start, 1.0, None),
            ("43", start, 2.0, None),
            ("44", start, 1.0, None),
        ]
        sensors = {
            str(i): {
                "id": i,
                "signal_type": "numeric" if i == 44 else "text",
                "boiler_name": "КА-1",
            }
            for i in (42, 43, 44)
        }
        with self.assertLogs("telemetry.discrete", level="WARNING"):
            rows = list(source.aggregate(sensors, start, end, settings))
        self.assertEqual(
            rows,
            [(42, end, None, "Открыт"), (43, end, None, "2"), (44, end, 1.0, None)],
        )
