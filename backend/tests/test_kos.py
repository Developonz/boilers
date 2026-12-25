import unittest
from types import SimpleNamespace

import pandas as pd
from ml_service.regression.kos import SOURCES, Kos


def with_draft(frame):
    draft = frame.pop("Разрежение вверху топки")
    frame["Разрежение в топке слева"] = draft - 1
    frame["Разрежение в топке справа"] = draft + 1
    return frame


class KosTest(unittest.TestCase):
    def test_workbook(self):
        frame = pd.DataFrame([[87, 195, 1.2, 0.15, -3, 0.7]], columns=list(SOURCES))
        kos = Kos(with_draft(frame))
        self.assertEqual(kos.scores.iloc[0], 82)
        self.assertEqual(kos.parts[:, 0].tolist(), [0.7, 0.7, 0.7, 1, 1, 0.7])

    def test_signed_pressure_and_text_dash(self):
        frame = pd.DataFrame(
            [
                [92, 145, 1.3, 0.1, -5, 0.37],
                [92, 145, 1.3, 0.12, -11, 0.37],
                [92, 145, 1.3, 0.12, 0, 0.37],
                [92, 145, 1.3, 0.12, -3, 0.37],
            ],
            columns=list(SOURCES),
        )
        self.assertEqual(Kos(with_draft(frame)).scores.tolist(), [80, 80, 80, 100])

    def test_ambiguous_and_norms(self):
        frame = pd.DataFrame(
            {
                "КА-1 КПД": [92],
                "КПД": [87],
                "КА-1 Q4 нормативный": [0.3],
                "КА-1 Разрежение в топке слева": [-2],
                "КА-1 Разрежение в топке справа": [-6],
            }
        )
        kos = Kos(frame)
        self.assertTrue(pd.isna(kos.scores.iloc[0]))
        self.assertEqual(kos.details()["coverage"], 20)
        self.assertEqual(kos.details()["parts"][4]["fact"], -4)

    def test_catalog(self):
        source = SimpleNamespace(catalog={"temperature": {"name": "КА-8 Тух средняя"}})
        kos = Kos(pd.DataFrame({"temperature": [140.0, None]}), source)
        self.assertEqual(kos.coverage.tolist(), [20, 0])
        self.assertEqual(kos.minimum.tolist(), [20, 0])
