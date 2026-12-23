"""Focused read-only-data checks: repair snapshots and preserving sensor spikes."""

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from ml_service.regression.acceleration import fast_causal_clean_numeric
from ml_service.regression.scoring_policy import install_scoring_policy
from shared.telemetry.repair_states import RepairSnapshots, operating_label


def write_snapshots(path, items, station="НИТЭЦ"):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Дата", "ОбъектПУ", "Оборудование"])
        for date, equipment in items:
            writer.writerow([date, station, json.dumps([equipment], ensure_ascii=False)])


class DashboardUpdatesTests(unittest.TestCase):
    def test_missing_primary_horizon_is_unscored_and_other_horizons_are_never_selected(self):
        from ml_service.risk.classifier import ClassifierHeads

        short = (pd.Timestamp("2025-02-01"), Path("24h"), {"options": {"horizon_hours": 24}})
        weekly = (pd.Timestamp("2025-01-01"), Path("168h"), {"options": {"horizon_hours": 168}})
        heads = ClassifierHeads(Path("."), "unused", {"primary_horizon": 168})
        head = heads.heads[0]
        with patch.object(head, "_versions", return_value=([short], ())):
            risk = heads.evaluate(pd.Timestamp("2025-03-01"))
        self.assertEqual(risk["status"], "not_configured")
        self.assertIsNone(risk["risk"])
        self.assertEqual(head._select([weekly, short], pd.Timestamp("2025-03-01"))[1], weekly[1])

    def test_primary_classifier_keeps_unscored_status_and_prefers_matching_forecast(self):
        from ml_service.risk.classifier import ClassifierHeads, unavailable

        heads = ClassifierHeads(Path("."), "unused", {
            "primary_horizon": 168, "models": [{"horizon_hours": 168}, {"horizon_hours": 168}],
        })
        for status in ("not_yet_available", "disabled", "error"):
            with (
                self.subTest(status=status),
                patch.object(heads.heads[0], "evaluate", return_value=unavailable("Исходная причина", status)),
                patch.object(heads.heads[1], "evaluate", return_value=unavailable("Другая причина")),
            ):
                result = heads.evaluate()
                self.assertEqual(result["status"], status)
                self.assertEqual(result["reason"], "Исходная причина")
        good = dict(status="ok", horizonHours=168, risk=False)
        with (
            patch.object(heads.heads[0], "evaluate", return_value=unavailable("Ещё нет", "not_yet_available")),
            patch.object(heads.heads[1], "evaluate", return_value=good),
        ):
            self.assertEqual(heads.evaluate()["status"], "ok")

    def test_recommendation_only_names_equipment_and_contribution_rounding_is_shared(self):
        import main
        from ml_service.regression.types import SensorEval

        se = SensorEval(
            "temperature",
            "checked",
            evaluated=True,
            level="B",
            ratio=2.4,
            ratio_now=2.5,
            fact=120,
            expected=100,
            spread=1,
            low=90,
            high=110,
            share=55.49,
        )
        ev = SimpleNamespace(
            window=pd.DataFrame({"temperature": [100.0, 110.0, 120.0]}),
            sensors={"temperature": se},
            frozen_hours={},
            lm=SimpleNamespace(cfg={"smooth_steps": 6}),
        )
        with patch.object(main.runtime.presenter.sensors, "equipment_of", return_value=[dict(name="Двигатель", code="M1")]):
            parameter = main.runtime.presenter.sensors.numeric_parameter(ev, "temperature", "")
        self.assertEqual(parameter["model"]["contributionPct"], 55.5)
        self.assertIn("вклад в отклонение котла 55,5%", parameter["riskReasons"])
        self.assertEqual(parameter["recommendation"], "Проверить оборудование: Двигатель (M1).")

    def test_kts_chart_has_a_week_independently_of_sensor_window(self):
        from ml_service.dashboard.views import health_series

        ix = pd.date_range("2026-01-01", periods=300, freq="h")
        health = pd.Series(90.0, index=ix)
        health.iloc[240] = np.nan
        ev = SimpleNamespace(at=ix[250], health=health, window=pd.DataFrame(index=ix[227:251]))
        self.assertEqual(len(health_series(ev)), 24)
        weekly = health_series(ev, hours=168)
        self.assertEqual(len(weekly), 168)
        self.assertEqual(weekly[0]["time"], ix[83].isoformat())
        self.assertEqual(weekly[-1]["time"], ev.at.isoformat())
        self.assertIsNone(next(p for p in weekly if p["time"] == ix[240].isoformat())["value"])
        ev.health = ev.health.loc[ix[245] :]
        self.assertEqual(len(health_series(ev, hours=168)), 6)

    def test_classifier_card_can_be_served_when_regressor_is_unavailable(self):
        from ml_service.dashboard.snapshots import SnapshotService
        from ml_service.regression.types import DataUnavailable

        at = pd.Timestamp("2025-01-01")
        risk = {"status": "ok", "risk": True, "label": "Есть", "asOf": at.isoformat()}
        boiler = SimpleNamespace(
            unit={"id": "1", "name": "К-1"},
            tpp={"id": "t", "name": "ТЭЦ"},
            classifier=SimpleNamespace(evaluate=lambda at: risk),
            service=SimpleNamespace(clamp=lambda value: at, data_range=lambda: {}, hourly_path=Path("unused")),
        )
        presenter = SimpleNamespace(store=SimpleNamespace(enabled=False), repairs=SimpleNamespace(lookup=lambda *_: {}))
        snapshots = SnapshotService(SimpleNamespace(boilers=[boiler]), presenter, False, None, None)
        with (
            patch("ml_service.dashboard.snapshots.telemetry_moment", return_value=(at, {})),
            patch.object(snapshots, "get_bundle", side_effect=DataUnavailable("regressor unavailable")),
            patch.object(snapshots, "assess_risk", return_value=risk),
        ):
            payload = snapshots.compute_dashboard_snapshot(None, boiler)
        self.assertTrue(payload["overview"]["classifier"]["risk"])
        self.assertIsNone(payload["summary"]["healthScore"])

    def test_bundle_cache_refreshes_state_when_only_repair_file_changes(self):
        from ml_service.dashboard.snapshots import SnapshotService

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "repairs.csv"
            equip = {"Оборудование": "К-5", "Состояние": "ХР"}
            write_snapshots(path, [("2025-01-01", equip)])
            repairs = RepairSnapshots(tmp, path, shift_hours=0)
            ev = SimpleNamespace(at=pd.Timestamp("2025-01-01 12:00"))
            boiler = SimpleNamespace(
                key=("n", "5"),
                tpp={"name": "НИТЭЦ"},
                unit={"name": "К-5"},
                service=SimpleNamespace(evaluate=lambda at: ev, history_h=100, hourly_path=path, last_performance={}),
            )
            def bundle(evaluation, _, state):
                return dict(ev=evaluation, state=state, summary={}, alerts=[])

            presenter = SimpleNamespace(store=SimpleNamespace(enabled=False), repairs=repairs,
                build_bundle=bundle, present_bundle=lambda payload, _: payload)
            fleet = SimpleNamespace(boilers=[boiler], select=lambda: boiler)
            snapshots = SnapshotService(fleet, presenter, False, None, None)
            with (
                patch("ml_service.dashboard.snapshots.telemetry_moment", return_value=(ev.at, {})),
                patch.object(snapshots, "paused_bundle", side_effect=lambda _, at, state: bundle(ev, boiler, state)),
            ):
                original = snapshots.get_bundle(None)
                self.assertEqual(original["state"]["operatingState"], "cold_reserve")
                self.assertEqual(snapshots.get_bundle(None)["state"]["operatingState"], "cold_reserve")
                write_snapshots(path, [("2025-01-01", {**equip, "Состояние": "Вкл"})])
                stat = path.stat()
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))
                changed = snapshots.get_bundle(None)
                self.assertIsNot(changed, original)
                self.assertEqual(changed["state"]["operatingState"], "working")

    def test_labels_follow_supplied_priority_and_strict_null(self):
        at = pd.Timestamp("2025-01-02")
        parse = lambda value: pd.Timestamp(value) if value else None
        plan = {"Дата создания": "2025-01-01", "Категория ремонта": "Плановый", "Штраф": None}
        for code, state in [
            ("Вкл", "working"),
            ("ИСП", "testing"),
            ("ХР", "cold_reserve"),
            ("ЗРР", "restricted"),
            ("АР", "repair"),
        ]:
            self.assertEqual(
                operating_label({"Состояние": code}, at, parse)["operatingState"], state
            )
        self.assertEqual(
            operating_label({"Состояние": "ХР", "Ремонты": [plan]}, at, parse)["operatingState"],
            "planned_no_penalty",
        )
        self.assertEqual(
            operating_label({"Состояние": "Вкл", "Ремонты": [plan]}, at, parse)["operatingState"],
            "working",
        )
        for penalty in [0, "", 1]:
            p = {**plan, "Штраф": penalty}
            self.assertEqual(
                operating_label({"Состояние": "АР", "Ремонты": [p]}, at, parse)["operatingState"],
                "repair",
            )
        p = {k: v for k, v in plan.items() if k != "Штраф"}
        self.assertEqual(
            operating_label({"Состояние": "АР", "Ремонты": [p]}, at, parse)["operatingState"],
            "repair",
        )

    def test_csv_snapshot_selection_shift_and_future_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Ремонты_НИТЭЦ.csv"
            write_snapshots(
                path,
                [
                    ("01.01.2025", {"Оборудование": "КА-5", "Состояние": "Вкл"}),
                    ("2025-01-02", {"Оборудование": "К-5", "Состояние": "ХР"}),
                ],
            )
            service = RepairSnapshots(tmp, path, shift_hours=5)
            args = ({"id": "n", "name": "НИТЭЦ"}, {"id": "5", "name": "КА-5"})
            self.assertEqual(service.lookup(*args, "2025-01-02 04:00")["operatingState"], "working")
            self.assertEqual(
                service.lookup(*args, "2025-01-02 06:00")["operatingState"], "cold_reserve"
            )
            self.assertEqual(
                service.lookup(*args, "2025-01-04")["operatingStateSource"], "telemetry"
            )

    def test_snapshot_age_at_selected_hour(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "repairs.csv"
            five = {"Оборудование": "КА-5", "Состояние": "ХР"}
            write_snapshots(path, [
                ("2025-01-01", five),
                ("2025-01-02 02:00", {**five, "Оборудование": "КА-6"}),
                ("2025-01-03", five),
            ])
            repairs = RepairSnapshots(tmp, path, shift_hours=5)
            args = ({"name": "Н-ИТЭЦ"}, {"name": "КА-5"})
            self.assertEqual(repairs.lookup(*args, "2025-01-01 21:00Z")["operatingState"], "cold_reserve")
            old = repairs.lookup(*args, "2025-01-02 06:00")
            self.assertEqual(old["operatingStateSource"], "telemetry")
            self.assertIn("01.01.2025 05:00", old["operatingStateWarning"])
            self.assertIn("Более свежих", old["operatingStateWarning"])
            partial = repairs.lookup(*args, "2025-01-02 08:00")
            self.assertIn("02.01.2025 07:00", partial["operatingStateWarning"])
            self.assertIn("котёл не распознан", partial["operatingStateWarning"])

    def test_latest_repair_and_future_creation(self):
        service = RepairSnapshots(".", shift_hours=0)
        repairs = [
            {"Дата создания": "2025-01-01", "Категория ремонта": "Аварийный", "Штраф": 1},
            {"Дата создания": "2025-01-03", "Категория ремонта": "Плановый", "Штраф": None},
        ]
        equip = {"Состояние": "ХР", "Ремонты": repairs}
        self.assertEqual(
            operating_label(equip, pd.Timestamp("2025-01-02"), service.timestamp)["operatingState"],
            "cold_reserve",
        )
        self.assertEqual(
            operating_label(equip, pd.Timestamp("2025-01-04"), service.timestamp)["operatingState"],
            "planned_no_penalty",
        )

    def test_repair_file_reload_and_station_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "repairs.csv"
            equip = {"Оборудование": "KA-5", "Состояние": "ХР"}
            write_snapshots(path, [("2025-01-01", equip)])
            service = RepairSnapshots(tmp, path, shift_hours=0)
            self.assertEqual(
                service.lookup({"name": "Другая ТЭЦ"}, {"name": "К-5"}, "2025-01-01 12:00")[
                    "operatingStateSource"
                ],
                "telemetry",
            )
            self.assertEqual(
                service.lookup({"name": "НИТЭЦ"}, {"name": "К-5"}, "2025-01-01 12:00")[
                    "operatingState"
                ],
                "cold_reserve",
            )
            old = service.version
            write_snapshots(path, [("2025-01-01", {**equip, "Состояние": "ЗРР"})])
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))
            self.assertEqual(
                service.lookup({"name": "НИТЭЦ"}, {"name": "К-5"}, "2025-01-01 12:00")[
                    "operatingState"
                ],
                "restricted",
            )
            self.assertNotEqual(old, service.version)

    def test_corrupt_file_has_explicit_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "repairs.csv"
            path.write_text("wrong;header\n1;2", encoding="utf-8")
            result = RepairSnapshots(tmp, path).lookup(
                {"name": "НИТЭЦ"}, {"name": "К-5"}, "2025-01-01"
            )
            self.assertEqual(result["operatingStateSource"], "telemetry")
            self.assertIn("прочитать", result["operatingStateWarning"])

    def test_spikes_remain_but_frozen_segments_are_still_masked(self):
        ix = pd.date_range("2025-01-01", periods=260, freq="h")
        raw = pd.DataFrame({"s": np.sin(np.arange(260) * 0.7)}, index=ix)
        raw.iloc[150, 0] += 100
        raw.iloc[220:, 0] = 5.0
        clean, masks = fast_causal_clean_numeric(
            raw, np.ones(260, bool), ["s"], min_history_h=24, mask_spikes=False
        )
        self.assertTrue(masks["spikes"].iloc[150, 0])
        self.assertEqual(clean.iloc[150, 0], raw.iloc[150, 0])
        self.assertTrue(pd.isna(clean.iloc[-1, 0]))
        old, _ = fast_causal_clean_numeric(raw, np.ones(260, bool), ["s"], mask_spikes=True)
        self.assertTrue(pd.isna(old.iloc[150, 0]))

    def test_export_cleaner_policy_works_with_acceleration_disabled(self):
        def legacy(frame, running, columns, spike_factor=8.0, **kwargs):
            return fast_causal_clean_numeric(
                frame, running, columns, spike_factor=spike_factor, mask_spikes=True, **kwargs
            )

        module = SimpleNamespace(causal_clean_numeric=legacy)
        core = SimpleNamespace(cfg={"causal_cleaning": {"spike_factor": 8.0}}, members=[])
        with patch.dict(os.environ, {"MODEL_ACCELERATION": "0", "MODEL_MASK_SPIKES": "false"}):
            install_scoring_policy(core, module)
            ix = pd.date_range("2025-01-01", periods=100, freq="h")
            raw = pd.DataFrame({"s": np.sin(np.arange(100))}, index=ix)
            raw.iloc[80, 0] = 100.0
            clean, _ = module.causal_clean_numeric(raw, np.ones(100, bool), ["s"])
            self.assertEqual(clean.iloc[80, 0], 100.0)
            self.assertTrue(np.isinf(core.cfg["causal_cleaning"]["spike_factor"]))


if __name__ == "__main__":
    unittest.main()
