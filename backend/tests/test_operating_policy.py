"""Repair snapshots must not run either model, even on a cold backend."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from ml_service.dashboard import snapshots as dashboard_snapshots
from ml_service.regression.operating_policy import assessment_paused


class OperatingPolicyTests(unittest.TestCase):
    def test_display_only_probe_cannot_start_models_if_repair_changes_to_work(self):
        import main

        boiler = SimpleNamespace(
            service=SimpleNamespace(hourly_path=Path("unused")), tpp={}, unit={}
        )
        with (
            patch.object(dashboard_snapshots, "telemetry_moment", return_value=(pd.Timestamp("2026-01-01"), {})),
            patch.object(
                main.runtime.presenter.repairs,
                "lookup",
                return_value=dict(operatingState="working", operatingStateSource="repairs"),
            ),
            patch.object(
                main.runtime.snapshots, "get_bundle", side_effect=AssertionError("Native inference outside queue")
            ),
        ):
            with self.assertRaisesRegex(ValueError, "общую очередь"):
                main.runtime.snapshots.compute_dashboard_snapshot(
                    pd.Timestamp("2026-01-01"), boiler, allow_inference=False
                )

    def test_automatic_repair_hours_do_not_inspect_model_packages(self):
        from unittest.mock import Mock

        from ml_service.jobs.observation_worker import ObservationWorker

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hourly.parquet"
            hours = pd.date_range("2026-01-01", periods=200, freq="h")
            pd.DataFrame({"TimeValue": hours, "load": 0.0}).to_parquet(path, index=False)
            versions = Mock(
                side_effect=AssertionError("Classifier packages inspected during repair")
            )
            boiler = SimpleNamespace(
                key=("t", "1"),
                service=SimpleNamespace(hourly_path=path),
                classifier=SimpleNamespace(heads=[SimpleNamespace(_versions=versions)]),
            )
            store = SimpleNamespace(
                settings=SimpleNamespace(timezone="Asia/Irkutsk"),
                due_hours=lambda *args: [hours[-1]],
                advance=Mock(),
            )
            calculate = Mock(return_value={"storage": {"status": "ok"}})
            worker = ObservationWorker(
                store,
                SimpleNamespace(boilers=[boiler]),
                calculate,
                operating_state=lambda *args: dict(
                    operatingState="repair", operatingStateSource="repairs"
                ),
            )
            with patch("shared.model_packages.identity.artifact_identity") as weights:
                worker.tick()
                weights.assert_not_called()
            versions.assert_not_called()
            calculate.assert_called_once()
            store.advance.assert_called_once()

    def test_only_authoritative_nonoperating_states_pause_inference(self):
        for mode in ("repair", "planned_no_penalty", "cold_reserve"):
            self.assertTrue(
                assessment_paused(dict(operatingState=mode, operatingStateSource="repairs"))
            )
        for mode in ("working", "restricted", "testing", "unknown"):
            self.assertFalse(
                assessment_paused(dict(operatingState=mode, operatingStateSource="repairs"))
            )
        self.assertFalse(
            assessment_paused(dict(operatingState="repair", operatingStateSource="telemetry"))
        )

    def test_cold_repair_keeps_raw_parameters_without_loading_or_calling_models(self):
        import main
        from ml_service.dashboard.persistence import DashboardPersistence
        from ml_service.regression.service import RegressorService

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text(
                json.dumps(
                    dict(
                        run_col="load",
                        trained_until="2026-11-01",
                        views=[dict(name="mean::instant")],
                    )
                ),
                encoding="utf-8",
            )
            (model / "model.py").write_text(
                'raise AssertionError("Weights must not be loaded")', encoding="utf-8"
            )
            pd.DataFrame(
                {
                    "датчик": ["load", "pressure", "state_number", "state_text"],
                    "роль": [
                        "условие",
                        "проверяется",
                        "состояние механизма",
                        "состояние механизма",
                    ],
                }
            ).to_csv(model / "sensors.csv", index=False, encoding="utf-8-sig")
            raw = pd.DataFrame(
                {
                    "TimeValue": pd.date_range("2026-01-01", periods=200, freq="h"),
                    "load": 0.0,
                    "pressure": 5.0,
                    "state_number": 2,
                    "state_text": "Откл",
                }
            )
            path = root / "hourly.parquet"
            raw.to_parquet(path, index=False)
            service = RegressorService(
                root, str(path), str(model), "mean::instant", None, 24, 0.5, 3, (1, 2, 3)
            )
            boiler = SimpleNamespace(
                key=("t", "1"),
                tpp=dict(id="t", name="ТЭЦ"),
                unit=dict(id="1", name="К-1", description=""),
                service=service,
                classifier=SimpleNamespace(evaluate=lambda at: self.fail("Classifier called")),
            )
            repair = dict(
                operatingState="repair",
                operatingStateLabel="Аварийный ремонт",
                operatingStateSource="repairs",
            )
            store = SimpleNamespace(enabled=False)
            with (
                patch.object(main.runtime.presenter, "repairs", SimpleNamespace(lookup=lambda *args: repair)),
                patch.object(main.runtime.presenter, "persistence", DashboardPersistence(store)),
                patch.object(main.runtime.snapshots, "get_bundle", side_effect=AssertionError("Detector called")),
                patch("ml_service.regression.service.load_model", side_effect=AssertionError("Native weights loaded")),
            ):
                payload = main.runtime.snapshots.compute_dashboard_snapshot(raw.TimeValue.iloc[-1], boiler)
                # Display-only repair data bypasses even a completely busy queue.
                import threading

                from ml_service.dashboard.fleet_registry import Fleet
                from ml_service.jobs.queue import CalculationQueue, DashboardCalculations

                queue = CalculationQueue(workers=1)
                release, started = threading.Event(), threading.Event()

                def occupied():
                    started.set()
                    release.wait(4)

                busy = queue.request(("busy",), ("t", "other"), occupied)
                self.assertTrue(started.wait(1))
                try:
                    with (
                        patch.object(main.runtime.presenter, "store", store),
                        patch(
                            "ml_service.dashboard.snapshot_cache.DashboardSnapshotCache.risk_identity",
                            side_effect=AssertionError("Classifier package inspected"),
                        ),
                    ):
                        calculations = DashboardCalculations(
                            Fleet([boiler]),
                            lambda *args: self.fail("Repair was queued for calculation"),
                            None,
                            queue,
                            restore=main.runtime.snapshots.restore_dashboard_snapshot,
                        )
                        _, job = calculations.begin(raw.TimeValue.iloc[-1], boiler)
                        self.assertTrue(job.future.done())
                        self.assertEqual(
                            job.future.result()["classifier"]["status"], "not_applicable"
                        )
                        self.assertFalse(busy.future.done())
                finally:
                    release.set()
                    queue.close()
            with (
                patch.object(main.runtime.presenter, "repairs", SimpleNamespace(lookup=lambda *args: repair)),
                patch.object(main.runtime.presenter, "store", store),
                patch.object(main.runtime.presenter, "persistence", DashboardPersistence(store)),
                patch.object(
                    service,
                    "evaluate",
                    side_effect=AssertionError("Direct detector call during repair"),
                ),
                patch(
                    "ml_service.regression.service.load_model",
                    side_effect=AssertionError("Weights loaded during repair"),
                ),
            ):
                direct = main.runtime.snapshots.get_bundle(raw.TimeValue.iloc[-1], boiler, apply_reviews=False)
                self.assertEqual(direct["classifier"]["status"], "not_applicable")
                risk = main.runtime.snapshots.assess_risk(boiler, raw.TimeValue.iloc[-1])
                self.assertEqual(risk["status"], "not_applicable")
            self.assertTrue(payload["unit"]["dataAvailable"])
            self.assertEqual(payload["overview"]["operatingState"], "repair")
            self.assertIsNone(payload["overview"]["healthScore"])
            self.assertIsNone(payload["classifier"]["risk"])
            self.assertEqual(payload["classifier"]["status"], "not_applicable")
            self.assertTrue(payload["parameters"])
            self.assertNotIn("_timelines", payload)
            self.assertEqual(len(payload["summary"]["states"]), 2)
            self.assertFalse(payload["alerts"])
            self.assertTrue(service.last_performance["inference_skipped"])


if __name__ == "__main__":
    unittest.main()
