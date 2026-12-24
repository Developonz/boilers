"""Historical snapshots survive fresh cache objects without any native inference."""

import json
import shutil
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from ml_service.dashboard.snapshot_cache import DashboardSnapshotCache


class Store:
    enabled = True

    def __init__(self):
        self.rows = {}

    def initialize(self):
        pass

    def dashboard_snapshot(self, *key):
        return deepcopy(self.rows.get(key))

    def dashboard_snapshot_source(self, scope, at, model_key, version):
        return next((deepcopy(payload) for key, payload in self.rows.items()
                     if key[:3] == (scope, at, model_key)
                     and payload.get('_source_version') == list(version)), None)

    def tag_dashboard_source(self, scope, at, model_key, input_key, version):
        self.rows[(scope, at, model_key, input_key)].update(
            _source_version=list(version), _snapshot_input_key=input_key)

    def save_dashboard_snapshot(self, *args):
        *key, payload = args
        self.rows.setdefault(tuple(key), json.loads(json.dumps(payload)))
        return deepcopy(self.rows[tuple(key)])


class DashboardCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps({"trained_until": "2025-01-01"}), encoding="utf-8"
        )
        (model / "model.py").write_text("# synthetic metadata fixture", encoding="utf-8")
        self.path = root / "hourly.parquet"
        self.raw = pd.DataFrame(
            {
                "TimeValue": pd.date_range("2025-01-02", periods=300, freq="h"),
                "pressure": range(300),
            }
        )
        self.raw.to_parquet(self.path, index=False)
        self.at = self.raw.TimeValue.iloc[200]
        service = SimpleNamespace(
            hourly_path=self.path,
            model_root=model,
            months_cfg="",
            base_dir=root,
            view_name="mean::instant",
            history_h=None,
            window_h=24,
            health_good=0.5,
            health_zero=3,
            levels=(1, 2, 3),
            model_unit="К-1",
        )
        self.boiler = SimpleNamespace(
            key=("t", "1"),
            tpp={"id": "t", "name": "Station"},
            unit={"id": "1", "name": "К-1"},
            service=service,
            classifier=None,
        )
        self.store = Store()
        self.cache = DashboardSnapshotCache(self.store)
        self.calls = 0

    def compute(self, at=None):
        self.calls += 1
        return dict(
            unit={"dataAvailable": True},
            overview={},
            storage={"status": "ok"},
            classifier={"status": "disabled"},
            parameters={},
            _timelines={"pressure": [{"value": float(self.calls)}]},
        )

    def test_new_device_and_restart_restore_saved_graphs_without_compute(self):
        first = self.cache.get(self.at, self.boiler, self.compute)
        restarted = DashboardSnapshotCache(self.store)
        second = restarted.get(
            self.at, self.boiler, lambda at: self.fail("Native inference repeated")
        )
        self.assertEqual(second["cacheSource"], "postgresql")
        self.assertEqual(first["_timelines"], second["_timelines"])
        self.assertEqual(self.calls, 1)

    def test_application_sources_and_installed_versions_are_not_model_versions(self):
        from unittest.mock import patch

        import main

        # Exercise production construction, not a differently configured test cache.
        backend = Path(main.__file__).parent
        original_read = Path.read_bytes

        def read(path):
            if path.is_relative_to(backend) and path.suffix == '.py':
                self.fail('Application source was used as a prediction identity')
            return original_read(path)

        with patch.object(main.runtime.presenter, 'store', self.store), \
                patch.object(main.runtime.snapshots, 'mapping_path', self.path.parent / 'missing.csv'), \
                patch.object(main.runtime.presenter.repairs, 'lookup', return_value={}), \
                patch('importlib.metadata.version', side_effect=AssertionError('Environment version read')), \
                patch.object(Path, 'read_bytes', read):
            main.runtime.snapshots.new_snapshot_cache().get(self.at, self.boiler, self.compute)
            restored = main.runtime.snapshots.new_snapshot_cache().get(
                self.at, self.boiler, lambda at: self.fail('Deployment repeated native inference'))
        self.assertEqual(restored['cacheSource'], 'postgresql')
        self.assertEqual(self.calls, 1)

    def test_model_relocation_and_new_file_timestamps_restore_same_prediction(self):
        self.cache.get(self.at, self.boiler, self.compute)
        relocated = self.path.parent / 'new_container' / 'renamed_model'
        shutil.copytree(self.boiler.service.model_root, relocated, copy_function=shutil.copyfile)
        relocated_data = relocated.parent / 'hourly.parquet'
        shutil.copyfile(self.path, relocated_data)
        self.boiler.service.model_root = relocated
        self.boiler.service.hourly_path = relocated_data
        restored = DashboardSnapshotCache(self.store).get(
            self.at, self.boiler, lambda at: self.fail('Identical content was recomputed'))
        self.assertEqual(restored['cacheSource'], 'postgresql')
        self.assertEqual(self.calls, 1)

    def test_classifier_revision_uses_content_and_settings_not_container_paths(self):
        folder = self.path.parent / 'classifier'
        folder.mkdir()
        (folder / 'config.json').write_text('{"threshold":0.4}', encoding='utf-8')
        (folder / 'weights.cbm').write_bytes(b'weights1')
        config = {'threshold': 0.4}
        head = SimpleNamespace(settings={'model_dir': str(folder), 'persist_hours': 3},
                               _versions=lambda: ([(self.at, folder, config)], 'stat-stamp'))
        self.boiler.classifier = head
        earlier = self.at - pd.Timedelta(hours=1)
        versions = self.cache.risk_revisions(self.boiler, [earlier, self.at])
        self.assertNotEqual(versions[earlier], versions[self.at])
        self.assertEqual(versions[earlier], self.cache.risk_revision(self.boiler, earlier))
        before = self.cache.risk_identity(self.boiler)
        relocated = self.path.parent / 'new_classifier'
        shutil.copytree(folder, relocated, copy_function=shutil.copyfile)
        head.settings['model_dir'] = str(relocated)
        head._versions = lambda: ([(self.at, relocated, config)], 'different-stat-stamp')
        self.assertEqual(before, self.cache.risk_identity(self.boiler))
        head.settings['persist_hours'] = 4
        self.assertNotEqual(before, self.cache.risk_identity(self.boiler))
        head.settings['persist_hours'] = 3
        (relocated / 'weights.cbm').write_bytes(b'weights2')
        self.assertNotEqual(before, self.cache.risk_identity(self.boiler))

    def test_future_append_keeps_old_snapshot_but_past_edit_invalidates_it(self):
        self.cache.get(self.at, self.boiler, self.compute)
        future = self.raw.iloc[[-1]].copy()
        future["TimeValue"] += pd.Timedelta("1h")
        appended = pd.concat([self.raw, future], ignore_index=True)
        appended.to_parquet(self.path, index=False)
        result = self.cache.get(self.at, self.boiler, self.compute)
        self.assertEqual(result["cacheSource"], "memory")
        self.assertEqual(self.calls, 1)
        self.assertEqual(
            result["overview"]["dataRange"]["end"],
            str(appended.TimeValue.iloc[-1]).replace(" ", "T"),
        )
        appended.loc[50, "pressure"] = 12345
        appended.to_parquet(self.path, index=False)
        self.assertEqual(
            self.cache.get(self.at, self.boiler, self.compute)["cacheSource"], "computed"
        )
        self.assertEqual(self.calls, 2)

    def test_model_and_alarm_view_have_separate_snapshots(self):
        self.cache.get(self.at, self.boiler, self.compute)
        self.boiler.service.view_name = "top5::instant"
        self.cache.get(self.at, self.boiler, self.compute)
        self.assertEqual(self.calls, 2)
        (self.boiler.service.model_root / "weights.npz").write_bytes(b"changed weights")
        self.cache.get(self.at, self.boiler, self.compute)
        self.assertEqual(self.calls, 3)

    def test_classifier_failure_does_not_discard_valid_regressor_snapshot(self):
        def failed(at):
            payload = self.compute(at)
            payload["classifier"] = {"status": "error"}
            return payload

        self.cache.get(self.at, self.boiler, failed)
        self.cache.get(self.at, self.boiler, failed)
        self.assertEqual(self.calls, 1)
        self.assertTrue(self.store.rows)
        saved = next(iter(self.store.rows.values()))
        self.assertEqual(saved["classifier"]["status"], "error")

    def test_latest_hour_is_fixed_during_calculation_and_future_append_can_be_saved(self):
        requested = self.raw.TimeValue.iloc[-1]

        def calculate(at):
            self.assertEqual(at, requested)
            future = self.raw.iloc[[-1]].copy()
            future["TimeValue"] += pd.Timedelta("1h")
            pd.concat([self.raw, future], ignore_index=True).to_parquet(self.path, index=False)
            payload = self.compute(at)
            payload["overview"]["asOf"] = at.isoformat()
            return payload

        self.cache.get(None, self.boiler, calculate)
        self.assertTrue(self.store.rows)
        restored = self.cache.get(
            requested, self.boiler, lambda at: self.fail("Snapshot was not saved")
        )
        self.assertEqual(restored["overview"]["asOf"], requested.isoformat())
        self.assertEqual(restored["cacheSource"], "memory")

    def test_disabled_database_still_reuses_same_hour_in_memory(self):
        self.store.enabled = False
        self.cache.get(self.at, self.boiler, self.compute)
        self.cache.get(self.at, self.boiler, lambda at: self.fail("Repeated native inference"))
        self.assertFalse(self.store.rows)
        self.assertEqual(self.calls, 1)

    def test_cache_probe_does_not_compute_and_restores_persistent_rows(self):
        self.assertIsNone(self.cache.get(self.at, self.boiler, None))
        self.assertEqual(self.calls, 0)
        self.cache.get(self.at, self.boiler, self.compute)
        restarted = DashboardSnapshotCache(self.store)
        self.assertEqual(restarted.get(self.at, self.boiler, None)["cacheSource"], "postgresql")
        self.assertEqual(self.calls, 1)

    def test_unchanged_database_snapshot_restores_without_hashing_sensor_history(self):
        from unittest.mock import patch
        self.cache.get(self.at, self.boiler, self.compute)
        restarted = DashboardSnapshotCache(self.store)
        with patch.object(restarted, 'input_identity', side_effect=AssertionError('Sensor history loaded')):
            restored = restarted.get(self.at, self.boiler, None)
        self.assertEqual(restored['cacheSource'], 'postgresql')

    def test_postgres_cache_miss_uses_revision_without_reading_raw_telemetry(self):
        from unittest.mock import patch

        from shared.telemetry.postgres_source import PostgresTelemetry

        path = PostgresTelemetry(self.store, 1, {})
        self.boiler.service.hourly_path = path
        self.store.dashboard_hour = lambda *args, **kwargs: None
        cache = DashboardSnapshotCache(self.store, hourly_renderer=lambda *args: None)
        version = ("postgresql:test", 6, 0, 0)
        with (patch("ml_service.dashboard.snapshot_cache.telemetry_moment", return_value=(self.at, {})),
              patch("ml_service.dashboard.snapshot_cache.file_version", return_value=version),
              patch.object(cache, "model_identity", return_value="model"),
              patch.object(cache, "input_identity", side_effect=AssertionError("full telemetry read"))):
            snapshot = cache.get(self.at, self.boiler, self.compute)
        self.assertEqual(snapshot["cacheSource"], "computed")
        self.assertEqual(snapshot["_source_version"], list(version))

    def test_postgres_append_during_inference_keeps_only_unchanged_prefix(self):
        from unittest.mock import patch
        from shared.telemetry.postgres_source import PostgresTelemetry

        path = PostgresTelemetry(self.store, 1, {})
        self.boiler.service.hourly_path = path
        self.store.dashboard_hour = lambda *args, **kwargs: None
        old, new = ("postgresql:test", 6, 0, 0), ("postgresql:test", 7, 0, 0)
        for safe in (True, False):
            cache = DashboardSnapshotCache(self.store, hourly_renderer=lambda *args: None)
            with (patch("ml_service.dashboard.snapshot_cache.telemetry_moment", return_value=(self.at, {})),
                  patch("ml_service.dashboard.snapshot_cache.file_version", side_effect=[old, new]),
                  patch.object(path, "matches_window", return_value=safe) as check,
                  patch.object(cache, "model_identity", return_value="model"),
                  patch("ml_service.dashboard.health_history.save_hour", return_value=False) as save):
                snapshot = cache.get(self.at, self.boiler, self.compute)
                check.assert_called_once_with(old, self.at)
                self.assertEqual(save.called, safe)
                self.assertEqual("retry" in snapshot["storage"], not safe)

    def test_queue_revision_detects_repair_and_weight_changes_without_native_load(self):
        repair_version = [1]
        cache = DashboardSnapshotCache(self.store, operating_revision=lambda: repair_version[0])
        first = cache.revision(self.at, self.boiler)
        self.assertIsNotNone(first)
        self.assertEqual(first, cache.revision(self.at, self.boiler))
        repair_version[0] += 1
        second = cache.revision(self.at, self.boiler)
        self.assertNotEqual(first, second)
        (self.boiler.service.model_root / 'weights.npz').write_bytes(b'new version')
        self.assertNotEqual(second, cache.revision(self.at, self.boiler))

    def test_repair_state_switches_identity_without_requiring_month_weights(self):
        state = dict(operatingState="repair", operatingStateSource="repairs",
                     operatingStateLabel="Аварийный ремонт")
        cache = DashboardSnapshotCache(self.store, operating_state=lambda *args: dict(state))
        (self.boiler.service.model_root / 'config.json').write_text(
            '{"trained_until":"2026-01-01"}', encoding='utf-8')
        cache.get(self.at, self.boiler, self.compute)
        cache.get(self.at, self.boiler, lambda at: self.fail("Repair was recomputed"))
        state.update(operatingState="planned_no_penalty", operatingStateLabel="Плановый ремонт")
        cache.get(self.at, self.boiler, self.compute)
        self.assertEqual(self.calls, 2)

    def test_paused_cache_never_hashes_sensor_history_or_inspects_classifier_packages(self):
        from unittest.mock import patch

        state=dict(operatingState='repair',operatingStateSource='repairs',operatingStateLabel='Ремонт')
        cache=DashboardSnapshotCache(self.store,operating_state=lambda *args:state)
        with patch.object(cache,'input_identity',side_effect=AssertionError('Full sensor history hashed')), \
             patch.object(cache,'risk_identity',side_effect=AssertionError('Classifier packages inspected')), \
             patch.object(cache,'selected_model',side_effect=AssertionError('Historical weights inspected')):
            self.assertIsNotNone(cache.revision(self.at,self.boiler))
            cache.get(self.at,self.boiler,self.compute)
            restored=cache.get(self.at,self.boiler,None)
            self.assertIsNotNone(restored)
        self.assertEqual(self.calls,1)


if __name__ == "__main__":
    unittest.main()
