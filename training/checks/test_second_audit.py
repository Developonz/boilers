"""Second-pass lifecycle regressions: complete exports, replacement and recovery."""

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from threading import Lock
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]
from lib.artifacts.bundles import BundleChangedError
from lib.artifacts.detectors import DetectorModelPublisher
from lib.artifacts.publication import export_ready, newer_export, publish_export, record_export
from lib.artifacts.storage import atomic_dump
from lib.inference import loader
from lib.training.pipeline import TrainingPipeline
from synthetic_data import detector_manifest_fixture as detector
from synthetic_data import settings


def manifest(folder):
    files = {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    (folder / "manifest.json").write_text(json.dumps(files), encoding="utf-8")
    return files


def classifier(folder, value, constructor="pass"):
    folder.mkdir(parents=True, exist_ok=True)
    runtime = folder / "runtime"
    runtime.mkdir(exist_ok=True)
    (runtime / "__init__.py").write_text("from .inference import Model\n")
    (runtime / "inference.py").write_text(
        "class Model:\n    def __init__(self, folder):\n        "
        + constructor
        + "\n    def late(self):\n        from .helper import VALUE\n        return VALUE\n"
    )
    (runtime / "helper.py").write_text(f"VALUE = {value}\n")
    (folder / "config.json").write_text(
        json.dumps(dict(version="direct-risk-1", runtime_files=["runtime/helper.py"]))
    )
    for name in ("classifier.cbm", "feature_schema.csv", "requirements.txt"):
        (folder / name).write_text("")
    manifest(folder)


class SecondAuditTests(unittest.TestCase):
    def test_incomplete_new_export_never_replaces_previous_ready_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root / "experiments" / "test"
            current = dest / "К-1" / "model"
            history = dest / "К-1" / "model_history" / "2025-07"
            detector(current)
            detector(history)
            previous = (history / "manifest.json").read_bytes()

            def incomplete(state, context, spec, cfg, folder, **kwargs):
                folder = Path(folder)
                (folder / "config.json").write_text(
                    json.dumps(
                        dict(
                            available_at=str(state["cutoff"]),
                            checkpoint_fingerprint=kwargs["fingerprint"],
                        )
                    )
                )
                manifest(folder)

            spec = dict(method="AAKR", sources=["К-1"], recipients=["К-1"])
            progress = SimpleNamespace(stage=lambda *a: nullcontext(), say=lambda *a, **kw: None)
            publisher = DetectorModelPublisher(root, dest, "test", spec, {}, progress)
            cutoff = datetime(2025, 7, 1)
            with patch("lib.artifacts.detector_bundle.export", side_effect=incomplete):
                with self.assertRaisesRegex(ValueError, "Неполный пакет"):
                    publisher.publish({"cutoff": cutoff}, {"К-1": {}}, cutoff, "new")
            self.assertEqual((history / "manifest.json").read_bytes(), previous)
            self.assertTrue(export_ready(current, "token"))
            self.assertFalse((root / "models.csv").exists())

    def test_separate_standalone_bootstraps_share_the_loading_guard(self):
        probe = ModuleType("_second_audit_probe")
        probe.active = probe.peak = 0
        guard = Lock()

        def enter():
            with guard:
                probe.active += 1
                probe.peak = max(probe.peak, probe.active)
            time.sleep(0.03)
            with guard:
                probe.active -= 1

        probe.enter = enter
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(sys.modules, {probe.__name__: probe}),
        ):
            folder = Path(temp)
            classifier(folder, 1, "__import__('_second_audit_probe').enter()")
            copies = []
            for index in range(2):
                spec = importlib.util.spec_from_file_location(
                    f"_bundle_copy_{index}", ROOT / "lib/artifacts/bundles.py"
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                copies.append(module)

            def load(module):
                return module.load_runtime(module.read_bundle(folder, capture=True), "runtime", "")

            with ThreadPoolExecutor(max_workers=2) as pool:
                models = list(pool.map(load, copies))
            self.assertEqual(probe.peak, 1)
            self.assertEqual([model.late() for model in models], [1, 1])

    def test_successful_publication_survives_backup_cleanup_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, target = root / "source", root / "target"
            source.mkdir()
            target.mkdir()
            (source / "revision").write_text("new")
            (target / "revision").write_text("old")
            with (
                patch(
                    "lib.artifacts.publication.shutil.rmtree", side_effect=PermissionError("reader")
                ),
                patch("lib.artifacts.publication.time.sleep"),
                self.assertLogs("lib.artifacts.publication", level="WARNING"),
            ):
                publish_export(source, target)
            self.assertEqual((target / "revision").read_text(), "new")
            self.assertEqual(next(root.glob(".target.previous-*/revision")).read_text(), "old")

    def test_incomplete_regressor_never_ready_or_registered(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "model"
            folder.mkdir()
            (folder / "config.json").write_text(
                json.dumps(dict(available_at="2026-01-01", checkpoint_fingerprint="token"))
            )
            manifest(folder)
            self.assertFalse(export_ready(folder, "token"))
            self.assertFalse(newer_export(folder, "2025-01-01"))
            with self.assertRaises(ValueError):
                record_export(temp, "exp", "К-1", {}, {}, "2025-01-01", folder, folder)
            self.assertFalse((Path(temp) / "models.csv").exists())

    def test_complete_regressor_and_missing_runtime_member(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            detector(folder)
            self.assertTrue(export_ready(folder, "token"))
            self.assertTrue(newer_export(folder, "2025-05-01"))
            config = json.loads((folder / "config.json").read_text())
            config["runtime_files"] = ["lib/missing.py"]
            (folder / "config.json").write_text(json.dumps(config))
            manifest(folder)
            self.assertFalse(export_ready(folder, "token"))

    def test_missing_availability_is_not_newer(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            detector(folder, available=None)
            self.assertFalse(newer_export(folder, "2025-05-01"))

    def test_loaded_model_keeps_late_imports_after_folder_replaced(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            classifier(folder, 1)
            first = loader.load_classifier(folder)
            classifier(folder, 2)
            second = loader.load_classifier(folder)
            self.assertEqual(first.late(), 1)
            self.assertEqual(second.late(), 2)
            self.assertIs(loader.load_classifier(folder), second)

    def test_late_json_reads_use_the_loaded_versions_resources(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            classifier(folder, 1)
            runtime = folder / "runtime"
            (runtime / "paths.py").write_bytes((ROOT / "lib/paths.py").read_bytes())
            source = runtime / "inference.py"
            source.write_text(
                source.read_text()
                + "    def resource(self):\n        from .paths import package_bytes\n"
                "        import json\n        return json.loads(package_bytes('info.json'))\n"
            )
            (runtime / "info.json").write_text("1")
            manifest(folder)
            first = loader.load_classifier(folder)
            (runtime / "info.json").write_text("2")
            manifest(folder)
            second = loader.load_classifier(folder)
            self.assertEqual(first.resource(), 1)
            self.assertEqual(second.resource(), 2)

    def test_classifier_cache_is_bounded_and_external_model_stays_usable(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(loader, "CLASSIFIER_CACHE_SIZE", 2),
            patch.object(loader, "_CLASSIFIERS", loader.OrderedDict()),
        ):
            models = []
            for value in range(3):
                folder = Path(temp) / str(value)
                classifier(folder, value)
                models.append(loader.load_classifier(folder))
            self.assertEqual(len(loader._CLASSIFIERS), 2)
            self.assertEqual(models[0].late(), 0)

    def test_cache_hit_still_checks_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            classifier(folder, 1)
            loader.load_classifier(folder)
            (folder / "classifier.cbm").write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "changed"):
                loader.load_classifier(folder)

    def test_replacement_during_load_rejected_without_cache_entry(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(loader, "_CLASSIFIERS", loader.OrderedDict()),
        ):
            folder = Path(temp)
            classifier(folder, 1, "(folder / 'manifest.json').write_text('{}')")
            with self.assertRaises(BundleChangedError):
                loader.load_classifier(folder)
            self.assertFalse(loader._CLASSIFIERS)

    def test_missing_declared_classifier_source_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            classifier(folder, 1)
            (folder / "runtime/helper.py").unlink()
            manifest(folder)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                loader.load_classifier(folder)

    def test_atomic_state_write_retries_and_preserves_previous_on_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "state.joblib"
            atomic_dump({"revision": 1}, path)
            with patch("lib.artifacts.storage.joblib.dump", side_effect=OSError("disk")):
                with self.assertRaises(OSError):
                    atomic_dump({"revision": 2}, path)
            self.assertEqual(joblib.load(path), {"revision": 1})
            self.assertEqual(list(path.parent.iterdir()), [path])
            original = os.replace
            attempts = []

            def replace(source, destination):
                attempts.append(1)
                if len(attempts) < 3:
                    raise PermissionError("reader")
                return original(source, destination)

            with (
                patch("lib.artifacts.storage.os.replace", side_effect=replace),
                patch("lib.artifacts.publication.time.sleep"),
            ):
                atomic_dump({"revision": 3}, path)
            self.assertEqual(len(attempts), 3)
            self.assertEqual(joblib.load(path), {"revision": 3})

    def test_unsupported_selection_fails_before_loading_data(self):
        cfg = settings(models=["AAKR"], feature_sets=["forecast"])
        with patch(
            "lib.preprocessing.catalog.load_sources", side_effect=AssertionError("too late")
        ):
            with self.assertRaisesRegex(ValueError, "Нет поддержанных"):
                TrainingPipeline(cfg).run(train_classifiers=False)


if __name__ == "__main__":
    unittest.main()
