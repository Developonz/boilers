"""Shared runtimes preserve learned state, historical sources and portable inference."""

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]

from lib.artifacts.bundles import file_digest, read_bundle, runtime_reference
from lib.artifacts.shared_runtime import compact_export, convert_package, default_runtime_store
from lib.config import detector_config
from lib.inference.loader import load_detector
from lib.preprocessing.catalog import load_sources
from lib.training.pipeline import run
from test_runtime_performance import fixture
from synthetic_data import detector_manifest_fixture


def expand(source, destination):
    """Simulate an existing pre-migration export with its exact frozen code."""
    bundle = read_bundle(source, capture=True)
    shutil.copytree(source, destination)
    for name in json.loads((source / "runtime_ref.json").read_bytes())["files"]:
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bundle.resources[name])
    (destination / "runtime_ref.json").unlink()
    (destination / "bundle_loader.py").unlink()
    loader = (source / "model.py").read_text(encoding="utf-8").replace(
        'root / "bundle_loader.py"', 'root / "lib/artifacts/bundles.py"'
    )
    (destination / "model.py").write_text(loader, encoding="utf-8")
    manifest = {p.relative_to(destination).as_posix(): file_digest(p)
                for p in destination.rglob("*")
                if p.is_file() and p.name != "manifest.json" and "__pycache__" not in p.parts}
    (destination / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return destination


class SharedRuntimeMetadataTests(unittest.TestCase):
    def test_classifier_folds_use_one_store_at_run_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for family in ("К-1", "К-2"):
                for fold in ("fold_01", "fold_02"):
                    folder = root / "experiments_v3" / family / fold / ".classifier-test/model"
                    self.assertEqual(default_runtime_store(folder), root / "runtimes")

    def test_single_package_cli_copy_with_current_archive_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root / "old"
            detector_manifest_fixture(old)
            config = json.loads((old / "config.json").read_bytes())
            config["version"] = "monitoring-3.2"
            (old / "config.json").write_text(json.dumps(config), encoding="utf-8")
            manifest = json.loads((old / "manifest.json").read_bytes())
            manifest["config.json"] = file_digest(old / "config.json")
            (old / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            destination = root / "new"
            destination.mkdir()  # A user may create the output folder beforehand.
            command = [sys.executable, "-X", "utf8", str(ROOT / "compact_models.py"),
                       "--source", str(old), "--output", str(destination)]
            result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse((destination / "lib").exists())
            read_bundle(destination)
            self.assertEqual(len(list((root / "runtimes").glob("*/runtime.zip"))), 1)


class SharedRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cfg = fixture(cls.root)
        cfg.update(models=["AAKR", "CatBoost"], feature_sets=["conditions"],
                   threshold_policy={"methods": ["global"]})
        cls.cfg = detector_config(cfg)
        with redirect_stdout(io.StringIO()):
            run(cls.cfg)
            contexts, issues = load_sources(cls.cfg)
        assert not issues
        cls.raw = contexts["К-1"]["frame"]
        cls.exports = sorted((cls.root / "out").glob("experiments/*/*/model"))
        cls.model = next(p for p in cls.exports if "AAKR" in str(p))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_new_training_shares_one_runtime_between_methods_and_months(self):
        packages = self.exports + sorted((self.root / "out").glob("experiments/*/*/model_history/*"))
        identities = set()
        for package in packages:
            bundle = read_bundle(package, capture=True)
            identities.add(json.loads(bundle.resources["runtime_ref.json"])["sha256"])
            self.assertFalse((package / "lib").exists())
            self.assertIn("lib/inference/runtime.py", bundle.manifest)
            self.assertTrue((package / "bundle_loader.py").exists())
        self.assertEqual(len(identities), 1)
        self.assertEqual(len(list((self.root / "out/runtimes").glob("*/runtime.zip"))), 1)

    def test_conversion_of_old_package_preserves_scores_and_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = expand(self.model, root / "old/model")
            original_manifest = (old / "manifest.json").read_bytes()
            expected = load_detector(old).score(self.raw)
            target = root / "deployment/К-1/model"
            result = convert_package(old, target, root / "deployment/runtimes")
            actual = load_detector(target).score(self.raw)
            pd.testing.assert_frame_equal(expected.hourly, actual.hourly)
            pd.testing.assert_frame_equal(expected.expected, actual.expected)
            self.assertEqual(file_digest(old / "state.joblib"), file_digest(target / "state.joblib"))
            self.assertEqual(original_manifest, (old / "manifest.json").read_bytes())
            self.assertEqual(result["status"], "converted")
            self.assertEqual(convert_package(old, target, root / "deployment/runtimes")["status"], "already_converted")

    def test_dashboard_loads_both_shared_regressor_methods(self):
        sys.path.insert(0, str(ROOT.parent / "backend"))
        from ml_service.regression.artifacts import load_model

        for package in self.exports:
            expected = load_detector(package).score(self.raw)
            dashboard = load_model(package, "mean::instant")
            actual = dashboard.model.score(self.raw)
            pd.testing.assert_frame_equal(expected.hourly, actual.hourly)

    def test_distinct_frozen_sources_do_not_share_a_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            one = expand(self.model, root / "one")
            two = expand(self.model, root / "two")
            source = two / "lib/__init__.py"
            source.write_bytes(source.read_bytes() + b"\n# historical revision\n")
            manifest = json.loads((two / "manifest.json").read_bytes())
            manifest["lib/__init__.py"] = file_digest(source)
            (two / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            first = compact_export(one, root / "runtimes")
            second = compact_export(two, root / "runtimes")
            self.assertNotEqual(first, second)
            self.assertIn(b"historical revision", read_bundle(two, capture=True).resources["lib/__init__.py"])

    def test_missing_and_corrupted_archive_are_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = expand(self.model, root / "old")
            target = root / "deploy/model"
            convert_package(old, target, root / "deploy/runtimes")
            archive, _ = runtime_reference(target)
            content = archive.read_bytes()
            archive.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "runtime"):
                read_bundle(target)
            archive.write_bytes(content + b"corruption")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_bundle(target)

    def test_failed_in_place_publication_keeps_original_package(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = expand(self.model, root / "model")
            before = (old / "manifest.json").read_bytes()
            with patch("lib.artifacts.publication.publish_export", side_effect=OSError("disk failure")):
                with self.assertRaisesRegex(OSError, "disk failure"):
                    convert_package(old, old, root / "runtimes")
            self.assertEqual((old / "manifest.json").read_bytes(), before)
            self.assertTrue((old / "lib").is_dir())
            read_bundle(old)

    def test_cli_single_package_in_place_and_standalone_copy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = expand(self.model, root / "model")
            weights = file_digest(old / "state.joblib")
            command = [sys.executable, "-X", "utf8", str(ROOT / "compact_models.py"),
                       "--source", str(old), "--in-place"]
            result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(file_digest(old / "state.joblib"), weights)
            self.assertFalse((old / "lib").exists())
            destination = root / "deployment/model"
            store = root / "deployment/runtimes"
            convert_package(old, destination, store, standalone=True)
            shutil.rmtree(store)
            # The archive inside this package suffices for an isolated move.
            shutil.move(destination, root / "isolated")
            read_bundle(root / "isolated")
            self.assertEqual(file_digest(root / "isolated/state.joblib"), weights)

    def test_existing_other_model_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = expand(self.model, root / "old")
            target = root / "deploy/model"
            convert_package(old, target, root / "deploy/runtimes")
            before = (target / "manifest.json").read_bytes()
            weights = old / "state.joblib"
            weights.write_bytes(weights.read_bytes() + b"different revision")
            manifest = json.loads((old / "manifest.json").read_bytes())
            manifest["state.joblib"] = file_digest(weights)
            (old / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(FileExistsError):
                convert_package(old, target, root / "deploy/runtimes")
            self.assertEqual((target / "manifest.json").read_bytes(), before)

    def test_cli_migrates_history_and_relocated_package_loads_without_checkout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expand(self.model, root / "old/К-1/model")
            expand(self.model, root / "old/К-1/model_history/2024-04")
            command = [sys.executable, "-X", "utf8", str(ROOT / "compact_models.py"),
                       "--source", str(root / "old"), "--output", str(root / "converted")]
            completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            shutil.move(root / "converted", root / "moved")
            shutil.rmtree(root / "old")
            package = root / "moved/К-1/model"
            code = ("import importlib.util; from pathlib import Path; "
                    f"p=Path({str(package)!r}); "
                    "s=importlib.util.spec_from_file_location('portable',p/'model.py'); "
                    "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                    "model=m.load(p); print(len(model.needed()))")
            env = {**os.environ, "PYTHONPATH": "", "BOILER_RUNTIME_DIR": ""}
            isolated = subprocess.run([sys.executable, "-I", "-c", code], cwd=root,
                                      env=env, capture_output=True, text=True)
            self.assertEqual(isolated.returncode, 0, isolated.stdout + isolated.stderr)
            self.assertGreater(int(isolated.stdout.strip()), 0)
            self.assertEqual(len(list((root / "moved/runtimes").glob("*/runtime.zip"))), 1)


if __name__ == "__main__":
    unittest.main()
