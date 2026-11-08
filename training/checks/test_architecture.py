"""Public extension points and compatibility of previously serialized model names."""

import ast
import importlib
import io
import pickle
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.models.aakr import AAKRModel
from lib.models.base import NormalModel
from lib.models.registry import ModelFactory


class ArchitectureTests(unittest.TestCase):
    def test_internal_imports_resolve_without_compatibility_files(self):
        library = ROOT / "lib"
        for path in library.rglob("*.py"):
            package = ["lib", *path.relative_to(library).parts[:-1]]
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(node, ast.ImportFrom) or not node.level:
                    continue
                parts = package[: len(package) - node.level + 1]
                parts += node.module.split(".") if node.module else []
                module = importlib.import_module(".".join(parts))
                for alias in node.names:
                    if not hasattr(module, alias.name):
                        with self.subTest(file=path, line=node.lineno, name=alias.name):
                            importlib.import_module(".".join(parts + [alias.name]))

    def test_export_cannot_recursively_copy_its_own_sources(self):
        from uuid import uuid4

        from lib.inference.runtime import export
        from lib.paths import PACKAGE_ROOT

        target = PACKAGE_ROOT / ("invalid_export_" + uuid4().hex)
        with self.assertRaisesRegex(ValueError, "вне папки исходников"):
            export({}, {}, {}, {}, target)
        self.assertFalse(target.exists())

    def test_historical_pickle_loads_without_import_aliases_or_refitting(self):
        from lib.artifacts.serialization import load_artifact

        state = {"method": "AAKR", "cfg": {"threads": 1}, "updates": 7}
        payload = (
            b"\x80\x04cmonitoring_v3.models\nNormalModel\n)\x81"
            + pickle.dumps(state, protocol=4)[2:-1]
            + b"b."
        )
        with patch.object(NormalModel, "fit_initial", side_effect=AssertionError("refit")):
            restored = load_artifact(io.BytesIO(payload))
        self.assertIs(type(restored), AAKRModel)
        self.assertEqual(restored.updates, 7)
        self.assertNotIn("monitoring_v3.models", sys.modules)
        self.assertFalse((ROOT / "lib/monitoring_v3").exists())

    def test_array_artifacts_support_compression_and_memory_mapping(self):
        import tempfile

        import joblib
        import numpy as np
        from lib.artifacts.serialization import load_artifact

        with tempfile.TemporaryDirectory() as temp:
            for compress in (0, 3):
                path = Path(temp) / (str(compress) + ".joblib")
                source = {"x": np.arange(20).reshape(4, 5)}
                joblib.dump(source, path, compress=compress)
                np.testing.assert_array_equal(load_artifact(path)["x"], source["x"])
                if compress == 0:
                    mapped = load_artifact(path, mmap_mode="r")["x"]
                    self.assertIsInstance(mapped, np.memmap)
                    np.testing.assert_array_equal(mapped, source["x"])
                    mapped._mmap.close()

    def test_old_normal_model_state_migrates_without_refitting(self):
        state = {"method": "AAKR", "cfg": {"threads": 1}, "updates": 7, "targets": ["sensor"]}
        restored = object.__new__(NormalModel)
        restored.__setstate__(state)
        self.assertIs(type(restored), AAKRModel)
        self.assertEqual(restored.updates, 7)
        self.assertEqual(restored.targets, ["sensor"])

    def test_new_predictor_can_be_registered_without_changing_scheduler(self):
        general, related = object(), object()
        with patch.dict(ModelFactory._extensions, clear=True):
            ModelFactory.register("custom", lambda spec, cfg: general)
            ModelFactory.register("custom", lambda spec, cfg: related, variant="related")
            self.assertIs(
                ModelFactory.create({"method": "custom", "variant": "conditions"}, {}), general
            )
            self.assertIs(
                ModelFactory.create({"method": "custom", "variant": "related"}, {}), related
            )
            with self.assertRaises(ValueError):
                ModelFactory.register("custom", lambda spec, cfg: None)

    def test_registered_model_runs_through_config_scheduler_and_portable_export(self):
        import tempfile
        from contextlib import redirect_stdout

        import pandas as pd
        from lib.config import load
        from lib.inference.loader import load_detector
        from lib.training.pipeline import run
        from lib.training.specifications import experiments
        from test_runtime_performance import fixture

        with (
            tempfile.TemporaryDirectory() as temp,
            redirect_stdout(io.StringIO()),
            patch.dict(ModelFactory._extensions, clear=True),
        ):
            ModelFactory.register("custom", lambda spec, cfg: AAKRModel(cfg), variant="conditions")
            cfg = load(
                overrides={
                    **fixture(temp),
                    "models": ["custom"],
                    "feature_sets": ["conditions", "related", "forecast"],
                }
            )
            self.assertEqual({s["variant"] for s in experiments(cfg)}, {"conditions"})
            result = run(cfg, train_classifiers=False)
            self.assertTrue(
                result["status"].status.eq("complete").all(), result["status"].to_string()
            )
            models = pd.read_csv(Path(cfg["output"]) / "models.csv")
            self.assertEqual(set(models.method), {"custom"})
            self.assertEqual(load_detector(models.iloc[0].model_dir).spec["method"], "custom")

    def test_correction_links_can_be_selected_directly_and_invalid_combinations_rejected(self):
        from lib.config import load
        from lib.training.specifications import experiments

        cfg = load(
            overrides={
                "models": ["MSET+CatBoostCorrection"],
                "scenarios": ["local"],
                "feature_sets": ["conditions", "related"],
            }
        )
        self.assertEqual({s["method"] for s in experiments(cfg)}, {"MSET+CatBoostCorrection"})
        with self.assertRaisesRegex(ValueError, "Unsupported model/input"):
            ModelFactory.create({"method": "HistGradientBoosting", "variant": "related"}, {})
        with self.assertRaisesRegex(ValueError, "safe"):
            ModelFactory.register("../bad", lambda spec, cfg: None)

    def test_builtin_experiment_matrix_remains_85_cases(self):
        from lib.config import load
        from lib.training.specifications import experiments

        cfg = load(
            overrides={
                "groups": {"test": ["К-1", "К-2"]},
                "scenarios": ["local", "pooled", "transfer"],
                "models": [
                    "analogs",
                    "AAKR",
                    "MSET",
                    "CatBoost",
                    "HistGradientBoosting",
                    "CatBoostMulti",
                    "CatBoostCorrection",
                ],
                "feature_sets": ["conditions", "related", "forecast"],
                "horizons": [1, 6],
            }
        )
        specs = list(experiments(cfg))
        self.assertEqual(len(specs), 85)
        self.assertEqual(sum(len(s["recipients"]) for s in specs), 102)
        expected = {
            ("analogs", "conditions", 0): "AnalogsModel",
            ("AAKR", "conditions", 0): "AAKRModel",
            ("AAKR", "related", 0): "RelatedKernelModel",
            ("MSET", "conditions", 0): "MSETModel",
            ("MSET", "related", 0): "RelatedKernelModel",
            ("CatBoost", "conditions", 0): "CatBoostModel",
            ("CatBoost", "related", 0): "RelatedModel",
            ("CatBoost", "forecast", 1): "CatBoostModel",
            ("CatBoost", "forecast", 6): "CatBoostModel",
            ("HistGradientBoosting", "conditions", 0): "HistogramModel",
            ("CatBoostMulti", "conditions", 0): "MultiTargetModel",
            **{
                (m, v, 0): "AnalogCorrection" if v == "conditions" else "RelatedCorrectionModel"
                for m in (
                    "CatBoostCorrection",
                    "AAKR+CatBoostCorrection",
                    "MSET+CatBoostCorrection",
                )
                for v in ("conditions", "related")
            },
        }
        self.assertEqual({(s["method"], s["variant"], s["horizon"]) for s in specs}, set(expected))
        for spec in specs:
            with self.subTest(spec=spec):
                self.assertEqual(
                    type(ModelFactory.create(spec, cfg)).__name__,
                    expected[spec["method"], spec["variant"], spec["horizon"]],
                )


if __name__ == "__main__":
    unittest.main()
