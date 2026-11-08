"""Historical frozen exports cannot replace another model's imported modules."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.inference.runner import _runtime


class HistoricalRuntimeIsolationTests(unittest.TestCase):
    def test_historical_package_versions_restore_the_callers_namespace(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            host = ModuleType("monitoring_v3")
            host.VALUE = 99
            with patch.dict(sys.modules, {"monitoring_v3": host}):
                for value in (1, 2):
                    folder = root / str(value)
                    package = folder / "monitoring_v3"
                    package.mkdir(parents=True)
                    (package / "__init__.py").write_text(f"VALUE = {value}\n")
                    (folder / "model.py").write_text(
                        "import sys\nfrom types import SimpleNamespace\n"
                        "def load(folder):\n"
                        "    sys.path.insert(0, folder)\n"
                        "    import monitoring_v3\n"
                        "    return SimpleNamespace(value=monitoring_v3.VALUE)\n"
                    )
                    previous_path = list(sys.path)
                    with _runtime(folder, "incremental") as (model, _):
                        self.assertEqual(model.value, value)
                    self.assertIs(sys.modules["monitoring_v3"], host)
                    self.assertEqual(sys.path, previous_path)

    def test_old_standalone_kernel_filename_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "kernel_models.py").write_text("VALUE = 7\n")
            (root / "boiler_monitoring.py").write_text("VALUE = 11\n")
            (root / "model.py").write_text(
                "import kernel_models, boiler_monitoring\n"
                "def load(folder):\n"
                "    return kernel_models.VALUE + boiler_monitoring.VALUE\n"
            )
            with _runtime(root, "actual") as (model, _):
                self.assertEqual(model, 18)
            self.assertNotIn("kernel_models", sys.modules)
