"""Load verified, immutable sources from this export."""
from pathlib import Path
import importlib.util
import json


def load(folder=None):
    root = Path(folder or Path(__file__).parent).resolve()
    spec = importlib.util.spec_from_file_location(
        "_boiler_export_bundle", root / "lib/artifacts/bundles.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bundle = module.read_bundle(root, {"model.py", "state.joblib", "config.json"}, capture=True)
    config = json.loads(bundle.resources["config.json"])
    required = module.detector_files(config, bundle.manifest)
    if not required.issubset(bundle.manifest):
        raise ValueError("Incomplete detector runtime")
    return module.load_runtime(bundle, "lib", ".inference.runtime")
