"""Load the exact frozen runtime referenced by this package."""
from pathlib import Path
import importlib.util
import json

def load(folder=None):
    root = Path(folder or Path(__file__).parent).resolve()
    spec = importlib.util.spec_from_file_location("_boiler_bundle_bootstrap", root / "bundle_loader.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bundle = module.read_bundle(root, set(['config.json', 'lib/inference/runtime.py', 'state.joblib']), capture=True)
    config = json.loads(bundle.resources["config.json"])
    required = module.detector_files(config, bundle.manifest) if True else set(config.get("runtime_files", []))
    if not required.issubset(bundle.manifest):
        raise ValueError("Incomplete portable runtime")
    return module.load_runtime(bundle, 'lib', '.inference.runtime')
