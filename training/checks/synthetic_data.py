"""Small deterministic model fixtures shared by current regression checks."""

import numpy as np
import pandas as pd
from lib.config import load


def detector_manifest_fixture(folder, available="2025-06-01"):
    """Structurally complete metadata fixture; dummy weights are never loaded."""
    import hashlib
    import json
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in (
        "model.py",
        "state.joblib",
        "requirements.txt",
        "sensors.csv",
        "scaler.json",
        "lib/__init__.py",
        "lib/inference/runtime.py",
        "lib/artifacts/serialization.py",
        "lib/artifacts/legacy_names.json",
    ):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}" if name.endswith(".json") else "", encoding="utf-8")
    (folder / "config.json").write_text(
        json.dumps(dict(available_at=available, checkpoint_fingerprint="token"))
    )
    manifest = {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def settings(**overrides):
    return load(
        overrides=dict(
            min_train_rows=100,
            min_sensor_rows=20,
            calibration_rows=24,
            validate_rows=24,
            memory_rows=80,
            replay_rows=30,
            update_rows=200,
            cb_initial_trees=8,
            cb_update_trees=3,
            cb_max_trees=40,
            cb_depth=2,
            neighbors=10,
            startup_hours=2,
            threads=1,
            **overrides,
        )
    )


def sample(n=400):
    rng = np.random.default_rng(21)
    ix = pd.date_range("2024-01-01", periods=n, freq="h")
    f = pd.DataFrame(
        dict(load=rng.uniform(50, 150, n), state=np.where(np.arange(n) % 17 < 10, "on", "off")),
        index=ix,
    )
    y = pd.DataFrame(
        dict(
            temperature=0.3 * f.load + rng.normal(0, 0.2, n),
            pressure=0.02 * f.load + rng.normal(0, 0.02, n),
        ),
        index=ix,
    )
    return (f, y)
