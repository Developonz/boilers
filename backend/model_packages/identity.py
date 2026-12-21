"""Identify inference artifacts by content independently of their installation path."""

from pathlib import Path

from storage.keys import digest
from telemetry.access import FileDigests

_files = FileDigests(256)


def artifact_identity(folder):
    """Hash changed artifact files only. Runtime bytecode is never a model version."""
    folder = Path(folder)
    manifest = folder / "manifest.json"
    names = (
        [manifest, folder / "config.json"]
        if manifest.exists()
        else [
            p
            for p in folder.iterdir()
            if p.suffix in (".json", ".joblib", ".cbm", ".pkl", ".py", ".npz")
        ]
    )
    return digest([(path.name, _files.read(path)) for path in sorted(names) if path.is_file()])
