"""Build portable model archives directly from a source snapshot."""

import hashlib

from ..paths import PACKAGE_ROOT
from .bundles import VerifiedBundle, file_digest


def runtime_sources(*, lifetime=False):
    """One immutable source snapshot, without notebooks, training runners or reports."""
    sources = {}
    for path in PACKAGE_ROOT.rglob("*"):
        relative = path.relative_to(PACKAGE_ROOT)
        if path.suffix not in {".py", ".json"} or relative.parts[0] in {
            "training",
            "reporting",
            "research",
        }:
            continue
        if relative.parts[0] == "risk":
            allowed = (
                {"__init__.py", "features.py", "options.py", "portable.py"}
                if lifetime
                else {
                    "__init__.py",
                    "residual_features.py",
                    "residual_dataset.py",
                    "residual_training.py",
                }
            )
            if len(relative.parts) == 2 and path.name not in allowed:
                continue
            if len(relative.parts) > 2 and not (
                lifetime
                and relative.parts[1] == "lifetime"
                and path.name
                in {
                    "__init__.py",
                    "models.py",
                    "dataset.py",
                    "portable.py",
                    "regressor.py",
                }
            ):
                continue
        if relative.parts[0] == "inference" and path.name not in {
            "__init__.py",
            "runtime.py",
        }:
            continue
        if relative.parts[0] == "artifacts" and path.name not in {
            "__init__.py",
            "serialization.py",
            "legacy_names.json",
            "bundles.py",
        }:
            continue
        sources["lib/" + relative.as_posix()] = path.read_bytes()
    return sources


def finalize_runtime(folder, sources):
    """Hash physical payloads and virtual members together before publication."""
    manifest = {
        str(p.relative_to(folder)).replace("\\", "/"): file_digest(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
        and p.name != "manifest.json"
        and "__pycache__" not in p.relative_to(folder).parts
    }
    manifest.update(
        {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()}
    )
    sources = {**sources, "config.json": (folder / "config.json").read_bytes()}
    # compact_export supplies the final shared loader and verifies the staged bundle.
    bundle = VerifiedBundle(folder, manifest, sources, None)
    from .shared_runtime import compact_export

    compact_export(folder, bundle=bundle, virtual=True)
