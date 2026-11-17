"""Common resumable checkpoint IO; task-specific compatibility stays with each trainer."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .serialization import load_artifact
from .storage import atomic_dump


def semantic_code(source, names=None):
    """Stable algorithm syntax across Python versions, whitespace and docstrings."""
    import ast
    import json

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
    roots = (
        [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        if names
        else [tree]
    )

    def plain(value):
        if isinstance(value, ast.AST):
            return {
                "node": type(value).__name__,
                "fields": {
                    key: plain(item)
                    for key, item in ast.iter_fields(value)
                    if item is not None and item != []
                },
            }
        if isinstance(value, list):
            return [plain(item) for item in value]
        if isinstance(value, bytes):
            return {"bytes": value.hex()}
        return value

    return json.dumps(
        [plain(node) for node in roots],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    ).encode()


@dataclass(frozen=True)
class CacheIdentity:
    fingerprint: str
    compatible: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheRead:
    package: dict | None
    status: str
    reason: str = ""
    migrated: bool = False


class TrainingCache:
    def __init__(self, path):
        self.path = Path(path)
        from ..paths import PACKAGE_ROOT

        if self.path.resolve().is_relative_to(PACKAGE_ROOT.resolve()):
            raise ValueError("Checkpoint модели должен находиться вне папки исходников lib")

    def read(
        self, *, enabled=True, required=(), identity: CacheIdentity | None = None
    ) -> CacheRead:
        if not enabled:
            return CacheRead(None, "disabled")
        if not self.path.exists():
            return CacheRead(None, "missing")
        try:
            package = load_artifact(self.path)
        except Exception as exc:
            return CacheRead(None, "unreadable", type(exc).__name__ + ": " + str(exc))
        if not isinstance(package, dict):
            return CacheRead(None, "incomplete", "checkpoint is not a dictionary")
        if "fingerprint" in package and not isinstance(package["fingerprint"], str):
            return CacheRead(None, "incomplete", "training fingerprint must be a string")
        missing = {name for name in required if name not in package or package[name] is None}
        if missing:
            return CacheRead(None, "incomplete", "missing fields: " + ", ".join(sorted(missing)))
        migrated = False
        if identity is not None:
            found = package.get("fingerprint")
            if found != identity.fingerprint:
                if found not in identity.compatible:
                    return CacheRead(None, "incompatible", "training fingerprint differs")
                migrated = True
        return CacheRead(package, "loaded", migrated=migrated)

    def save(self, package):
        atomic_dump(package, self.path)


@lru_cache(maxsize=1)
def legacy_lifetime_sources(algorithm_digest):
    """Known pre-refactor source bytes are used only as hash suffixes, never executed."""
    import base64
    import hashlib
    import json
    import zlib

    from ..paths import package_bytes

    archive = json.loads(package_bytes("artifacts/cache_compatibility.json"))
    result = []
    for row in archive.get("lifetime_fingerprints", []):
        if row.get("compatible_algorithm") != algorithm_digest:
            continue
        source = zlib.decompress(base64.b64decode(row["sources"]))
        if hashlib.sha256(source).hexdigest() != row["sha256"]:
            raise ValueError("Damaged lifetime compatibility registry")
        result.append(source)
    return tuple(result)
