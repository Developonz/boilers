"""Filesystem locations independent of module layout."""

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent


def package_bytes(relative):
    """Read a resource from an immutable export or the training checkout."""
    root = sys.modules[__package__.split(".")[0]]
    frozen = getattr(root, "__bundle_resources__", None)
    if frozen is not None:
        try:
            return frozen[relative]
        except KeyError:
            raise FileNotFoundError("Resource absent from frozen runtime: " + relative) from None
    return (PACKAGE_ROOT / relative).read_bytes()
