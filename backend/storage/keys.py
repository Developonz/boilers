"""Content keys shared by persistent calculations and disposable UI snapshots."""

import hashlib
import json


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")
        ).encode()
    ).hexdigest()


def lock_number(value):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big", signed=True)
