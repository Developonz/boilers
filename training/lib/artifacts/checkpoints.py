"""Compatibility of learned state, separate from incidental implementation changes."""

import base64
import hashlib
import importlib.metadata
import json
import shutil
import uuid
import zlib
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ..config import DEFAULTS
from ..models.registry import ModelFactory
from ..paths import PACKAGE_ROOT

STATE_CONTRACT = 4
LIBRARIES = ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "joblib")


def semantic_config(cfg, model_only=False, method=None):
    result = {**DEFAULTS, **cfg}
    result.pop("aakr_experiments", None)
    result["aakr_policy"] = {
        k: v
        for k, v in result["aakr_policy"].items()
        if k not in ("spread_modes", "memory_selections")
    }
    for flag in ("operating_counts","stable_context"):
        if not result["aakr_policy"].get(flag):
            result["aakr_policy"].pop(flag,None)
    if result["aakr_policy"].get("memory_selection", "diverse") == "diverse":
        result["aakr_policy"] = {
            k: v
            for k, v in result["aakr_policy"].items()
            if k
            not in (
                "memory_selection",
                "memory_block_hours",
                "memory_coverage_fraction",
                "memory_min_per_regime",
                "memory_coverage_cap",
                "memory_seed",
            )
        }
    if "condition_monitor" not in cfg or not cfg["condition_monitor"].get("enabled", False):
        result.pop("condition_monitor", None)
    if "aakr_policy" not in cfg:
        result["aakr_policy"] = {**DEFAULTS["aakr_policy"], "enabled": False}
    if not result["aakr_policy"].get("enabled", False):
        result.pop("aakr_policy")
    elif result["aakr_policy"].get("spread_mode", "statistical") == "statistical":
        # These defaults do not change the historical constant-scale algorithm.
        result["aakr_policy"] = {
            k: v
            for k, v in result["aakr_policy"].items()
            if k not in ("spread_mode", "spread_min_effective", "spread_floor_fraction")
        }
    if method is not None and ModelFactory.kernel_family(method) != "AAKR":
        result.pop("aakr_policy", None)
    result = {
        k: v
        for k, v in result.items()
        if k
        not in (
            "output",
            "models",
            "feature_sets",
            "horizons",
            "scenarios",
            "groups",
            "data_root",
            "data_paths",
            "sensor_file",
            "sensor_rules",
        )
    }
    if result.get("related_policy") == DEFAULTS["related_policy"]:
        result.pop("related_policy", None)
    if model_only:
        result.pop("threshold_policy", None)
    return result


def _data_chunks(contexts, cutoff, cfg, spec):
    for library in LIBRARIES:
        yield (library + importlib.metadata.version(library)).encode()
    yield Path(cfg["sensor_rules"]).read_bytes()
    for unit in spec["sources"]:
        context = contexts[unit]
        past = context["frame"].loc[lambda d: d.index < cutoff]
        yield unit.encode()
        if cfg.get("zone_policy"):
            if cfg["zone_policy"].get("rule_screen"):
                excluded = context["rule_rejected"].reindex(past.index)
                yield pd.util.hash_pandas_object(excluded, index=True).to_numpy().tobytes()
            labels = context["zones"].reindex(past.index)
            yield json.dumps(list(labels.columns)).encode()
            yield pd.util.hash_pandas_object(labels, index=True).to_numpy().tobytes()
        yield pd.util.hash_pandas_object(past, index=True).to_numpy().tobytes()
        for key in ("roles", "aliases", "declared_units"):
            yield json.dumps(context[key], sort_keys=True).encode()


def signatures(contexts, cutoff, cfg, spec):
    """Hash data once, producing implementation and stable state signatures."""
    if spec.get("aakr_policy"):
        from ..config.detectors import experiment_config

        cfg = experiment_config(cfg, spec)
    implementation = hashlib.sha256(
        json.dumps(dict(cfg=cfg, spec=spec), sort_keys=True, ensure_ascii=False).encode()
    )
    for source in sorted(PACKAGE_ROOT.rglob("*.py")):
        implementation.update(source.read_bytes())
    semantic = semantic_config(cfg, model_only=True)
    if ModelFactory.kernel_family(spec["method"]) != "AAKR":
        semantic.pop("aakr_policy", None)
    state_description = dict(contract=STATE_CONTRACT, cfg=semantic, spec=spec)
    if cfg.get("condition_monitor", {}).get("enabled") and ModelFactory.kernel_family(spec["method"]) == "AAKR":
        state_description["condition_monitor_contract"] = "shared_dictionary_v2"
    if ModelFactory.classical_kernel(spec["method"], spec["variant"]):
        state_description["kernel_related_contract"] = "classical_all_pinv_complete_v2"
    if ModelFactory.kernel_family(spec["method"]) == "AAKR" and spec["variant"] == "conditions":
        state_description["aakr_conditions_contract"] = "conditions_only_v1"
    if ModelFactory.kernel_family(spec["method"]) == "AAKR" and cfg.get("aakr_policy", {}).get(
        "enabled"
    ):
        state_description["aakr_contract"] = (
            "seasonal_memory_temporal_bandwidth_physical_distance_v5"
        )
    if spec["variant"] == "related" and spec["method"] in (
        "CatBoostCorrection",
        "AAKR+CatBoostCorrection",
        "MSET+CatBoostCorrection",
    ):
        state_description["correction_related_contract"] = "self_free_temporal_chains_v1"
    if spec["method"] in ("AAKR+CatBoostCorrection", "MSET+CatBoostCorrection"):
        state_description["correction_base_contract"] = "conditional_kernel_local_mset_v1"
    state = hashlib.sha256(
        json.dumps(state_description, sort_keys=True, ensure_ascii=False).encode()
    )
    for chunk in _data_chunks(contexts, cutoff, cfg, spec):
        implementation.update(chunk)
        state.update(chunk)
    return (implementation.hexdigest(), state.hexdigest())


@lru_cache(maxsize=1)
def _legacy_code():
    from ..paths import package_bytes

    try:
        content = package_bytes("artifacts/cache_compatibility.json")
    except FileNotFoundError:
        return ()
    registry = json.loads(content)
    if registry["contract"] != STATE_CONTRACT:
        return ()
    result = []
    seen = set()
    for item in registry["versions"]:
        code = zlib.decompress(base64.b64decode(item["code_zlib_base64"]))
        if hashlib.sha256(code).hexdigest() != item["code_sha256"]:
            raise ValueError("Damaged cache compatibility registry")
        lf = code.replace(b"\r\n", b"\n")
        for variant in (code, lf, lf.replace(b"\n", b"\r\n")):
            key = hashlib.sha256(variant).digest()
            if key not in seen:
                result.append((item["id"], variant))
                seen.add(key)
    return tuple(result)


def legacy_compatible(saved, contexts, cutoff, cfg, spec):
    if (cfg.get("condition_monitor", {}).get("enabled")
            and ModelFactory.kernel_family(spec["method"]) == "AAKR"
            and getattr(saved["state"].get("condition_monitor"), "contract", None) != 2):
        return False
    if (
        ModelFactory.kernel_family(spec["method"]) == "AAKR"
        and cfg.get("aakr_policy", {}).get("enabled", False)
        and getattr(saved["state"]["model"], "aakr_distance_contract", None) != 5
    ):
        return False
    if (
        ModelFactory.kernel_family(spec["method"]) == "AAKR"
        and spec["variant"] == "conditions"
        and getattr(saved["state"]["model"], "sensor_input_mode", None) != "conditions_only"
    ):
        return False
    old_cfg = getattr(saved["state"]["model"], "cfg", None)
    if old_cfg is None:
        return False
    old_semantic, new_semantic = (
        semantic_config(old_cfg, model_only=True),
        semantic_config(cfg, model_only=True),
    )
    if ModelFactory.kernel_family(spec["method"]) != "AAKR":
        old_semantic.pop("aakr_policy", None)
        new_semantic.pop("aakr_policy", None)
    if old_semantic != new_semantic:
        return False
    description = json.dumps(
        dict(cfg=old_cfg, spec=spec), sort_keys=True, ensure_ascii=False
    ).encode()
    candidates = []
    for name, code in _legacy_code():
        digest = hashlib.sha256(description)
        digest.update(code)
        candidates.append(digest)
    if not candidates:
        return False
    for chunk in _data_chunks(contexts, cutoff, cfg, spec):
        for digest in candidates:
            digest.update(chunk)
    return any((digest.hexdigest() == saved.get("fingerprint") for digest in candidates))


def checkpoint_compatible(saved, token, state_token, contexts, cutoff, cfg, spec):
    if saved.get("compatibility") is not None:
        return saved["compatibility"] == state_token
    return saved.get("fingerprint") == token or legacy_compatible(
        saved, contexts, cutoff, cfg, spec
    )


def backup_checkpoint(path):
    """Copy before replacing; preserve the old model on any failed recomputation."""
    path = Path(path).resolve()
    parent = path.parent
    folder = parent / "previous_versions"
    if folder.is_symlink() or folder.resolve().parent != parent:
        raise ValueError("Checkpoint backup must stay inside its checkpoint directory")
    folder.mkdir(exist_ok=True)
    backup = folder / (path.stem + "-" + uuid.uuid4().hex + ".joblib")
    shutil.copy2(path, backup)
    return backup


def fingerprint(contexts, cutoff, cfg, spec):
    return signatures(contexts, cutoff, cfg, spec)[0]
