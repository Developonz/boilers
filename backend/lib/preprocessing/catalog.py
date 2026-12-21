"""Source catalog, preparation identity checks and source audit artifacts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import ST_NODATA, STATE_COL, TIME_COL
from .contracts import validate_prepared_unit
from .grid import normalize_grid
from .policy import SourcePreparationPolicy
from .rules import read_rules
from .schema import SensorSchema
from .tables import TableReader
from .unit import UnitPreprocessor

PREPARATION_KEYS = (
    "groups",
    "step",
    "run_thresholds",
    "threshold_fraction",
    "startup_hours",
    "load_hold_hours",
    "regime_policy",
    "first_test",
    "history_policy",
    "min_sensor_rows",
    "event_overrides",
    "admission_delay_days",
    "post_repair_hours",
    "minimum_coverage",
)


def _source_stamp(path):
    path = Path(path).resolve()
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def _preparation_signature(cfg):
    digest = hashlib.sha256(
        json.dumps({k: cfg[k] for k in PREPARATION_KEYS}, sort_keys=True, default=str).encode()
    )
    if "journal_comparison" in cfg:
        digest.update(json.dumps(cfg["journal_comparison"], sort_keys=True, default=str).encode())
    if "detector_policy" in cfg:
        digest.update(json.dumps(cfg["detector_policy"], sort_keys=True, default=str).encode())
    for key in ("sensor_file", "sensor_rules"):
        path = Path(cfg[key]).resolve()
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def prepared_sources_valid(contexts, cfg):
    """Reuse audited matrices only while their source files and preparation agree."""
    if not isinstance(contexts, dict):
        return False
    units = {u for members in cfg["groups"].values() for u in members}
    if set(contexts) != units:
        return False
    required = {
        "frame",
        "cleaned",
        "roles",
        "regime",
        "features",
        "quality",
        "input_quality",
        "changes",
        "events",
        "eligible",
        "regime_spec",
        "preparation_rules",
        "load",
        "targets",
        "unit",
        "path",
        "declared_units",
        "aliases",
        "threshold",
        "threshold_source",
        "preparation_reference_end",
        "original_roles",
    }
    try:
        signature = _preparation_signature(cfg)
        for unit, context in contexts.items():
            validate_prepared_unit(context, require_source=True)
            if not required.issubset(context):
                return False
            if context["unit"] != unit:
                return False
            path = cfg["data_paths"].get(unit) or Path(cfg["data_root"]) / unit / "hourly.parquet"
            if (
                context.get("_source_stamp") != _source_stamp(path)
                or context.get("_preparation_signature") != signature
            ):
                return False
            if not context["features"].index.equals(context["frame"].index):
                return False
    except (OSError, ValueError, KeyError, AttributeError):
        return False
    return True


class SourceCatalog:
    def __init__(self, config):
        self.config = config
        self.schema = SensorSchema(config["sensor_file"])
        self.tables = TableReader()
        self.policy = SourcePreparationPolicy(config)

    def load(self, output=None, strict=True):
        cfg = self.config
        rules = read_rules(cfg["sensor_rules"])
        preparation_signature = _preparation_signature(cfg)
        units = list(dict.fromkeys((u for group in cfg["groups"].values() for u in group)))
        roles = {u: self.schema.read(u) for u in units}
        if any(
            (
                r["role"] != "exclude"
                and str(r["original"]).strip().casefold() in ("состояние", "_тип")
                for rows in roles.values()
                for r in rows
            )
        ):
            raise ValueError("Repair metadata cannot be assigned a predictor/target role")
        if any(
            r["role"] != "exclude" and str(r["original"]).strip().casefold().startswith("event_")
            for rows in roles.values() for r in rows
        ):
            raise ValueError("Event journal annotations cannot be predictor features or targets")
        for members in cfg["groups"].values():
            aligned, _ = self.schema.align_load_roles({u: roles[u] for u in members})
            roles.update(aligned)
        contexts, issues = ({}, [])
        for unit in units:
            path = Path(
                cfg["data_paths"].get(unit) or Path(cfg["data_root"]) / unit / "hourly.parquet"
            )
            if not path.is_file():
                issues.append(dict(unit=unit, problem="missing_source", path=str(path.resolve())))
                continue
            try:
                stamp = _source_stamp(path)
                raw = self.tables.read(str(path))
                if TIME_COL not in raw:
                    raise ValueError(f"Missing {TIME_COL}")
                raw = self.policy.crop(raw, roles[unit])
                numeric_original = set(
                    (
                        r["original"]
                        for r in roles[unit]
                        if r["role"] in ("target", "condition", "load")
                    )
                )
                state_original = [r["original"] for r in roles[unit] if r["role"] == "state"]
                grid, source_audit = normalize_grid(
                    raw, cfg["step"], numeric_original, state_original
                )
                if STATE_COL not in grid:
                    grid[STATE_COL] = ST_NODATA
                mapped, channel_roles, declared_units, aliases, audit = self.schema.map_frame(
                    grid, roles[unit], unit
                )
                additions = {}
                for r in roles[unit]:
                    if r["role"] != "exclude" and r["key"] not in channel_roles:
                        additions[r["key"]] = pd.Series(np.nan, index=mapped.index)
                        channel_roles[r["key"]] = r["role"]
                        declared_units[r["key"]] = r["units"]
                if additions:
                    mapped = pd.concat(
                        [mapped, pd.DataFrame(additions, index=mapped.index)], axis=1
                    )
                selection = self.policy.apply(
                    mapped, grid, channel_roles, declared_units, aliases, roles[unit]
                )
                mapped, channel_roles = selection.frame, selection.roles
                declared_units, aliases = selection.units, selection.aliases
                roles[unit] = selection.source_roles
                comparison_exclusions = selection.exclusions
                preparation_cfg = selection.preparation_config
                load_cols = [c for c, r in channel_roles.items() if r == "load"]
                if len(load_cols) != 1:
                    raise ValueError("Load channel missing or ambiguous")
                c = UnitPreprocessor(preparation_cfg, rules).prepare(mapped, channel_roles, unit)
                c.update(
                    path=str(path.resolve()),
                    audit=pd.DataFrame(audit),
                    declared_units=declared_units,
                    aliases=aliases,
                    **source_audit,
                    original_roles=roles[unit],
                )
                load_row = next(row for row in roles[unit] if row["role"] == "load")
                if load_row.get("sources"):
                    from .schema import canonical_name

                    source_rows = [next(row for row in roles[unit]
                                        if row["original"] == original)
                                   for original in load_row["sources"]]
                    component_keys = [canonical_name(row["key"], unit) for row in source_rows]
                    inverse = {key: original for original, key in aliases.items()}
                    c["load_definition"] = dict(column=c["load"], sources=component_keys,
                                                raw_sources=[inverse[key] for key in component_keys])
                if self.policy.enabled:
                    c["comparison_exclusions"] = comparison_exclusions
                if stamp != _source_stamp(path) or preparation_signature != _preparation_signature(
                    cfg
                ):
                    raise ValueError(
                        "Источник или правила изменились во время подготовки; повторите аудит"
                    )
                c.update(_source_stamp=stamp, _preparation_signature=preparation_signature)
                contexts[unit] = validate_prepared_unit(c, require_source=True)
                if output:
                    from ..reporting.source_audit import audit_unit

                    audit_unit(c, cfg, Path(output) / unit)
            except (ValueError, KeyError) as exc:
                issues.append(dict(unit=unit, problem=str(exc), path=str(path.resolve())))
        if output:
            dest = Path(output)
            dest.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(issues, columns=["unit", "problem", "path"]).to_csv(
                dest / "source_issues.csv", index=False, encoding="utf-8-sig"
            )
        if strict and issues:
            raise ValueError("Source audit failed: " + json.dumps(issues, ensure_ascii=False))
        return (contexts, issues)


def load_sources(cfg, output=None, strict=True):
    return SourceCatalog(cfg).load(output, strict)
