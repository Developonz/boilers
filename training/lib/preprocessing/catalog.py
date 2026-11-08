"""Source catalog, preparation identity checks and source audit artifacts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import ST_NODATA, STATE_COL, TIME_COL
from .grid import normalize_grid
from .history import healthy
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


def audit_unit(context, cfg, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest.mkdir(parents=True, exist_ok=True)
    c = context
    c["audit"].to_csv(dest / "sensor_audit.csv", index=False, encoding="utf-8-sig")
    c["events"].to_csv(dest / "events_to_review.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(c["regime_spec"]["audit"]).to_csv(
        dest / "motor_current_audit.csv", index=False, encoding="utf-8-sig"
    )
    c["regime"].assign(
        eligible=c["eligible"], healthy=healthy(c, cfg["first_test"], cfg)
    ).to_parquet(dest / "regimes.parquet")
    c["quality"].to_parquet(dest / "quality.parquet")
    sensor = c["frame"][c["targets"]].agg(["count", "nunique", "min", "max"]).T
    sensor["missing_fraction"] = c["frame"][c["targets"]].isna().mean()
    sensor.to_csv(dest / "sensor_statistics.csv", encoding="utf-8-sig")
    step_h = float(pd.Timedelta(cfg["step"]) / pd.Timedelta("1h"))
    audit = dict(
        unit=c["unit"],
        source=c["path"],
        rows=len(c["frame"]),
        raw_rows=c["raw_rows"],
        invalid_timestamps=c["invalid_timestamps"],
        duplicate_timestamps=c["duplicate_timestamps"],
        load=c["load"],
        threshold=c["threshold"],
        threshold_source=c["threshold_source"],
        threshold_history_end=str(c["preparation_reference_end"]),
        load_current_conflicts=int(c["regime"]["evidence_conflict"].sum()),
        modes_hours={
            str(k): float(v * step_h) for k, v in c["regime"]["mode"].value_counts().items()
        },
        work_label_but_stopped=int(
            (c["frame"]["Состояние"].eq("Работа") & c["regime"]["mode"].eq("стоит")).sum()
        ),
        load_unknown=int(c["regime"]["mode"].eq("неизвестно").sum()),
        label_status="repair reasons and correctness require human review",
    )
    (dest / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    from ..reporting.plots import plot_preparation

    fig = plot_preparation(c)
    fig.savefig(dest / "load_and_modes.png", dpi=130)
    plt.close(fig)


class SourceCatalog:
    def __init__(self, config):
        self.config = config
        self.schema = SensorSchema(config["sensor_file"])
        self.tables = TableReader()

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
                if "journal_comparison" in cfg or "detector_policy" in cfg:
                    from ..events.journal import ANOMALY, STATE, anomalies, crop_source, options

                    policy = options(cfg)
                    raw = crop_source(raw, cfg)
                    if any(
                        (
                            r["role"] != "exclude" and str(r["original"]).startswith("Ж_")
                            for r in roles[unit]
                        )
                    ):
                        raise ValueError(
                            "Journal annotations cannot be predictor features or targets"
                        )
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
                comparison_exclusions = []
                preparation_cfg = cfg
                if "journal_comparison" in cfg or "detector_policy" in cfg:
                    if policy["use_journal"]:
                        if STATE not in grid or ANOMALY not in grid:
                            raise ValueError("New dataset requires " + STATE + " and " + ANOMALY)
                        mapped = pd.concat([mapped, grid[[STATE, ANOMALY]]], axis=1)
                        anomalies(mapped)
                    reference = pd.Timestamp(cfg["first_test"])
                    if policy["allow_small_samples"]:
                        load_name = next((c for c, r in channel_roles.items() if r == "load"))
                        observed = mapped.index[
                            mapped[load_name].gt(0) & mapped["Состояние"].eq("Работа")
                        ]
                        if len(observed) and (not (observed < reference).any()):
                            reference = observed[0] + pd.DateOffset(
                                months=policy["minimum_history_months"]
                            )
                            preparation_cfg = {**cfg, "first_test": str(reference)}
                    if policy["drop_empty_initial"]:
                        initial = mapped.loc[mapped.index < reference]
                        comparison_exclusions = [
                            c for c in channel_roles if not initial[c].notna().any()
                        ]
                        if any((channel_roles[c] == "load" for c in comparison_exclusions)):
                            raise ValueError("Load has no observations before first_test")
                        mapped = mapped.drop(columns=comparison_exclusions)
                        channel_roles = {
                            c: r for c, r in channel_roles.items() if c not in comparison_exclusions
                        }
                        declared_units = {
                            c: v for c, v in declared_units.items() if c in channel_roles
                        }
                        aliases = {c: v for c, v in aliases.items() if v in channel_roles}
                        roles[unit] = [
                            dict(r, role="exclude") if r["key"] in comparison_exclusions else r
                            for r in roles[unit]
                        ]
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
                if "journal_comparison" in cfg or "detector_policy" in cfg:
                    c["comparison_exclusions"] = comparison_exclusions
                if stamp != _source_stamp(path) or preparation_signature != _preparation_signature(
                    cfg
                ):
                    raise ValueError(
                        "Источник или правила изменились во время подготовки; повторите аудит"
                    )
                c.update(_source_stamp=stamp, _preparation_signature=preparation_signature)
                contexts[unit] = c
                if output:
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
