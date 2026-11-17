"""Cache for sensor-window risk classification."""

import gc
import hashlib
import json
from pathlib import Path
from typing import cast

import pandas as pd

from ..performance import PerformanceRecorder
from ..preprocessing.contracts import UnitContext, validate_unit_context
from .features import direct_features
from .storage import _experiment_json


def trim_direct_contexts(contexts) -> dict[str, UnitContext]:
    """Free large legacy regression-only matrices after the source audit is saved."""
    for c in contexts.values():
        for field in ("features", "quality", "input_quality", "changes"):
            c.pop(field, None)
        validate_unit_context(c)
    gc.collect()
    return cast(dict[str, UnitContext], contexts)


def prepare_direct_cache(contexts, cfg, options, root, progress=print):
    """One float32 matrix per boiler, eligible hours only; never a fleet-wide union."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    entries = {}
    summaries = []
    feature_keys = (
        "window_hours",
        "lags_hours",
        "trends_hours",
        "delta_hours",
        "switch_hours",
        "include_since_start",
        "include_startup",
        "minimum_numeric_coverage",
    )
    profiler = PerformanceRecorder(root)
    with profiler.measure("Подготовка окон датчиков", "preparation"):
        for unit, c in contexts.items():
            signature = hashlib.sha256(
                json.dumps(
                    dict(
                        contract=4,
                        options={k: options[k] for k in feature_keys},
                        step=cfg["step"],
                        roles=c["roles"],
                        units=c.get("declared_units", {}),
                        reference=str(c.get("preparation_reference_end")),
                        threshold_source=c.get("threshold_source"),
                        evidence=c.get("regime_spec", {}),
                    ),
                    sort_keys=True,
                    default=str,
                ).encode()
            )
            for frame in (
                c["cleaned"][
                    [s for s, r in c["roles"].items() if r in ("load", "condition", "target")]
                ],
                c["frame"][[s for s, r in c["roles"].items() if r == "state"]],
                c["regime"][["mode", "since_start_hours"]],
            ):
                signature.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
            folder = root / unit / signature.hexdigest()[:24]
            folder.mkdir(parents=True, exist_ok=True)
            marker = folder / "complete.json"
            required = [
                "features.parquet",
                "metadata.parquet",
                "schema.csv",
                "profile.csv",
                "preview.parquet",
                "tail.parquet",
            ]
            if marker.exists() and all(((folder / name).exists() for name in required)):
                row = json.loads(marker.read_text(encoding="utf-8"))
                progress(unit + ": признаки восстановлены из кеша")
            else:
                progress(unit + ": подготовка признаков только пригодных часов")
                x, meta, schema = direct_features(c, cfg, options, eligible_only=True)
                profile = schema.merge(
                    pd.DataFrame(
                        dict(
                            feature=x.columns,
                            dtype=x.dtypes.astype(str).to_numpy(),
                            missing_fraction=x.isna().mean().to_numpy(),
                            unique_values=x.nunique(dropna=True).to_numpy(),
                        )
                    ),
                    on="feature",
                )
                x.to_parquet(folder / "features.parquet")
                meta.to_parquet(folder / "metadata.parquet")
                schema.to_csv(folder / "schema.csv", index=False, encoding="utf-8-sig")
                profile.to_csv(folder / "profile.csv", index=False, encoding="utf-8-sig")
                x.head(5).to_parquet(folder / "preview.parquet")
                x.tail(1).to_parquet(folder / "tail.parquet")
                row = dict(
                    unit=unit,
                    source_rows=len(meta),
                    eligible_rows=len(x),
                    features=len(x.columns),
                    numeric_sensors=sum(
                        (r in ("target", "condition", "load") for r in c["roles"].values())
                    ),
                    categorical_sensors=sum((r == "state" for r in c["roles"].values())),
                    matrix_mb=float(x.memory_usage(deep=True).sum() / 1024**2),
                    folder=str(folder.resolve()),
                )
                _experiment_json(marker, row)
                del x, meta, schema, profile
                gc.collect()
            entries[unit] = {**row, "folder": str(folder.resolve())}
            summaries.append(entries[unit])
        return (entries, pd.DataFrame(summaries))


def cached_direct_labels(context, entry, cfg, options):
    from .residual_features import risk_labels

    c = context
    folder = Path(entry["folder"])
    signature = hashlib.sha256(
        json.dumps(
            dict(
                horizon=options["horizon_hours"],
                lead=options["min_lead_hours"],
                testing=hashlib.sha256(
                    pd.util.hash_pandas_object(
                        c["frame"].get("_Тип", pd.Series("", index=c["frame"].index)), index=True
                    )
                    .to_numpy()
                    .tobytes()
                ).hexdigest(),
                events=c["events"].to_json(date_format="iso"),
                step=cfg["step"],
            ),
            sort_keys=True,
        ).encode()
    ).hexdigest()[:20]
    target = folder / f"labels_{options['horizon_hours']}h_{signature}.parquet"
    audit_path = target.with_suffix(".json")
    if target.exists() and audit_path.exists():
        return (pd.read_parquet(target), json.loads(audit_path.read_text(encoding="utf-8")))
    meta = pd.read_parquet(folder / "metadata.parquet")
    source_rows = len(meta)
    meta = meta.loc[meta.eligible].copy()
    testing = (
        c["frame"]
        .get("_Тип", pd.Series("", index=c["frame"].index))
        .reindex(meta.index)
        .isin(["ИСП", "ЗРР"])
    )
    as_of = c["frame"].index[-1]
    y, g, audit, known = risk_labels(
        meta.index[~testing],
        c["events"],
        options["horizon_hours"],
        as_of,
        as_of,
        observed=c["cleaned"][c["load"]].notna(),
        min_lead_hours=options["min_lead_hours"],
        return_audit=True,
        return_available_at=True,
    )
    meta["label"] = y
    meta["label_group"] = c["unit"] + "::" + g.astype(str)
    meta["label_known_at"] = known
    meta["source_end"] = as_of
    audit.update(
        unit=c["unit"],
        horizon_hours=options["horizon_hours"],
        source_rows=source_rows,
        excluded_testing_rows=int(testing.sum()),
        eligible_rows=len(meta),
        positive_rows=int(y.eq(1).sum()),
        negative_rows=int(y.eq(0).sum()),
        positive_events=int(g.loc[y.eq(1)].nunique()),
    )
    meta.to_parquet(target)
    _experiment_json(audit_path, audit)
    return (meta, audit)


def experiment_columns(entries, units, variant):
    if variant not in ("numeric", "numeric_states", "full"):
        raise ValueError("FEATURE_VARIANTS: numeric, numeric_states, full.")
    schemas = [
        pd.read_csv(Path(entries[u]["folder"]) / "schema.csv", keep_default_na=False) for u in units
    ]
    common = set(schemas[0].feature)
    for schema in schemas[1:]:
        common &= set(schema.feature)
    selected = schemas[0].loc[schemas[0].feature.isin(common)].copy()
    for schema in schemas[1:]:
        other = schema.set_index("feature")
        own = selected.set_index("feature")
        for feature in selected.feature:
            if (
                str(own.loc[feature, "units"]).strip().casefold()
                != str(other.loc[feature, "units"]).strip().casefold()
            ):
                raise ValueError("Разные физические единицы общего признака: " + feature)
    if variant == "numeric":
        selected = selected.loc[
            selected.feature.str.startswith("num::") | selected.feature.eq("unit")
        ]
    elif variant == "numeric_states":
        selected = selected.loc[
            ~selected.feature.eq("since_start_hours")
            & ~selected.feature.str.endswith("::held_hours")
        ]
    if not selected.feature.str.startswith("num::").any():
        raise ValueError("Нет общих физических числовых каналов для группы.")
    return selected


def load_experiment_features(entries, units, variant, max_mb=2048):
    schema = experiment_columns(entries, units, variant)
    columns = list(schema.feature)
    ncat = int(schema.kind.eq("category").sum())
    nnum = len(schema) - ncat
    estimate = (
        sum((entries[u]["eligible_rows"] for u in units)) * (nnum * 4 + ncat * 80 + 64) / 1024**2
    )
    if max_mb is not None and estimate > max_mb:
        raise ValueError(
            f"Оценка активной матрицы {estimate:.0f} МБ > MAX_FEATURE_MATRIX_MB={max_mb}. Сократите группу/набор признаков или измените лимит при достаточной памяти."
        )
    parts = {}
    for unit in units:
        p = pd.read_parquet(Path(entries[unit]["folder"]) / "features.parquet", columns=columns)
        p.index.name = "time"
        parts[unit] = p
    x = pd.concat(parts, names=["unit", "time"]).swaplevel().sort_index(kind="stable")
    x.index.names = ["time", "unit"]
    del parts
    gc.collect()
    return (x, schema, float(x.memory_usage(deep=True).sum() / 1024**2))
