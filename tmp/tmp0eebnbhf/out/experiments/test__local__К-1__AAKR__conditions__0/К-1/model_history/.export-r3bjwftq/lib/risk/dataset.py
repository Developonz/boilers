"""Dataset for sensor-window risk classification."""

import pandas as pd

from .features import _direct_category, direct_features
from .options import direct_options


def direct_dataset(contexts, cfg, options, progress=None):
    from .residual_features import risk_labels

    options = direct_options(options)
    xs = {}
    ms = {}
    schemas = []
    audits = []
    for unit, context in contexts.items():
        if progress:
            progress(f"{unit}: подготовка признаков и исходов")
        x, meta, schema = direct_features(context, cfg, options)
        testing = context["frame"].get("_Тип", pd.Series("", index=meta.index)).isin(["ИСП", "ЗРР"])
        index = meta.index[meta.eligible & ~testing]
        observed = context["cleaned"][context["load"]].notna()
        as_of = context["frame"].index[-1]
        y, g, audit, available = risk_labels(
            index,
            context["events"],
            options["horizon_hours"],
            as_of,
            as_of,
            observed=observed,
            min_lead_hours=options["min_lead_hours"],
            return_audit=True,
            return_available_at=True,
        )
        meta["label"] = y.reindex(meta.index)
        meta["label_group"] = (unit + "::" + g.astype(str)).reindex(meta.index)
        meta["label_known_at"] = available.reindex(meta.index)
        meta["source_end"] = as_of
        audit.update(
            unit=unit,
            total_rows=len(meta),
            eligible_rows=int(meta.eligible.sum()),
            numeric_sensors=len(
                [c for c, r in context["roles"].items() if r in ("load", "condition", "target")]
            ),
            categorical_sensors=len([c for c, r in context["roles"].items() if r == "state"]),
            features=len(x.columns),
            preparation_reference_end=context.get("preparation_reference_end"),
            excluded_reference_rows=int((~meta.preparation_ready).sum()),
            positive_rows=int(y.eq(1).sum()),
            negative_rows=int(y.eq(0).sum()),
            positive_events=int(g.loc[y.eq(1)].nunique()),
            unlabelled_rows=int(y.isna().sum()),
        )
        xs[unit] = x
        ms[unit] = meta
        schemas.append(schema)
        audits.append(audit)

    def combine(parts):
        result = pd.concat(parts, names=["unit", "time"]).swaplevel().sort_index(kind="stable")
        result.index.names = ["time", "unit"]
        return result

    features = combine(xs)
    meta = combine(ms)
    schema = pd.concat(schemas, ignore_index=True).drop_duplicates("feature")
    for name in schema.loc[schema.kind.eq("category"), "feature"]:
        features[name] = _direct_category(features[name])
    return (features, meta, schema, pd.DataFrame(audits))
