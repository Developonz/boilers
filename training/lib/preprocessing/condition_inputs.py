"""Self-free views of operating conditions, shared by fitting and inference."""

import pandas as pd


def target_values(context, columns, horizon=0):
    eligible = context["eligible"]
    if horizon:
        step = pd.Timedelta(context.get("preparation_config", {}).get("step", "1h"))
        shift = max(1, int(round(pd.Timedelta(hours=horizon) / step)))
        eligible = eligible & eligible.shift(shift, fill_value=False)
        eligible &= (
            context["eligible"].rolling(shift + 1, min_periods=shift + 1).sum().eq(shift + 1)
        )
    return context["cleaned"].reindex(columns=columns).where(eligible)


def monitored_conditions(contexts, spec, settings):
    available = []
    for unit in spec["sources"]:
        c = contexts[unit]
        components = set((c.get("load_definition") or {}).get("sources", ()))
        available.append(
            {s for s, r in c["roles"].items() if r == "condition" and s not in components}
        )
    common = set.intersection(*available) if available else set()
    chosen = sorted(common) if settings["inputs"] == "auto" else list(settings["inputs"])
    if set(chosen) - common:
        raise ValueError(
            "Monitored conditions must be available in every training unit and must not be load components: "
            + str(sorted(set(chosen) - common))
        )
    return chosen


def safe_columns(context, target):
    # A whitelist, not string-based deletion: regime/evidence features can depend
    # on several currents or on oil pressure and must not leak the target back.
    raw = [
        s
        for s, r in context["roles"].items()
        if r in ("load", "condition", "state") and s != target
    ]
    names = raw + ["unit", "month_sin", "month_cos"]
    names += [s + "::delta_1h" for s in raw if context["roles"][s] in ("load", "condition")]
    names += [s + "::held_hours" for s in raw if context["roles"][s] == "state"]
    return [s for s in dict.fromkeys(names) if s in context["features"]]


def inputs(context, target, columns, neighbors=(), horizon=0):
    if (
        target in columns
        or target in neighbors
        or any(c.startswith(target + "::") for c in columns)
    ):
        raise ValueError("Self-derived input in condition check: " + target)
    f = context["features"].reindex(columns=columns).copy()
    if neighbors:
        f = pd.concat(
            [f, context["cleaned"].reindex(columns=neighbors).add_prefix("neighbor::")], axis=1
        )
    if horizon:
        f = f.shift(
            max(
                1,
                int(
                    round(
                        pd.Timedelta(hours=horizon)
                        / pd.Timedelta(context.get("preparation_config", {}).get("step", "1h"))
                    )
                ),
            )
        )
    f.attrs["load_column"] = context["load"]
    f.attrs["state_columns"] = [s for s in columns if context["roles"].get(s) == "state"]
    return f
