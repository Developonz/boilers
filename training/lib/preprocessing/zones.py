"""Plant limits, matched via the unit's audited ASU names. Unknown = -1."""

import re
from collections import Counter
from io import BytesIO

import numpy as np
import pandas as pd

NUMBER = r"[+-]?\d+(?:[.,]\d+)?"
TERM = re.compile(
    rf"(≤|≥|>|<|>=|<=)?\s*({NUMBER})(?:\s*…\s*({NUMBER}))?"
    r"\s*(?:°[CС]|мм|%|кгс/см²|кгс/м²|мкСм/см|об/мин|А)?"
)


def read_limits(content, units):
    import openpyxl

    book = openpyxl.load_workbook(BytesIO(content), read_only=True, data_only=True)
    result = {}
    try:
        for unit in units:
            sheet = book[unit.replace("К-", "КА-")]
            rows = iter(sheet.values)
            header = next(rows)
            for i, title in (
                (2, "Код датчика"),
                (5, "ЗЕЛЁНАЯ"),
                (6, "ЖЁЛТАЯ"),
                (8, "КРАСНАЯ"),
            ):
                if not str(header[i]).startswith(title):
                    raise ValueError(f"{sheet.title}: неверный столбец {i + 1}")
            rules = {}
            for row in rows:
                if not any(row[i] for i in (5, 6, 8)):
                    continue
                code = str(row[2])
                if row[1] != unit or not row[2] or code in rules:
                    raise ValueError(f"{unit}: проверьте агрегат и код {code}")
                rules[code] = {
                    "original": row[3],
                    "norm": row[4],
                    "green": row[5],
                    "yellow": row[6],
                    "red": row[8],
                }
            result[unit] = rules
    finally:
        book.close()
    return result


def _matches(values, description):
    result = np.zeros(len(values), bool)
    for part in str(description).split(" или "):
        m = TERM.fullmatch(part.strip())
        if not m:
            raise ValueError("unsupported_rule")
        op, left, right = m.groups()
        a = float(left.replace(",", "."))
        if right is not None and not op:
            b = float(right.replace(",", "."))
            result |= (values >= min(a, b)) & (values <= max(a, b))
        elif right is None:
            result |= {
                None: np.equal,
                "≤": np.less_equal,
                "<=": np.less_equal,
                "≥": np.greater_equal,
                ">=": np.greater_equal,
                "<": np.less,
                ">": np.greater,
            }[op](values, a)
        else:
            raise ValueError("unsupported_rule")
    return result


def classify(series, rule):
    norm = str(rule["norm"]).lower()
    if "nh4" in norm or "при " in norm or "по нагрузке" in norm:
        raise ValueError("requires_mode")
    values = series.to_numpy(dtype=float, na_value=np.nan)
    red = rule["red"]
    if red == ">80 °С (эл.дв) / >70 °С (мех.)":
        # Require agreement under both possible bearing types.
        motor = classify(series, dict(rule, red=">80 °С"))[0]
        gear = classify(series, dict(rule, red=">70 °С"))[0]
        uncertain = (motor != gear) & np.isfinite(values)
        motor[uncertain] = -1
        return (
            motor,
            int(uncertain.sum()),
            int(((motor < 0) & np.isfinite(values) & ~uncertain).sum()),
        )
    if isinstance(red, str) and red.endswith(" (или выброс)"):
        red = red.removesuffix(" (или выброс)")
    hits = np.stack(
        [_matches(values, text) for text in (rule["green"], rule["yellow"], red)]
    )
    count = hits.sum(axis=0)
    finite = np.isfinite(values)
    labels = np.where(finite & (count == 1), hits.argmax(axis=0), -1).astype("int8")
    return labels, int((finite & (count > 1)).sum()), int((finite & (count == 0)).sum())


def label_unit(context, rules):
    def name(text):
        return " ".join(str(text).split())

    keys = {}
    for row in context["audit"].to_dict("records"):
        if row["status"] == "matched" and row["key"] in context["cleaned"]:
            keys.setdefault(name(row["original"]), []).append(row["key"])
    counts = Counter(name(r["original"]) for r in rules.values())
    labels, audit = {}, []
    for code, rule in rules.items():
        original = name(rule["original"])
        entry = dict(unit=context["unit"], code=code, **rule)
        audit.append(entry)
        candidates = keys.get(original, [])
        if len(candidates) != 1 or counts[original] != 1:
            entry["status"] = "ambiguous" if candidates else "unmatched"
            continue
        key = entry["sensor"] = candidates[0]
        try:
            zones, overlap, gap = classify(context["cleaned"][key], rule)
        except ValueError as error:
            entry["status"] = str(error)
            continue
        labels[key] = zones
        entry.update(
            status="parsed",
            overlap=overlap,
            gap=gap,
            green_rows=int((zones == 0).sum()),
            yellow_rows=int((zones == 1).sum()),
            red_rows=int((zones == 2).sum()),
            unknown_rows=int((zones < 0).sum()),
        )
    return pd.DataFrame(labels, index=context["frame"].index), pd.DataFrame(audit)


def training_view(context, policy, step):
    """Separate fit/calibration copy. Never modify the evaluation inputs."""
    from .features import ConditionFeatureBuilder

    zones = context["zones"]
    blocked = zones.ge(1 if policy["exclude_yellow"] else 2)
    selected = blocked.any(axis=1)
    view = dict(context)
    if policy.get("rule_screen"):
        # Exclusions apply only to training and its calibration, never to the scored timeline.
        rejected = context["rule_rejected"].reindex(selected.index)
        if rejected.isna().any():
            raise ValueError("Missing diagnostic admission mask")
        view["eligible"] = context["eligible"] & ~rejected
        blocked = blocked.reindex(columns=list(context["roles"]), fill_value=False)
        blocked.loc[rejected] = True
        selected = selected | rejected
    if policy["branch"] == "sensor":
        # Admission coverage describes telemetry availability before deliberate masking.
        view["observed_cleaned"] = context["cleaned"]
    elif policy["branch"] == "hour":
        view["eligible"] = context["eligible"] & ~selected
        blocked = pd.DataFrame({key: selected for key in context["roles"]})
    else:
        raise ValueError("Unknown masking policy")
    cleaned = context["cleaned"].copy()
    for key in blocked:
        cleaned[key] = cleaned[key].mask(blocked[key])
    view["cleaned"] = cleaned
    inputs = [
        key
        for key, role in context["roles"].items()
        if role in ("condition", "load", "state")
    ]
    view["input_coverage"] = cleaned[inputs].notna().mean(axis=1)
    features = ConditionFeatureBuilder(step).transform(
        cleaned, context["roles"], context["regime"], context["unit"]
    )
    view["features"] = features.reindex(columns=context["features"].columns)
    return view
