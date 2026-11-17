"""Events Evaluation."""

import pandas as pd

from .intervals import label_intervals as _intervals
from .journal import STATE


def evaluation_events(context, cfg):
    """Common assessment truth; never change training events or fitted models."""
    original = context["events"]
    rows = original.to_dict("records")
    for row in rows:
        row["anchor_source"] = "physical_stop" if pd.notna(row.get("stop")) else "missing"
        if row.get("type") == "Авария" and pd.isna(row.get("stop")) and pd.notna(row.get("start")):
            row["stop"] = row["start"]
            row["anchor_source"] = "repair_label_start"
    frame = context["frame"]
    step = pd.Timedelta(cfg["step"])
    for column, labels in [
        ("Состояние", ("Аварийный ремонт",)),
        (STATE, ("Авария", "Аварийный ремонт")),
    ]:
        if column not in frame:
            continue
        for start, end, label in _intervals(frame[column].str.strip(), step):
            if label not in labels:
                continue
            overlapping = [
                r
                for r in rows
                if pd.notna(r.get("start"))
                and pd.notna(r.get("end"))
                and (r["start"] < end)
                and (r["end"] > start)
            ]
            physical = [
                r
                for r in rows
                if r.get("anchor_source") == "physical_stop"
                and pd.notna(r.get("stop"))
                and (abs(r["stop"] - start) <= pd.Timedelta("72h"))
            ]
            matches = overlapping or physical
            if matches:
                row = min(
                    matches,
                    key=lambda r: abs(
                        (r["stop"] if pd.notna(r.get("stop")) else r["start"]) - start
                    ),
                )
                if (
                    pd.notna(row.get("verified"))
                    and bool(row.get("verified"))
                    and (row.get("type") != "Авария")
                ):
                    continue
                if pd.isna(row.get("stop")):
                    row["stop"] = start
                    row["anchor_source"] = (
                        "repair_label_start" if column == "Состояние" else "journal_label_start"
                    )
                row.setdefault("original_registry_type", row["type"])
                row["type"] = "Авария"
                row["source"] = str(row.get("source", "")) + "+" + column
                row["start"] = min(row["start"], start)
                row["end"] = max(row["end"], end)
            else:
                rows.append(
                    dict(
                        event_id=f"{context['unit']}::{column}::{start.isoformat()}",
                        start=start,
                        end=end,
                        stop=start,
                        type="Авария",
                        source=column,
                        anchor_source="repair_label_start"
                        if column == "Состояние"
                        else "journal_label_start",
                        label_available_at=start,
                        observed_stop=False,
                        verified=False,
                        open_ended=end >= frame.index[-1] + step,
                    )
                )
    result = pd.DataFrame(rows) if rows else original.copy()
    if result.empty:
        result["anchor_source"] = pd.Series(dtype=str)
        return result
    for col in ("start", "end", "stop"):
        result[col] = pd.to_datetime(result[col])
    return result.sort_values(["start", "stop"]).reset_index(drop=True)
