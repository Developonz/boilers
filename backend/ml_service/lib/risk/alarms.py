"""Alarms for sensor-window risk classification."""

import numpy as np
import pandas as pd


def direct_alarm_evaluate(
    predictions, contexts, options, threshold, step="1h", as_of=None, start=None, end=None
):
    """Causal confirmation and repeat suppression, including gaps/unknown outcomes."""
    from ..alarms.scoring import alarm_stream
    from ..events.registry import event_type_at

    policy = dict(
        step=step,
        persist_hours=options["alarm_persist_hours"],
        merge_hours=options["alarm_merge_hours"],
    )
    parts = {}
    events = []
    tp_groups = set()
    false = uncertain = positive_notifications = 0
    background = active_background = 0
    for unit in predictions.index.get_level_values("unit").unique():
        p = predictions.xs(unit, level="unit").sort_index().copy()
        local_threshold = (
            threshold.xs(unit, level="unit").reindex(p.index)
            if isinstance(threshold, pd.Series) and isinstance(threshold.index, pd.MultiIndex)
            else threshold
        )
        threshold_known = np.isfinite(local_threshold)
        binary = pd.Series(
            np.where(
                p.score.notna() & threshold_known,
                np.where(p.score.ge(local_threshold), 2.0, 0.0),
                np.nan,
            ),
            index=p.index,
        )
        stream, _ = alarm_stream(binary, policy)
        p["alarm_active"] = stream.active
        p["alarm_notification"] = stream.notification
        known = p.label.notna() & p.score.notna() & threshold_known
        if as_of is not None:
            known &= pd.to_datetime(p.label_known_at).le(pd.Timestamp(as_of))
        label = p.label.where(known)
        bg = label.eq(0)
        positive = label.eq(1) & p.alarm_notification
        false += int((bg & p.alarm_notification).sum())
        uncertain += int((~known & p.alarm_notification).sum())
        positive_notifications += int(positive.sum())
        tp_groups.update(p.loc[positive, "label_group"].astype(str))
        background += int(bg.sum())
        active_background += int((bg & p.alarm_active).sum())
        if unit in contexts:
            c = contexts[unit]
            date = pd.Timestamp(as_of) if as_of is not None else c["frame"].index[-1]
            left = pd.Timestamp(start) if start is not None else p.index.min()
            right = pd.Timestamp(end) if end is not None else p.index.max() + pd.Timedelta(step)
            for e in c["events"].itertuples():
                kind, available = event_type_at(e, date)
                if (
                    kind != "Авария"
                    or pd.isna(e.stop)
                    or (not left <= e.stop < right)
                    or pd.isna(available)
                    or (available > date)
                ):
                    continue
                window = (p.index >= e.stop - pd.Timedelta(hours=options["horizon_hours"])) & (
                    p.index < e.stop
                )
                belongs = p.label_group.astype(str).str.endswith(str(e.event_id))
                notices = p.loc[window & belongs & positive]
                observed = p.loc[window & belongs & known]
                events.append(
                    dict(
                        unit=unit,
                        event_id=e.event_id,
                        stop=e.stop,
                        detected=bool(len(notices)),
                        scored_points=len(observed),
                        full_window_in_period=e.stop - pd.Timedelta(hours=options["horizon_hours"])
                        >= left,
                        first_warning=notices.index[0] if len(notices) else pd.NaT,
                        lead_hours=float((e.stop - notices.index[0]) / pd.Timedelta("1h"))
                        if len(notices)
                        else np.nan,
                    )
                )
        parts[unit] = p
    combined = (
        pd.concat(parts, names=["unit", "time"]).swaplevel().sort_index()
        if parts
        else predictions.copy()
    )
    combined.index.names = ["time", "unit"]
    event_table = pd.DataFrame(events)
    hours = background * float(pd.Timedelta(step) / pd.Timedelta("1h"))
    recall = float(event_table.detected.mean()) if len(event_table) else None
    precision = len(tp_groups) / (len(tp_groups) + false) if len(tp_groups) + false else None
    metrics = dict(
        events=len(event_table),
        detected_events=int(event_table.detected.sum()) if len(event_table) else 0,
        event_recall=recall,
        notification_precision=precision,
        false_notifications=false,
        true_notifications=len(tp_groups),
        duplicate_notifications=positive_notifications - len(tp_groups),
        uncertain_notifications=uncertain,
        background_hours=hours,
        false_alarms_per_720h=false * 720 / hours if hours else None,
        background_alarm_fraction=active_background / background if background else None,
        unscored_events=int(event_table.scored_points.eq(0).sum()) if len(event_table) else 0,
        median_lead_hours=float(event_table.lead_hours.median())
        if len(event_table) and event_table.lead_hours.notna().any()
        else None,
    )
    metrics["event_f1"] = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else 0.0
    )
    return (metrics, combined, event_table)


def direct_event_report(package, contexts, threshold=None):
    from ..events.registry import event_type_at

    rows = []
    predictions = package["predictions"]
    left = pd.Timestamp(package["available_at"])
    horizon = pd.Timedelta(hours=package["options"]["horizon_hours"])
    for unit, context in contexts.items():
        part = (
            predictions.xs(unit, level="unit")
            if unit in predictions.index.get_level_values("unit")
            else pd.DataFrame()
        )
        right = context["frame"].index[-1]
        for event in context["events"].itertuples():
            kind, known = event_type_at(event, right)
            if kind != "Авария" or pd.isna(event.stop) or (not left <= event.stop <= right):
                continue
            if package["options"].get("test_end") and event.stop >= pd.Timestamp(
                package["options"]["test_end"]
            ):
                continue
            window = (
                part.loc[(part.index >= event.stop - horizon) & (part.index < event.stop)]
                if len(part)
                else part
            )
            window = (
                window.loc[window.evaluation_eligible & window.label.eq(1)]
                if len(window)
                else window
            )
            if len(window):
                window = window.loc[
                    window.label_group.astype(str).str.endswith(str(event.event_id))
                ]
            warnings = (
                window.loc[
                    window.score.ge(package["threshold"] if threshold is None else threshold)
                ]
                if len(window)
                else window
            )
            rows.append(
                dict(
                    unit=unit,
                    event_id=event.event_id,
                    stop=event.stop,
                    scored_points=len(window),
                    window_complete_in_test=event.stop - horizon >= left,
                    detected=bool(len(warnings)),
                    first_warning=warnings.index[0] if len(warnings) else pd.NaT,
                    lead_hours=float((event.stop - warnings.index[0]) / pd.Timedelta("1h"))
                    if len(warnings)
                    else np.nan,
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "unit",
            "event_id",
            "stop",
            "scored_points",
            "window_complete_in_test",
            "detected",
            "first_warning",
            "lead_hours",
        ],
    )
