"""Chronological multi-event evaluation and explicit accounting of every failure."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ...events.registry import event_type_at
from .dataset import targets, temporal_split

IDENTITY = ["training_method", "family", "model", "feature_set", "source_id"]


def variant_meta(dataset, units, variant, options):
    take = dataset.meta.index.get_level_values("unit").isin(units)
    if variant == "sensors_regressor" and options["trigger"] == "continuous":
        take &= dataset.meta.regressor_available.fillna(False).to_numpy(bool)
    return dataset.meta.loc[take]


def plan_folds(meta, options, units, train_not_before=None):
    """Choose readiness from PAST labels only; never search test for favourable events."""
    if meta.empty:
        return pd.DataFrame([dict(status="not_ready", reason="no_landmarks")])
    first = meta.index.get_level_values("time").min()
    last = pd.Timestamp(options["test_end"]) if options["test_end"] else meta.outcome_at.max()
    start = (
        pd.Timestamp(options["validation_end"])
        if options["validation_end"]
        else (first + pd.Timedelta(days=options["validation_days"])).to_period("M").start_time
    )
    if start >= last:
        return pd.DataFrame(
            [
                dict(
                    validation_end=start,
                    test_end=last,
                    status="not_ready",
                    reason="no_test_period_after_initial_history",
                )
            ]
        )
    rows = []
    while start < last:
        end = min(start + pd.DateOffset(months=options["test_months"]), last)
        chosen = None
        # Widen validation backwards when a recent interval has no independent failure.
        days = list(
            range(int(options["validation_days"]), int(options["max_validation_days"]) + 1, 30)
        )
        for width in days:
            train_end = (
                pd.Timestamp(options["train_end"])
                if options["train_end"]
                else start - pd.Timedelta(days=width)
            )
            if train_end <= first or (
                train_not_before is not None and train_end < train_not_before
            ):
                break
            bounds = dict(
                train_end=train_end, validation_end=start, test_end=end, evaluation_end=last
            )
            masks = temporal_split(meta, bounds, options)
            train = targets(meta.loc[masks["train"]], train_end, options)
            validation = targets(meta.loc[masks["validation"]], start, options)
            train_events = (
                train.loc[train.outcome.eq(1), "event_id"].groupby(level="unit").nunique().sum()
            )
            val_events = (
                validation.loc[validation.outcome.eq(1), "event_id"]
                .groupby(level="unit")
                .nunique()
                .sum()
            )
            missing = set(units) - set(train.index.get_level_values("unit"))
            ready = (
                train_events >= options["initial_train_events"]
                and val_events >= options["initial_validation_events"]
                and not missing
            )
            chosen = dict(
                **bounds,
                train_rows=len(train),
                validation_rows=len(validation),
                test_rows=int(masks["test"].sum()),
                train_events=int(train_events),
                validation_events=int(val_events),
                status="ready" if ready else "not_ready",
                reason="" if ready else "not_enough_past_events_or_units",
                missing_units=json.dumps(sorted(missing), ensure_ascii=False),
            )
            if (
                ready
                or options["train_end"]
                or train_events < options["initial_train_events"]
                or missing
            ):
                break
        rows.append(
            chosen
            or dict(
                validation_end=start,
                test_end=end,
                status="not_ready",
                reason="insufficient_past_calendar",
            )
        )
        start = (
            end
            if chosen is not None and chosen["status"] == "ready"
            else start + pd.DateOffset(months=1)
        )
    return pd.DataFrame(rows)


def failure_ledger(contexts, as_of):
    rows = []
    for unit, context in contexts.items():
        for _, event in context["events"].iterrows():
            if event_type_at(event, as_of)[0] != "Авария":
                continue
            stop = event.get("stop", pd.NaT)
            rows.append(
                dict(
                    unit=unit,
                    event_id=str(event.event_id),
                    event_time=stop if pd.notna(stop) else event.get("start", pd.NaT),
                    physical_stop=pd.notna(stop),
                )
            )
    return pd.DataFrame(rows, columns=["unit", "event_id", "event_time", "physical_stop"])


def event_tables(predictions, ledger, meta, options):
    """Macro error across independent events; missing median remains missing, never zero."""
    all_points = predictions.reset_index()
    p = all_points.loc[all_points.outcome.eq(1)].copy() if len(all_points) else all_points
    event_rows, examples = [], []
    for item in ledger.to_dict("records"):
        take = (
            p.loc[p.unit.eq(item["unit"]) & p.event_id.astype(str).eq(item["event_id"])]
            if len(p)
            else p
        )
        finite = take.predicted_hours.notna() if len(take) else pd.Series(dtype=bool)
        available = meta.loc[
            (meta.index.get_level_values("unit") == item["unit"])
            & meta.event_id.astype(str).eq(item["event_id"])
        ]
        reason = (
            "evaluated"
            if finite.any()
            else "no_median"
            if len(take)
            else "unpaired_stop"
            if not item["physical_stop"]
            else "no_causal_samples"
            if available.empty
            else "outside_test_or_unobserved_outcome"
        )
        if reason == "outside_test_or_unobserved_outcome" and len(all_points):
            unit_points = all_points.loc[all_points.unit.eq(item["unit"])]
            if len(unit_points) and pd.Timestamp(item["event_time"]) <= unit_points.time.min():
                reason = "training_or_validation_event"
            elif len(unit_points) and unit_points.event_id.astype(str).eq(item["event_id"]).any():
                reason = "outcome_not_observed_within_horizon"
        row = dict(
            **item,
            test_points=len(take),
            issued_points=int(finite.sum()),
            estimate_coverage=float(finite.mean()) if len(take) else np.nan,
            status=reason,
            mae_hours=np.nan,
            bias_hours=np.nan,
            conditional_mae_hours=np.nan,
        )
        if finite.any():
            error = take.loc[finite, "predicted_hours"] - take.loc[finite, "duration_hours"]
            row.update(mae_hours=float(error.abs().mean()), bias_hours=float(error.mean()))
        if len(take):
            ce = take.conditional_hours - take.duration_hours
            row.update(
                conditional_mae_hours=float(ce.abs().mean()),
                minimum_actual_hours=float(take.duration_hours.min()),
                maximum_actual_hours=float(take.duration_hours.max()),
            )
            # Fixed lead targets only select existing predictions; no invented input rows.
            used = set()
            for lead in options["evaluation_leads_hours"]:
                distance = (take.duration_hours - lead).abs()
                pos = distance.idxmin()
                if distance.loc[pos] > options["landmark_hours"] / 2 or pos in used:
                    continue
                used.add(pos)
                point = take.loc[pos]
                examples.append(
                    dict(
                        **item,
                        requested_lead_hours=lead,
                        prediction_time=point.time,
                        actual_hours=point.duration_hours,
                        predicted_hours=point.predicted_hours,
                        absolute_error_hours=abs(point.predicted_hours - point.duration_hours),
                        conditional_hours=point.conditional_hours,
                        available_at=point.get("available_at"),
                        status=point.get("time_status"),
                    )
                )
        event_rows.append(row)
    events = pd.DataFrame(
        event_rows,
        columns=[
            "unit",
            "event_id",
            "event_time",
            "physical_stop",
            "test_points",
            "issued_points",
            "estimate_coverage",
            "status",
            "mae_hours",
            "bias_hours",
            "conditional_mae_hours",
            "minimum_actual_hours",
            "maximum_actual_hours",
        ],
    )
    summaries = []
    for unit in [*ledger.unit.unique(), "ALL"]:
        part = events.loc[events.unit.eq(unit)] if unit != "ALL" else events
        if part.empty:
            summaries.append(
                dict(
                    unit=unit,
                    registry_events=0,
                    test_events=0,
                    events_with_estimate=0,
                    mae_hours=np.nan,
                    evaluation_status="no_test_events",
                )
            )
            continue
        evaluated = part.test_points.gt(0)
        summaries.append(
            dict(
                unit=unit,
                registry_events=len(part),
                test_events=int(evaluated.sum()),
                events_with_estimate=int(part.mae_hours.notna().sum()),
                test_points=int(part.test_points.sum()),
                issued_points=int(part.issued_points.sum()),
                estimate_coverage=part.issued_points.sum() / part.test_points.sum()
                if part.test_points.sum()
                else np.nan,
                mae_hours=part.mae_hours.mean(),
                bias_hours=part.bias_hours.mean(),
                conditional_mae_hours=part.conditional_mae_hours.mean(),
                evaluation_status="multiple_events"
                if evaluated.sum() >= options["minimum_test_events"]
                else "too_few_test_events",
            )
        )
    return events, pd.DataFrame(examples), pd.DataFrame(summaries)


def save_event_reports(root, dataset, contexts, options):
    """Rebuild aggregate OOT reports from persisted predictions, including interrupted runs."""
    root = Path(root)
    path = root / "experiment_index.csv"
    if not path.exists():
        return pd.DataFrame()
    index = pd.read_csv(path)
    rows = []
    for identity, versions in index.groupby(IDENTITY, dropna=False, sort=False):
        frames = []
        for record in versions.to_dict("records"):
            folder = Path(record["folder"])
            marker = folder / "report.json"
            try:
                report = json.loads(marker.read_text(encoding="utf-8"))
                if report["fingerprint"] != record["fingerprint"] or any(
                    str(v) != str(record.get(k)) for k, v in report["bounds"].items()
                ):
                    continue
                p = pd.read_parquet(folder / "predictions.parquet")
            except (OSError, ValueError, KeyError):
                continue
            p = p.loc[p.partition.eq("test")].copy()
            p["available_at"] = record["validation_end"]
            frames.append(p)
        if not frames:
            continue
        data = pd.concat(frames).sort_index(kind="stable")
        if data.index.has_duplicates:
            raise ValueError("Пересекающиеся тестовые периоды: нельзя считать один прогноз дважды")
        units = json.loads(versions.iloc[0]["units"])
        last = (
            pd.Timestamp(options["test_end"])
            if options["test_end"]
            else dataset.meta.outcome_at.max()
        )
        ledger = failure_ledger({u: contexts[u] for u in units}, last)
        # Preserve recipients with no registered failure in summaries too.
        events, examples, summary = event_tables(data, ledger, dataset.meta, options)
        missing = set(units) - set(summary.unit)
        summary = pd.concat(
            [
                summary,
                pd.DataFrame(
                    [
                        dict(
                            unit=u,
                            registry_events=0,
                            test_events=0,
                            events_with_estimate=0,
                            mae_hours=np.nan,
                            evaluation_status="no_test_events",
                        )
                        for u in sorted(missing)
                    ]
                ),
            ],
            ignore_index=True,
        )
        for i, item in summary.iterrows():
            part = (
                data
                if item.unit == "ALL"
                else data.loc[data.index.get_level_values("unit") == item.unit]
            )
            summary.loc[i, "all_test_rows"] = len(part)
            summary.loc[i, "test_cycles"] = part.cohort.nunique()
        summary["training_versions"] = len(frames)
        samples = []
        for record in versions.to_dict("records"):
            sample_path = Path(record["folder"]) / "samples.csv"
            if sample_path.exists():
                samples.append(pd.read_csv(sample_path))
        if samples:
            counts = pd.concat(samples, ignore_index=True)
            for i, item in summary.iterrows():
                for phase in ("train", "validation"):
                    count = counts.loc[counts.unit.eq(item.unit) & counts.partition.eq(phase)]
                    for field in ("rows", "failures"):
                        summary.loc[i, phase + "_" + field + "_min"] = count[field].min()
                        summary.loc[i, phase + "_" + field + "_max"] = count[field].max()
        target = Path(versions.iloc[0]["folder"]).parent.parent / "event_report"
        target.mkdir(parents=True, exist_ok=True)
        (target / "report.json").write_text(
            json.dumps(
                dict(
                    landmark_hours=options["landmark_hours"],
                    evaluation_end=str(last),
                    versions=versions.folder.tolist(),
                ),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        for name, table in (("events", events), ("examples", examples), ("summary", summary)):
            table.to_csv(target / (name + ".csv"), index=False, encoding="utf-8-sig")
        data.to_parquet(target / "predictions.parquet")
        for key, value in zip(IDENTITY, identity):
            summary[key] = value
        summary["report_folder"] = str(target.resolve())
        rows.append(summary)
    result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    result.to_csv(root / "event_metrics.csv", index=False, encoding="utf-8-sig")
    return result
