"""Thresholds for sensor-window risk classification."""

import numpy as np
import pandas as pd

from .alarms import direct_alarm_evaluate


def direct_threshold(y, scores, options):
    from sklearn.metrics import precision_recall_curve

    if not len(y):
        columns = [
            "threshold",
            "precision",
            "recall",
            "f05",
            "f1",
            "f2",
            "allowed",
            "selection_valid",
            "tp",
            "fp",
            "fn",
            "tn",
        ]
        return (
            np.inf,
            pd.DataFrame(columns=columns, dtype=float),
            "validation_empty: порог не подобран",
        )
    p, r, thresholds = precision_recall_curve(y, scores)
    table = pd.DataFrame(dict(threshold=thresholds, precision=p[:-1], recall=r[:-1]))
    for beta, name in ((0.5, "f05"), (1, "f1"), (2, "f2")):
        denominator = beta * beta * table.precision + table.recall
        table[name] = (
            (1 + beta * beta) * table.precision * table.recall / denominator.replace(0, np.nan)
        )
        table[name] = table[name].fillna(0.0)
    table["allowed"] = True
    table["selection_valid"] = pd.Series(y).nunique() == 2
    npos = int(np.asarray(y).sum())
    nneg = len(y) - npos
    table["tp"] = np.rint(table.recall * npos).astype(int)
    predicted = len(scores) - np.searchsorted(
        np.sort(np.asarray(scores)), table.threshold.to_numpy(), side="left"
    )
    table["fp"] = predicted - table.tp
    table["fn"] = npos - table.tp
    table["tn"] = nneg - table.fp
    if options["minimum_precision"] is not None:
        table["allowed"] = table.precision.ge(options["minimum_precision"])
    allowed = table.loc[table.allowed & table.selection_valid]
    if allowed.empty:
        reason = (
            "validation_single_class"
            if pd.Series(y).nunique() != 2
            else "validation_precision_constraint_unmet"
        )
        return (np.inf, table, reason + ": порог не подобран")
    chosen = allowed.sort_values(
        [options["threshold_metric"], "precision", "threshold"], ascending=False
    ).iloc[0]
    return (float(chosen.threshold), table, "selected_on_validation_" + options["threshold_metric"])


def direct_thresholds(package):
    """Four decisions from the saved validation PR curve, including old artifacts."""
    table = package["threshold_table"].copy()
    for beta, name in ((0.5, "f05"), (1, "f1"), (2, "f2")):
        denominator = beta * beta * table.precision + table.recall
        table[name] = (
            (1 + beta * beta) * table.precision * table.recall / denominator.replace(0, np.nan)
        ).fillna(0.0)
    if "tp" not in table and "split_summary" in package:
        val = package["split_summary"].loc[lambda d: d.partition.eq("validation")]
        if len(val):
            pos = int(val.positive.iloc[0])
            neg = int(val.negative.iloc[0])
            table["tp"] = np.rint(table.recall * pos)
            table["fp"] = (
                (table.tp / table.precision.replace(0, np.nan) - table.tp).fillna(0).round()
            )
            table["fn"] = pos - table.tp
            table["tn"] = neg - table.fp
    if {"tp", "tn", "fp", "fn"}.issubset(table):
        for beta, name in ((0.5, "f05"), (1, "f1"), (2, "f2")):
            positive = (
                (1 + beta**2)
                * table.tp
                / ((1 + beta**2) * table.tp + beta**2 * table.fn + table.fp).replace(0, np.nan)
            )
            negative = (
                (1 + beta**2)
                * table.tn
                / ((1 + beta**2) * table.tn + beta**2 * table.fp + table.fn).replace(0, np.nan)
            )
            table["macro_" + name] = (positive.fillna(0) + negative.fillna(0)) / 2
    allowed = table.loc[table["allowed"].eq(True)] if "allowed" in table else table
    if "selection_valid" in allowed:
        allowed = allowed.loc[allowed.selection_valid]
    rules = {"default_05": dict(threshold=0.5, title="Стандартный порог 0.5", status="fixed")}
    for metric, title in [
        ("f1", "Максимум F1"),
        ("f2", "Максимум F2 · приоритет Recall"),
        ("f05", "Максимум F0.5 · приоритет Precision"),
    ]:
        row = (
            allowed.sort_values([metric, "precision", "threshold"], ascending=False).iloc[0]
            if len(allowed)
            else None
        )
        rules["best_" + metric] = dict(
            threshold=float(row.threshold) if row is not None else np.inf,
            title=title,
            category="positive_class",
            available=row is not None,
            status="validation_" + metric
            if row is not None
            else "threshold_unavailable: недостаточно классов или не выполнено ограничение Precision",
        )
    if package.get("options", {}).get("macro_thresholds", False):
        for metric, title in [
            ("macro_f1", "Максимум macro F1 · оба класса"),
            ("macro_f2", "Максимум macro F2 · оба класса"),
            ("macro_f05", "Максимум macro F0.5 · оба класса"),
        ]:
            row = (
                allowed.sort_values([metric, "precision", "threshold"], ascending=False).iloc[0]
                if len(allowed) and metric in allowed
                else None
            )
            rules["best_" + metric] = dict(
                threshold=float(row.threshold) if row is not None else np.inf,
                title=title,
                category="both_classes",
                available=row is not None,
                status="validation_" + metric
                if row is not None
                else "threshold_unavailable: недостаточно классов в validation",
            )
    rules.update(package.get("alarm_thresholds", {}))
    return (rules, table)


def direct_alarm_thresholds(predictions, contexts, options, step, as_of, start, end):
    scores = predictions.score.dropna().to_numpy()
    if not len(scores):
        return ({}, pd.DataFrame())
    candidates = np.unique(
        np.r_[
            np.quantile(scores, np.linspace(0, 1, int(options["alarm_candidates"]))),
            np.nextafter(scores.max(), np.inf),
        ]
    )
    rows = []
    for threshold in candidates:
        metrics, _, _ = direct_alarm_evaluate(
            predictions, contexts, options, float(threshold), step, as_of, start, end
        )
        rows.append(dict(threshold=float(threshold), **metrics))
    table = pd.DataFrame(rows)
    table["allowed"] = table.false_alarms_per_720h.le(
        options["alarm_budget"]
    ) & table.background_alarm_fraction.le(options["alarm_background_fraction"])
    rules = {}
    for name, objective, title in [
        ("alarm_budget_recall", "event_recall", "Эпизоды: максимум Recall при бюджете"),
        ("alarm_budget_f1", "event_f1", "Эпизоды: максимум F1 при бюджете"),
    ]:
        allowed = table.loc[table.allowed & table[objective].notna() & table.events.gt(0)]
        selected = (
            allowed.sort_values(
                [objective, "false_notifications", "threshold"], ascending=[False, True, False]
            ).iloc[0]
            if len(allowed)
            else None
        )
        rules[name] = dict(
            threshold=float(selected.threshold) if selected is not None else np.inf,
            available=selected is not None,
            title=title,
            category="alarm_policy",
            status=(
                "selected_on_validation_alarm_budget"
                if selected.detected_events > 0
                else "constraints_met_but_no_events_detected"
            )
            if selected is not None
            else "threshold_unavailable: нет пригодного подбора по эпизодам",
            validation=dict(selected.to_dict()) if selected is not None else {},
        )
    return (rules, table)
