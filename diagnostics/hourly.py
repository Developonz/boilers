"""Hourly screening only. Missing hours are explicit and break consecutive runs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .expressions import Expression, from_prefix
from .operators import BASE, MIN_HISTORY, OPERATORS

__all__ = ["BASE", "MIN_HISTORY", "WINDOW", "Engine", "hourly_grid", "number"]

WINDOW = 168


@dataclass(frozen=True, slots=True)
class Evaluation:
    value: pd.Series | float | int
    issues: frozenset[str] = frozenset()
    checks: tuple[dict, ...] = ()
    evidence: frozenset[str] = frozenset()


def number(x):
    return round(float(x), 6) if pd.notna(x) and np.isfinite(x) else None


def hourly_grid(frame):
    if (
        not isinstance(frame.index, pd.DatetimeIndex)
        or frame.index.has_duplicates
        or frame.index.hasnans
        or not frame.index.equals(frame.index.floor("h"))
    ):
        raise ValueError("Ожидаются уникальные часовые отметки")
    if frame.columns.has_duplicates or not len(frame):
        raise ValueError("Проверьте историю и уникальность ItemID")
    return (
        frame.sort_index()
        .asfreq("h")
        .apply(pd.to_numeric, errors="coerce")
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)
    )


class Engine:
    def __init__(self, frame):
        self.frame = hourly_grid(frame)
        self.empty = pd.Series(np.nan, index=self.frame.index)
        self.cache: dict[Expression, Evaluation] = {}

    def evaluate(self, expr, checks, issues):
        result = self._run(expr if isinstance(expr, Expression) else from_prefix(expr))
        checks.extend(result.checks)
        issues.update(result.issues)
        return result.value

    def _run(self, expr):
        if expr not in self.cache:
            self.cache[expr] = self._compute(expr)
        return self.cache[expr]

    def _compute(self, expr):
        if expr.op == "constant":
            return Evaluation(expr.value)
        if expr.op == "item":
            tag = expr.value
            if tag not in self.frame:
                return Evaluation(self.empty, frozenset(["Нет привязки " + tag]))
            x = self.frame[tag]
            if pd.isna(x.iloc[-1]):
                return Evaluation(x, frozenset(["Нет значения " + tag]))
            return Evaluation(x, evidence=frozenset([tag]))

        spec = OPERATORS[expr.op]
        if spec.unavailable:
            empty = (
                self.empty.astype("boolean") if expr.kind == "boolean" else self.empty
            )
            return Evaluation(empty, frozenset([spec.unavailable]))

        children = [self._run(arg) for arg in expr.args]
        values = [child.value for child in children]
        issues = frozenset().union(*(c.issues for c in children))
        checks = tuple(check for c in children for check in c.checks)
        evidence = frozenset().union(*(c.evidence for c in children))
        if spec.symbol:
            a, b = [
                x if isinstance(x, pd.Series) else pd.Series(x, index=self.frame.index)
                for x in values
            ]
            result = spec.function(a, b).astype("boolean").where(a.notna() & b.notna())
            margin = spec.direction * (a - b)
            checks = (
                {
                    "change24": number(margin.iloc[-1] - margin.iloc[-25])
                    if len(margin) > 24
                    else None,
                    "passed": bool(result.fillna(False).iloc[-1]),
                    "left": number(a.iloc[-1]),
                    "op": spec.symbol,
                    "right": number(b.iloc[-1]),
                    "margin": number(margin.iloc[-1]),
                },
            )
        else:
            result = spec.function(*values)
            if (
                expr.op == "z"
                and pd.isna(result.iloc[-1])
                and pd.notna(values[0].iloc[-1])
            ):
                issues = issues.union(["Для z мало истории или нулевой разброс"])
        if expr.kind == "boolean" and (pd.isna(result.iloc[-1]) or not result.iloc[-1]):
            evidence = frozenset()
        return Evaluation(result, issues, checks, evidence)

    def branches(self, rule):
        for test in rule["tests"]:
            issues = set()
            checks = []
            if rule["reason"]:
                values = self.empty.astype("boolean")
            else:
                values = self.evaluate(test["condition"], checks, issues)
            yield test, values, checks, sorted(issues)

    def history(self, rule):
        result = self.empty.astype("boolean") if not rule["tests"] else None
        for _, values, _, _ in self.branches(rule):
            result = values if result is None else result | values
        return result

    def snapshot(self, rule):
        out = {k: v for k, v in rule.items() if k != "tests"}
        branches = []
        for test, series, checks, issues in self.branches(rule):
            recent = series.tail(WINDOW)
            state = None if pd.isna(recent.iloc[-1]) else bool(recent.iloc[-1])
            streak = int(recent.fillna(False).iloc[::-1].cumprod().sum())
            matched = self._run(test["condition"]).evidence if state else ()
            branches.append(
                {
                    "formula": test["formula"],
                    "timing": test["timing"],
                    "items": test["items"],
                    "evidence": sorted(
                        i
                        for i in matched
                        if i in self.frame and pd.notna(self.frame[i].iloc[-1])
                    ),
                    "hit": state,
                    "issues": issues,
                    "checks": checks,
                    "streak": streak,
                    "history": "".join(
                        "?" if pd.isna(v) else "1" if v else "0" for v in recent
                    ),
                }
            )
        hit = any(b["hit"] for b in branches)
        partial = any(b["hit"] is None or b["issues"] for b in branches)
        known = any(b["hit"] is not None for b in branches)
        return dict(
            out,
            branches=branches,
            partial=partial,
            state="hit"
            if hit
            else "unknown"
            if not known
            else "partial"
            if partial
            else "clear",
        )
