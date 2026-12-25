"""Hourly screening only. Missing hours are explicit and break consecutive runs."""

import operator

import numpy as np
import pandas as pd

BASE = 168
MIN_HISTORY = 120
WINDOW = 168
SYMBOL = {"gt": ">", "ge": "≥", "lt": "<", "le": "≤"}


def items(expr):
    if not isinstance(expr, list):
        return set()
    if expr[0] == "item":
        return {expr[1]}
    return set().union(*(items(arg) for arg in expr[1:]))


def evidence(expr, checks):
    """Keep only true disjuncts, including for nested conjunctions."""
    if expr[0] in ("and", "or"):
        parts = [evidence(arg, checks) for arg in expr[1:]]
        if expr[0] == "and" and not all(parts):
            return set()
        return set().union(*parts)
    return items(expr) if next(checks, None) else set()


BLOCKED = {
    "map": "Нужна режимная карта",
    "curve": "Нужна характеристика",
    "lag_s": "Нужны данные внутри часа",
    "running_sum": "Нужен состав работающих механизмов",
    "median15": "Нужны 15-минутные окна",
    "span15": "Нужны 15-минутные окна",
    "all_running15": "Нужны 15-минутные окна",
}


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
        self.references = {}

    def evaluate(self, expr, checks, issues):
        if not isinstance(expr, list):
            return expr
        op, *args = expr

        def run(arg):
            return self.evaluate(arg, checks, issues)

        if op == "item":
            tag = args[0]
            x = self.frame.get(tag, self.empty)
            if tag not in self.frame:
                issues.add("Нет привязки " + tag)
            elif pd.isna(x.iloc[-1]):
                issues.add("Нет значения " + tag)
            return x
        if op in BLOCKED:
            issues.add(BLOCKED[op])
            return self.empty.astype("boolean") if op == "all_running15" else self.empty
        if op == "z":
            key = str(args[0])
            x = run(args[0])
            if key not in self.references:
                prev = x.shift().rolling(BASE, min_periods=MIN_HISTORY)
                spread = prev.std(ddof=0)
                self.references[key] = (x - prev.mean()) / spread.where(spread > 1e-10)
            result = self.references[key]
            if pd.isna(result.iloc[-1]) and pd.notna(x.iloc[-1]):
                issues.add("Для z мало истории или нулевой разброс")
            return result
        if op == "abs":
            return abs(run(args[0]))
        if op == "sub":
            return run(args[0]) - run(args[1])
        if op in ("and", "or"):
            values = list(map(run, args))
            result = values[0]
            for v in values[1:]:
                result = (result & v) if op == "and" else (result | v)
            return result
        if op in SYMBOL:
            a, b = map(run, args)
            if not isinstance(a, pd.Series):
                a = pd.Series(a, index=self.frame.index)
            if not isinstance(b, pd.Series):
                b = pd.Series(b, index=self.frame.index)
            valid = a.notna() & b.notna()
            result = getattr(operator, op)(a, b).astype("boolean").where(valid)
            sign = 1 if op in ("gt", "ge") else -1
            margin = sign * (a - b)
            checks.append(
                {
                    "change24": number(margin.iloc[-1] - margin.iloc[-25])
                    if len(margin) > 24
                    else None,
                    "passed": bool(result.fillna(False).iloc[-1]),
                    "left": number(a.iloc[-1]),
                    "op": SYMBOL[op],
                    "right": number(b.iloc[-1]),
                    "margin": number(margin.iloc[-1]),
                }
            )
            return result
        minimum = args.pop(0) if op == "span_valid" else len(args)
        table = pd.concat(list(map(run, args)), axis=1)
        if op == "mean":
            return table.mean(axis=1, skipna=False)
        if op == "sum":
            return table.sum(axis=1, skipna=False)
        if op in ("span", "span_valid"):
            return (table.max(axis=1) - table.min(axis=1)).where(
                table.count(axis=1) >= minimum
            )
        raise ValueError(op)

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
            matched = (
                evidence(test["condition"], iter(c["passed"] for c in checks))
                if state
                else set()
            )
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
