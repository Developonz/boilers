"""Compile the editable KA workbook. No Python or Excel formula evaluation."""

import ast
import math
import re
from pathlib import Path

from openpyxl import load_workbook

from .bind_rules import parse

COMPARE = {ast.Gt: "gt", ast.Lt: "lt", ast.GtE: "ge", ast.LtE: "le"}
TAG = re.compile(r"\[([^\[\]\s]+)\]")
TIMING = re.compile(r"^(сразу|2 × 15 мин|[≥>] \d+ мин)\s+(.+)$")


def compile_condition(text):
    names = []

    def replace(match):
        names.append(match[1])
        return f"_sensor_{len(names)}"

    source = TAG.sub(
        replace, text.translate(str.maketrans({"−": "-", "≥": ">=", "≤": "<="}))
    )
    source = source.replace(" ИЛИ ", " or ").replace(" И ", " and ")

    def node(x):
        if isinstance(x, ast.Name) and re.fullmatch(r"_sensor_[1-9]\d*", x.id):
            return ["item", names[int(x.id[8:]) - 1]]
        if (
            isinstance(x, ast.Constant)
            and type(x.value) in (int, float)
            and math.isfinite(x.value)
        ):
            return x.value
        if (
            isinstance(x, ast.UnaryOp)
            and isinstance(x.op, ast.USub)
            and isinstance(x.operand, ast.Constant)
        ):
            return -node(x.operand)
        if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Sub):
            return ["sub", node(x.left), node(x.right)]
        if isinstance(x, ast.Compare) and len(x.ops) == 1 and type(x.ops[0]) in COMPARE:
            return [COMPARE[type(x.ops[0])], node(x.left), node(x.comparators[0])]
        if isinstance(x, ast.BoolOp):
            return ["and" if isinstance(x.op, ast.And) else "or", *map(node, x.values)]
        if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and not x.keywords:
            fn = x.func.id
            if fn in ("map", "curve") and x.args and isinstance(x.args[0], ast.Name):
                return [fn, x.args[0].id, *map(node, x.args[1:])]
            if fn in {
                "abs",
                "z",
                "mean",
                "sum",
                "span",
                "span_valid",
                "lag_s",
                "running_sum",
                "median15",
                "span15",
                "all_running15",
            }:
                return [fn, *map(node, x.args)]
        raise ValueError("Неизвестная операция")

    if "_sensor_" in text or len(text) > 4096:
        raise ValueError("Некорректная формула")
    expr = parse(node(ast.parse(source, mode="eval").body), lambda name: ["item", name])

    def contains_item(x):
        return isinstance(x, list) and (
            x[0] == "item" or any(map(contains_item, x[1:]))
        )

    def validate(x, logical):
        if isinstance(x, list):
            op, *args = x
            if (
                op in {"and", "or", "lt", "gt", "le", "ge", "all_running15"}
            ) != logical:
                raise ValueError("Проверьте сравнения")
            if op in {"z", "mean", "sum", "span", "span_valid"}:
                operands = args[1:] if op == "span_valid" else args
                if not all(contains_item(a) for a in operands):
                    raise ValueError("Ожидается выражение по датчикам")
            if op != "item":
                for arg in args:
                    validate(arg, op in {"and", "or"})
        elif logical:
            raise ValueError("Ожидается условие")

    validate(expr, True)
    if not names:
        raise ValueError("Нет ItemID")
    return expr


def load_rules(path=None):
    book = load_workbook(
        path or Path(__file__).with_name("KA_rules.xlsx"), read_only=True
    )
    rules = {}
    try:
        rows = book["Правила"].values
        if tuple(next(rows))[:2] != ("Правило", "Событие"):
            raise ValueError("Проверьте заголовок справочника")
        for n, row in enumerate(rows, 2):
            if not any(row):
                continue
            key, event, _, formula, notes, limits, calc, action, status, source = row[
                :10
            ]
            if (
                not re.fullmatch(r"KA[1-8]-[\w-]+", str(key))
                or key in rules
                or not event
            ):
                raise ValueError(f"Строка {n}, неверный или повторный ID {key}")
            tests = []
            reason = ""
            if not formula or str(formula).startswith("Из исходника"):
                reason = notes or "Нет привязки"
            else:
                try:
                    for line in formula.splitlines():
                        timing, condition = TIMING.fullmatch(line.strip()).groups()
                        tests.append(
                            {
                                "formula": condition,
                                "timing": timing,
                                "condition": compile_condition(condition),
                                "items": sorted(set(TAG.findall(condition))),
                            }
                        )
                except (
                    SyntaxError,
                    ValueError,
                    AttributeError,
                    IndexError,
                    RecursionError,
                    OverflowError,
                    TypeError,
                ):
                    reason = f"Ошибка формулы в D{n}, проверка {len(tests) + 1}"
                    tests = []
            if "отключено" in (status or "").lower():
                reason = status
            rules[key] = {
                "id": key,
                "boiler": int(key[2]),
                "event": event,
                "notes": notes,
                "restrictions": limits,
                "calculation": calc,
                "action": action,
                "status": status,
                "source": source,
                "reason": reason,
                "tests": tests,
            }
    finally:
        book.close()
    return list(rules.values())
