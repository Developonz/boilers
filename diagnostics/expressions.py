"""Compile text into immutable nodes shared within one workbook."""

import ast
import math
import re
from dataclasses import dataclass

from .operators import OPERATORS, Kind

COMPARE = {ast.Gt: "gt", ast.Lt: "lt", ast.GtE: "ge", ast.LtE: "le"}
TAG = re.compile(r"\[([^\[\]\s]+)\]")


@dataclass(frozen=True, slots=True)
class Expression:
    op: str
    args: tuple["Expression", ...]
    kind: Kind
    value: str | int | float | None = None
    history: int = 0

    def items(self):
        if self.op == "item":
            yield self.value
        for child in self.args:
            yield from child.items()

    def to_dict(self):
        if not self.args:
            return {self.op: self.value}
        return {"operator": self.op, "args": [a.to_dict() for a in self.args]}


def call(op, args):
    spec = OPERATORS.get(op)
    if spec is None:
        raise ValueError(f"Неизвестная функция {op}")
    n = len(spec.inputs)
    if len(args) < n or (len(args) > n and not spec.repeat_last):
        raise ValueError(
            f"{op} ожидает {'минимум ' if spec.repeat_last else ''}{n} арг., получено {len(args)}"
        )
    for i, arg in enumerate(args):
        expected = spec.inputs[min(i, n - 1)]
        valid = arg.kind == expected
        if expected == "numeric":
            valid = arg.kind in ("series", "number")
        elif expected == "positive":
            valid = type(arg.value) is int and arg.value > 0
        if not valid:
            raise ValueError(f"{op}, аргумент {i + 1} должен иметь тип {expected}")
    if op == "span_valid" and args[0].value >= len(args):
        raise ValueError("span_valid требует больше значений, чем передано")
    series = any(a.kind == "series" for a in args)
    if spec.symbol and not series:
        raise ValueError("Сравнение должно зависеть от датчика")
    result = spec.result
    if result == "numeric":
        result = "series" if series else "number"
    return Expression(
        op, tuple(args), result, history=spec.history + max(a.history for a in args)
    )


def constant(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Ожидается конечное число")
    return Expression("constant", (), "number", value)


def from_prefix(expr):
    """Compatibility with previously exported prefix arrays."""
    if not isinstance(expr, list):
        return constant(expr)
    op, *args = expr
    if op == "item":
        return Expression("item", (), "series", args[0])
    return call(
        op,
        [
            Expression("name", (), "name", a) if isinstance(a, str) else from_prefix(a)
            for a in args
        ],
    )


class Compiler:
    def __init__(self):
        self.nodes = {}

    def compile(self, text):
        if (
            not isinstance(text, str)
            or len(text) > 4096
            or "_sensor_" in text
            or "#" in text
            or "\\" in text
        ):
            raise ValueError("Недопустимая формула")
        names = {}

        def replace(match):
            key = f"_sensor_{len(names)}"
            names[key] = match[1]
            return key

        source = TAG.sub(replace, text.strip()).translate(
            str.maketrans({"−": "-", "≥": ">=", "≤": "<="})
        )
        source = re.sub(r"\bИЛИ\b", "or", source)
        source = re.sub(r"\bИ\b", "and", source)
        try:
            tree = ast.parse(source, mode="eval")
            if sum(1 for _ in ast.walk(tree)) > 1024:
                raise ValueError("Слишком много операций")
            expr = self._node(tree.body, names, 0)
        except (SyntaxError, RecursionError, OverflowError) as exc:
            raise ValueError(
                "Проверьте синтаксис, скобки и числовые константы"
            ) from exc
        if expr.kind != "boolean" or not names:
            raise ValueError("Требуется логическое условие с ItemID")
        return expr

    def _node(self, x, names, depth):
        if depth > 64:
            raise ValueError("Слишком глубокое выражение")

        def child(arg):
            return self._node(arg, names, depth + 1)

        if isinstance(x, ast.Name):
            expr = (
                Expression("item", (), "series", names[x.id])
                if x.id in names
                else Expression("name", (), "name", x.id)
            )
        elif isinstance(x, ast.Constant):
            expr = constant(x.value)
        elif (
            isinstance(x, ast.UnaryOp)
            and isinstance(x.op, ast.USub)
            and isinstance(x.operand, ast.Constant)
        ):
            expr = constant(-constant(x.operand.value).value)
        elif isinstance(x, ast.BinOp) and isinstance(x.op, ast.Sub):
            expr = call("sub", [child(x.left), child(x.right)])
        elif (
            isinstance(x, ast.Compare) and len(x.ops) == 1 and type(x.ops[0]) in COMPARE
        ):
            expr = call(
                COMPARE[type(x.ops[0])], [child(x.left), child(x.comparators[0])]
            )
        elif isinstance(x, ast.BoolOp):
            expr = call(
                "and" if isinstance(x.op, ast.And) else "or", list(map(child, x.values))
            )
        elif (
            isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and not x.keywords
        ):
            expr = call(x.func.id, list(map(child, x.args)))
        else:
            raise ValueError("Недопустимая операция или цепочка сравнений")
        return self.nodes.setdefault(expr, expr)


def compile_condition(text):
    return Compiler().compile(text)
