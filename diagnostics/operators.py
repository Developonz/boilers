"""Signatures and implementations for the hourly diagnostic language."""

import operator
from collections.abc import Callable
from dataclasses import dataclass
from functools import reduce
from typing import Literal

import pandas as pd

BASE = 168
MIN_HISTORY = 120
Kind = Literal["series", "number", "boolean", "name", "positive", "numeric"]


@dataclass(frozen=True, slots=True)
class Operator:
    inputs: tuple[Kind, ...]
    result: Kind
    function: Callable | None = None
    repeat_last: bool = False
    history: int = 0
    unavailable: str = ""
    symbol: str = ""
    direction: int = 1


OPERATORS: dict[str, Operator] = {}


def add(name: str, spec: Operator):
    if name in OPERATORS:
        raise ValueError(f"Оператор {name} уже зарегистрирован")
    if bool(spec.function) == bool(spec.unavailable):
        raise ValueError(f"{name} требует функцию или причину недоступности")
    OPERATORS[name] = spec


def register(name: str, *inputs: Kind, result: Kind = "series", **options):
    def decorate(function):
        add(name, Operator(inputs, result, function, **options))
        return function

    return decorate


register("abs", "numeric", result="numeric")(abs)
register("sub", "numeric", "numeric", result="numeric")(operator.sub)
for name, symbol, direction in (
    ("gt", ">", 1),
    ("ge", "≥", 1),
    ("lt", "<", -1),
    ("le", "≤", -1),
):
    register(
        name, "numeric", "numeric", result="boolean", symbol=symbol, direction=direction
    )(getattr(operator, name))


@register("and", "boolean", "boolean", result="boolean", repeat_last=True)
def conjunction(*values):
    return reduce(operator.and_, values)


@register("or", "boolean", "boolean", result="boolean", repeat_last=True)
def disjunction(*values):
    return reduce(operator.or_, values)


@register("z", "series", history=BASE)
def standardize(x):
    prev = x.shift().rolling(BASE, min_periods=MIN_HISTORY)
    spread = prev.std(ddof=0)
    return (x - prev.mean()) / spread.where(spread > 1e-10)


@register("mean", "series", repeat_last=True)
def average(*values):
    return pd.concat(values, axis=1).mean(axis=1, skipna=False)


@register("sum", "series", repeat_last=True)
def total(*values):
    return pd.concat(values, axis=1).sum(axis=1, skipna=False)


@register("span", "series", "series", repeat_last=True)
def span(*values):
    return span_valid(len(values), *values)


@register("span_valid", "positive", "series", repeat_last=True)
def span_valid(minimum, *values):
    table = pd.concat(values, axis=1)
    return (table.max(axis=1) - table.min(axis=1)).where(table.count(axis=1) >= minimum)


for name, reason in (
    ("map", "Нужна режимная карта"),
    ("curve", "Нужна характеристика"),
):
    add(name, Operator(("name", "series"), "series", unavailable=reason))
add(
    "lag_s",
    Operator(("series", "positive"), "series", unavailable="Нужны данные внутри часа"),
)
add(
    "running_sum",
    Operator(
        ("series",),
        "series",
        repeat_last=True,
        unavailable="Нужен состав работающих механизмов",
    ),
)
for name in ("median15", "span15", "all_running15"):
    logical = name == "all_running15"
    add(
        name,
        Operator(
            ("series",),
            "boolean" if logical else "series",
            repeat_last=logical,
            unavailable="Нужны 15-минутные окна",
        ),
    )
