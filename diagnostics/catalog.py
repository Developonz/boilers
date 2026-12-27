"""Compile the editable KA workbook. No Python or Excel formula evaluation."""

import re
from pathlib import Path

from openpyxl import load_workbook

from .expressions import Compiler, compile_condition

__all__ = ["compile_condition", "load_rules"]

TIMING = re.compile(r"^(сразу|2 × 15 мин|[≥>] \d+ мин)\s+(.+)$")


def load_rules(path=None):
    book = load_workbook(
        path or Path(__file__).with_name("KA_rules.xlsx"), read_only=True
    )
    rules = {}
    compiler = Compiler()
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
                    if not isinstance(formula, str):
                        raise TypeError("Формула должна быть текстом")
                    for line in formula.splitlines():
                        match = TIMING.fullmatch(line.strip())
                        if not match:
                            raise ValueError(
                                "Укажите выдержку перед условием, например «сразу»"
                            )
                        timing, condition = match.groups()
                        expr = compiler.compile(condition)
                        tests.append(
                            {
                                "formula": condition,
                                "timing": timing,
                                "condition": expr,
                                "items": sorted(set(expr.items())),
                            }
                        )
                except (ValueError, TypeError) as exc:
                    reason = f"Ошибка формулы в D{n}, проверка {len(tests) + 1} — {exc}"
                    tests = []
            if "отключено" in (status or "").lower() and not reason.startswith(
                "Ошибка формулы"
            ):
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
