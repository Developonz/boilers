"""Validate an edited workbook before restarting data-service."""

import argparse
import json
import os
from pathlib import Path

from .catalog import load_rules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "book", nargs="?", type=Path, default=os.getenv("DIAGNOSTIC_BOOK")
    )
    parser.add_argument(
        "--rule", help="Показать формулу, ItemID и дерево выбранного правила"
    )
    args = parser.parse_args()
    try:
        rules = load_rules(args.book)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    errors = [r for r in rules if r["reason"].startswith("Ошибка формулы")]
    counts = [len(r["tests"]) for r in rules]
    print(
        f"Правил {len(rules)}, с условиями {sum(bool(n) for n in counts)}, условий {sum(counts)}, ошибок формул {len(errors)}"
    )
    for rule in errors:
        print(rule["id"], rule["reason"])
    if args.rule:
        selected = next((r for r in rules if r["id"] == args.rule), None)
        if selected is None:
            parser.error("Не найдено правило " + args.rule)
        print(
            json.dumps(
                selected,
                default=lambda expr: expr.to_dict(),
                ensure_ascii=False,
                indent=2,
            )
        )
    if errors or not rules:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
