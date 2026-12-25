"""Validate KA_rules.json and prepare a disabled import plan for one station.

python bind_rules.py --rule KA4-П02
python bind_rules.py --mapping mapping.csv --output plan.json
CSV columns: boiler,item_id,sensor_id. Boiler is 1..8, sensor_id is sensors.id.
Use only a verified crosswalk for the target station and database.
"""
import argparse
import csv
import json
import math
from pathlib import Path


def catalog(path):
    ids = {}
    reverse = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            boiler = int(row["boiler"])
            item = row["item_id"].strip()
            key = boiler, item
            sensor = int(row["sensor_id"])
            if not item or boiler not in range(1, 9) or sensor < 1:
                raise ValueError(f"Invalid mapping {key}")
            if ids.setdefault(key, sensor) != sensor or reverse.setdefault(sensor, key) != key:
                raise ValueError(f"Ambiguous mapping {key} / {sensor}")
    return ids


def parse(expr, resolve):
    """Parse a prefix expression without executing text from the workbook."""
    if type(expr) in (int, float) and math.isfinite(expr):
        return expr
    if not isinstance(expr, list) or not expr:
        raise ValueError(f"Invalid expression {expr!r}")
    op, *args = expr
    if op == "item" and len(args) == 1 and isinstance(args[0], str) and args[0]:
        return resolve(args[0])
    if op in {"map", "curve"} and len(args) == 2 and isinstance(args[0], str):
        return [op, args[0], parse(args[1], resolve)]
    if op in {"z", "abs", "median15", "span15"}:
        valid = len(args) == 1
    elif op in {"gt", "ge", "lt", "le", "sub", "lag_s"}:
        valid = len(args) == 2
    elif op in {"and", "or", "span"}:
        valid = len(args) >= 2
    elif op in {"mean", "sum", "running_sum", "all_running15"}:
        valid = bool(args)
    elif op == "span_valid":
        valid = bool(args) and type(args[0]) is int and 1 <= args[0] < len(args)
    else:
        valid = False
    if not valid:
        raise ValueError(f"Invalid operation {op!r} with {len(args)} arguments")
    return [op, *(parse(arg, resolve) for arg in args)]


def bind(rule, mapping):
    items = set()
    missing = set()

    def resolve(item):
        items.add(item)
        if mapping is None:
            return ["item", item]
        sensor = mapping.get((rule["boiler"], item))
        if sensor is None:
            missing.add(item)
            return None
        return ["sensor", sensor]

    tests = [dict(t, condition=parse(t["condition"], resolve)) for t in rule["tests"]]
    if sorted(items) != rule["inputs"] or bool(tests) == bool(rule["unresolved"]):
        raise ValueError(f"Inconsistent inputs for {rule['id']}")
    return dict(rule, enabled=False, missing_items=sorted(missing),
                tests=[] if missing else tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--rule")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.loads(Path(__file__).with_name("KA_rules.json").read_text(encoding="utf-8"))
    if data["schema"] != 1:
        parser.error("Unknown schema")
    mapping = catalog(args.mapping) if args.mapping else None
    rules = [bind(r, mapping) for r in data["rules"] if not args.rule or r["id"] == args.rule]
    if not rules or len({r["id"] for r in rules}) != len(rules):
        parser.error("Missing or duplicate rule")
    status = ("связь с БД не проверялась" if mapping is None else
              f"неполных сопоставлений {sum(bool(r['missing_items']) for r in rules)}")
    print(f"Правил {len(rules)}, с формулами {sum(bool(r['tests']) for r in rules)}, {status}")
    if args.rule:
        print(json.dumps(rules[0], ensure_ascii=False, indent=2))
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(dict(schema=1, rules=rules), stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
