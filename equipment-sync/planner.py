"""Compute a deterministic reconciliation without changing the database."""

import re
from collections import defaultdict


def name_key(value):
    return " ".join(str(value or "").split()).casefold().replace("ё", "е")


def code_key(value):
    value = str(value or "").strip()
    return (value.lstrip("0") or "0") if value.isdecimal() else value


def boiler_number(name):
    match = re.search(
        r"(?<!\w)(?:[кk][аa]?|кот[её]л(?:оагрегат)?)\s*[-–№]?\s*0*(\d+)(?!\d)",
        str(name),
        re.IGNORECASE,
    )
    return int(match[1]) if match else None


def reconcile(data, state, *, skip_missing=False):
    skipped = []
    by_code = defaultdict(list)
    all_names = set()
    for sensor in state["sensors"]:
        all_names.update(name_key(sensor[k]) for k in ("name", "source_column"))
        if sensor["kod_itemopc"]:
            by_code[code_key(sensor["kod_itemopc"])].append(sensor)
    by_name = defaultdict(list)
    for s in state["sensors"]:
        if s["kod_itemopc"]:
            for key in {name_key(s["name"]), name_key(s["source_column"])} - {""}:
                by_name[key].append(s)
    boilers = {
        b["id"]: boiler_number(b["name"]) or boiler_number(b["external_id"])
        for b in state["boilers"]
    }
    by_equipment = defaultdict(list)
    for e in state["equipment"]:
        by_equipment[e["boiler_id"], code_key(e["external_id"])].append(e)
    linked = defaultdict(set)
    for link in state["links"]:
        linked[link["sensor_id"]].add(link["equipment_id"])

    rejected = list(data["errors"])
    selected = {}
    wanted = {}
    by_external = {b["external_id"]: b["id"] for b in state["boilers"]}
    for code, ka in data.get("scopes", {}).items():
        if ka not in by_external:
            rejected.append(["Оборудование", code, ka, "Неизвестный ka_id"])
        else:
            wanted[by_external[ka], code] = data["catalog"][code]
    for row in data["rows"]:
        number = boiler_number(row["name"])
        candidates = [
            s
            for s in by_name[name_key(row["name"])]
            if (not row["code"] or code_key(row["code"]) == code_key(s["kod_itemopc"]))
            and (
                not number
                or not boilers[s["boiler_id"]]
                or number == boilers[s["boiler_id"]]
            )
        ]
        if len(candidates) != 1:
            named = by_name[name_key(row["name"])]
            coded = [
                item
                for item in by_code[code_key(row["code"])]
                if not number or boilers[item["boiler_id"]] in (None, number)
            ]
            missing = False
            if candidates:
                reason = f"Неоднозначный датчик, совпадений {len(candidates)}"
            elif number and number not in boilers.values():
                reason = f"Не найден котёл КА-{number}"
            elif named and coded:
                reason = "Название и код указывают на разные датчики или котлы"
            elif named:
                reason = "Название найдено, проверьте котёл и код. В БД " + ", ".join(
                    f"КА-{boilers[item['boiler_id']]} / {item['kod_itemopc']}"
                    for item in named[:5]
                )
            elif name_key(row["name"]) in all_names:
                reason = "Датчик найден по названию, но в БД нет кода OPC"
            elif coded:
                reason = "Код найден, другое название в БД: " + ", ".join(
                    str(item["name"]) for item in coded[:5]
                )
            elif (
                not number
                or not row["code"]
                or list(boilers.values()).count(number) != 1
            ):
                reason = (
                    "Нет совпадения, для проверки нужны однозначный котёл и код датчика"
                )
            else:
                reason = f"КА-{number}: нет кода на котле и нет совпадения по названию на станции"
                missing = True
            target = skipped if missing and skip_missing else rejected
            target.append([row["ref"], row["code"], row["name"], reason])
            continue
        s = candidates[0]
        sid = s["id"]
        codes = sorted(set(row["equipment"]))
        if sid in selected and selected[sid][1] != codes:
            rejected.append(
                [
                    row["ref"],
                    row["code"],
                    row["name"],
                    "Разные списки для одного датчика",
                ]
            )
            continue
        selected[sid] = (s["boiler_id"], codes)
        for code in codes:
            ka = data.get("scopes", {}).get(code)
            if ka and by_external.get(ka) != s["boiler_id"]:
                rejected.append(
                    [row["ref"], code, ka, "Датчик и оборудование разных котлов"]
                )
            wanted[s["boiler_id"], code] = data["catalog"][code]

    create, update, add, remove, changed = [], [], [], [], set()
    identifiers = {}
    for (bid, code), name in sorted(wanted.items()):
        items = by_equipment[bid, code_key(code)]
        if len(items) > 1:
            rejected.append([bid, code, name, "Несколько объектов в БД с этим кодом"])
            continue
        if not items:
            create.append([bid, code, name])
            changed.add(bid)
        else:
            item = items[0]
            identifiers[bid, code] = item["id"]
            if (item["external_id"], item["name"]) != (code, name):
                update.append([code, name, item["id"]])
                changed.add(bid)

    for sid, (bid, codes) in sorted(selected.items()):
        keep = set()
        for code in codes:
            eid = identifiers.get((bid, code))
            if eid in linked[sid]:
                keep.add(eid)
            else:
                add.append([sid, bid, code])
                changed.add(bid)
        for eid in sorted(linked[sid] - keep):
            remove.append([sid, eid])
            changed.add(bid)
    return {
        "create": create,
        "update": update,
        "add": add,
        "remove": remove,
        "changed": sorted(changed),
        "expected": {k: v[1] for k, v in selected.items()},
        "skipped_sensors": skipped,
        "errors": rejected,
    }
