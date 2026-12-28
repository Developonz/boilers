"""Offline study of operating modes and rule-based admission for notebook 08."""

import hashlib
import json
import re
from pathlib import Path

import openpyxl
import pandas as pd
import pyarrow.parquet as pq

from ..config import detector_config, notebook_config, saved_settings
from ..models.aakr_memory import operating_counts
from ..preprocessing.schema import canonical_name, read_roles
from .zone_comparison import ZoneComparison


def load_catalog(source, root, units, output):
    """Create an isolated role workbook. Preserve steam flow as a monitored signal."""
    book = openpyxl.load_workbook(source)
    audit = []
    for unit in units:
        sheet = book[unit.replace("К-", "КА-")]
        path = root / unit / "hourly.parquet"
        headers = pq.read_schema(path).names
        reduced = "расход приведенной нагрузки"
        found = [c for c in headers if canonical_name(c, unit) == reduced]
        if len(found) > 1:
            raise ValueError(f"{unit}: несколько каналов приведённой нагрузки {found}")
        rows = [r for r in sheet.iter_rows(min_row=2) if r[0].value]
        old = [r for r in rows if r[1].value == "нагрузка"]
        if found:
            matching = [r for r in rows if canonical_name(r[0].value, unit) == reduced]
            if len(matching) > 1:
                raise ValueError(f"{unit}: дубли нагрузки в Excel")
            for row in old:
                row[1].value = "проверять"
                row[2].value = canonical_name(row[0].value, unit)
            if matching:
                row = matching[0]
                row[0].value, row[1].value, row[2].value = found[0], "нагрузка", reduced
            else:
                sheet.append([found[0], "нагрузка", reduced])
        audit.append(
            {
                "unit": unit,
                "source": found[0] if found else " + ".join(r[0].value for r in old),
                "fallback": not found,
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    # XLSX stores timestamps. Avoid invalidating model checkpoints on an unchanged rerun.
    fingerprint = output.with_suffix(".sha256")
    digest = hashlib.sha256(
        Path(source).read_bytes() + json.dumps(audit, sort_keys=True).encode()
    ).hexdigest()
    if not (
        output.exists()
        and fingerprint.exists()
        and fingerprint.read_text()
        == digest + hashlib.sha256(output.read_bytes()).hexdigest()
    ):
        book.save(output)
        fingerprint.write_text(digest + hashlib.sha256(output.read_bytes()).hexdigest())
    book.close()
    for unit in units:
        keys = [r["key"] for r in read_roles(output, unit) if r["role"] == "load"]
        if not keys:
            raise ValueError(f"{unit}: нет нагрузки")
    return pd.DataFrame(audit)


def balance_candidates(columns, unit):
    return [
        c
        for c in columns
        if canonical_name(c, unit) == "небаланс пар/вода"
        and re.search(r"средн\w*\s+10\s*мин", c, re.IGNORECASE)
    ]


def mill_channels(names, num):
    """Only actual motor currents and temperatures from the same mill."""
    groups = {}
    for name in names:
        text = " ".join(name.lower().split())
        text = re.sub(
            r"^[кk][аa][- ]?(\d+)\s+",
            lambda m: "" if m[1] == str(num) else "other ",
            text,
        )
        match = re.fullmatch(
            r"(ток двигателя|[тt] аэросмеси) (ммт|мв|псу)[ -]*(\d+)([а-я])(?: (.*))?",
            text,
        )
        if not match or match[3] != str(num):
            continue
        kind, family, _, letter, point = match.groups()
        if kind == "ток двигателя":
            if point:
                continue
            role = "feeder" if family == "псу" else "mill"
        elif family != "псу":
            role = "temperature"
        else:
            continue
        groups.setdefault(letter, {}).setdefault(role, []).append(name)
    for letter, channels in groups.items():
        if len(channels.get("mill", [])) != 1 or len(channels.get("feeder", [])) != 1:
            continue
        motor = channels["mill"][0]
        for temp in channels.get("temperature", []):
            if ("ммт" in motor.lower()) == ("ммт" in temp.lower()):
                yield letter, motor, channels["feeder"][0], temp


def mill_checks(context, num):
    from diagnostics.catalog import compile_condition
    from diagnostics.hourly import Engine

    bindings = []
    frame = {}
    for i, (letter, motor, feeder, temp) in enumerate(
        mill_channels(context["aliases"], num)
    ):
        names = [motor, feeder, temp]
        keys = [context["aliases"][name] for name in names]
        if not all(key in context["cleaned"] for key in keys):
            continue
        tags = [f"{prefix}{i}" for prefix in ("I", "P", "A")]
        for key, tag in zip(keys, tags):
            frame[tag] = context["cleaned"][key]
        bindings.append(
            {
                "letter": letter,
                "motor": motor,
                "feeder": feeder,
                "temperature": temp,
                "tags": tags,
            }
        )
    if not frame:
        return {}, []
    engine = Engine(pd.DataFrame(frame))
    outputs = {}
    for binding in bindings:
        i, p, a = [f"z([{tag}])" for tag in binding.pop("tags")]
        for code, formula in {
            "М01": f"({i} > 3) И (abs({p}) ≤ 2) И ({a} < -2)",
            "М02": f"({a} > 3) И (({i} < -2) ИЛИ ({p} < -2))",
        }.items():
            values = engine.evaluate(compile_condition(formula), [], set())
            outputs[code] = values if code not in outputs else outputs[code] | values
    return outputs, bindings


def diagnostics_for(context, catalog, mapping, folder, screen, consecutive):
    from diagnostics.audit import read_unit
    from diagnostics.hourly import Engine

    unit = context["unit"]
    path = Path(context["path"])
    num = int(unit.split("-")[-1])
    rules = [r for r in catalog if r["boiler"] == num]
    index = context["frame"].index
    try:
        raw, audit = read_unit(path.parents[1], num, rules, mapping)
        if raw.index.has_duplicates:
            raise ValueError(f"{unit}: повторные часы телеметрии")
        raw = raw.reindex(index)
    except FileNotFoundError as exc:
        print(unit, exc, "Доступны только проверки по именам.")
        raw = pd.DataFrame(index=index)
        audit = pd.DataFrame(columns=["boiler", "item_id", "column", "status"])
    engine = Engine(raw)
    sensors = balance_candidates(pq.read_schema(path).names, unit)
    key = "небаланс пар/вода"
    proxy = (
        len(sensors) == 1
        and context["aliases"].get(sensors[0]) == key
        and key in context["cleaned"]
    )
    results, details = {}, []
    mills, bindings = mill_checks(context, num)
    for rule in rules:
        rid = rule["id"]
        code = rid.split("-", 1)[1]
        reason = rule["reason"]
        values = engine.history(rule)
        if (
            code in ("Б01", "Б02")
            and not rule["tests"]
            and reason == "Нет ItemID текущего небаланса"
            and proxy
        ):
            threshold = 10 if code == "Б01" else 30
            x = context["cleaned"][key]
            values = x.ge(threshold).astype("boolean").where(x.notna())
            reason = f"Часовой прокси ≥ {threshold} т/ч по {sensors[0]}. Выдержка не подтверждена"
        elif (
            code in mills
            and "отключено" not in reason.lower()
            and not reason.startswith("Ошибка")
            and (
                not rule["tests"]
                or (
                    not reason
                    and not any(set(t["items"]) <= set(raw) for t in rule["tests"])
                )
            )
        ):
            values = mills[code]
            reason = "Часовая проверка по названиям, только сопоставленные точки. См. mills.csv"
        elif rule["tests"]:
            missing = sorted(
                {t for b in rule["tests"] for t in b["items"] if t not in raw}
            )
            if missing:
                reason += " Нет привязки " + ", ".join(missing)
        results[rid] = values
        details.append(
            {"unit": unit, "rule": rid, "event": rule["event"], "note": reason}
        )
    history = pd.DataFrame(results, index=index).astype("boolean")
    working = context["eligible"] & context["frame"]["Состояние"].eq("Работа")
    selected = [
        key for key in history if key in screen or key.split("-", 1)[1] in screen
    ]
    if not selected:
        raise ValueError(f"{unit}: не найдены правила для отбора")
    checked = history.where(working, axis=0)
    for row in details:
        x = checked[row["rule"]]
        active = x.fillna(False)
        row.update(
            checked=int(x.count()),
            hits=int(active.sum()),
            episodes=int((active & ~active.shift(fill_value=False)).sum()),
            admission=row["rule"] in selected,
        )
    hits = checked[selected].fillna(False).astype(int)
    reject = (
        hits.rolling(consecutive, min_periods=consecutive)
        .sum()
        .ge(consecutive)
        .any(axis=1)
    )
    context["rule_rejected"] = reject
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(bindings, columns=["letter", "motor", "feeder", "temperature"]).to_csv(
        folder / "mills.csv", index=False, encoding="utf-8-sig"
    )
    history.to_parquet(folder / "rule_hours.parquet")
    audit.to_csv(folder / "rule_mapping.csv", index=False, encoding="utf-8-sig")
    states = [k for k, v in context["roles"].items() if v == "state"]
    counts = operating_counts(context["cleaned"], states)
    labels = pd.DataFrame(
        {
            "working": working,
            "load": context["cleaned"][context["load"]],
            "rules_checked": checked.count(axis=1),
            "rules_hit": checked.sum(axis=1, min_count=1),
            "screen_checked": checked[selected].count(axis=1),
            "rejected": reject,
        },
        index=index,
    )
    for value, name in [(0, "green"), (1, "yellow"), (2, "red")]:
        labels[name] = context["zones"].eq(value).sum(axis=1)
    labels.join(counts.add_prefix("on_")).to_parquet(folder / "admission.parquet")
    return details


def prepare(
    root,
    output,
    units,
    first_test,
    workbook,
    book,
    mapping,
    screen=("Б01", "Б02"),
    consecutive=1,
    exclude_yellow=False,
    calibration=False,
):
    from diagnostics.catalog import load_rules

    root, output = Path(root).resolve(), Path(output).resolve()
    if type(consecutive) is not int or consecutive < 1:
        raise ValueError("Нужно целое число часов ≥ 1")
    sensor_file = output / "roles.xlsx"
    loads = load_catalog("sensor_roles.xlsx", root, units, sensor_file)
    loads.to_csv(output / "loads.csv", index=False, encoding="utf-8-sig")
    settings = saved_settings(
        next(Path(".").glob("02_Регрессоры.ipynb")),
        names=("SETTINGS", "PROFILE", "SENSOR_RULES"),
    )
    cfg = dict(settings["SETTINGS"])
    cfg.update(
        groups={u: [u] for u in units},
        data_root=str(root),
        data_paths={},
        first_test=first_test,
        sensor_file=str(sensor_file),
        models=["AAKR"],
        scenarios=["local"],
        feature_sets=["conditions"],
        aakr_policy={
            **cfg.get("aakr_policy", {}),
            "enabled": True,
            "spread_mode": "statistical",
            "memory_selection": "representative",
            "regime_gate": False,
            "operating_counts": True,
            "stable_context": True,
        },
    )
    profile = {**settings["PROFILE"], "allow_small_samples": False}
    cfg = detector_config(notebook_config(cfg, settings.get("SENSOR_RULES")), profile)
    study = ZoneComparison.prepare(
        cfg,
        workbook,
        output,
        exclude_yellow=exclude_yellow,
        calibration_methods=["baseline", "green_only", "zone_optimized"]
        if calibration
        else ["baseline"],
    )
    catalog = load_rules(book)
    mistakes = [
        r["reason"] for r in catalog if r["reason"].startswith("Ошибка формулы")
    ]
    if mistakes:
        raise ValueError(mistakes)
    summary = []
    identity = hashlib.sha256(study.identity.encode())
    for unit, c in study.contexts.items():
        folder = study.output / "audit" / unit
        summary.extend(
            diagnostics_for(c, catalog, Path(mapping), folder, screen, consecutive)
        )
        identity.update(
            pd.util.hash_pandas_object(c["rule_rejected"]).to_numpy().tobytes()
        )
    report = pd.DataFrame(summary)
    for code in screen:
        if not (report.rule.eq(code) | report.rule.str.endswith("-" + code)).any():
            raise ValueError(f"Неизвестный код отбора {code}")
    report.to_csv(study.output / "rule_audit.csv", index=False, encoding="utf-8-sig")
    unavailable = report[report.admission].groupby("unit").checked.sum()
    if unavailable.eq(0).any():
        print(
            "Внимание, нет проверок отбора у",
            unavailable[unavailable.eq(0)].index.tolist(),
        )
    if not report.loc[report.admission, "checked"].sum():
        raise ValueError(
            "Нет ни одного проверенного условия отбора. См. rule_audit.csv"
        )
    base = study.configs["baseline"]
    study.configs["reference"] = {
        **base,
        "output": str(study.output / "reference"),
        "aakr_policy": {
            **base["aakr_policy"],
            "stable_context": False,
            "operating_counts": False,
        },
    }
    for name, config in list(study.configs.items()):
        if name.split("__")[0] != ("sensor" if workbook is not None else "baseline"):
            continue
        dest = "rules" + name[len(name.split("__")[0]) :]
        study.configs[dest] = {
            **config,
            "output": str(study.output / dest),
            "zone_policy": {
                **config["zone_policy"],
                "branch": "sensor",
                "rule_screen": True,
                "base_branch": "rules",
            },
        }
    if "hour" in study.configs and not study.summary().hour_remaining.any():
        print("По зонам не осталось ни одного часа. Ветку hour пропускаем.")
        study.configs = {
            k: v for k, v in study.configs.items() if k.split("__")[0] != "hour"
        }
    identity.update(json.dumps(study.configs, sort_keys=True, default=str).encode())
    study.identity = identity.hexdigest()
    return study, loads, report
