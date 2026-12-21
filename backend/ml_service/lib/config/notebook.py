"""One chronological lifecycle; legacy fast/refit settings are intentionally absent."""

import ast
import json
import math
import os
from copy import deepcopy
from numbers import Real
from pathlib import Path

from .core import read_settings, resolve


def configure(cfg, rule_overrides=None):
    """Persist only effective notebook rules; keep base files and model semantics intact."""
    from ..preprocessing.rules import read_rules

    cfg = resolve(cfg)
    if rule_overrides and any((rule_overrides.get(k) for k in ("defaults", "sensors"))):
        rules = deepcopy(read_rules(cfg["sensor_rules"]))
        rules["defaults"] = {**rules.get("defaults", {}), **rule_overrides.get("defaults", {})}
        rules.setdefault("sensors", {})
        for sensor, options in rule_overrides.get("sensors", {}).items():
            rules["sensors"][sensor] = {**rules["sensors"].get(sensor, {}), **options}
        dest = Path(cfg["output"]) / "notebook_settings" / "sensor_rules.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")
        cfg["sensor_rules"] = str(dest.resolve())
    return cfg


def notebook_config(settings=None, rule_overrides=None):
    """Reload the base file and apply notebook overrides before each preparation."""

    cfg = read_settings(os.environ.get("BOILER_CONFIG_JSON", "incremental_settings.json"))
    cfg.update(settings or {})
    thresholds = cfg.get("run_thresholds", {})
    if not isinstance(thresholds, dict):
        raise ValueError('run_thresholds должен быть словарём: {"К-5": 140.0}')
    for unit, value in thresholds.items():
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or (not math.isfinite(float(value)))
        ):
            raise ValueError(f"run_thresholds[{unit!r}]: укажите конечное число, например 140.0")
    return configure(cfg, rule_overrides)


def check_preparation_thresholds(contexts, cfg):
    """Never present an old context as if it used the currently selected threshold."""
    from ..preprocessing.regimes import run_threshold

    for unit, c in contexts.items():
        selected = cfg["run_thresholds"].get(unit)
        expected = (
            float(selected)
            if selected is not None
            else run_threshold(
                c["frame"][c["load"]],
                c["frame"].get("Состояние"),
                c.get("preparation_reference_end", cfg["first_test"]),
                cfg["threshold_fraction"],
            )
        )
        if not math.isclose(float(c["threshold"]), expected, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(
                f"{unit}: текущий порог работы {expected:g}, но данные подготовлены с порогом {c['threshold']:g}. Повторите ячейку «Данные, режимы и события до обучения»."
            )


def saved_settings(path, names=("SETTINGS", "SENSOR_RULES"), *, on_expression="raise"):
    """Read literals only; opening a notebook never executes its cells."""
    if on_expression not in ("raise", "warn"):
        raise ValueError("on_expression must be raise or warn")
    path = Path(path)
    out = {}
    if not path.exists():
        return out
    for cell in json.loads(path.read_text(encoding="utf-8-sig")).get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    try:
                        out[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        message = (
                            "Настройка "
                            + target.id
                            + " содержит выражения; укажите её явно в DATA_SETTINGS."
                        )
                        if on_expression == "raise":
                            raise ValueError(message) from None
                        print(message)
    return out
