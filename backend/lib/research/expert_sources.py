"""Restore the preparation belonging to archived predictions, never fit/predict."""

import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

from ..inference.loader import load_detector


def restore_review_source(folder, context, current_cfg):
    """Use verified frozen code, aliases, rules and regime settings of that export.

    Current sensor_roles.xlsx is only used to classify otherwise unused channels;
    it never overrides the trained model's roles or the original load definition.
    The caller must still verify the complete saved scoring fingerprint.
    """
    model = load_detector(folder)
    namespace = model.__class__.__module__.split(".")[0]
    schema = importlib.import_module(namespace + ".preprocessing.schema")
    catalog_type = importlib.import_module(namespace + ".preprocessing.catalog").SourceCatalog
    runtime = sys.modules[model.__class__.__module__]
    unit = context["unit"]
    aliases = model.cfg.get("input_aliases", {})
    current_rows = context.get("original_roles", [])
    rows = []
    for original, key in aliases.items():
        matches = [r for r in current_rows if r["original"] == original]
        fallback = matches[0]["role"] if matches else "target"
        if fallback == "exclude":
            fallback = "target"
        rows.append(dict(original=original, key=key, declared_key=key,
                         role=model.roles.get(key, fallback),
                         units=model.declared_units.get(key, "")))
    known = {r["key"] for r in rows}
    for key, role in model.roles.items():
        if key not in known:
            rows.append(dict(original=key, key=key, declared_key=key, role=role,
                             units=model.declared_units.get(key, "")))
    definition = getattr(model, "load_definition", None)
    if definition:
        for row in rows:
            if row["key"] == definition["column"]:
                row["sources"] = definition["raw_sources"]
    # These paths serve only source IO/provenance. Numerical settings and sensor
    # rules come from the model; nothing reads the current rule file's contents.
    with tempfile.TemporaryDirectory(prefix="expert-preparation-") as temporary:
        rules = Path(temporary) / "rules.json"
        rules.write_text(json.dumps(model.rules, ensure_ascii=False), encoding="utf-8")
        cfg = {**model.config, "groups": {"saved": [unit]},
               "data_paths": {unit: context["path"]},
               "sensor_file": current_cfg["sensor_file"], "sensor_rules": str(rules),
               "output": temporary}
        catalog = catalog_type(cfg)
        catalog.schema = SimpleNamespace(
            read=lambda selected: [dict(r) for r in rows],
            align_load_roles=schema.align_load_roles,
            map_frame=schema.map_frame,
        )
        restored, issues = catalog.load(strict=False)
        if issues or unit not in restored:
            raise ValueError("Не удалось восстановить исходную подготовку: " + str(issues))
        prepared = restored[unit]
        # Transfer/group exports can use donor regime parameters. Preserve them
        # instead of estimating recipient parameters from the current source.
        exact = runtime.prepare_unit(prepared["frame"], model.roles, unit, model.config,
                                     model.rules, threshold=model.threshold,
                                     regime_spec=model.regime_spec)
        prepared.update(exact)
        prepared["declared_units"] = model.declared_units
        prepared["aliases"] = aliases
        prepared["original_roles"] = rows
        if definition:
            prepared["load_definition"] = definition
    return dict(model.config), prepared
