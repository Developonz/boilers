"""One declared steam-load value for station cards and boiler details."""

import re
import unicodedata

import numpy as np
import pandas as pd


def _name(value):
    text = unicodedata.normalize("NFKC", str(value)).casefold().replace("ё", "е")
    text = re.sub(r"^[кk][аa]?\s*[-–]?\s*(\d+)\s*", r"ка-\1 ", text)
    return " ".join(text.split())


def _physical_sources(model, configured):
    if configured:
        return list(configured)
    definition = model.cfg.get("load_definition") or {}
    if definition.get("raw_sources"):
        return list(definition["raw_sources"])
    column = model.run_col
    normalized = _name(column)
    # Specifically identified historical role mistakes: display only. Frozen
    # models retain their original inputs until a fresh training.
    if normalized == "ка-3 расход острого пара на 4 ст. пароперегревателя":
        return ["KA-3 Расход острого пара за котлом нитка Б"]
    match = re.fullmatch(r"ка-([5-8]) (?:f|расход) перегретого пара нитка а", normalized)
    if match:
        prefix = f"KA-{match[1]} F перегретого пара нитка "
        return [prefix + "А", prefix + "Б"]
    return [column]


def _resolve_sources(frame, sources):
    lookup = {}
    for column in frame:
        lookup.setdefault(_name(column), []).append(column)
    resolved = []
    for source in sources:
        hits = [source] if source in frame else lookup.get(_name(source), [])
        if len(hits) != 1 or hits[0] in resolved:
            return None
        resolved.append(hits[0])
    return resolved


def steam_load(frame, at, model, configured=None):
    """Read the selected hour; missing components never borrow another flow/hour."""
    sources = _physical_sources(model, configured)
    resolved = _resolve_sources(frame, sources)
    if resolved is None:
        return dict(value=None, sources=sources)
    if at not in frame.index:
        return dict(value=None, sources=resolved)
    values = frame.loc[at, resolved]
    values = pd.to_numeric(values.astype(str).str.replace("\xa0", "", regex=False)
                           .str.replace(" ", "", regex=False)
                           .str.replace(",", ".", regex=False), errors="coerce")
    total = float(values.sum()) if np.isfinite(values.to_numpy(dtype=float)).all() else None
    return dict(value=total, sources=resolved)


def add_model_load(frame, model):
    """Materialize a declared derived input for a newly trained model's UI."""
    definition = model.cfg.get("load_definition") or {}
    if not definition:
        return frame
    sources = definition.get("raw_sources", [])
    if not sources:
        raise ValueError("В пакете составной нагрузки не указаны raw_sources")
    columns = _resolve_sources(frame, sources)
    if columns is None:
        return frame.assign(**{model.run_col: np.nan})
    values = frame.reindex(columns=columns).apply(lambda col: pd.to_numeric(
        col.astype(str).str.replace("\xa0", "", regex=False).str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False), errors="coerce"))
    total = values.replace([np.inf, -np.inf], np.nan).sum(axis=1, min_count=len(columns))
    return frame.assign(**{model.run_col: total})
