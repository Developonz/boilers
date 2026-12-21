"""Artifacts Catalog."""

import json
from pathlib import Path

import pandas as pd


def read_report(path):
    """An empty optional report is a valid result, including a CRLF-only CSV."""
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def experiment_directories(cfg):
    rows = []
    for meta in sorted((Path(cfg["output"]) / "experiments").glob("*/experiment.json")):
        spec = json.loads(meta.read_text(encoding="utf-8"))
        for unit in spec["recipients"]:
            directory = meta.parent / unit
            if (directory / "prequential_errors.parquet").exists():
                rows.append(
                    dict(
                        experiment=meta.parent.name,
                        unit=unit,
                        method=spec["method"],
                        scenario=spec["scenario"],
                        variant=spec["variant"],
                        directory=directory,
                    )
                )
    return rows
