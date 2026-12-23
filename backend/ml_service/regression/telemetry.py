"""Read model inputs from a bounded hourly telemetry window."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from shared.profiling import measure_stage
from shared.telemetry.access import file_version

from .types import FEATURE_RX, LABEL_COLS, TIME_COL, DataUnavailable


def resolve_hourly_path(base_dir: Path, configured: str) -> Path:
    """HOURLY_PATH (абсолютный или от папки дашборда), иначе data/hourly.parquet или первый hourly.parquet в data/."""
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else base_dir / path
    default = base_dir / "data" / "hourly.parquet"
    if default.exists():
        return default
    found = sorted((base_dir / "data").glob("**/hourly.parquet"))
    return found[0] if found else default


def read_hourly(
    path: Path, numeric_columns=None, columns=None, start=None, end=None, *, source_version=None
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Часовая таблица: время в индексе (сетка 1 ч), только сами датчики (без __min/__max/…, служебных и меток)."""
    from shared.telemetry.access import parquet_columns, read_telemetry

    names = parquet_columns(path)
    if TIME_COL not in names:
        raise DataUnavailable(f"В {path.name} нет столбца времени «{TIME_COL}»")
    cols = [
        c
        for c in names
        if c == TIME_COL or not (FEATURE_RX.search(c) or c.startswith("_") or c in LABEL_COLS)
    ]
    if columns is not None:
        columns = set(columns)
        cols = [c for c in cols if c == TIME_COL or str(c).strip() in columns]
    from shared.telemetry.postgres_source import PostgresTelemetry

    if isinstance(path, PostgresTelemetry) and (start is not None or end is not None):
        version = source_version or file_version(path)
        with measure_stage("telemetry", excluding=("postgres",)):
            df = path.read(cols, start=start, end=end)
        if not path.matches_window(version, end):
            raise DataUnavailable("Телеметрия обновилась во время чтения. Повторите запрос.")
    else:
        df = read_telemetry(path, columns=cols).copy()
    df.columns = [
        str(c).strip() for c in df.columns
    ]  # пробелы в конце имён — как при обучении (k2_lib их обрезает)
    df = df.loc[:, ~df.columns.duplicated()]
    stamps = pd.to_datetime(df.pop(TIME_COL), errors="coerce")
    df.index = pd.DatetimeIndex(stamps).round("1h")
    df = df[df.index.notna()]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if start is not None or end is not None:
        df = df.loc[start:end]
    df = df.asfreq("1h")
    df.index.name = TIME_COL
    # Roles/scaler, rather than the Parquet storage type, determine which
    # model inputs are numeric. Match legacy training: decimal commas are
    # accepted; OPC status text and infinities become missing observations.
    # Do not apply this conversion to categorical mechanism states.
    for c in set(numeric_columns or ()) & set(df.columns):
        values = df[c]
        if not pd.api.types.is_numeric_dtype(values):
            values = pd.to_numeric(
                values.astype(str)
                .str.replace("\xa0", "", regex=False)
                .str.replace(" ", "", regex=False)
                .str.replace(",", ".", regex=False),
                errors="coerce",
            )
        df[c] = values.astype("float64").replace([np.inf, -np.inf], np.nan)
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    text = [c for c in df.columns if c not in set(numeric)]
    for c in numeric:
        df[c] = df[c].astype("float64")
    for c in text:
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    return df, numeric, text
