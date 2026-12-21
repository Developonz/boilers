"""Resolve legacy OPC identifiers independently of equipment names."""

from pathlib import Path

import pandas as pd


class SensorIds:
    """OPC identifiers are independent of the equipment name lookup."""

    def __init__(self, path):
        self.path, self._stamp, self._ids = Path(path), None, {}

    def __call__(self, column, prefix=""):
        if not self.path.exists():
            return None
        stat = self.path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp != self._stamp:
            for encoding in ("utf-8-sig", "cp1251"):
                try:
                    data = pd.read_csv(self.path, encoding=encoding, dtype=str)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError("Не удалось прочитать файл OPC-сопоставления")
            columns = {str(c).strip().casefold(): c for c in data}
            id_column = next(
                (
                    columns[c]
                    for c in (
                        "kod_itemopc",
                        "kod itemopc",
                        "kod",
                    )
                    if c in columns
                ),
                None,
            )
            self._ids = {}
            if id_column and "Наименование OPC-показателя" in data:
                for _, row in data.iterrows():
                    if pd.notna(row[id_column]) and pd.notna(row["Наименование OPC-показателя"]):
                        self._ids[
                            " ".join(row["Наименование OPC-показателя"].casefold().split())
                        ] = row[id_column].strip()
            self._stamp = stamp
        short = (
            column[len(prefix) :].lstrip(" :._-")
            if prefix and column.startswith(prefix)
            else column
        )
        return next(
            (
                self._ids[k]
                for k in (" ".join(column.casefold().split()), " ".join(short.casefold().split()))
                if k in self._ids
            ),
            None,
        )
