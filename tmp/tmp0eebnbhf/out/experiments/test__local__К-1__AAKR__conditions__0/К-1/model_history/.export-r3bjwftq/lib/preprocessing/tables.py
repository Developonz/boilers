"""Tabular telemetry sources; numeric model features remain separate from labels."""

import glob
import os
import re

import pandas as pd

FEATURE_RX = re.compile("__(min|max|std|n)$")


class TableReader:
    """Read parquet, delimited text or Excel without changing source semantics."""

    @staticmethod
    def detect_separator(path):
        with open(path, encoding="utf-8-sig", errors="ignore") as f:
            head = f.readline()
        return max([";", ",", "\t"], key=head.count)

    @staticmethod
    def read(path, features=False):
        """Таблица из parquet / csv / xlsx. features=False — без часовых признаков «Датчик__min/__max/__std/__n»."""
        keep = lambda cols: [c for c in cols if features or not FEATURE_RX.search(str(c))]
        if os.path.isdir(path):
            files = sorted(glob.glob(os.path.join(path, "*.parquet")))
            return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        ext = os.path.splitext(path)[1].lower()
        if ext in (".xlsx", ".xls"):
            return pd.read_excel(path)
        if ext == ".parquet":
            import pyarrow.parquet as pq

            return pd.read_parquet(path, columns=keep(pq.read_schema(path).names))
        d = pd.read_csv(
            path, sep=TableReader.detect_separator(path), encoding="utf-8-sig", low_memory=False
        )
        return d[keep(d.columns)]


def read_table(path, features=False):
    return TableReader.read(path, features)
