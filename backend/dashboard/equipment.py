"""Legacy OPC equipment lookup and alert labels."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .signals import display_name


def _norm_key(text: Any) -> str:
    """Ключ сопоставления имени показателя: пробелы и регистр не важны."""
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def equipment_line(equipment: List[Dict[str, Any]]) -> str:
    """Оборудование одной строкой для текста рекомендации: «ВГД-1А (НИТ360081)»."""
    parts = [e["name"] + (f" ({e['code']})" if e.get("code") else "") for e in equipment]
    return ", ".join(parts)


def unique_equipment(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Уникальное оборудование из списка датчиков эпизода (для тревоги по котлу)."""
    merged: List[Dict[str, Any]] = []
    for sensor in items:
        for eq in sensor.get("equipment") or []:
            if eq not in merged:
                merged.append(eq)
    return merged


class EquipmentMapping:
    def __init__(self, path: Path | None):
        self.items = {}
        if path is not None:
            self._load(path)

    def _load(self, path: Path) -> None:
        """Читает файл связей показателей и оборудования (код, элемент, ItemID OPC)."""
        if not path.exists():
            return
        table = None
        for encoding in ("utf-8-sig", "cp1251"):
            try:
                table = pd.read_csv(path, encoding=encoding, dtype=str)
                break
            except (UnicodeDecodeError, ValueError):
                continue
        if table is None:
            return
        for _, row in table.iterrows():
            name, eq = row.get("Наименование OPC-показателя"), row.get("Оборудование / элемент")
            if pd.isna(name) or pd.isna(eq) or not str(name).strip() or not str(eq).strip():
                continue
            entry = {
                "name": str(eq).strip(),
                "code": (str(row.get("Код оборудования", "")).strip() or None),
            }
            items = self.items.setdefault(_norm_key(name), [])
            if entry not in items:
                items.append(entry)

    def lookup(self, col: str, prefix: str = "") -> List[Dict[str, Any]]:
        """Оборудование, к которому относится показатель: ищем по полному имени колонки
        (как в файле связей, с префиксом «КА-N») и без префикса."""
        for key in (col, display_name(col, prefix)):
            if not key:
                continue
            found = self.items.get(_norm_key(key))
            if found:
                return found
        return []
