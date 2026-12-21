"""Select published packages by availability without opening model weights."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class PublishedVersion:
    available_at: pd.Timestamp
    effective_from: pd.Timestamp
    folder: Path
    config: dict
    priority: int = 0


class ModelHistory:
    """One chosen detector history or one chosen classifier family, never all experiments."""

    def __init__(self, path):
        self.root = Path(path).resolve()
        entries = []
        if (self.root / "index.json").is_file():
            index = json.loads((self.root / "index.json").read_text(encoding="utf-8"))
            for position, row in enumerate(index):
                folder = (self.root / row["folder"]).resolve()
                if not folder.is_relative_to(self.root):
                    raise ValueError("Папка версии выходит за пределы выбранного каталога")
                entries.append(self._read(folder, position))
        elif (self.root / "config.json").is_file():
            entries.append(self._read(self.root))
        else:
            history = self.root / "model_history"
            history = history if history.is_dir() else self.root
            if history.is_dir():
                for folder in sorted(history.iterdir()):
                    if not folder.is_dir() or folder.name.startswith(".") or ".tmp" in folder.name:
                        continue
                    if (folder / "config.json").is_file() and re.fullmatch(
                        r"\d{4}-\d{2}(?:-\d{2})?", folder.name
                    ):
                        entries.append(self._read(folder, 1, monthly=True))
            final = self.root / "model"
            if (final / "config.json").is_file():
                version = self._read(final)
                # A final copy of an old model must not override the historical
                # package of an earlier month merely because it was copied later.
                boundary = max([v.effective_from for v in entries] + [version.effective_from])
                entries.append(
                    PublishedVersion(version.available_at, boundary, final, version.config)
                )
        if not entries:
            raise ValueError(
                "Нет пакетов моделей: укажите папку котла с model/model_history, "
                "model_history, конкретный model или каталог классификатора с index.json: "
                + str(self.root)
            )
        # Equal-dated index entries use the last published record. For a final
        # detector duplicate, the explicit monthly history has priority.
        self.versions = sorted(
            entries, key=lambda v: (v.effective_from, v.available_at, v.priority)
        )

    @staticmethod
    def _read(folder, priority=0, monthly=False):
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        value = config.get("available_at")
        if value:
            available = pd.Timestamp(value)
        elif config.get("trained_until"):
            available = pd.Timestamp(config["trained_until"]) + pd.Timedelta(
                config.get("step", "1h")
            )
        else:
            raise ValueError("В пакете нет даты доступности: " + str(folder))
        if pd.isna(available) or available.tz is not None:
            raise ValueError("Некорректная дата доступности пакета: " + str(folder))
        effective = (
            max(available, pd.Period(folder.name, freq="M").start_time) if monthly else available
        )
        return PublishedVersion(available, effective, folder, config, priority)

    def select(self, at):
        at = pd.Timestamp(at)
        found = [v for v in self.versions if v.available_at <= at and v.effective_from <= at]
        return found[-1] if found else None

    def batches(self, index):
        """Bound score matrices by month and split immediately at version changes."""
        first = 0
        previous = None
        for i, moment in enumerate(index):
            version = self.select(moment)
            key = (version.folder if version else None, moment.to_period("M"))
            if i and key != previous:
                yield self.select(index[first]), index[first:i]
                first = i
            previous = key
        if len(index):
            yield self.select(index[first]), index[first:]
