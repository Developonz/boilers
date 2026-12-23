"""Materialize PostgreSQL telemetry with repair labels for the training library."""

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from shared.telemetry.postgres_source import PostgresTelemetry
from shared.telemetry.repair_states import _station, _unit, snapshot_frame

from ml_service.data_tools.opc_repair_labels import label_hours, ticket_time
from ml_service.data_tools.repair_schema import (
    EXCLUDE_STATUS,
    parse_json,
    repair_category,
    repair_type,
    snapshot_dates,
    state_of,
)


class RepairLabels:
    def __init__(self, path, cutoff, shift_hours):
        self.shift = pd.Timedelta(hours=shift_hours)
        self.strict_station = isinstance(path, pd.DataFrame)
        if self.strict_station:
            frame = path.copy()
        else:
            with Path(path).open("rb") as stream:
                first = stream.readline()
            separator = max((b";", b",", b"\t"), key=first.count).decode("ascii")
            try:
                frame = pd.read_csv(path, sep=separator, encoding="utf-8-sig", dtype=str,
                                    keep_default_na=False)
            except UnicodeDecodeError:
                frame = pd.read_csv(path, sep=separator, encoding="cp1251", dtype=str,
                                    keep_default_na=False)
        frame.columns = [c.strip() for c in frame.columns]
        frame["_date"] = snapshot_dates(frame["Дата"])
        frame = frame.loc[frame["_date"] + self.shift < cutoff].sort_values("_date", kind="stable")
        self.has_station = "ОбъектПУ" in frame
        self.records = {}
        self.coverage = {}
        for row in frame.to_dict("records"):
            station = _station(row.get("ОбъектПУ"))
            dates = self.coverage.setdefault(station, [row["_date"], row["_date"]])
            dates[1] = row["_date"]
            equipment = parse_json(row["Оборудование"])
            for item in equipment if isinstance(equipment, list) else [equipment]:
                if not isinstance(item, dict) or not (unit := _unit(item.get("Оборудование"))):
                    continue
                repairs = item.get("Ремонты")
                repairs = parse_json(repairs) if isinstance(repairs, str) else repairs
                for ticket in repairs if isinstance(repairs, list) else [repairs]:
                    if not isinstance(ticket, dict):
                        continue
                    number = str(ticket.get("Номер заявки") or "")
                    key = number or json.dumps(ticket, ensure_ascii=False, sort_keys=True)
                    self.records.setdefault((station, unit), {})[key] = ticket
        if not self.coverage:
            raise ValueError("В истории заявок нет снимков, доступных на дату обучения")

    @classmethod
    def from_store(cls, store, station, cutoff, shift_hours):
        with store.connection() as conn:
            frame = snapshot_frame(conn, station, (cutoff - pd.Timedelta(hours=shift_hours)).to_pydatetime())
        if frame.empty:
            raise ValueError("В PostgreSQL нет снимков заявок до даты обучения")
        return cls(frame, cutoff, shift_hours)

    def prepared(self, unit, station):
        key = _station(station) if self.has_station else ""
        if key not in self.coverage:
            if len(self.coverage) == 1 and not self.strict_station:
                key = next(iter(self.coverage))
            else:
                raise ValueError(f"В истории заявок нет станции {station}")
        dates = self.coverage[key]
        coverage = (dates[0].normalize() + self.shift,
                    dates[1].normalize() + self.shift + pd.Timedelta(days=1))
        records = self.records.get((key, _unit(unit)), {})
        rows = []
        for ticket in records.values():
            kind = repair_type(ticket.get("Тип ремонта"))
            category = repair_category(ticket.get("Категория ремонта"))
            start = ticket_time(ticket, "Начало", "Итоговое начало")
            end = ticket_time(ticket, "Окончание", "Итоговое окончание")
            rows.append({
                "заявка": str(ticket.get("Номер заявки") or ""),
                "тип": kind, "категория": category, "состояние": state_of(kind, category),
                "статус": str(ticket.get("Статус заявки") or ""),
                "начало": start, "конец": end,
            })
        frame = pd.DataFrame(rows, columns=["заявка", "тип", "категория", "состояние",
                                           "статус", "начало", "конец"])
        frame["начало"] = pd.to_datetime(frame["начало"]) + self.shift
        frame["конец"] = (pd.to_datetime(frame["конец"]) + self.shift).fillna(coverage[1])
        frame["учтена"] = (frame["конец"].gt(frame["начало"])
                          & ~frame["статус"].str.contains(EXCLUDE_STATUS, case=False, na=False))
        return frame, coverage


def write_snapshot(store, boiler, unit, cutoff, path, labels, history_start=None):
    source = PostgresTelemetry(store, boiler["registry_id"], {})
    revision = source.version()[1]
    first, last = source.bounds()
    if last < cutoff:
        raise ValueError(f"{unit}: история PostgreSQL заканчивается {last}, требуется {cutoff}")
    if history_start:
        first = max(first, pd.Timestamp(history_start))
    if first >= cutoff:
        raise ValueError(f"{unit}: нет истории до {cutoff}")
    # The regression pipeline needs a real row on or after the cutoff to open
    # that month, while training and label availability are still cutoff-bound.
    last = min(last, cutoff + pd.Timedelta(hours=24))
    options = boiler["options"]
    tickets, coverage = labels.prepared(options.get("repair_unit") or unit,
                                        options.get("repair_station") or boiler["tpp_name"])
    schema = pa.schema([
        ("TimeValue", pa.timestamp("ns")),
        *((name, pa.float64() if row["signal_type"] == "numeric" else pa.string())
          for name, row in source.catalog.items()),
        *((name, pa.string()) for name in ("Состояние", "_Заявка", "_Тип", "_Категория")),
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        count = 0
        with pq.ParquetWriter(temporary, schema) as writer:
            while first <= last:
                end = min(last, first + pd.Timedelta(days=31) - pd.Timedelta(hours=1))
                frame = source.read_local(None, start=first, end=end)
                if not frame.empty:
                    count += len(frame)
                    frame = frame.assign(**label_hours(frame["TimeValue"], tickets, coverage))
                    writer.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False))
                first = end + pd.Timedelta(hours=1)
        with store.connection() as conn:
            changed = conn.execute("""
                SELECT 1 FROM telemetry_revision_changes WHERE boiler_id=%s AND revision>%s
                  AND (changed_from IS NULL OR changed_from<=%s) LIMIT 1
            """, (boiler["registry_id"], revision, store.timestamp(last))).fetchone()
        if changed:
            raise RuntimeError(f"{unit}: телеметрия обучающего периода изменилась во время чтения")
        if not count:
            raise ValueError(f"{unit}: обучающая телеметрия пуста")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
