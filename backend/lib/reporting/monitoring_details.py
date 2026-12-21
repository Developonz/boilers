"""Excel schema and streaming writer for detailed period monitoring."""

from datetime import datetime
from math import isfinite
from numbers import Real
from pathlib import Path
from uuid import uuid4

import pandas as pd

from .monitoring import MonitoringWorkbookWriter

BOILER_FIELDS = (
    ("timestamp", "Дата и время"),
    ("station_id", "ID ТЭЦ"),
    ("boiler_id", "ID котла"),
    ("boiler_kts", "КТС котла"),
    ("normalized_deviation", "Нормированное отклонение"),
    ("anomaly", "Аномалия"),
    ("risk", "Риск аварии на 168 ч"),
)
GROUPED_FIELDS = (
    BOILER_FIELDS[0],
    BOILER_FIELDS[1],
    ("station_name", "ТЭЦ"),
    BOILER_FIELDS[2],
    ("boiler_name", "Котёл"),
    *BOILER_FIELDS[3:],
    ("equipment_names", "Оборудование"),
)
SHEETS = {
    "Оценки котлов": tuple(label for _, label in BOILER_FIELDS),
    "Датчики": (
        "Дата и время",
        "ID ТЭЦ",
        "ID котла",
        "OPC_ID",
        "Название датчика",
        "Факт",
        "Ожидаемое значение",
        "Нижняя граница нормы",
        "Верхняя граница нормы",
        "Нормированное отклонение",
        "Аномалия",
    ),
    "Оборудование": (
        "Дата и время",
        "ID ТЭЦ",
        "ID котла",
        "Код оборудования",
        "Название оборудования",
        "Превышение у связанных датчиков",
    ),
    "ТЭЦ": ("ID ТЭЦ", "Название ТЭЦ"),
    "Котлы": ("ID ТЭЦ", "ID котла", "Название котла", "Описание котла"),
    "Привязки": ("ID ТЭЦ", "ID котла", "OPC_ID", "Код оборудования"),
}
GROUPED_HEADERS = tuple(label for _, label in GROUPED_FIELDS)


def assessment_label(value):
    return "Нет оценки" if pd.isna(value) else "Да" if value else "Нет"


def report_rows(table, fields):
    names = tuple(name for name, _ in fields)
    for record in table.loc[:, list(names)].itertuples(index=False, name=None):
        yield tuple(
            assessment_label(value)
            if key in {"risk", "anomaly"}
            else ("\n".join(value) or None)
            if key == "equipment_names" and isinstance(value, list)
            else value
            for key, value in zip(names, record, strict=True)
        )


def read_sheet(book, title, header):
    """Read all numbered continuation sheets for one logical table."""
    for sheet in book:
        if sheet.title != title and not (
            sheet.title.startswith(title + " ")
            and sheet.title[len(title) + 1 :].isdigit()
        ):
            continue
        rows = iter(sheet.values)
        actual = tuple(next(rows, ()))
        if actual != header:
            raise ValueError(
                f"Лист {sheet.title}: столбцы отличаются от формата выгрузки"
            )
        for row in rows:
            if any(value is not None for value in row):
                yield (*row, *([None] * (len(header) - len(row))))


class DetailedWorkbookWriter:
    max_data_rows = MonitoringWorkbookWriter.max_data_rows
    progress_rows = 50_000

    def save(
        self, output, stem, normalized, grouped, progress=None, *, before_replace=None
    ):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        staged, preview = [], {}
        try:
            for suffix, sheets in (("normalized", normalized), ("grouped", grouped)):
                target = output / f"{stem}__{suffix}.xlsx"
                temp = output / f".{target.stem}-{uuid4().hex}.tmp.xlsx"
                staged.append((temp, target))
                if progress:
                    progress(f"Запись Excel · {suffix}")
                self._write(temp, sheets, preview, progress=progress, label=suffix)
            if before_replace:
                before_replace()
            MonitoringWorkbookWriter._replace_pair(staged)
            return [str(target) for _, target in staged], preview
        finally:
            for temp, _ in staged:
                temp.unlink(missing_ok=True)

    def _write(self, path, sheets, preview, *, progress=None, label=""):
        from openpyxl import Workbook
        from openpyxl.cell import WriteOnlyCell
        from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter

        workbook = Workbook(write_only=True)
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill("solid", fgColor="23384D")
        wrapped = Alignment(vertical="center", wrap_text=True)
        try:
            for title, header, rows in sheets:
                sample = []

                def next_sheet(title, page, header):
                    name = title if page == 1 else f"{title} {page}"
                    ws = workbook.create_sheet(title=name)
                    ws.freeze_panes = "A2"
                    ws.sheet_view.showGridLines = False
                    cells = []
                    for position, heading in enumerate(header, 1):
                        width = max(17, min(36, len(heading) + 2))
                        if heading == "Оборудование":
                            width = 72
                        elif heading.startswith("Название") or heading == "OPC_ID":
                            width = 42
                        ws.column_dimensions[get_column_letter(position)].width = width
                        cell = WriteOnlyCell(ws, heading)
                        cell.font, cell.fill, cell.alignment = (
                            header_font,
                            header_fill,
                            wrapped,
                        )
                        cells.append(cell)
                    ws.append(cells)
                    ws.row_dimensions[1].height = 30
                    return ws

                page, count = 1, 0
                sheet = next_sheet(title, page, header)
                last = get_column_letter(len(header))
                for total, row in enumerate(rows, 1):
                    if count == self.max_data_rows:
                        sheet.auto_filter.ref = f"A1:{last}{count + 1}"
                        page += 1
                        sheet, count = next_sheet(title, page, header), 0
                    cells = []
                    for value in row:
                        if pd.isna(value) or (
                            isinstance(value, Real) and not isfinite(value)
                        ):
                            value = None
                        elif isinstance(value, pd.Timestamp):
                            value = value.to_pydatetime()
                        elif isinstance(value, str):
                            value = ILLEGAL_CHARACTERS_RE.sub("", value)
                            if len(value) > 32767:
                                raise ValueError(
                                    f"{title}: текст превышает предел ячейки Excel"
                                )
                        cell = WriteOnlyCell(sheet, value)
                        if isinstance(value, str):
                            cell.data_type = "s"
                            if "\n" in value:
                                cell.alignment = wrapped
                                sheet.row_dimensions[count + 2].height = min(
                                    409, 16 * len(value.splitlines()) + 8
                                )
                        elif isinstance(value, datetime):
                            cell.number_format = "dd.mm.yyyy hh:mm"
                        cells.append(cell)
                    sheet.append(cells)
                    count += 1
                    if progress and total % self.progress_rows == 0:
                        formatted = f"{total:,}".replace(",", " ")
                        progress(
                            f"Запись Excel · {label} · {title} · {formatted} строк"
                        )
                    if len(sample) < 50:
                        sample.append(row)
                sheet.auto_filter.ref = f"A1:{last}{count + 1}"
                preview[title] = pd.DataFrame(sample, columns=header)
            if progress:
                progress(f"Упаковка Excel · {label}")
            workbook.save(path)
        finally:
            workbook.close()
