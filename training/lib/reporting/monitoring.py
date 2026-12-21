"""Portable Excel output for the notebook's monitoring table."""

import math
import os
import shutil
import uuid
from datetime import datetime
from itertools import islice
from pathlib import Path

import pandas as pd

HEADERS = ["Дата и время", "ТЭЦ", "Котёл", "Риск аварии", "Оборудование"]
KTS_HEADERS = ["КТС котла", "КТС датчика"]
RISK_TEXT = {True: "Да", False: "Нет"}


def _number(value):
    return None if pd.isna(value) else float(value)


def monitoring_records(table, *, grouped):
    """Stream the same row layout for the workbook and the notebook preview."""
    with_kts = "boiler_kts" in table
    for record in table.itertuples(index=False):
        equipment = (
            record.equipment_names if isinstance(record.equipment_names, (list, tuple)) else []
        )
        base = (record.timestamp, record.station_name, record.boiler_name, record.risk)
        if not with_kts:
            if grouped:
                yield *base, "\n".join(equipment) or None
            else:
                for name in equipment or [None]:
                    yield *base, name
            continue
        sensor_scores = record.sensor_kts
        if grouped:
            scores = [
                (f"{sensor_scores[name]:g}" if sensor_scores.get(name) is not None else "—")
                for name in equipment
            ]
            yield (
                *base,
                "\n".join(equipment) or None,
                _number(record.boiler_kts),
                "\n".join(scores) or None,
            )
        else:
            for name in equipment or [None]:
                yield *base, name, _number(record.boiler_kts), _number(sensor_scores.get(name))


def monitoring_preview(table, normalized=False, limit=100):
    headers = [*HEADERS, *KTS_HEADERS] if "boiler_kts" in table else HEADERS
    preview = pd.DataFrame(
        islice(monitoring_records(table, grouped=not normalized), limit), columns=headers
    )
    preview["Дата и время"] = pd.to_datetime(preview["Дата и время"]).dt.strftime("%d.%m.%Y %H:%M")
    preview["Риск аварии"] = preview["Риск аварии"].map(RISK_TEXT).fillna("Нет оценки")
    return preview


class MonitoringWorkbookWriter:
    """Use the project's existing Python Excel dependency on the user's machine.

    Writes values only, with native Excel dates; no dashboard or Node runtime
    dependency is introduced into the exported Python notebook workflow.
    """

    max_data_rows = 1_048_575
    preview_rows = 1000

    @classmethod
    def _workbook(cls, table, path, grouped):
        from openpyxl import Workbook
        from openpyxl.cell import WriteOnlyCell
        from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
        from openpyxl.styles import Alignment, Font, PatternFill

        workbook = Workbook(write_only=True)
        headers = [*HEADERS, *KTS_HEADERS] if "boiler_kts" in table else HEADERS
        last_column = "G" if len(headers) == 7 else "E"
        font = Font(name="Arial", size=11, color="203442")
        alignment = Alignment(vertical="center", wrap_text=True)
        fills = {
            label: PatternFill("solid", fgColor=color)
            for label, color in (("Нет оценки", "EEEEEE"), ("Да", "FCE4D6"), ("Нет", "E2F0D9"))
        }

        def new_sheet():
            number = len(workbook.worksheets) + 1
            sheet = workbook.create_sheet("Мониторинг" + (f" {number}" if number > 1 else ""))
            sheet.sheet_view.showGridLines = False
            sheet.freeze_panes = "A2"
            sheet.sheet_format.defaultRowHeight = 28
            sheet.row_dimensions[1].height = 30
            for column, width in zip("ABCDEFG", (23, 22, 16, 19, 90 if grouped else 62, 18, 18)):
                sheet.column_dimensions[column].width = width
            header = []
            for title in headers:
                cell = WriteOnlyCell(sheet, title)
                cell.fill = PatternFill("solid", fgColor="23384D")
                cell.font = Font(name="Arial", size=11, bold=True, color="FFFFFF")
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                header.append(cell)
            sheet.append(header)
            sheet.print_title_rows = "1:1"
            sheet.page_setup.orientation = "landscape"
            sheet.sheet_properties.pageSetUpPr.fitToPage = True
            sheet.page_setup.fitToWidth = 1
            sheet.page_setup.fitToHeight = 0
            return sheet

        sheet = new_sheet()
        count = 0
        for record in monitoring_records(table, grouped=grouped):
            if count == cls.max_data_rows:
                sheet.auto_filter.ref = f"A1:{last_column}{count + 1}"
                sheet = new_sheet()
                count = 0
            count += 1
            row_no = count + 1
            when, station, boiler, risk, equipment, *kts = record
            label = "Нет оценки" if pd.isna(risk) else "Да" if risk else "Нет"
            values = [pd.Timestamp(when).to_pydatetime(), station, boiler, label, equipment, *kts]
            cells = []
            for column, value in enumerate(values, 1):
                if isinstance(value, str):
                    value = ILLEGAL_CHARACTERS_RE.sub("", value)
                    if len(value) > 32767:
                        raise ValueError("Список оборудования превышает предел текста ячейки Excel")
                cell = WriteOnlyCell(sheet, value)
                if isinstance(value, str):
                    cell.data_type = "s"  # Equipment names must never become formulas.
                cell.font = font
                cell.alignment = alignment
                if isinstance(value, datetime):
                    cell.number_format = "dd.mm.yyyy hh:mm"
                if column == 4:
                    cell.fill = fills[label]
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                cells.append(cell)
            lines = sum(
                max(1, math.ceil(len(line) / (85 if grouped else 57)))
                for line in (equipment or "").split("\n")
            )
            if lines > 1:
                sheet.row_dimensions[row_no].height = min(409, max(28, lines * 16 + 8))
            sheet.append(cells)
        sheet.auto_filter.ref = f"A1:{last_column}{count + 1}"
        try:
            workbook.save(path)
        finally:
            workbook.close()

    def save(self, table, output, stem, progress=None):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        staged = []
        try:
            for suffix, is_grouped in (
                ("normalized", False),
                ("grouped", True),
            ):
                target = output / f"{stem}__{suffix}.xlsx"
                temporary = target.with_name(target.stem + "." + uuid.uuid4().hex + ".tmp.xlsx")
                staged.append((temporary, target))
                if progress:
                    progress("Запись Excel: " + suffix)
                self._workbook(table, temporary, is_grouped)
            self._replace_pair(staged)
            # Notebook previews must not expand a whole year's equipment lists.
            names = [
                "equipment_name" if name == "equipment_names" else name for name in table.columns
            ]
            normalized = pd.DataFrame(
                islice(monitoring_records(table, grouped=False), self.preview_rows), columns=names
            )
            return [str(target) for _, target in staged], normalized
        finally:
            for temporary, _ in staged:
                temporary.unlink(missing_ok=True)

    @staticmethod
    def _replace_pair(staged):
        """Keep the previous pair if Excel blocks replacement of either file."""
        backups = {}
        replaced = []
        retained = set()
        try:
            for temporary, target in staged:
                if target.exists():
                    backup = temporary.with_suffix(".backup")
                    backups[target] = backup
                    shutil.copy2(target, backup)
            for temporary, target in staged:
                os.replace(temporary, target)
                replaced.append(target)
        except OSError as error:
            for target in reversed(replaced):
                backup = backups.get(target)
                try:
                    if backup:
                        os.replace(backup, target)
                    else:
                        target.unlink()
                except OSError:
                    if backup:
                        retained.add(backup)
            if retained:
                paths = ", ".join(map(str, retained))
                raise OSError(f"Не удалось восстановить прежние файлы. Копии сохранены: {paths}") from error
            raise
        finally:
            for backup in backups.values():
                if backup not in retained:
                    backup.unlink(missing_ok=True)


def show_monitoring_table(title, frame):
    from html import escape

    from IPython.display import HTML, display

    table = frame.astype(object).fillna("").to_html(index=False, escape=True)
    display(HTML(f"<details><summary>{escape(title)}</summary>{table}</details>"))
