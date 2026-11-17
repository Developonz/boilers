"""Portable XLSX writer for the project's Python environment (openpyxl dependency).

No notebook/display runtime is required on the user's server. Streaming rows and
shared styles keep a long, wide boiler history from duplicating a full workbook
in memory. The separate internal manifest is never an expert-facing worksheet.
"""

import json
import math
import os
import re
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HEADERS = ["Время", "Оценка", "Датчики с отклонениями", "Заключение эксперта", "Комментарий"]
VERDICTS = ["Не проверено", "Проблема подтверждена", "Штатная работа", "Недостаточно информации"]
COLORS = {
    "header": "173E52",
    "normal": "E2F0D9",
    "yellow": "FFF2CC",
    "orange": "F8CBAD",
    "red": "F4B7B7",
    "none": "E7E6E6",
    "input": "EDF2F6",
}
HEADER_ROW = 1


def safe_component(value):
    original = str(value)
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", original).strip(" .")
    if not value or re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", value):
        raise ValueError("Недопустимое имя папки: " + original)
    if value != original:
        # Avoid two physical boilers silently sharing one sanitized directory.
        import hashlib

        value += "_" + hashlib.sha256(original.encode()).hexdigest()[:8]
    return value


def cell_value(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is not None:
            raise ValueError("Excel: нужны даты без часового пояса исходного датасета")
        return stamp.to_pydatetime()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def severity(value):
    return (
        "none"
        if not np.isfinite(value)
        else "red"
        if value >= 3
        else "orange"
        if value >= 2
        else "yellow"
        if value > 1
        else None
    )


class ExpertWorkbookWriter:
    def __init__(self):
        from openpyxl.styles import Alignment, Font, PatternFill

        self.font = Font(name="Calibri", size=11, color="203442")
        self.heading_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        self.wrap = Alignment(vertical="top", wrap_text=True)
        self.top = Alignment(vertical="top")
        self.fills = {key: PatternFill("solid", fgColor=color) for key, color in COLORS.items()}

    def _cell(self, ws, value, fill=None, *, header=False, number=False, wrap=False):
        from openpyxl.cell import WriteOnlyCell
        from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

        value = cell_value(value)
        if isinstance(value, str):
            value = ILLEGAL_CHARACTERS_RE.sub("", value)
            if len(value) > 32767:
                raise ValueError("Текст превышает предел Excel в 32767 символов")
        cell = WriteOnlyCell(ws, value=value)
        if isinstance(value, str):
            cell.data_type = "s"  # Never turn sensor names/states into executable formulas.
        cell.font = self.heading_font if header else self.font
        cell.alignment = self.wrap if wrap else self.top
        if fill:
            cell.fill = self.fills[fill]
        if isinstance(value, datetime):
            cell.number_format = "dd.mm.yyyy hh:mm"
        elif number:
            cell.number_format = "General"
        return cell

    def _sheet(self, workbook, variant, index):
        from openpyxl.utils import get_column_letter
        from openpyxl.worksheet.datavalidation import DataValidation

        ws = workbook.create_sheet(variant.name)
        sensors = list(variant.readings)
        if len(sensors) + len(HEADERS) > 16384:
            raise ValueError("Число датчиков превышает предел столбцов Excel")
        ws.sheet_view.showGridLines = False
        ws.sheet_view.zoomScale = 85
        ws.freeze_panes = f"F{HEADER_ROW + 1}"
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.orientation = "landscape"
        ws.page_setup.paperSize = "8"  # OpenXML A3; WriteOnlyWorksheet has no paper constants.
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.print_title_rows = f"{HEADER_ROW}:{HEADER_ROW}"
        widths = [21, 18, 48, 30, 42] + [23] * len(sensors)
        for i, width in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = width
        ws.row_dimensions[HEADER_ROW].height = 92
        ws.sheet_format.defaultRowHeight = 32
        ws.append(
            [
                self._cell(ws, label, "header", header=True, wrap=True)
                for label in HEADERS + [variant.captions[s] for s in sensors]
            ]
        )
        end = HEADER_ROW + len(index)
        ws.auto_filter.ref = f"A{HEADER_ROW}:{get_column_letter(len(widths))}{end}"
        validation = DataValidation(
            type="list", formula1='"' + ",".join(VERDICTS) + '"', allow_blank=True
        )
        validation.errorTitle = "Выберите заключение"
        validation.error = "Используйте список; подробности можно написать в комментарии."
        validation.showErrorMessage = True
        validation.add(f"D{HEADER_ROW + 1}:D{end}")
        ws.data_validations.append(validation)
        readings = variant.readings.reindex(index)
        deviation = variant.deviations.reindex(index=index, columns=sensors).to_numpy(dtype=float)
        states = variant.status.reindex(index).fillna("Нет оценки")
        for offset, (when, values) in enumerate(
            zip(index, readings.itertuples(index=False, name=None))
        ):
            coefficients = deviation[offset]
            ordered = np.flatnonzero(np.isfinite(coefficients) & (coefficients > 1))
            ordered = ordered[np.argsort(-coefficients[ordered], kind="stable")]
            names = [variant.captions[sensors[j]] for j in ordered]
            description = "; ".join(names)
            while len(description) > 32000:
                names.pop()
                description = (
                    "; ".join(names) + f"; ещё {len(ordered) - len(names)} — выделены в таблице"
                )
            state = states.iloc[offset]
            fill = "red" if state == "Аномалия" else "normal" if state == "Норма" else "none"
            row = [
                self._cell(ws, when),
                self._cell(ws, state, fill, wrap=True),
                self._cell(ws, description, wrap=True),
                self._cell(ws, "Не проверено", "input", wrap=True),
                self._cell(ws, None, "input", wrap=True),
            ]
            row.extend(
                self._cell(
                    ws, value, "none" if pd.isna(value) else severity(coefficients[j]), number=True
                )
                for j, value in enumerate(values)
            )
            ws.append(row)

    def write(self, path, manifest_path, unit, variants, index, *, overwrite=False):
        """Publish a whole period atomically; reviewed files are preserved by default."""
        from openpyxl import Workbook

        path, manifest_path = Path(path), Path(manifest_path)
        if path.exists() and not overwrite:
            return "сохранён существующий файл"
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
        meta_tmp = manifest_path.with_name(
            "." + manifest_path.name + "." + uuid.uuid4().hex + ".tmp"
        )
        wb = Workbook(write_only=True)
        wb.properties.creator = "Служба мониторинга"
        wb.properties.title = "Проверка показаний котла " + unit
        wb.properties.identifier = uuid.uuid4().hex
        try:
            for variant in variants:
                self._sheet(wb, variant, index)
            wb.save(temporary)
            metadata = dict(
                version=1,
                workbook_id=wb.properties.identifier,
                unit=unit,
                start=str(index[0]),
                end=str(index[-1]),
                rows=len(index),
                header_row=HEADER_ROW,
                colour_limits=[1, 2, 3],
                sheets={v.name: v.metadata for v in variants},
            )
            meta_tmp.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
            )
            if overwrite:
                os.replace(meta_tmp, manifest_path)
                os.replace(temporary, path)
            else:
                # No race can replace an expert's file created during generation.
                os.link(temporary, path)
                try:
                    os.replace(meta_tmp, manifest_path)
                except BaseException:
                    path.unlink()
                    raise
            return "создан"
        finally:
            wb.close()
            temporary.unlink(missing_ok=True)
            meta_tmp.unlink(missing_ok=True)


def expert_export_report(result):
    """Small notebook index, with technical identities/warnings collapsed."""
    from html import escape

    from .html import show_html, table

    body = "<p>Папка выгрузки: <b>" + escape(result.attrs["output"]) + "</b></p>"
    columns = [c for c in result if c != "замечания"]
    body += table("Файлы для экспертов", result[columns], opened=True)
    body += table(
        "Для автора: соответствие вариантов расчётам", pd.DataFrame(result.attrs["variants"])
    )
    notes = (
        result.loc[result["замечания"].ne(""), ["котёл", "замечания"]].drop_duplicates()
        if not result.empty
        else pd.DataFrame()
    )
    if not notes.empty:
        body += table("Не удалось восстановить часть оценок датчиков", notes, opened=True)
    skipped = pd.DataFrame(result.attrs["skipped"])
    if not skipped.empty:
        body += table("Не выгруженные участки и расчёты", skipped, opened=True)
    show_html(body)
