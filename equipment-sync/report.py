"""Operator-readable preview. Treat all imported text as literal Excel data."""

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


def write_report(folder, data, state=None, plan=None):
    wb = Workbook()
    wb.remove(wb.active)

    def sheet(title, headers, rows):
        ws = wb.create_sheet(title)
        ws.append(headers)
        for cell in ws[1]:
            cell.font = Font(color="FFFFFF", bold=True)
            cell.fill = PatternFill("solid", fgColor="155E75")
        for i, row in enumerate(rows, 2):
            for j, value in enumerate(row, 1):
                cell = ws.cell(i, j, value)
                if isinstance(value, str):
                    cell.data_type = "s"
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        for i, col in enumerate(ws.columns, 1):
            width = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[get_column_letter(i)].width = min(
                72, max(14, width + 3)
            )

    sheet(
        "Ошибки",
        ["Источник", "Код", "Название", "Причина"],
        plan["errors"] if plan else data["errors"],
    )
    sheet(
        "Сопоставления",
        ["Источник", "Код датчика", "Name", "Коды оборудования"],
        (
            [r["ref"], r["code"], r["name"], ", ".join(r["equipment"])]
            for r in data["rows"]
        ),
    )
    sheet("Пустые строки связей", ["Источник", "Код", "Name"], data["empty"])
    sheet("Пропущенные листы", ["Лист"], ([s] for s in data["skipped"]))
    used = {code for row in data["rows"] for code in row["equipment"]}
    sheet(
        "Справочник",
        ["Код", "Оборудование", "Указано в связях"],
        ([k, v, "Да" if k in used else "Нет"] for k, v in data["catalog"].items()),
    )
    if plan is not None:
        sheet(
            "Пропущенные датчики",
            ["Источник", "Код датчика", "Name", "Причина"],
            plan["skipped_sensors"],
        )
        boilers = {b["id"]: b["name"] for b in state["boilers"]}
        equipment = {e["id"]: e for e in state["equipment"]}
        sensors = {s["id"]: s for s in state["sensors"]}
        changes = [[boilers[b], "Создать", "", "", c, n] for b, c, n in plan["create"]]
        for code, name, eid in plan["update"]:
            old = equipment[eid]
            changes.append(
                [
                    boilers[old["boiler_id"]],
                    "Обновить",
                    old["external_id"],
                    old["name"],
                    code,
                    name,
                ]
            )
        sheet(
            "Оборудование",
            ["Котёл", "Действие", "Старый код", "Старое имя", "Новый код", "Новое имя"],
            changes,
        )
        links = []
        for sid, eid in plan["remove"]:
            s, e = sensors[sid], equipment[eid]
            links.append(
                [
                    boilers[s["boiler_id"]],
                    "Удалить связь",
                    s["kod_itemopc"],
                    s["name"],
                    e["external_id"],
                    e["name"],
                ]
            )
        for sid, bid, code in plan["add"]:
            s = sensors[sid]
            links.append(
                [
                    boilers[bid],
                    "Добавить связь",
                    s["kod_itemopc"],
                    s["name"],
                    code,
                    data["catalog"][code],
                ]
            )
        sheet(
            "Изменения связей",
            [
                "Котёл",
                "Действие",
                "Код OPC",
                "Датчик",
                "Код оборудования",
                "Оборудование",
            ],
            links,
        )
    wb.save(folder / "preview.xlsx")
