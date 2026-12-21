import tempfile
import unittest
from io import BytesIO
from pathlib import Path

from openpyxl import Workbook, load_workbook

from planner import reconcile
from report import write_report
from workbook import read


def example(extra=(), *, formatted=False):
    book = Workbook()
    master = book.active
    master.title = "Оборудование"
    master.append(["Код", "Наименование"])
    master.append([36488 if formatted else "000036488", "Вентилятор"])
    if formatted:
        master["A2"].number_format = "000000000"
    master.append(["000005678", "Двигатель"])
    for row in extra:
        master.append(row)
    sheet = book.create_sheet("Отчёт 73")
    sheet.append(["Выгрузка"])
    sheet.append(
        [
            "Name",
            "Код",
            "Оборудование 1",
            "Код2",
            "Оборудование 2",
            "Код 3",
            "Оборудование3",
        ]
    )
    sheet.append(
        ["КА-5 T", 36488, "Вентилятор", "5678", "Двигатель", "5678", "Двигатель"]
    )
    sheet.append(["КА-6 T"])
    book.create_sheet("Справка")
    return book


def parse(book, clear=False):
    f = BytesIO()
    book.save(f)
    return read(f.getvalue(), clear)


def fixture():
    return {
        "boilers": [
            {"id": i, "name": f"КА-{i}", "external_id": str(i)} for i in [5, 6]
        ],
        "sensors": [
            {
                "id": i,
                "boiler_id": i,
                "kod_itemopc": "101",
                "name": f"КА-{i} T",
                "source_column": None,
            }
            for i in [5, 6]
        ],
        "equipment": [
            {"id": 1, "boiler_id": 5, "external_id": "36488", "name": "Старое имя"},
            {"id": 2, "boiler_id": 5, "external_id": "321", "name": "Узел"},
            {"id": 3, "boiler_id": 6, "external_id": "36488", "name": "Другой котёл"},
        ],
        "links": [
            {"sensor_id": 5, "equipment_id": 1},
            {"sensor_id": 5, "equipment_id": 2},
            {"sensor_id": 6, "equipment_id": 3},
        ],
    }


class TestSync(unittest.TestCase):
    def test_numeric_format_and_multiple_links(self):
        d = parse(example(formatted=True))
        self.assertFalse(d["errors"])
        self.assertEqual(d["rows"][0]["equipment"], ["000005678", "000036488"])
        self.assertEqual(len(d["empty"]), 1)
        self.assertEqual(d["skipped"], ["Справка"])

    def test_plan_and_repeat(self):
        src, db = parse(example()), fixture()
        p = reconcile(src, db)
        self.assertFalse(p["errors"])
        self.assertEqual(p["create"], [[5, "000005678", "Двигатель"]])
        self.assertEqual(p["update"], [["000036488", "Вентилятор", 1]])
        self.assertEqual(p["remove"], [[5, 2]])
        self.assertEqual(p["add"], [[5, 5, "000005678"]])
        self.assertEqual(p["changed"], [5])
        with tempfile.TemporaryDirectory() as tmp:
            write_report(Path(tmp), src, db, p)
            report = load_workbook(Path(tmp) / "preview.xlsx")
            self.assertEqual(report["Изменения связей"]["E3"].value, "000005678")
            report.close()
        db["equipment"][0].update(external_id="000036488", name="Вентилятор")
        db["equipment"].append(
            {"id": 4, "boiler_id": 5, "external_id": "000005678", "name": "Двигатель"}
        )
        db["links"][1]["equipment_id"] = 4
        self.assertFalse(reconcile(src, db)["changed"])

    def test_clear_requires_explicit_flag(self):
        p = reconcile(parse(example(), True), fixture())
        self.assertIn([6, 3], p["remove"])

    def test_ambiguous_or_unknown_code(self):
        self.assertTrue(parse(example([["36488", "Второй объект"]]))["errors"])
        for value in [123456, "=B3+1", 42.2]:
            b = example()
            b["Отчёт 73"]["B3"] = value
            self.assertTrue(parse(b)["errors"])

    def test_conflict_between_tabs(self):
        b = example()
        s = b.create_sheet("ABC")
        s.append(["Код", "Name", "Оборудование 1"])
        s.append([36488, "КА-5 T", "Вентилятор"])
        self.assertTrue(reconcile(parse(b), fixture())["errors"])

    def test_no_sensor_fallback(self):
        db = fixture()
        db["sensors"][0]["name"] = "Другой канал"
        self.assertTrue(reconcile(parse(example()), db)["errors"])

    def test_single_pair_and_duplicate_sensor_name(self):
        book = example()
        sheet = book["Отчёт 73"]
        sheet.delete_cols(4, 4)
        data = parse(book)
        self.assertEqual(data["rows"][0]["equipment"], ["000036488"])
        state = fixture()
        state["sensors"].append(dict(state["sensors"][0], id=33, kod_itemopc="102"))
        self.assertTrue(reconcile(data, state)["errors"])
        sheet["D2"] = "Kod_ItemOPC"
        sheet["D3"] = "101"
        self.assertFalse(reconcile(parse(book), state)["errors"])

    def test_mismatched_second_title_is_rejected(self):
        book = example()
        book["Отчёт 73"]["E3"] = "Другой двигатель"
        self.assertTrue(parse(book)["errors"])

    def test_equipment_without_sensor_with_explicit_boiler(self):
        book = example([["000000077", "Отдельный объект", "6"]])
        book["Оборудование"]["C1"] = "ka_id"
        plan = reconcile(parse(book), fixture())
        self.assertIn([6, "000000077", "Отдельный объект"], plan["create"])

    def test_duplicate_in_database(self):
        db = fixture()
        db["equipment"].append(
            {"id": 4, "boiler_id": 5, "external_id": "000036488", "name": "Дубль"}
        )
        self.assertTrue(reconcile(parse(example()), db)["errors"])

    def test_variable_mapping_headers(self):
        book = example()
        del book["Отчёт 73"]
        book.create_sheet("Источники").append(["Код", "Оборудование"])
        first = book.create_sheet("П1,2+О (ПТС)")
        first.append(["Name", "Код", *[f"Оборудование {n}" for n in range(1, 9)]])
        first.append(["КА-5 T", 36488, "Вентилятор"])
        first["J2"] = " ДВИГАТЕЛЬ "
        second = book.create_sheet("П3,4 (ТС)")
        second.append(
            [
                "Name",
                "Designation",
                "Short_Name",
                "Код",
                "Оборудование 1",
                "Код2",
                *[f"Оборудование {n}" for n in range(2, 8)],
            ]
        )
        second.append(["КА-6 T", "x", "y", 36488, "Вентилятор", 5678, "Двигатель"])
        data = parse(book)
        self.assertFalse(data["errors"])
        self.assertIn("Источники", data["skipped"])
        self.assertEqual(len(data["rows"]), 2)
        self.assertEqual(data["rows"][0]["equipment"], ["000036488"])
        self.assertEqual(data["rows"][1]["equipment"], ["000005678", "000036488"])

    def test_only_explicit_codes_in_current_row(self):
        book = example([["000000003", "Двигатель"]])
        sheet = book["Отчёт 73"]
        sheet.delete_cols(6, 2)
        sheet["D3"] = None
        sheet.append(["КА-7 T", 36488, "Вентилятор", 3, "Двигатель"])
        sheet.append(["КА-8 T", None, "Вентилятор"])
        data = parse(book)
        self.assertFalse(data["errors"])
        self.assertEqual(data["rows"][0]["equipment"], ["000036488"])
        self.assertEqual(data["rows"][1]["equipment"], ["000000003", "000036488"])
        self.assertEqual(len(data["empty"]), 2)

    def test_skip_only_missing(self):
        data = parse(example())
        row = data["rows"][0]
        row.update(name="КА-5 Нет датчика", code="999")
        db = fixture()
        self.assertTrue(reconcile(data, db)["errors"])
        plan = reconcile(data, db, skip_missing=True)
        self.assertFalse(plan["errors"])
        self.assertEqual(len(plan["skipped_sensors"]), 1)
        for key in ("add", "remove", "create", "update", "changed"):
            self.assertFalse(plan[key])
        with tempfile.TemporaryDirectory() as tmp:
            write_report(Path(tmp), data, db, plan)
            report = load_workbook(Path(tmp) / "preview.xlsx")
            self.assertEqual(report["Пропущенные датчики"]["B2"].value, "999")
            report.close()
        for name, code in [
            ("КА-5 T", "999"),
            ("КА-5 Другой", "101"),
            ("КА-8 X", "999"),
            ("КА-5 X", ""),
            ("X", "999"),
        ]:
            row.update(name=name, code=code)
            plan = reconcile(data, db, skip_missing=True)
            self.assertTrue(plan["errors"])
            self.assertFalse(plan["skipped_sensors"])
