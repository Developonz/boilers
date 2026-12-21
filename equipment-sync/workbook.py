"""Read equipment and mappings by column headers, independently of tab names."""

import os
import re
from collections import defaultdict
from io import BytesIO

import openpyxl

from planner import code_key, name_key


def value(cell):
    if cell is None or cell.value is None:
        return ""
    v = cell.value
    if cell.data_type in {"f", "e"} or isinstance(v, bool):
        raise ValueError("Формула или ошибка Excel, сохраните значения")
    if isinstance(v, (float, int)):
        if int(v) != v or abs(v) >= 10**15:
            raise ValueError(f"Некорректный числовой код {v}")
        fmt = cell.number_format.split(";")[0]
        return str(int(v)).zfill(len(fmt) if re.fullmatch("0+", fmt) else 0)
    return str(v).strip()


def header(rows, master):
    for line, cells in enumerate(rows, 1):
        if line > 50:
            break
        names = [name_key(c.value) for c in cells]
        if master:
            codes = {"код", "код оборудования", "код объекта", "код ео", "code"}
            titles = {
                "name",
                "название",
                "наименование",
                "оборудование",
                "наименование оборудования",
                "название оборудования",
                "наименование ео",
                "наименование объекта",
                "объект",
            }
            if os.getenv("CATALOG_CODE_HEADER"):
                codes = {name_key(os.environ["CATALOG_CODE_HEADER"])}
            if os.getenv("CATALOG_NAME_HEADER"):
                titles = {name_key(os.environ["CATALOG_NAME_HEADER"])}
            ci = [i for i, h in enumerate(names) if h in codes]
            ni = [i for i, h in enumerate(names) if h in titles]
            if not ci or not ni:
                continue
            if len(ci) != 1 or len(ni) != 1:
                raise ValueError(f"Строка {line}: неоднозначные заголовки справочника")
            return (
                line,
                ci[0],
                ni[0],
                {},
                names.index("ka_id") if "ka_id" in names else None,
            )
        ni = [
            i
            for i, h in enumerate(names)
            if h in {"name", "имя датчика", "наименование датчика"}
        ]
        if not ni:
            continue
        pairs = {}
        for i, h in enumerate(names):
            match = re.fullmatch(r"(код|оборудование)[\s_]*№?\s*(\d*)", h)
            if not match:
                continue
            field, n = match.groups()
            pair = pairs.setdefault(int(n or 1), {})
            if field in pair:
                raise ValueError(f"Строка {line}: дублирующийся столбец {h}")
            pair[field] = i
        if not pairs or not any("оборудование" in pair for pair in pairs.values()):
            continue
        if len(ni) != 1:
            raise ValueError(f"Строка {line}: требуется один столбец Name")
        opc = [
            i
            for i, h in enumerate(names)
            if h in {"kod_itemopc", "код датчика", "код асу тп"}
        ]
        if len(opc) > 1:
            raise ValueError("Повторный код датчика")
        return line, opc[0] if opc else None, ni[0], pairs, None
    return None


def read(content, clear_empty=False):
    book = openpyxl.load_workbook(BytesIO(content), data_only=False, read_only=True)
    try:
        return parse(book, clear_empty)
    finally:
        book.close()


def parse(book, clear_empty):
    sheets = [s for s in book if name_key(s.title) == "оборудование"]
    if len(sheets) != 1:
        raise ValueError("Нужен один лист Оборудование")
    catalog, scopes, errors, rows, skipped, empty = {}, {}, [], [], [], []
    aliases = defaultdict(set)
    for sheet in sheets + [s for s in book if s not in sheets]:
        master = sheet in sheets
        sheet.reset_dimensions()
        source = iter(sheet.rows)
        try:
            found = header(source, master)
        except ValueError as exc:
            errors.append([sheet.title, "", "", str(exc)])
            continue
        if not found:
            if master:
                raise ValueError("Не найдены код и название на листе Оборудование")
            skipped.append(sheet.title)
            continue
        line, ci, ni, pairs, scope = found
        for pos, cells in enumerate(source, line + 1):
            ref = f"{sheet.title}!{pos}"

            def get(i, cells=cells):
                return value(cells[i]) if i is not None and i < len(cells) else ""

            code = name = ""
            try:
                code, name = get(ci), get(ni)
                if master:
                    if not (code or name):
                        continue
                    if not code or not name:
                        raise ValueError("Не указан код или имя оборудования")
                    if code in catalog and catalog[code] != name:
                        raise ValueError("Разные названия у одного кода")
                    boiler = get(scope)
                    if boiler and scopes.setdefault(code, boiler) != boiler:
                        raise ValueError("Противоречащие ka_id")
                    catalog[code] = name
                    aliases[code_key(code)].add(code)
                    continue
                targets = set()
                for n, pair in pairs.items():
                    short = get(pair.get("код"))
                    if not short:
                        continue
                    title = get(pair.get("оборудование"))
                    matches = aliases.get(code_key(short), ())
                    label = f"код «{short}»"
                    if len(matches) != 1:
                        message = f"Оборудование {n}, {label}: найдено {len(matches)} вариантов"
                        if matches:
                            options = sorted(matches)[:10]
                            details = [
                                f"{item} (ka_id={scopes[item]})"
                                if item in scopes
                                else item
                                for item in options
                            ]
                            message += ". Коды: " + ", ".join(details)
                            if len(matches) > len(options):
                                message += ", …"
                        raise ValueError(message)
                    full = next(iter(matches))
                    if title and name_key(title) != name_key(catalog[full]):
                        raise ValueError(
                            f"Пара {n}, {full}: «{title}» не совпадает со справочником «{catalog[full]}»"
                        )
                    targets.add(full)
                if not (targets or name or code):
                    continue
                if not name:
                    raise ValueError("Нет Name")
                if not targets:
                    empty.append([ref, code, name])
                    if not clear_empty:
                        continue
                rows.append(
                    {
                        "ref": ref,
                        "code": code,
                        "name": name,
                        "equipment": sorted(targets),
                    }
                )
            except ValueError as exc:
                errors.append([ref, code, name, str(exc)])
    if not catalog or not (rows or scopes):
        errors.append(["", "", "", "Пустой справочник или нет строк сопоставления"])
    return {
        "catalog": catalog,
        "scopes": scopes,
        "rows": rows,
        "errors": errors,
        "skipped": skipped,
        "empty": empty,
    }
