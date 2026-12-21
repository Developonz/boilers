"""Single-run catalog reconciliation: inspect, plan, apply."""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from dotenv import load_dotenv

import database
import rollback
from planner import reconcile
from report import write_report
from workbook import read


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def digest(data):
    return hashlib.sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def export_links(db, station, folder):
    rows = database.export_station(db, station)
    with (folder / "links.pending").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "tpp_id",
                "ka_id",
                "kod_itemopc",
                "equipment_id",
                "equipment_name",
            ],
            delimiter=";",
        )
        writer.writeheader()
        writer.writerows(rows)


def target(station):
    return {
        "station": station,
        "host": os.environ["POSTGRES_HOST"],
        "port": os.getenv("POSTGRES_PORT", "5432"),
        "database": os.environ["POSTGRES_DB"],
        "schema": os.getenv("POSTGRES_SCHEMA", "digital_toir_predict"),
    }


def undo(args, folder):
    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}_[0-9]{6}Z", args.run or ""):
        raise ValueError("Укажите --run и имя каталога запуска apply из reports")
    source = Path("reports") / args.run
    if not (source / "receipt.json").is_file():
        raise ValueError(
            "Нет квитанции apply. Запуск другой версии или указан не тот каталог."
        )
    station = os.environ["STATION_ID"].strip()

    def read(name):
        return json.loads((source / name).read_text(encoding="utf-8"))

    receipt = read("receipt.json")
    before, after = read("before.json"), read("after.json")
    if receipt != {
        "target": target(station),
        "before": digest(before),
        "after": digest(after),
        "kind": "apply",
    }:
        raise ValueError("Изменились настройки подключения или файлы запуска.")
    if before == after:
        print("Этот запуск не изменил каталог.")
        return 0
    with database.connect() as db:
        current = database.snapshot(db, station, bool(args.confirm))
        if current == before:
            print("Исходное состояние уже восстановлено.")
            return 0
        plan = rollback.inverse(before, after, current)
        token = digest([args.run, receipt, plan])
        save(folder / "rollback.json", dict(run=args.run, fingerprint=token, **plan))
        print(
            "Удалить новых объектов:",
            len(plan["delete_equipment"]),
            "восстановить объектов:",
            len(plan["restore_equipment"]),
            "снять связей:",
            len(plan["remove_links"]),
            "вернуть связей:",
            len(plan["restore_links"]),
        )
        if not args.confirm:
            print("Отпечаток отмены:", token)
            return 0
        if args.confirm != token:
            raise ValueError("Не совпадает отпечаток отмены")
        rollback.restore(db, plan, station, before)
        export_links(db, station, folder)
    print("Каталог восстановлен. Транзакция зафиксирована.")
    (folder / "links.pending").rename(folder / "links.csv")
    return 0


def main():
    load_dotenv(Path(__file__).with_name(".env"), interpolate=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["inspect", "plan", "apply", "stations", "rollback"],
        nargs="?",
        default="plan",
    )
    parser.add_argument(
        "--file", type=Path, default=Path(os.getenv("WORKBOOK", "input/mapping.xlsx"))
    )
    parser.add_argument("--confirm", help="Отпечаток из plan")
    parser.add_argument(
        "--clear-empty",
        action="store_true",
        help="Убрать все связи у явно перечисленных датчиков с пустыми ячейками",
    )
    parser.add_argument("--run", help="Имя папки apply внутри reports для отката")
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Пропустить датчики без совпадений по коду и имени",
    )
    args = parser.parse_args()
    if args.skip_missing and args.mode not in ("plan", "apply"):
        parser.error("--skip-missing применяется только с plan и apply")
    if args.run and args.mode != "rollback":
        parser.error("--run применяется только с rollback")
    if args.mode == "stations":
        for row in database.inventory():
            print(row)
        return 0
    folder = Path("reports") / datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    folder.mkdir(parents=True)
    print("Отчёт:", folder)
    if args.mode == "rollback":
        return undo(args, folder)
    content = args.file.read_bytes()
    data = read(content, args.clear_empty)
    save(folder / "workbook.json", data)
    tabs = sorted({r["ref"].rsplit("!", 1)[0] for r in data["rows"]})
    print(
        "Оборудование:",
        len(data["catalog"]),
        "строки:",
        len(data["rows"]),
        "без связей:",
        len(data["empty"]),
        "ошибки:",
        len(data["errors"]),
    )
    print("Листы с данными:", tabs, "пропущены:", data["skipped"])
    if args.mode == "inspect" or data["errors"]:
        write_report(folder, data)
    if data["errors"]:
        print("Первые ошибки:", data["errors"][:5])
        return 2
    if args.mode == "inspect":
        return 0
    station = os.environ["STATION_ID"].strip()
    if not station:
        raise ValueError("Заполните STATION_ID")
    apply = args.mode == "apply"
    with database.connect() as db:
        state = database.snapshot(db, station, apply)
        plan = reconcile(data, state, skip_missing=args.skip_missing)
        print("Пропущено строк без датчика:", len(plan["skipped_sensors"]))
        token = digest(
            {
                "station": station,
                "host": os.environ["POSTGRES_HOST"],
                "port": os.getenv("POSTGRES_PORT", "5432"),
                "database": os.environ["POSTGRES_DB"],
                "schema": os.getenv("POSTGRES_SCHEMA", "digital_toir_predict"),
                "file": hashlib.sha256(content).hexdigest(),
                "clear_empty": args.clear_empty,
                "skip_missing": args.skip_missing,
                "state": state,
                "plan": plan,
            }
        )
        save(folder / "before.json", state)
        save(folder / "plan.json", dict(station=station, fingerprint=token, **plan))
        print(
            "Датчиков в БД:",
            len(state["sensors"]),
            "сопоставлено:",
            len(plan["expected"]),
        )
        print(
            "Создать объектов:",
            len(plan["create"]),
            "изменить:",
            len(plan["update"]),
            "добавить связей:",
            len(plan["add"]),
            "убрать:",
            len(plan["remove"]),
        )
        if not apply or plan["errors"]:
            write_report(folder, data, state, plan)
        if plan["errors"]:
            print(
                "Запись заблокирована. Ошибок:", len(plan["errors"]), plan["errors"][:5]
            )
            return 2
        if not apply:
            print("Отпечаток плана:", token)
            return 0
        if args.confirm != token:
            raise ValueError("Нет подтверждения актуального плана. Повторите plan.")
        database.execute(db, plan)
        database.verify(db, plan)
        after = database.read_state(db, station)
        save(folder / "after.json", after)
        save(
            folder / "receipt.json",
            {
                "target": target(station),
                "before": digest(state),
                "after": digest(after),
                "kind": "apply",
            },
        )
        export_links(db, station, folder)
    print("Транзакция зафиксирована. Изменённых котлов:", len(plan["changed"]))
    (folder / "links.pending").rename(folder / "links.csv")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, psycopg.Error) as exc:
        sys.exit(f"Ошибка: {exc}")
