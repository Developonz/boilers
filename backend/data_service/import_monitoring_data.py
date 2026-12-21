"""Import authoritative catalogues and hourly Parquet data into PostgreSQL."""

import argparse
import logging
import os
import threading
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from shared.storage.database import DatabaseSettings, DatabaseUnavailable, PostgresStore
from shared.storage.fleet_import import import_fleet
from shared.telemetry.import_sources import source_path
from shared.telemetry.importer import import_sources, poll_interval, watch_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-schema", action="store_true", help="Создать или обновить схему PostgreSQL")
    parser.add_argument("--import-fleet", nargs="?", const="", metavar="JSON",
                        help="Перенести парк из FLEET_CONFIG или data/boilers.json в PostgreSQL")
    parser.add_argument("--links", type=Path, help="Связи оборудования CSV/XLSX")
    parser.add_argument("--boiler-id", type=int, action="append", default=[],
                        help="Внутренний ID котла из PostgreSQL; можно повторять")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="База относительных путей импорта")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[1] / ".env")
    parser.add_argument("--check", action="store_true", help="Проверить источники из БД и связи без записи")
    parser.add_argument("--watch", action="store_true", help="Импортировать новые версии файлов на постоянной основе")
    parser.add_argument("--allow-unmatched-links", action="store_true",
                        help="Разрешить строки связей вне выбранного набора источников")
    args = parser.parse_args()
    if (args.init_schema or args.import_fleet is not None) and (args.links or args.check or args.boiler_id or args.watch):
        parser.error("Подготовка схемы и перенос парка выполняются отдельно от импорта телеметрии")
    if args.check and args.watch:
        parser.error("--check и --watch несовместимы")
    if not args.init_schema and args.import_fleet is None and not args.links:
        parser.error("для импорта нужен --links")

    load_dotenv(args.env_file, override=False, encoding="utf-8-sig")
    logging.basicConfig(level=logging.INFO)
    settings = DatabaseSettings.from_env()
    if not settings.enabled:
        raise SystemExit("Настройте POSTGRES_ENABLED=true и подключение в --env-file")
    store = PostgresStore(replace(settings, manage_schema=args.init_schema))
    try:
        if args.init_schema:
            store.initialize()
            print(f"Схема {settings.schema} готова.")
        if args.import_fleet is not None:
            config = args.import_fleet or os.getenv("FLEET_CONFIG", "").strip() or "data/boilers.json"
            path = source_path(args.root, config)
            count = import_fleet(store, path, args.root.resolve())
            print(f"{settings.schema}: перенесено котлов из {path}: {count}")
            return
        if args.init_schema:
            return
        if not args.watch:
            import_sources(store, args)
            return
        watch_sources(store, args, poll_interval(), threading.Event())
    except KeyboardInterrupt:
        if not args.watch:
            raise
    except (OSError, ValueError, DatabaseUnavailable) as error:
        parser.exit(1, f"{error}\n")
    finally:
        store.close()


if __name__ == "__main__":
    main()
