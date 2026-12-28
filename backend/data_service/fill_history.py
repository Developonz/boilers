"""Загрузить пропуски по всем котлам без ожидания часового цикла."""
import argparse
import logging
import threading
from dataclasses import replace

import pandas as pd
import psycopg
from shared.storage.database import DatabaseSettings, PostgresStore

from data_service.warehouse import (
    HOUR,
    OpcWarehouse,
    WarehouseSettings,
    gap_lock,
    logger,
    match_channels,
    repair_history,
    source_groups,
    warehouse_sensors,
)


def fill_history(store, settings, first, until, *, refresh=False):
    """Process dashboard hour labels [first, until), leaving both scheduler cursors alone."""
    first, until = (pd.Timestamp(store.timestamp(t)) for t in (first, until))
    if any(pd.isna(t) or t != t.floor("h") for t in (first, until)) or first >= until:
        raise ValueError("Укажите целые часы, конец должен быть позже начала")
    if until - HOUR > settings.through(pd.Timestamp.now(tz="UTC")) - settings.overlap * HOUR:
        raise ValueError("Конец периода заходит в окно текущей синхронизации")
    boilers = warehouse_sensors(store, settings.station)
    settings = replace(settings, gap_seeds={})
    stop = threading.Event()
    total = failures = 0
    logger.info("КХД: дозагрузка с %s до %s, котлов %d, ожидаю доступ к проверке пропусков",
                first, until, len(boilers))
    with store.connection() as local, gap_lock(local, wait=True), \
            psycopg.connect(**settings.connection, autocommit=True) as remote:
        source = OpcWarehouse(remote, settings)
        for scope, group in source_groups(source, boilers).items():
            try:
                assigned = match_channels(source, group, scope)
            except (psycopg.Error, ValueError):
                failures += 1
                logger.exception("КХД: не удалось сопоставить каналы источника %s", scope)
                continue
            failures += len(group.keys() - assigned.keys())
            left = first
            while left < until:
                end = min(left + settings.repair_hours * HOUR, until) - HOUR
                try:
                    total += repair_history(
                        local, source, scope, assigned, end, store, settings, stop, set(),
                        window=(first, left - HOUR, end, until - HOUR), refresh=refresh,
                    )
                except (psycopg.Error, ValueError, OSError) as exc:
                    local.rollback()
                    failures += 1
                    logger.error("КХД: ошибка дозагрузки %s — %s, источник %s, %s", left, end, scope, exc)
                    break
                left = end + HOUR
    logger.info("КХД: дозагрузка завершена, записано значений %d, ошибок %d", total, failures)
    if failures:
        raise RuntimeError("Дозагрузка выполнена частично. После устранения ошибок повторите команду")
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="first", help="Первый час дашборда, по умолчанию KHD_GAP_REPAIR_FROM")
    parser.add_argument("--until", required=True, help="Исключающая правая граница по времени дашборда")
    parser.add_argument("--refresh", action="store_true",
                        help="Также исправить уже записанные значения в явно заданном диапазоне")
    args = parser.parse_args()
    if args.refresh and not args.first:
        parser.error("Для --refresh явно укажите --from и --until")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    store = PostgresStore(replace(DatabaseSettings.from_env(), manage_schema=False))
    try:
        settings = WarehouseSettings.from_env(store.settings.timezone)
        first = args.first or settings.gap_from
        if first is None:
            parser.error("Укажите --from или KHD_GAP_REPAIR_FROM")
        fill_history(store, settings, first, args.until, refresh=args.refresh)
    finally:
        store.close()


if __name__ == "__main__":
    main()
