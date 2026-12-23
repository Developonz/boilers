"""Read-only smoke test of the warehouse used by data-service."""

import argparse
import math
import os
import sys
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import psycopg
from psycopg import sql


def env(key, default=""):
    return os.getenv("KHD_" + key, default).strip()


def columns(db, table):
    cursor = db.execute(sql.SQL("SELECT * FROM {} LIMIT 0").format(table))
    return {c.name.replace("_", "").casefold(): c.name for c in cursor.description}


def field(names, *choices, optional=False):
    for key in choices:
        if key in names:
            return sql.Identifier(names[key])
    if not optional:
        raise ValueError(
            f"Нет колонки {' / '.join(choices)}. Есть: {', '.join(names.values())}"
        )


def source_system_id(boiler):
    if boiler not in range(1, 9):
        raise ValueError("Для КХД нужен номер котла от 1 до 8")
    first = 1 + 2 * ((boiler - 1) // 2)
    key = f"KHD_SOURCE_SYSTEM_ID_{first}_{first + 1}"
    source_id = os.getenv(key, "").strip()
    if not source_id:
        raise ValueError(f"Для КА-{boiler} заполните {key} в .env")
    return source_id


def query(db, boiler=None):
    schema = env("SCHEMA", "dw_gen")
    items = sql.Identifier(schema, "item_opc")
    values = sql.Identifier(schema, "value_opc")
    i, v = columns(db, items), columns(db, values)
    item_source = field(i, "sourcesystemid", optional=True)
    value_source = field(v, "sourcesystemid", optional=True)
    if bool(item_source) != bool(value_source):
        missing = "value_opc" if item_source else "item_opc"
        raise ValueError(f"В {missing} нет source_system_id. Проверьте ключ связи таблиц.")
    if item_source:
        if boiler is None:
            raise ValueError("Укажите --boiler 1…8 для выбора источника КХД")
        source_id = source_system_id(boiler)
        print(f"КА-{boiler}, source_system_id={source_id}")
        scoped = sql.SQL("(SELECT * FROM {} WHERE {}={})")
        items = scoped.format(items, item_source, sql.Literal(source_id))
        values = scoped.format(values, value_source, sql.Literal(source_id))
    item = field(i, "koditemopc")
    code = field(v, "koditemopc")
    at = field(v, "timevalue", "timestamp")
    quality = field(v, "currstatus")
    value = field(v, "currvalue")
    label = field(v, "currtext", "valuetext", "txt", optional=True)
    extra = sql.SQL("")
    text = sql.SQL("NULL::text")
    if label:
        text = sql.SQL("v.{}::text").format(label)
    if env("DISCRETE_TABLE"):
        if boiler is None:
            raise ValueError(
                "Для diskret_status укажите --boiler"
            )
        source_id = source_system_id(boiler)
        table = sql.Identifier(schema, env("DISCRETE_TABLE"))
        d = columns(db, table)
        extra = sql.SQL("LEFT JOIN {} d ON d.{}=i.{} AND d.{}=v.{} AND d.{}={}").format(
            table,
            field(d, "koddiskret"),
            field(i, "koddiskret"),
            field(d, "statusval"),
            value,
            field(d, "sourcesystemid"),
            sql.Literal(source_id),
        )
        text = sql.SQL("COALESCE(NULLIF(btrim(d.{}::text), ''), {})").format(field(d, "description"), text)
    elif not label:
        print(
            "Нет текстовой колонки и не задан справочник. Для состояний останутся числовые коды."
        )
    print(f"Структура {schema}.item_opc и {schema}.value_opc проверена.")
    return (
        sql.SQL("""
        SELECT i.{item}::text, v.{at}, v.{value}, {text}
        FROM {values} v JOIN {items} i ON v.{code}=i.{item} {extra}
        WHERE v.{quality}=192 AND v.{at}>=%s AND v.{at}<%s
          AND (v.{value} IS NOT NULL OR {text} IS NOT NULL)
    """).format(
            items=items,
            values=values,
            code=code,
            item=item,
            at=at,
            quality=quality,
            value=value,
            text=text,
            extra=extra,
        ),
        item,
        items,
    )


def sample(db, statement, begin, end, zone, code):
    base, item, items = statement
    params = [begin.astimezone(zone), end.astimezone(zone)]
    if code:
        found = db.execute(
            sql.SQL("SELECT 1 FROM {} AS catalog WHERE {}::text=%s LIMIT 2").format(items, item),
            (code,),
        ).fetchall()
        if len(found) != 1:
            print(f"OPC {code}: совпадений в item_opc — {len(found)}, требуется одно.")
            return False
        base += sql.SQL(" AND i.{}::text=%s").format(item)
        params.append(code)
    rows = db.execute(base + sql.SQL(" LIMIT 100"), params).fetchall()
    title = f"OPC {code}" if code else "Общая выборка"
    if not rows:
        print(f"{title}: нет измерений качества 192 с заполненным значением.")
        return False
    for sensor, at, value, label in rows:
        if not isinstance(at, datetime):
            raise TypeError("Время измерения не является датой PostgreSQL")
        if label or (value is not None and math.isfinite(float(value))):
            print(
                f"{title}: прочитано {len(rows)} строк (лимит 100). Пример: OPC {sensor}, "
                f"{at}, значение {value}, подпись {label or '—'}"
            )
            return True
    print(f"{title}: нет пригодных значений в выборке.")
    return False


def run(db, args):
    zone = ZoneInfo(env("TIMEZONE", "Asia/Irkutsk"))
    db.execute("SELECT set_config('TimeZone', %s, true)", (zone.key,))
    statement = query(db, args.boiler)
    lag = int(env("LAG_MINUTES", "10"))
    if not 0 <= lag <= 59:
        raise ValueError("KHD_LAG_MINUTES должен быть от 0 до 59")
    end = (datetime.now(UTC) - timedelta(minutes=lag)).replace(
        minute=0, second=0, microsecond=0
    )
    begin = end - timedelta(hours=args.hours)
    print(f"Закрытые часы: {begin.astimezone(zone)} — {end.astimezone(zone)}")
    results = [
        sample(db, statement, begin, end, zone, code) for code in args.code or [None]
    ]
    if not all(results):
        return 2
    base, item, _ = statement
    if args.code:
        base += sql.SQL(" AND i.{}::text=ANY(%s)").format(item)
    params = [end.astimezone(zone), (end + timedelta(hours=1)).astimezone(zone)]
    if args.code:
        params.append(args.code)
    if not db.execute(base + sql.SQL(" LIMIT 1"), params).fetchone():
        print(
            "История читается, но в проверенной выборке пока нет записи после границы часа. "
            "Синхронизация может ожидать новые данные."
        )
        return 2
    print(
        "Проверка чтения пройдена. Локальная БД и расчёт часовых значений не проверялись."
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description="Проверка чтения КХД без записи")
    parser.add_argument("--code", action="append", help="Kod_ItemOPC, можно повторять")
    parser.add_argument(
        "--hours", type=int, default=1, help="Число закрытых часов (1–168)"
    )
    parser.add_argument(
        "--boiler", type=int, choices=range(1, 9), help="Номер котла для выбора источника КХД"
    )
    args = parser.parse_args()
    if not 1 <= args.hours <= 168:
        parser.error("--hours от 1 до 168")
    try:
        if not env("HOST") or not env("USER"):
            raise ValueError("Заполните KHD_HOST и KHD_USER в .env")
        with psycopg.connect(
            host=env("HOST"),
            port=int(env("PORT", "5432")),
            dbname=env("DB", "dw"),
            user=env("USER"),
            password=os.getenv("KHD_PASSWORD", ""),
            sslmode=env("SSLMODE", "prefer"),
            connect_timeout=10,
            application_name="khd-check",
            options="-c default_transaction_read_only=on -c statement_timeout=30000",
        ) as db:
            print("Подключение к КХД установлено. Только чтение.")
            return run(db, args)
    except (psycopg.Error, ValueError, KeyError, TypeError) as exc:
        print(f"Ошибка проверки: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
