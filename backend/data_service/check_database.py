"""Verify an existing monitoring database without migrations or background jobs."""

import sys

import psycopg
from psycopg import sql
from shared.storage.database import DatabaseSettings


def main():
    settings = DatabaseSettings.from_env()
    print(
        f"PostgreSQL {settings.host}:{settings.port}/{settings.dbname}, схема {settings.schema}"
    )
    try:
        with psycopg.connect(
            host=settings.host,
            port=settings.port,
            dbname=settings.dbname,
            user=settings.user,
            password=settings.password,
            connect_timeout=max(1, int(settings.timeout)),
            options="-c default_transaction_read_only=on -c statement_timeout=15000",
        ) as db:
            query = sql.SQL("""
                SELECT st.external_id, st.name, count(DISTINCT b.id), count(s.id)
                FROM {schema}.stations st
                LEFT JOIN {schema}.boilers b ON b.station_id = st.id
                LEFT JOIN {schema}.sensors s ON s.boiler_id = b.id
                GROUP BY st.id, st.external_id, st.name ORDER BY st.external_id
            """).format(schema=sql.Identifier(settings.schema))
            rows = db.execute(query).fetchall()
    except psycopg.Error as error:
        print(f"Ошибка проверки PostgreSQL: {error}", file=sys.stderr)
        return 1
    for code, name, boilers, sensors in rows:
        print(f"{code} / {name} — котлов {boilers}, датчиков {sensors}")
    if not any(row[3] for row in rows):
        print("Доступ есть, но каталог датчиков пуст.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
