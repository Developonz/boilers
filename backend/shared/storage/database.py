"""PostgreSQL persistence. Business rows are immutable; caches are transactional."""

import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from shared.profiling import measure_stage

from .calculations import CalculationRecords
from .catalog import CatalogQueries
from .dashboard import DashboardRecords
from .keys import lock_number
from .observations import ObservationProgress
from .reviews import ExpertReviews

logger = logging.getLogger(__name__)


class DatabaseUnavailable(RuntimeError):
    pass


class ReviewConflict(ValueError):
    pass


@dataclass(frozen=True)
class DatabaseSettings:
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 5432
    dbname: str = ""
    user: str = ""
    password: str = ""
    schema: str = "digital_toir_predict"
    timezone: str = "Asia/Irkutsk"
    pool_size: int = 6
    timeout: float = 5.0
    catalog_required: bool = False
    manage_schema: bool = True

    @classmethod
    def from_env(cls):
        configured = os.getenv("POSTGRES_ENABLED", "").lower()
        if configured not in ("", "true", "false", "1", "0"):
            raise ValueError("POSTGRES_ENABLED: true или false")
        enabled = configured in ("true", "1") if configured else bool(os.getenv("POSTGRES_DB"))
        return cls(
            enabled=enabled,
            host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
            port=int(os.getenv("POSTGRES_PORT", "5432")),
            dbname=os.getenv("POSTGRES_DB", ""),
            user=os.getenv("POSTGRES_USER", ""),
            password=os.getenv("POSTGRES_PASSWORD", ""),
            schema=os.getenv("POSTGRES_SCHEMA", "digital_toir_predict"),
            timezone=os.getenv("DASHBOARD_TIMEZONE", "Asia/Irkutsk"),
            pool_size=int(os.getenv("POSTGRES_POOL_SIZE", "6")),
            timeout=float(os.getenv("POSTGRES_TIMEOUT_SECONDS", "5")),
            catalog_required=enabled,
            manage_schema=not enabled,
        )


class PostgresStore(
    CatalogQueries, CalculationRecords, DashboardRecords, ExpertReviews, ObservationProgress
):
    """Expose monitoring queries through one pool and timestamp policy."""

    def __init__(self, settings=None):
        self.settings = settings or DatabaseSettings.from_env()
        if not re.fullmatch(
            "[a-z_][a-z0-9_]*", self.settings.schema
        ) or self.settings.schema.startswith("pg_"):
            raise ValueError("POSTGRES_SCHEMA: lower_snake_case, без префикса pg_")
        if self.settings.pool_size < 2 or self.settings.timeout <= 0:
            raise ValueError("POSTGRES_POOL_SIZE >= 2, POSTGRES_TIMEOUT_SECONDS > 0")
        self.enabled = self.settings.enabled
        self._pool = None
        self._initialized = False
        self._init_lock = threading.RLock()
        self._classifier_lock = threading.Lock()
        self._classifier_inflight = {}
        self._retry_at = 0.0
        self.error = None

    def timestamp(self, value):
        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            raise ValueError("Не указан момент наблюдения")
        if stamp.tz is None:
            stamp = stamp.tz_localize(
                self.settings.timezone, ambiguous="raise", nonexistent="raise"
            )
        return stamp.tz_convert("UTC").to_pydatetime()

    def initialize(self):
        if not self.enabled:
            raise DatabaseUnavailable("PostgreSQL не настроен: заполните POSTGRES_* в backend/.env")
        if time.monotonic() < self._retry_at:
            raise DatabaseUnavailable(self.error or "PostgreSQL временно недоступен")
        with self._init_lock:
            if self._initialized:
                return
            try:
                from psycopg.conninfo import make_conninfo
                from psycopg.rows import dict_row
                from psycopg_pool import ConnectionPool

                if self._pool is None:
                    s = self.settings
                    connection = make_conninfo(
                        host=s.host,
                        port=s.port,
                        dbname=s.dbname,
                        user=s.user,
                        password=s.password,
                        connect_timeout=max(1, int(s.timeout)),
                        application_name="digital_toir_predict",
                    )
                    self._pool = ConnectionPool(
                        connection,
                        min_size=0,
                        max_size=s.pool_size,
                        open=True,
                        timeout=s.timeout,
                        kwargs={"row_factory": dict_row},
                        configure=self._configure_connection,
                        reconnect_timeout=15,
                    )
                if self.settings.manage_schema:
                    with self._pool.connection() as conn:
                        self._migrate(conn)
                else:
                    with self._pool.connection() as conn:
                        relation = f"{self.settings.schema}.dashboard_hours"
                        if conn.execute("SELECT to_regclass(%s) AS relation", (relation,)).fetchone()["relation"] is None:
                            raise DatabaseUnavailable(
                                "Схема PostgreSQL требует подготовки. Выполните import_monitoring_data.py --init-schema."
                            )
                self._initialized = True
                self.error = None
            except DatabaseUnavailable:
                raise
            except Exception as exc:
                self._failed(exc)
                raise DatabaseUnavailable(self.error) from exc

    def _configure_connection(self, conn):
        from psycopg import sql

        # A pool belongs to one store/schema. Set these once per connection.
        with conn.transaction():
            conn.execute(sql.SQL("SET search_path TO {}, pg_catalog").format(
                sql.Identifier(self.settings.schema)))
            conn.execute("SET TIME ZONE 'UTC'")

    def _migrate(self, conn):
        from psycopg import sql

        conn.execute(
            "SELECT pg_advisory_xact_lock(%s)",
            (lock_number("digital_toir_predict/migration"),),
        )
        conn.execute(
            sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
                sql.Identifier(self.settings.schema)
            )
        )
        conn.execute(
            sql.SQL("SET LOCAL search_path TO {}, pg_catalog").format(
                sql.Identifier(self.settings.schema)
            )
        )
        conn.execute('''CREATE TABLE IF NOT EXISTS schema_migrations (
            name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())''')
        applied = {r['name'] for r in conn.execute('SELECT name FROM schema_migrations').fetchall()}
        for migration in sorted((Path(__file__).resolve().parents[1] / "migrations").glob("*.sql")):
            if migration.name not in applied:
                logger.info('Applying PostgreSQL migration %s', migration.name)
                conn.execute(migration.read_text(encoding="utf-8"))
                conn.execute('INSERT INTO schema_migrations(name) VALUES (%s)', (migration.name,))

    def _failed(self, exc):
        self.error = (
            "PostgreSQL недоступен ("
            + type(exc).__name__
            + "). Проверьте подключение и права на схему."
        )
        self._retry_at = time.monotonic() + 15
        logger.warning("%s", self.error)

    @contextmanager
    def connection(self):
        self.initialize()
        from psycopg import Error, InterfaceError, OperationalError
        from psycopg_pool import PoolTimeout

        try:
            with measure_stage("postgres"), self._pool.connection() as conn:
                yield conn
        except PoolTimeout as exc:
            raise DatabaseUnavailable("Истекло ожидание свободного соединения PostgreSQL") from exc
        except Error as exc:
            state = exc.sqlstate or ""
            if (state.startswith("08") or state in {"57P01", "57P02", "57P03"}
                    or (not state and isinstance(exc, (InterfaceError, OperationalError)))):
                self._failed(exc)
                raise DatabaseUnavailable(self.error) from exc
            reason = f"Ошибка запроса PostgreSQL: {type(exc).__name__} ({state or 'без SQLSTATE'})"
            logger.warning("%s", reason)
            raise DatabaseUnavailable(reason) from exc

    def close(self):
        if self._pool is not None:
            self._pool.close()
