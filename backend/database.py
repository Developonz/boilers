"""PostgreSQL persistence. Business rows are immutable; caches are transactional."""

import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class DatabaseUnavailable(RuntimeError):
    pass


class ReviewConflict(ValueError):
    pass


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")
        ).encode()
    ).hexdigest()


def lock_number(value):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big", signed=True)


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

    @classmethod
    def from_env(cls):
        enabled = os.getenv("POSTGRES_ENABLED", "").lower()
        if enabled not in ("", "true", "false", "1", "0"):
            raise ValueError("POSTGRES_ENABLED: true или false")
        return cls(
            enabled=enabled in ("true", "1") if enabled else bool(os.getenv("POSTGRES_DB")),
            host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
            port=int(os.getenv("POSTGRES_PORT", "5432")),
            dbname=os.getenv("POSTGRES_DB", ""),
            user=os.getenv("POSTGRES_USER", ""),
            password=os.getenv("POSTGRES_PASSWORD", ""),
            schema=os.getenv("POSTGRES_SCHEMA", "digital_toir_predict"),
            timezone=os.getenv("DASHBOARD_TIMEZONE", "Asia/Irkutsk"),
            pool_size=int(os.getenv("POSTGRES_POOL_SIZE", "6")),
            timeout=float(os.getenv("POSTGRES_TIMEOUT_SECONDS", "5")),
        )


class PostgresStore:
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
                from psycopg import sql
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
                        reconnect_timeout=15,
                    )
                with self._pool.connection() as conn:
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
                    for migration in sorted((Path(__file__).parent / "migrations").glob("*.sql")):
                        conn.execute(migration.read_text(encoding="utf-8"))
                self._initialized = True
                self.error = None
            except Exception as exc:
                self._failed(exc)
                raise DatabaseUnavailable(self.error) from exc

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
        from psycopg import Error, sql
        from psycopg_pool import PoolTimeout

        try:
            with self._pool.connection() as conn:
                conn.execute(
                    sql.SQL("SET LOCAL search_path TO {}, pg_catalog").format(
                        sql.Identifier(self.settings.schema)
                    )
                )
                conn.execute("SET LOCAL TIME ZONE 'UTC'")
                yield conn
        except (Error, PoolTimeout) as exc:
            self._failed(exc)
            raise DatabaseUnavailable(self.error) from exc

    def close(self):
        if self._pool is not None:
            self._pool.close()

    def classifier(self, scope, at, model_key, input_key, compute):
        from psycopg.types.json import Jsonb

        key = digest(["classifier", scope, str(at), model_key, input_key])
        with self.connection() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_number(key),))
            row = conn.execute(
                "SELECT payload FROM prediction_cache WHERE cache_key=%s", (key,)
            ).fetchone()
            if row:
                return {**row["payload"], "_persistentCacheKey": key, "cacheSource": "postgresql"}
            result = compute()
            # Missing packages, failed inference and missing inputs must be retried.
            if result.get("status") == "ok" and isinstance(result.get("risk"), bool):
                conn.execute(
                    """INSERT INTO prediction_cache
                    (cache_key,cache_kind,tpp_id,boiler_id,timestamp,model_key,input_key,payload)
                    VALUES (%s,'classifier',%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                    (key, *scope, self.timestamp(at), model_key, input_key, Jsonb(result)),
                )
            return {**result, "_persistentCacheKey": key, "cacheSource": "computed"}

    def observations(self, scope, names, at, model_key, input_key, parameters, risk):
        """Publish the entire boiler/hour in one transaction; never round stored ratios."""
        from psycopg.types.json import Jsonb

        key = digest(["observations", scope, str(at), model_key, input_key, parameters, risk])
        with self.connection() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_number(key),))
            previous = conn.execute(
                "SELECT payload FROM prediction_cache WHERE cache_key=%s", (key,)
            ).fetchone()
            if previous:
                return previous["payload"]
            # First encounters of the same unknown OPC channel at different hours
            # must receive one persistent UUID, including across server workers.
            conn.execute(
                "SELECT pg_advisory_xact_lock(%s)", (lock_number(digest(["registry", scope])),)
            )
            records, ids = self._write_observations(conn, scope, names, at, parameters, risk)
            conn.execute(
                """INSERT INTO prediction_cache
                (cache_key,cache_kind,tpp_id,boiler_id,timestamp,model_key,input_key,payload,observation_ids)
                VALUES (%s,'observations',%s,%s,%s,%s,%s,%s,%s)""",
                (key, *scope, self.timestamp(at), model_key, input_key, Jsonb(records), ids),
            )
            return records

    def dashboard_snapshot(self, scope, at, model_key, input_key):
        key = digest(["dashboard", scope, str(at), model_key, input_key])
        with self.connection() as conn:
            row = conn.execute(
                "SELECT payload FROM prediction_cache WHERE cache_key=%s", (key,)
            ).fetchone()
        return row["payload"] if row else None

    def dashboard_snapshot_source(self, scope, at, model_key, source_version):
        """An unchanged source file needs no full telemetry fingerprint after restart."""
        from psycopg.types.json import Jsonb
        with self.connection() as conn:
            row = conn.execute(
                """SELECT payload FROM prediction_cache
                WHERE cache_kind='dashboard' AND tpp_id=%s AND boiler_id=%s
                    AND timestamp=%s AND model_key=%s
                    AND payload->'_source_version'=%s
                ORDER BY created_at DESC LIMIT 1""",
                (*scope, self.timestamp(at), model_key, Jsonb(list(source_version))),
            ).fetchone()
        return row["payload"] if row else None

    def tag_dashboard_source(self, scope, at, model_key, input_key, source_version):
        """Update only verified source metadata; predictions/observation IDs stay intact."""
        from psycopg.types.json import Jsonb
        with self.connection() as conn:
            conn.execute(
                "UPDATE prediction_cache SET payload=payload || %s WHERE cache_key=%s",
                (Jsonb(dict(_source_version=list(source_version), _snapshot_input_key=input_key)),
                 digest(["dashboard", scope, str(at), model_key, input_key])),
            )

    def save_dashboard_snapshot(self, scope, at, model_key, input_key, payload):
        from psycopg.types.json import Jsonb

        key = digest(["dashboard", scope, str(at), model_key, input_key])
        # Inference is outside this transaction: it may need classifier/observation
        # connections itself. Concurrent writers publish one complete JSON object.
        with self.connection() as conn:
            conn.execute(
                """INSERT INTO prediction_cache
                (cache_key,cache_kind,tpp_id,boiler_id,timestamp,model_key,input_key,payload)
                VALUES (%s,'dashboard',%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                (key, *scope, self.timestamp(at), model_key, input_key, Jsonb(payload)),
            )
            return conn.execute(
                "SELECT payload FROM prediction_cache WHERE cache_key=%s", (key,)
            ).fetchone()["payload"]

    def snapshot_reviews(self, versions):
        """One read for the whole fleet; preserve each detector's review scope."""
        from psycopg.types.json import Jsonb

        if not versions:
            return []
        with self.connection() as conn:
            return conn.execute(
                """SELECT DISTINCT ON (s.tpp_id,s.boiler_id,c.model_key,s.sensor_id)
                r.*,s.tpp_id,s.boiler_id,s.sensor_id,c.model_key,o.timestamp AS observation_timestamp
                FROM expert_reviews r JOIN sensor_registry s ON s.id=r.f_id
                JOIN sensor_observations o ON o.id=r.observation_id
                JOIN prediction_cache c ON c.observation_ids @> ARRAY[r.observation_id]
                    AND c.cache_kind='observations' AND c.tpp_id=s.tpp_id AND c.boiler_id=s.boiler_id
                JOIN jsonb_to_recordset(%s) AS v(tpp_id text,boiler_id text,model_key text)
                    ON v.tpp_id=s.tpp_id AND v.boiler_id=s.boiler_id AND v.model_key=c.model_key
                ORDER BY s.tpp_id,s.boiler_id,c.model_key,s.sensor_id,r.id DESC""",
                (Jsonb(versions),),
            ).fetchall()

    def _write_observations(self, conn, scope, names, at, parameters, risk):
        """One registry read and bulk writes, independent of the sensor count.

        The caller already owns the boiler's registry advisory lock. Explicit
        sequence IDs let RETURNING rows be matched by ordinal, including multiple
        observations of the same binding, without assuming SQL result order.
        """
        from psycopg.types.json import Jsonb

        existing = conn.execute(
            """SELECT id,sensor_id,sensor_name,equipment_id,equipment_name,tpp_name,boiler_name
            FROM sensor_registry WHERE tpp_id=%s AND boiler_id=%s ORDER BY id""",
            scope,
        ).fetchall()
        known, registry = {}, {}
        for row in existing:
            known.setdefault(row["sensor_name"], row["sensor_id"])
            registry[(row["sensor_id"], row["equipment_id"], row["equipment_name"])] = row
        records, pending, changed = {}, [], {}
        for parameter in parameters:
            sensor_id = (
                parameter.get("sensor_id") or known.get(parameter["name"]) or str(uuid.uuid4())
            )
            known.setdefault(parameter["name"], sensor_id)
            records[parameter["column"]] = []
            for equipment in parameter.get("equipment") or [{"code": None, "name": None}]:
                key = (
                    sensor_id,
                    str(equipment["code"]) if equipment.get("code") is not None else None,
                    str(equipment["name"]) if equipment.get("name") is not None else None,
                )
                old = registry.get(key)
                if old is None or (old["sensor_name"], old["tpp_name"], old["boiler_name"]) != (
                    parameter["name"],
                    *names,
                ):
                    changed[key] = dict(
                        sensor_id=sensor_id,
                        sensor_name=parameter["name"],
                        equipment_id=key[1],
                        equipment_name=key[2],
                    )
                elif key in changed:
                    del changed[key]
                pending.append((parameter, equipment, key, records[parameter["column"]]))
        if changed:
            rows = conn.execute(
                """INSERT INTO sensor_registry
                (tpp_id,tpp_name,boiler_id,boiler_name,sensor_id,sensor_name,equipment_id,equipment_name)
                SELECT %s,%s,%s,%s,x.sensor_id,x.sensor_name,x.equipment_id,x.equipment_name
                FROM jsonb_to_recordset(%s) AS x(sensor_id text,sensor_name text,equipment_id text,equipment_name text)
                ON CONFLICT (tpp_id,boiler_id,sensor_id,equipment_id,equipment_name)
                DO UPDATE SET sensor_name=EXCLUDED.sensor_name,tpp_name=EXCLUDED.tpp_name,boiler_name=EXCLUDED.boiler_name
                RETURNING id,sensor_id,equipment_id,equipment_name""",
                (scope[0], names[0], scope[1], names[1], Jsonb(list(changed.values()))),
            ).fetchall()
            for row in rows:
                registry[(row["sensor_id"], row["equipment_id"], row["equipment_name"])] = row
        if not pending:
            return records, []
        values = [
            dict(ordinal=i, f_id=registry[key]["id"], sensor_deviation=p["deviation"])
            for i, (p, e, key, target) in enumerate(pending)
        ]
        inserted = conn.execute(
            """WITH source AS MATERIALIZED (
                SELECT x.*,nextval(pg_get_serial_sequence('sensor_observations','id')) AS new_id
                FROM jsonb_to_recordset(%s) AS x(ordinal bigint,f_id bigint,sensor_deviation double precision)
            ), inserted AS (
                INSERT INTO sensor_observations(id,f_id,sensor_deviation,risk,timestamp)
                OVERRIDING SYSTEM VALUE
                SELECT new_id,f_id,sensor_deviation,%s,%s FROM source ORDER BY ordinal
                RETURNING id
            ) SELECT source.ordinal,inserted.id FROM inserted JOIN source ON inserted.id=source.new_id
              ORDER BY source.ordinal""",
            (Jsonb(values), risk, self.timestamp(at)),
        ).fetchall()
        ids = []
        for row in inserted:
            parameter, equipment, key, target = pending[row["ordinal"]]
            ids.append(row["id"])
            target.append(
                dict(
                    f_id=registry[key]["id"],
                    observation_id=row["id"],
                    sensor_id=key[0],
                    equipment_id=equipment.get("code"),
                    equipment_name=equipment.get("name"),
                )
            )
        return records, ids

    def reviews(self, scope, model_key):
        with self.connection() as conn:
            return conn.execute(
                """SELECT DISTINCT ON (s.sensor_id) r.*,s.sensor_id,o.timestamp AS observation_timestamp
                FROM expert_reviews r JOIN sensor_registry s ON s.id=r.f_id
                JOIN sensor_observations o ON o.id=r.observation_id
                JOIN prediction_cache c ON c.observation_ids @> ARRAY[r.observation_id]
                WHERE c.cache_kind='observations' AND c.model_key=%s AND s.tpp_id=%s AND s.boiler_id=%s
                  AND c.tpp_id=s.tpp_id AND c.boiler_id=s.boiler_id
                ORDER BY s.sensor_id,r.id DESC""",
                (model_key, *scope),
            ).fetchall()

    def review(
        self, scope, f_id, observation_id, decision, problem_type, comment="", supersedes_id=None
    ):
        with self.connection() as conn:
            target = conn.execute(
                """SELECT s.*,c.model_key FROM sensor_registry s
                JOIN sensor_observations o ON o.f_id=s.id
                JOIN prediction_cache c ON c.observation_ids @> ARRAY[o.id] AND c.cache_kind='observations'
                  AND c.tpp_id=s.tpp_id AND c.boiler_id=s.boiler_id
                WHERE s.id=%s AND o.id=%s AND s.tpp_id=%s AND s.boiler_id=%s""",
                (f_id, observation_id, *scope),
            ).fetchone()
            if target is None:
                raise ValueError("Наблюдение не принадлежит выбранному датчику и котлу")
            conn.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                (lock_number(digest([scope, target["sensor_id"], target["model_key"]])),),
            )
            latest = conn.execute(
                """SELECT r.* FROM expert_reviews r
                JOIN sensor_registry s ON s.id=r.f_id
                JOIN prediction_cache c ON c.observation_ids @> ARRAY[r.observation_id] AND c.cache_kind='observations'
                  AND c.tpp_id=s.tpp_id AND c.boiler_id=s.boiler_id
                WHERE s.tpp_id=%s AND s.boiler_id=%s AND s.sensor_id=%s AND c.model_key=%s
                ORDER BY r.id DESC LIMIT 1""",
                (*scope, target["sensor_id"], target["model_key"]),
            ).fetchone()
            if latest and all(
                latest[k] == v
                for k, v in (
                    ("observation_id", observation_id),
                    ("decision", decision),
                    ("problem_type", problem_type),
                    ("comment", comment),
                )
            ):
                return latest  # Retrying a completed POST is harmless.
            if (latest["id"] if latest else None) != supersedes_id:
                raise ReviewConflict(
                    "Решение уже изменилось. Обновите карточку и повторите проверку."
                )
            if decision == "withdrawn" and (
                not latest
                or latest["decision"] != "rejected"
                or latest["f_id"] != f_id
                or latest["observation_id"] != observation_id
                or latest["problem_type"] != problem_type
            ):
                raise ReviewConflict(
                    "Отменить можно только последнее опровержение этого наблюдения"
                )
            return conn.execute(
                """INSERT INTO expert_reviews
                (f_id,observation_id,decision,problem_type,comment,supersedes_id)
                VALUES (%s,%s,%s,%s,%s,%s) RETURNING *""",
                (f_id, observation_id, decision, problem_type, comment, supersedes_id),
            ).fetchone()

    def due_hours(self, scope, hours, limit=24):
        from psycopg.types.json import Jsonb

        if len(hours) == 0:
            return []
        latest = pd.Timestamp(hours[-1])
        key = digest(["worker", scope])
        with self.connection() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_number(key),))
            conn.execute(
                """INSERT INTO prediction_cache
                (cache_key,cache_kind,tpp_id,boiler_id,timestamp,model_key,input_key,payload)
                VALUES (%s,'worker',%s,%s,%s,'','',%s) ON CONFLICT DO NOTHING""",
                (
                    key,
                    *scope,
                    self.timestamp(latest),
                    Jsonb({"start": latest.isoformat(), "last": None}),
                ),
            )
            state = conn.execute(
                "SELECT payload FROM prediction_cache WHERE cache_key=%s", (key,)
            ).fetchone()["payload"]
        left = pd.Timestamp(state["last"] or state["start"])
        selected = hours[hours > left] if state["last"] else hours[hours >= left]
        return list(selected[:limit])

    def advance(self, scope, at):
        from psycopg.types.json import Jsonb

        with self.connection() as conn:
            conn.execute(
                """UPDATE prediction_cache SET timestamp=%s,payload=payload || %s
                WHERE cache_key=%s AND (payload->>'last' IS NULL OR (payload->>'last')::timestamp <= %s::timestamp)""",
                (
                    self.timestamp(at),
                    Jsonb({"last": pd.Timestamp(at).isoformat()}),
                    digest(["worker", scope]),
                    pd.Timestamp(at).to_pydatetime(),
                ),
            )
