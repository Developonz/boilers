"""Prediction persistence and calculation identity."""

from __future__ import annotations

import hashlib
import math
import uuid
from concurrent.futures import Future

from .keys import digest, lock_number


class CalculationRecords:
    @staticmethod
    def _legacy_classifier(conn, boiler_id, timestamp, model_key, input_key):
        # The legacy key already identifies the package, settings and inputs.
        return conn.execute(
            """SELECT r.*,c.calculation_key FROM calculations c
                JOIN model_versions m ON m.id=c.model_version_id
                JOIN classifier_results r ON r.calculation_id=c.id
                WHERE c.boiler_id=%s AND c.timestamp=%s AND c.input_hash=%s
                  AND c.settings->>'review_key'=%s AND m.kind='classifier'
                  AND m.metadata->>'legacy'='true' ORDER BY c.id DESC LIMIT 1""",
            (boiler_id, timestamp, input_key, model_key),
        ).fetchone()

    @staticmethod
    def _calculation_identity(scope, timestamp, kind, model_key, input_key, details):
        artifact_hash = details.get("artifact_hash") or kind + ":" + model_key
        settings = {**details.get("settings", {}), "review_key": model_key}
        settings_hash = digest(settings)
        key = digest([kind, scope, timestamp.isoformat(), artifact_hash, settings_hash, input_key])
        return artifact_hash, settings, settings_hash, key

    def _calculation(self, conn, scope, boiler_id, at, kind, model_key, input_key, details=None):
        from psycopg.types.json import Jsonb

        details = details or {}
        timestamp = self.timestamp(at)
        if kind == "classifier":
            imported = self._legacy_classifier(conn, boiler_id, timestamp, model_key, input_key)
            if imported:
                return imported["calculation_id"], imported["calculation_key"], False
        artifact_hash, settings, settings_hash, key = self._calculation_identity(
            scope, timestamp, kind, model_key, input_key, details
        )
        select_version = "SELECT id,kind FROM model_versions WHERE artifact_hash=%s"
        version = conn.execute(select_version, (artifact_hash,)).fetchone()
        if version is None:
            version = conn.execute(
                """INSERT INTO model_versions(kind,method,artifact_hash,available_at,metadata)
                VALUES (%s,%s,%s,%s,%s) ON CONFLICT(artifact_hash) DO NOTHING RETURNING id,kind""",
                (
                    kind,
                    details.get("method") or kind,
                    artifact_hash,
                    self.timestamp(details["available_at"]) if details.get("available_at") else None,
                    Jsonb(details.get("metadata", {})),
                ),
            ).fetchone()
            if version is None:
                version = conn.execute(select_version, (artifact_hash,)).fetchone()
        if version["kind"] != kind:
            raise ValueError("Один пакет не может быть одновременно регрессором и классификатором")
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_number(key),))
        row = conn.execute(
            """INSERT INTO calculations(calculation_key,boiler_id,model_version_id,
            timestamp,input_hash,settings_hash,settings,status,reason)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT(calculation_key) DO NOTHING RETURNING id""",
            (
                key,
                boiler_id,
                version["id"],
                timestamp,
                input_key,
                settings_hash,
                Jsonb(settings),
                details.get("status", "ok"),
                details.get("reason"),
            ),
        ).fetchone()
        if row:
            return row["id"], key, True
        return (
            conn.execute("SELECT id FROM calculations WHERE calculation_key=%s", (key,)).fetchone()["id"],
            key,
            False,
        )

    @staticmethod
    def _classifier_payload(row, key, source):
        return {
            **row["details"],
            "score": row["probability"],
            "threshold": row["threshold"],
            "thresholdSource": row["threshold_rule"],
            "risk": row["risk"],
            "confirmed": row["confirmed"],
            "_calculation_id": row["calculation_id"],
            "_persistentCacheKey": key,
            "cacheSource": source,
        }

    def classifier(self, scope, at, model_key, input_key, compute, details=None):
        timestamp = self.timestamp(at)
        _, _, _, key = self._calculation_identity(
            scope, timestamp, "classifier", model_key, input_key, details or {}
        )
        with self._classifier_lock:
            pending = self._classifier_inflight.get(key)
            if pending is None:
                pending = self._classifier_inflight[key] = Future()
                owner = True
            else:
                owner = False
        if not owner:
            return dict(pending.result())
        try:
            result = self._classify_once(scope, at, model_key, input_key, compute, details, timestamp, key)
        except BaseException as exc:
            pending.set_exception(exc)
            raise
        else:
            pending.set_result(result)
            return result
        finally:
            with self._classifier_lock:
                del self._classifier_inflight[key]

    def _classify_once(self, scope, at, model_key, input_key, compute, details, timestamp, key):
        from psycopg.types.json import Jsonb

        with self.connection() as conn:
            row = conn.execute(
                """SELECT r.*,c.calculation_key FROM calculations c
                   JOIN classifier_results r ON c.id=r.calculation_id WHERE c.calculation_key=%s""",
                (key,),
            ).fetchone()
            if row is None:
                boiler_id = self._boiler(conn, scope)
                row = self._legacy_classifier(conn, boiler_id, timestamp, model_key, input_key)
        if row:
            return self._classifier_payload(row, row["calculation_key"], "postgresql")

        # The model can take seconds and may read telemetry using this same pool.
        # Only hold a connection and the write lock while publishing results.
        result = compute()
        if result.get("status") != "ok" or not isinstance(result.get("risk"), bool):
            return {**result, "_persistentCacheKey": key, "cacheSource": "computed"}
        with self.connection() as conn:
            calculation, key, _ = self._calculation(
                conn, scope, self._boiler(conn, scope), at, "classifier", model_key, input_key, details
            )
            row = conn.execute(
                "SELECT * FROM classifier_results WHERE calculation_id=%s", (calculation,)
            ).fetchone()
            if row:
                return self._classifier_payload(row, key, "postgresql")
            extra = {
                k: v
                for k, v in result.items()
                if k
                not in {
                    "score",
                    "threshold",
                    "thresholdSource",
                    "risk",
                    "confirmed",
                    "cacheSource",
                    "_persistentCacheKey",
                    "_calculation_id",
                }
            }
            row = conn.execute(
                """INSERT INTO classifier_results(calculation_id,probability,threshold,
                threshold_rule,risk,confirmed,details) VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING *""",
                (
                    calculation,
                    result["score"],
                    result["threshold"],
                    result.get("thresholdSource"),
                    result["risk"],
                    result.get("confirmed"),
                    Jsonb(extra),
                ),
            ).fetchone()
            return self._classifier_payload(row, key, "computed")

    def observations(self, scope, names, at, model_key, input_key, parameters, *, details=None):
        """One sensor per calculation; equipment links never duplicate its estimate.

        Classifiers own their independent results and never change sensor IDs.
        """
        from psycopg import sql
        from psycopg.types.json import Jsonb

        with self.connection() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_number(digest(["registry", scope])),))
            boiler_id = self._boiler(conn, scope, names)
            calculation, _, fresh = self._calculation(
                conn, scope, boiler_id, at, "regressor", model_key, input_key, details
            )
            sensor_key = sql.Identifier(
                "kod_itemopc" if self.settings.catalog_required else "legacy_identifier"
            )
            if self.settings.catalog_required:
                channels = {
                    row["source_column"].strip(): row["kod_itemopc"]
                    for row in conn.execute(
                        "SELECT source_column,kod_itemopc FROM sensors WHERE boiler_id=%s AND source_column IS NOT NULL",
                        (boiler_id,),
                    )
                }
                normalized, by_column = {}, {}
                for p in parameters:
                    sensor_id = channels.get(p["column"].strip())
                    if sensor_id is None:
                        continue  # Derived model inputs have no physical OPC channel.
                    value = p.get("deviation")
                    if value is not None and (not math.isfinite(value) or value < 0):
                        raise ValueError(
                            "Отклонение датчика должно быть конечным неотрицательным числом или NULL"
                        )
                    by_column[p["column"]] = sensor_id
                    normalized[sensor_id] = {"external_id": sensor_id, "deviation": value}
            else:
                known = {
                    r["name"]: r["legacy_identifier"]
                    for r in conn.execute(
                        """SELECT name,legacy_identifier FROM sensors
                           WHERE boiler_id=%s AND legacy_identifier IS NOT NULL ORDER BY id""",
                        (boiler_id,),
                    ).fetchall()
                }
                normalized, by_column, links = {}, {}, {}
                for p in parameters:
                    sensor_id = p.get("sensor_id") or known.setdefault(p["name"], str(uuid.uuid4()))
                    by_column[p["column"]] = sensor_id
                    value = p.get("deviation")
                    if value is not None and (not math.isfinite(value) or value < 0):
                        raise ValueError(
                            "Отклонение датчика должно быть конечным неотрицательным числом или NULL"
                        )
                    item = dict(
                        external_id=sensor_id,
                        name=p["name"],
                        unit=p.get("unit"),
                        signal_type=p.get("signal_type", "numeric"),
                        deviation=value,
                    )
                    if sensor_id in normalized and normalized[sensor_id]["deviation"] != value:
                        raise ValueError("Для одного датчика в расчёте получены разные оценки: " + p["name"])
                    normalized[sensor_id] = item
                    for e in p.get("equipment") or []:
                        if not e.get("code") and not e.get("name"):
                            continue
                        code = (
                            str(e["code"])
                            if e.get("code") is not None
                            else "name:" + hashlib.md5(e["name"].encode("utf-8")).hexdigest()
                        )
                        links[(sensor_id, code)] = dict(
                            sensor_external_id=sensor_id,
                            external_id=code,
                            name=str(e.get("name") or e["code"]),
                        )
                if normalized:
                    conn.execute(
                        """INSERT INTO sensors(boiler_id,legacy_identifier,name,unit,signal_type)
                        SELECT %s,x.external_id,x.name,x.unit,x.signal_type FROM jsonb_to_recordset(%s)
                        x(external_id text,name text,unit text,signal_type text,deviation float8)
                        ON CONFLICT(boiler_id,legacy_identifier) DO UPDATE SET name=EXCLUDED.name,
                        unit=COALESCE(EXCLUDED.unit,sensors.unit),signal_type=EXCLUDED.signal_type
                        WHERE (sensors.name,sensors.unit,sensors.signal_type) IS DISTINCT FROM
                              (EXCLUDED.name,COALESCE(EXCLUDED.unit,sensors.unit),EXCLUDED.signal_type)""",
                        (boiler_id, Jsonb(list(normalized.values()))),
                    )
                if links:
                    conn.execute(
                        """INSERT INTO equipment(boiler_id,external_id,name)
                        SELECT DISTINCT ON(x.external_id) %s,x.external_id,x.name FROM jsonb_to_recordset(%s)
                        x(external_id text,name text,sensor_external_id text)
                        ORDER BY x.external_id,x.name
                        ON CONFLICT(boiler_id,external_id) DO UPDATE SET name=EXCLUDED.name
                        WHERE equipment.name IS DISTINCT FROM EXCLUDED.name""",
                        (boiler_id, Jsonb(list(links.values()))),
                    )
                    conn.execute(
                        """INSERT INTO sensor_equipment(sensor_id,equipment_id)
                        SELECT s.id,e.id FROM jsonb_to_recordset(%s)
                        x(external_id text,name text,sensor_external_id text)
                        JOIN sensors s ON s.boiler_id=%s AND s.legacy_identifier=x.sensor_external_id
                        JOIN equipment e ON e.boiler_id=%s AND e.external_id=x.external_id
                        ON CONFLICT DO NOTHING""",
                        (Jsonb(list(links.values())), boiler_id, boiler_id),
                    )
                if normalized:
                    conn.execute(
                        """DELETE FROM sensor_equipment se USING sensors s
                        WHERE se.sensor_id=s.id AND s.boiler_id=%s AND s.legacy_identifier=ANY(%s)
                        AND NOT EXISTS(SELECT 1 FROM jsonb_to_recordset(%s)
                            x(external_id text,name text,sensor_external_id text)
                            JOIN equipment e ON e.boiler_id=%s AND e.external_id=x.external_id
                            WHERE x.sensor_external_id=s.legacy_identifier AND e.id=se.equipment_id)""",
                        (boiler_id, list(normalized), Jsonb(list(links.values())), boiler_id),
                    )
            if fresh:
                if normalized:
                    conn.execute(
                        sql.SQL("""INSERT INTO sensor_observations(calculation_id,sensor_id,sensor_deviation)
                        SELECT %s,s.id,x.deviation FROM jsonb_to_recordset(%s)
                        x(external_id text,name text,unit text,signal_type text,deviation float8)
                        JOIN sensors s ON s.boiler_id=%s AND s.{}=x.external_id""").format(sensor_key),
                        (calculation, Jsonb(list(normalized.values())), boiler_id),
                    )
                result = (details or {}).get("result", {})
                values = tuple(
                    result.get(key) for key in ("score", "threshold", "health_coefficient", "is_anomaly")
                )
                if any(value is not None for value in values):
                    conn.execute(
                        """INSERT INTO regressor_results(calculation_id,score,threshold,
                        health_coefficient,is_anomaly) VALUES (%s,%s,%s,%s,%s)""",
                        (calculation, *values),
                    )
            records = {}
            rows = conn.execute(
                """SELECT COALESCE(s.kod_itemopc,s.legacy_identifier) AS sensor_id,o.id AS observation_id,
                o.calculation_id,e.id AS equipment_id,e.external_id AS equipment_code,e.name AS equipment_name
                FROM sensor_observations o JOIN sensors s ON s.id=o.sensor_id
                LEFT JOIN sensor_equipment se ON se.sensor_id=s.id LEFT JOIN equipment e ON e.id=se.equipment_id
                WHERE o.calculation_id=%s ORDER BY o.id,e.id""",
                (calculation,),
            ).fetchall()
            for row in rows:
                records.setdefault(row["sensor_id"], []).append(dict(row))
            return {column: records.get(sensor_id, []) for column, sensor_id in by_column.items()}
