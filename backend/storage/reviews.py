"""Review decisions, corrections and suppression."""

from __future__ import annotations

from .keys import digest, lock_number


class ExpertReviews:
    def snapshot_reviews(self, versions):
        from psycopg.types.json import Jsonb

        if not versions:
            return []
        with self.connection() as conn:
            return conn.execute(
                """SELECT DISTINCT ON(st.external_id,b.external_id,o.sensor_id,
                c.settings->>'review_key') r.*,COALESCE(s.kod_itemopc,s.legacy_identifier) AS sensor_id,
                st.external_id AS tpp_id,
                b.external_id AS boiler_id,c.settings->>'review_key' AS model_key,
                c.timestamp AS observation_timestamp
                FROM expert_reviews r JOIN sensor_observations o ON o.id=r.observation_id
                JOIN calculations c ON c.id=o.calculation_id JOIN sensors s ON s.id=o.sensor_id
                JOIN boilers b ON b.id=c.boiler_id JOIN stations st ON st.id=b.station_id
                JOIN jsonb_to_recordset(%s) v(tpp_id text,boiler_id text,model_key text)
                  ON v.tpp_id=st.external_id AND v.boiler_id=b.external_id
                  AND v.model_key=c.settings->>'review_key'
                ORDER BY st.external_id,b.external_id,o.sensor_id,c.settings->>'review_key',r.id DESC""",
                (Jsonb(versions),),
            ).fetchall()

    def reviews(self, scope, model_key):
        return self.snapshot_reviews([dict(tpp_id=scope[0], boiler_id=scope[1], model_key=model_key)])

    def review(
        self,
        scope,
        equipment_id,
        observation_id,
        decision,
        problem_type,
        comment="",
        supersedes_id=None,
    ):
        from .database import ReviewConflict

        with self.connection() as conn:
            target = conn.execute(
                """SELECT o.sensor_id,COALESCE(s.kod_itemopc,s.legacy_identifier) AS sensor_external_id,
                    c.settings->>'review_key' AS model_key
                FROM sensor_observations o JOIN calculations c ON c.id=o.calculation_id
                JOIN sensors s ON s.id=o.sensor_id
                JOIN boilers b ON b.id=c.boiler_id JOIN stations st ON st.id=b.station_id
                WHERE o.id=%s AND st.external_id=%s AND b.external_id=%s
                  AND (%s::bigint IS NULL OR EXISTS(SELECT 1 FROM sensor_equipment se
                    WHERE se.sensor_id=o.sensor_id AND se.equipment_id=%s)
                    OR (%s='withdrawn' AND EXISTS(SELECT 1 FROM expert_reviews previous
                        WHERE previous.id=%s AND previous.observation_id=o.id
                        AND previous.equipment_id=%s)))""",
                (
                    observation_id,
                    *scope,
                    equipment_id,
                    equipment_id,
                    decision,
                    supersedes_id,
                    equipment_id,
                ),
            ).fetchone()
            if not target:
                raise ValueError("Наблюдение или оборудование не принадлежит выбранному датчику и котлу")
            conn.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                (lock_number(digest([scope, target["sensor_id"], target["model_key"]])),),
            )
            latest = conn.execute(
                """SELECT r.* FROM expert_reviews r
                JOIN sensor_observations o ON o.id=r.observation_id JOIN calculations c ON c.id=o.calculation_id
                WHERE o.sensor_id=%s AND c.settings->>'review_key'=%s ORDER BY r.id DESC LIMIT 1""",
                (target["sensor_id"], target["model_key"]),
            ).fetchone()
            fields = dict(
                equipment_id=equipment_id,
                observation_id=observation_id,
                decision=decision,
                problem_type=problem_type,
                comment=comment,
            )
            if latest and all(latest[k] == value for k, value in fields.items()):
                return dict(latest, sensor_id=target["sensor_external_id"])
            if (latest["id"] if latest else None) != supersedes_id:
                raise ReviewConflict("Решение уже изменилось. Обновите карточку и повторите проверку.")
            if decision == "withdrawn" and (
                not latest
                or latest["decision"] != "rejected"
                or any(latest[k] != fields[k] for k in ("equipment_id", "observation_id", "problem_type"))
            ):
                raise ReviewConflict("Отменить можно только последнее опровержение этого наблюдения")
            if problem_type == "equipment_fault" and equipment_id is None:
                raise ValueError("Для проблемы оборудования выберите связанное оборудование")
            saved = conn.execute(
                """INSERT INTO expert_reviews(observation_id,equipment_id,decision,
                problem_type,comment,supersedes_id) VALUES (%s,%s,%s,%s,%s,%s) RETURNING *""",
                (observation_id, equipment_id, decision, problem_type, comment, supersedes_id),
            ).fetchone()
            return dict(saved, sensor_id=target["sensor_external_id"])


def review_json(row):
    return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}
