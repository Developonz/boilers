"""Read and publish hourly dashboard records and sensor histories."""

from __future__ import annotations

import pandas as pd

from .keys import digest


class DashboardRecords:
    def _dashboard_row(self, conn, row):
        if not row:
            return None
        payload = row["payload"]
        if not payload.get("_legacy_ids"):
            return payload
        # Only metadata IDs change. Original numerical results and graph arrays
        # remain untouched; the archive provides an audit trail of the mapping.
        old = [o for p in payload.get("parameters", {}).values() for o in p.get("observations", [])]
        observation_map = (
            {
                r["legacy_id"]: r["observation_id"]
                for r in conn.execute(
                    "SELECT * FROM legacy_observation_map WHERE legacy_id=ANY(%s)",
                    ([o["observation_id"] for o in old],),
                ).fetchall()
            }
            if old
            else {}
        )
        binding_map = (
            {
                r["legacy_id"]: r["equipment_id"]
                for r in conn.execute(
                    "SELECT * FROM legacy_binding_map WHERE legacy_id=ANY(%s)",
                    ([o["f_id"] for o in old],),
                ).fetchall()
            }
            if old
            else {}
        )
        for o in old:
            o["equipment_id"] = binding_map.get(o.pop("f_id"))
            o["observation_id"] = observation_map[o["observation_id"]]
        payload.pop("_legacy_ids", None)
        return payload

    def dashboard_snapshot(self, scope, at, model_key, input_key):
        with self.connection() as conn:
            row = conn.execute(
                "SELECT payload FROM dashboard_cache WHERE cache_key=%s",
                (digest(["dashboard", scope, str(at), model_key, input_key]),),
            ).fetchone()
            return self._dashboard_row(conn, row)

    def dashboard_snapshot_source(self, scope, at, model_key, source_version):
        from psycopg.types.json import Jsonb

        with self.connection() as conn:
            row = conn.execute(
                """SELECT d.payload FROM dashboard_cache d JOIN boilers b ON b.id=d.boiler_id
                JOIN stations s ON s.id=b.station_id WHERE s.external_id=%s AND b.external_id=%s
                AND d.timestamp=%s AND d.result_key=%s AND d.payload->'_source_version'=%s
                ORDER BY d.created_at DESC LIMIT 1""",
                (*scope, self.timestamp(at), model_key, Jsonb(list(source_version))),
            ).fetchone()
            return self._dashboard_row(conn, row)

    def tag_dashboard_source(self, scope, at, model_key, input_key, source_version):
        from psycopg.types.json import Jsonb

        with self.connection() as conn:
            conn.execute(
                "UPDATE dashboard_cache SET payload=payload||%s WHERE cache_key=%s",
                (
                    Jsonb(dict(_source_version=list(source_version), _snapshot_input_key=input_key)),
                    digest(["dashboard", scope, str(at), model_key, input_key]),
                ),
            )

    def save_dashboard_snapshot(self, scope, at, model_key, input_key, payload):
        from psycopg.types.json import Jsonb

        key = digest(["dashboard", scope, str(at), model_key, input_key])
        with self.connection() as conn:
            boiler_id = self._boiler(conn, scope)
            conn.execute(
                """INSERT INTO dashboard_cache(cache_key,boiler_id,timestamp,result_key,input_hash,
                regressor_calculation_id,classifier_calculation_id,presentation_version,payload)
                VALUES (%s,%s,%s,%s,%s,%s,%s,'1',%s) ON CONFLICT DO NOTHING""",
                (
                    key,
                    boiler_id,
                    self.timestamp(at),
                    model_key,
                    input_key,
                    payload.get("storage", {}).get("calculationId"),
                    (payload.get("classifier") or {}).get("_calculation_id"),
                    Jsonb(payload),
                ),
            )
            return self._dashboard_row(
                conn,
                conn.execute("SELECT payload FROM dashboard_cache WHERE cache_key=%s", (key,)).fetchone(),
            )

    def save_dashboard_hour(self, calculation, model_key, input_key, source, meta, classifier, details):
        """Publish a lookup only after its permanent calculation exists."""
        from psycopg.types.json import Jsonb

        with self.connection() as conn:
            conn.execute(
                """INSERT INTO dashboard_hours(calculation_id,dashboard_key,dashboard_input_hash,
                       dashboard_source_version,dashboard_meta,dashboard_classifier_id)
                    VALUES (%s,%s,%s,%s,%s,%s)
                    ON CONFLICT(calculation_id) DO UPDATE SET dashboard_key=EXCLUDED.dashboard_key,
                       dashboard_input_hash=EXCLUDED.dashboard_input_hash,
                       dashboard_source_version=EXCLUDED.dashboard_source_version,
                       dashboard_meta=EXCLUDED.dashboard_meta,dashboard_classifier_id=EXCLUDED.dashboard_classifier_id""",
                (calculation, model_key, input_key, Jsonb(list(source)), Jsonb(meta), classifier),
            )
            self._write_sensor_details(conn, details)

    @staticmethod
    def _write_sensor_details(conn, details):
        from psycopg.types.json import Jsonb

        if details:
            updated = conn.execute(
                """UPDATE sensor_observations o SET
                        channel_name=COALESCE(o.channel_name,x.channel_name),
                        expected=COALESCE(x.expected,o.expected),
                        norm_low=COALESCE(x.norm_low,o.norm_low),
                        norm_high=COALESCE(x.norm_high,o.norm_high),
                        contribution=COALESCE(x.contribution,o.contribution),
                        display=COALESCE(o.display,'{}') || x.display
                    FROM jsonb_to_recordset(%s) AS x(observation_id bigint,channel_name text,
                        expected float8,norm_low float8,norm_high float8,contribution float8,display jsonb)
                    WHERE o.id=x.observation_id""",
                (Jsonb(details),),
            )
            if updated.rowcount != len(details):
                raise ValueError("Каждая запись деталей должна относиться к одному существующему наблюдению.")

    def dashboard_hour(self, scope, at, model_key, *, source=None, input_key=None, accept_prior_source=False):
        from psycopg.types.json import Jsonb

        with self.connection() as conn:
            result = conn.execute(
                """SELECT c.id,c.status,c.reason,c.settings,r.score,r.threshold,
                        r.health_coefficient,r.is_anomaly,h.dashboard_meta,h.dashboard_input_hash,
                        h.dashboard_source_version,h.dashboard_classifier_id,
                        EXISTS (SELECT 1 FROM hourly_backfill q WHERE q.boiler_id=c.boiler_id
                                AND q.timestamp=c.timestamp AND q.status='retry' AND q.retry_at>now()) AS waiting_retry
                    FROM dashboard_hours h JOIN calculations c ON c.id=h.calculation_id
                    LEFT JOIN regressor_results r ON r.calculation_id=c.id
                    JOIN boilers b ON b.id=c.boiler_id JOIN stations st ON st.id=b.station_id
                    WHERE h.dashboard_key=%s AND st.external_id=%s AND b.external_id=%s
                      AND c.timestamp=%s AND (
                        (%s::text IS NOT NULL AND h.dashboard_input_hash=%s)
                        OR (%s::jsonb IS NOT NULL AND h.dashboard_source_version=%s)
                        OR (%s AND h.dashboard_source_version->>0=%s
                            AND (h.dashboard_source_version->>1)::bigint <= %s
                            AND NOT EXISTS (
                                SELECT 1 FROM telemetry_revision_changes v
                                WHERE v.boiler_id=b.id AND v.revision > (h.dashboard_source_version->>1)::bigint
                                  AND v.revision <= %s
                                  AND (v.changed_from IS NULL OR v.changed_from <= c.timestamp))))
                    ORDER BY c.id DESC LIMIT 1""",
                (
                    model_key,
                    *scope,
                    self.timestamp(at),
                    input_key,
                    input_key,
                    Jsonb(list(source)) if source is not None else None,
                    Jsonb(list(source)) if source is not None else None,
                    accept_prior_source,
                    source[0] if accept_prior_source else None,
                    source[1] if accept_prior_source else None,
                    source[1] if accept_prior_source else None,
                ),
            ).fetchone()
            if not result:
                return None
            rows = conn.execute(
                """SELECT o.id AS observation_id,o.sensor_id AS sensor_ref,
                        COALESCE(s.kod_itemopc,s.legacy_identifier) AS sensor_id,
                        s.name,s.unit,s.signal_type,o.sensor_deviation,o.calculation_id,
                        o.channel_name,o.display,o.expected,o.norm_low,o.norm_high,o.contribution,
                        m.value_numeric,m.value_text,
                        e.id AS equipment_id,e.external_id AS equipment_code,e.name AS equipment_name
                    FROM sensor_observations o JOIN sensors s ON s.id=o.sensor_id
                    LEFT JOIN sensor_measurements m ON m.sensor_id=s.id AND m.timestamp=%s
                    LEFT JOIN sensor_equipment se ON se.sensor_id=s.id
                    LEFT JOIN equipment e ON e.id=se.equipment_id
                    WHERE o.calculation_id=%s AND o.channel_name IS NOT NULL ORDER BY o.id,e.id""",
                (self.timestamp(at), result["id"]),
            ).fetchall()
            risk = (
                conn.execute(
                    """SELECT r.*,c.calculation_key FROM classifier_results r
                    JOIN calculations c ON c.id=r.calculation_id WHERE r.calculation_id=%s""",
                    (result["dashboard_classifier_id"],),
                ).fetchone()
                if result["dashboard_classifier_id"] is not None
                else None
            )
            return dict(
                result,
                sensors=rows,
                classifier=self._classifier_payload(risk, risk["calculation_key"], "postgresql")
                if risk
                else None,
            )

    def hourly_health(self, scope, end, hours, settings, *, source=None):
        """One historically available evaluation per hour under the same scoring settings."""
        from psycopg.types.json import Jsonb

        start = self.timestamp(pd.Timestamp(end) - pd.Timedelta(hours=hours - 1))
        validity = ""
        arguments = (*scope, start, self.timestamp(end), Jsonb(settings))
        if source is not None:
            validity = """AND EXISTS (
                        SELECT 1 FROM dashboard_hours h
                        WHERE h.calculation_id=c.id AND h.dashboard_source_version->>0=%s
                          AND (h.dashboard_source_version->>1)::bigint <= %s
                          AND NOT EXISTS (
                            SELECT 1 FROM telemetry_revision_changes v
                            WHERE v.boiler_id=b.id AND v.revision > (h.dashboard_source_version->>1)::bigint
                              AND v.revision <= %s
                              AND (v.changed_from IS NULL OR v.changed_from <= c.timestamp)))"""
            arguments += (source[0], source[1], source[1])
        with self.connection() as conn:
            return conn.execute(
                f"""SELECT DISTINCT ON(c.timestamp) c.timestamp,r.health_coefficient
                    FROM calculations c LEFT JOIN regressor_results r ON r.calculation_id=c.id
                    JOIN model_versions m ON m.id=c.model_version_id AND m.kind='regressor'
                    JOIN boilers b ON b.id=c.boiler_id JOIN stations st ON st.id=b.station_id
                    WHERE st.external_id=%s AND b.external_id=%s AND c.timestamp BETWEEN %s AND %s
                      AND (m.available_at IS NULL OR m.available_at<=c.timestamp)
                      AND (c.settings-'review_key')=%s {validity}
                    ORDER BY c.timestamp,m.available_at DESC NULLS LAST,c.id DESC""",
                arguments,
            ).fetchall()

    def tag_hourly_classifier(self, calculation, risk, revision):
        from psycopg.types.json import Jsonb

        status = {
            key: risk[key]
            for key in ("status", "kind", "reason", "message", "asOf", "horizonHours")
            if key in risk
        }
        with self.connection() as conn:
            conn.execute(
                """UPDATE dashboard_hours SET dashboard_classifier_id=%s,
                    dashboard_meta=dashboard_meta || %s WHERE calculation_id=%s""",
                (
                    risk.get("_calculation_id"),
                    Jsonb(dict(risk_revision=revision, risk_status=status)),
                    calculation,
                ),
            )

    def sensor_hourly_history(self, calculation, sensor_ref, end, hours):
        start = self.timestamp(pd.Timestamp(end) - pd.Timedelta(hours=hours - 1))
        with self.connection() as conn:
            return conn.execute(
                """SELECT DISTINCT ON(c.timestamp) c.timestamp,c.id AS calculation_id,o.id AS observation_id,
                        o.channel_name,o.expected,o.norm_low,o.norm_high,o.sensor_deviation,
                        m.artifact_hash,c.input_hash
                    FROM calculations anchor JOIN calculations c ON c.boiler_id=anchor.boiler_id
                    JOIN sensor_observations o ON o.calculation_id=c.id
                    JOIN model_versions m ON m.id=c.model_version_id
                    WHERE anchor.id=%s AND o.sensor_id=%s AND c.timestamp BETWEEN %s AND %s
                      AND (m.available_at IS NULL OR m.available_at<=c.timestamp)
                      AND (c.settings-'review_key')=(anchor.settings-'review_key')
                    ORDER BY c.timestamp,(c.id=anchor.id) DESC,m.available_at DESC NULLS LAST,c.id DESC""",
                (calculation, sensor_ref, start, self.timestamp(end)),
            ).fetchall()

    def archived_sensor_hours(self, requests, column):
        """Recover only the anchor point, where the historical snapshot's model applies."""
        from psycopg.types.json import Jsonb

        if not requests:
            return {}
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT DISTINCT ON(q.calculation_id) q.calculation_id,point.value
                    FROM jsonb_to_recordset(%s) q(calculation_id bigint,moment text)
                    JOIN dashboard_cache d ON d.regressor_calculation_id=q.calculation_id
                    CROSS JOIN LATERAL jsonb_array_elements(d.payload->'_timelines'->%s::text) point
                    WHERE point.value->>'time'=q.moment
                    ORDER BY q.calculation_id,d.created_at DESC""",
                (Jsonb([dict(calculation_id=calc, moment=at.isoformat()) for calc, at in requests]), column),
            ).fetchall()
            return {row["calculation_id"]: row["value"] for row in rows}

    def previous_mechanism_states(self, calculation, sensor_ids, at, mode):
        from shared.telemetry.mechanism_states import REFERENCE_HOURS

        start = pd.Timestamp(at) - pd.Timedelta(hours=REFERENCE_HOURS)
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT DISTINCT ON(o.sensor_id,c.timestamp)
                        o.sensor_id,o.display->>'currentLabel' AS state
                    FROM calculations anchor JOIN calculations c ON c.boiler_id=anchor.boiler_id
                    JOIN dashboard_hours r ON r.calculation_id=c.id
                    JOIN sensor_observations o ON o.calculation_id=c.id
                    WHERE anchor.id=%s AND o.sensor_id=ANY(%s) AND c.timestamp >= %s AND c.timestamp < %s
                      AND o.channel_name IS NOT NULL AND r.dashboard_meta->'state'->>'operatingState'=%s
                    ORDER BY o.sensor_id,c.timestamp,c.id DESC""",
                (calculation, sensor_ids, self.timestamp(start), self.timestamp(at), mode),
            ).fetchall()
            history = {}
            for row in rows:
                history.setdefault(row["sensor_id"], []).append(row["state"])
            return history

    def save_sensor_history(self, details):
        with self.connection() as conn:
            self._write_sensor_details(conn, details)
