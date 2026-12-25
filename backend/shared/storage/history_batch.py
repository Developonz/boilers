"""Publish a scored history block and its queue receipt in one transaction."""

from psycopg.types.json import Jsonb

from .keys import digest, lock_number
from .telemetry_versions import unchanged_through


class BatchChanged(RuntimeError):
    pass


def _copy(conn, statement, rows):
    with conn.cursor().copy(statement) as stage:
        for row in rows:
            stage.write_row(row)


def save_history_block(store, scope, boiler_id, token, source_version, rows):
    stamp = lambda at: store.timestamp(at)
    expected = {stamp(row["at"]) for row in rows}
    if not expected:
        raise BatchChanged("Пустая партия расчётов")
    with store.connection() as conn:
        # Hold the revision lock through both result publication and queue completion.
        if not unchanged_through(conn, boiler_id, source_version[1], max(expected), lock=True):
            raise BatchChanged("Изменились входные данные пакетного расчёта")
        claimed = {r['timestamp'] for r in conn.execute(
            """SELECT timestamp FROM hourly_backfill
               WHERE boiler_id=%s AND claim_token=%s AND status='running' FOR UPDATE""",
            (boiler_id, token),
        )}
        if claimed != expected:
            raise BatchChanged("Партия потеряла право записи в очередь")
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_number(digest(['registry', scope])),))
        versions = {}
        for row in rows:
            for info in (row['detector'], row.get('classifier')):
                if info and info['artifact'] not in versions:
                    versions[info['artifact']] = (info['kind'], info['method'], info['artifact'],
                                                  stamp(info['available']) if info.get('available') else None)
        with conn.cursor() as cursor:
            cursor.executemany("""INSERT INTO model_versions(kind,method,artifact_hash,available_at)
                                 VALUES (%s,%s,%s,%s) ON CONFLICT(artifact_hash) DO NOTHING""",
                               (versions[key] for key in sorted(versions)))
        conn.execute("""CREATE TEMP TABLE history_batch_hour (
            at timestamptz PRIMARY KEY, dashboard_key text, input_key text, stage_meta jsonb,
            reg_key text, reg_artifact text, reg_status text, reg_reason text,
            reg_settings jsonb, reg_settings_hash text, score float8, threshold float8,
            health float8, anomaly boolean, clf_key text, clf_artifact text, clf_settings jsonb,
            clf_settings_hash text, probability float8, risk_threshold float8, threshold_rule text,
            risk boolean, confirmed boolean, risk_details jsonb) ON COMMIT DROP""")

        def headers():
            for row in rows:
                reg, clf = row['detector'], row.get('classifier') or {}
                at = stamp(row['at'])
                input_key = digest(['history-batch-v2', list(source_version), at.isoformat(), row['dashboard_key']])
                reg_settings, clf_settings = reg['settings'], clf.get('settings', {})
                reg_hash, clf_hash = digest(reg_settings), digest(clf_settings)
                reg_key = digest(['regressor', scope, at, reg['artifact'], reg_hash, input_key])
                clf_key = digest(['classifier', scope, at, clf['artifact'], clf_hash, input_key]) if clf else None
                yield (at, row['dashboard_key'], input_key, Jsonb(row['meta']), reg_key,
                       reg['artifact'], reg['status'], reg['reason'], Jsonb(reg_settings), reg_hash,
                       reg['score'], reg['threshold'], reg['health'], reg['anomaly'], clf_key,
                       clf.get('artifact'), Jsonb(clf_settings), clf_hash, clf.get('probability'),
                       clf.get('threshold'), clf.get('rule'), clf.get('risk'), clf.get('confirmed'),
                       Jsonb(clf.get('details', {})))

        _copy(conn, "COPY history_batch_hour FROM STDIN", headers())
        # An interactive result may have arrived before the block was claimed.
        # Keep its calculation ID and expert annotations if it is still current.
        conn.execute("""DELETE FROM history_batch_hour x USING calculations c, dashboard_hours h
            WHERE c.boiler_id=%s AND c.timestamp=x.at AND h.calculation_id=c.id
              AND h.dashboard_key=x.dashboard_key AND (
                h.dashboard_source_version=%s OR (
                  h.dashboard_source_version->>0=%s
                  AND (h.dashboard_source_version->>1)::bigint <= %s
                  AND NOT EXISTS (SELECT 1 FROM telemetry_revision_changes v
                    WHERE v.boiler_id=c.boiler_id AND v.revision > (h.dashboard_source_version->>1)::bigint
                      AND v.revision <= %s AND (v.changed_from IS NULL OR v.changed_from <= c.timestamp))))
              AND h.dashboard_meta->>'risk_revision' IS NOT DISTINCT FROM x.stage_meta->>'risk_revision'""",
            (boiler_id, Jsonb(list(source_version)), source_version[0], source_version[1], source_version[1]),
        )
        conn.execute("""INSERT INTO calculations(calculation_key,boiler_id,model_version_id,timestamp,
                input_hash,settings_hash,settings,status,reason)
            SELECT x.reg_key,%s,m.id,x.at,x.input_key,x.reg_settings_hash,x.reg_settings,x.reg_status,x.reg_reason
            FROM history_batch_hour x JOIN model_versions m ON m.artifact_hash=x.reg_artifact
            UNION ALL
            SELECT x.clf_key,%s,m.id,x.at,x.input_key,x.clf_settings_hash,x.clf_settings,'ok',NULL
            FROM history_batch_hour x JOIN model_versions m ON m.artifact_hash=x.clf_artifact
            ON CONFLICT(calculation_key) DO NOTHING""", (boiler_id, boiler_id))
        conn.execute("""INSERT INTO regressor_results(calculation_id,score,threshold,health_coefficient,is_anomaly)
            SELECT c.id,x.score,x.threshold,x.health,x.anomaly FROM history_batch_hour x
            JOIN calculations c ON c.calculation_key=x.reg_key WHERE x.reg_status='ok' OR x.health IS NOT NULL
            ON CONFLICT(calculation_id) DO NOTHING""")
        conn.execute("""INSERT INTO classifier_results(calculation_id,probability,threshold,threshold_rule,risk,confirmed,details)
            SELECT c.id,x.probability,x.risk_threshold,x.threshold_rule,x.risk,x.confirmed,x.risk_details
            FROM history_batch_hour x JOIN calculations c ON c.calculation_key=x.clf_key
            ON CONFLICT(calculation_id) DO NOTHING""")
        conn.execute("""CREATE TEMP TABLE history_batch_sensor (
            at timestamptz, source_column text, deviation float8, expected float8, low float8,
            high float8, contribution float8, display jsonb) ON COMMIT DROP""")
        remaining = {r['at'] for r in conn.execute("SELECT at FROM history_batch_hour")}
        def sensors():
            for row in rows:
                at = stamp(row['at'])
                if at in remaining:
                    for sensor in row['sensors']:
                        yield (at, *sensor[:-1], Jsonb(sensor[-1]))

        _copy(conn, "COPY history_batch_sensor FROM STDIN", sensors())
        conn.execute("""INSERT INTO sensor_observations(calculation_id,sensor_id,sensor_deviation,
                channel_name,expected,norm_low,norm_high,contribution,display)
            SELECT c.id,s.id,o.deviation,o.source_column,o.expected,o.low,o.high,o.contribution,o.display
            FROM history_batch_sensor o JOIN history_batch_hour x ON x.at=o.at
            JOIN calculations c ON c.calculation_key=x.reg_key
            JOIN sensors s ON s.boiler_id=c.boiler_id AND s.source_column=o.source_column
            ON CONFLICT(calculation_id,sensor_id) DO NOTHING""")
        conn.execute("""INSERT INTO dashboard_hours(calculation_id,dashboard_key,dashboard_input_hash,
                dashboard_source_version,dashboard_meta,dashboard_classifier_id)
            SELECT r.id,x.dashboard_key,x.input_key,%s,x.stage_meta,k.id FROM history_batch_hour x
            JOIN calculations r ON r.calculation_key=x.reg_key
            LEFT JOIN calculations k ON k.calculation_key=x.clf_key
            ON CONFLICT(calculation_id) DO UPDATE SET dashboard_meta=EXCLUDED.dashboard_meta,
                dashboard_classifier_id=EXCLUDED.dashboard_classifier_id""", (Jsonb(list(source_version)),))
        failing = [(stamp(row['at']), row['retry'][:600]) for row in rows if row.get('retry')]
        if failing:
            conn.execute("""UPDATE hourly_backfill q SET status='retry',last_error=x.reason,
                retry_at=now()+interval '1 second'*LEAST(3600,60*(2^LEAST(q.attempts-1,6)))
                FROM unnest(%s::timestamptz[],%s::text[]) x(at,reason)
                WHERE q.boiler_id=%s AND q.claim_token=%s AND q.timestamp=x.at AND q.status='running'""",
                ([at for at, _ in failing], [reason for _, reason in failing], boiler_id, token),
            )
        conn.execute("""UPDATE hourly_backfill SET status='complete',last_error=NULL
            WHERE boiler_id=%s AND claim_token=%s AND status='running'""", (boiler_id, token))
        return len(claimed) - len(failing)
