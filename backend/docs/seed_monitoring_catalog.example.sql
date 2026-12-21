-- psql -v schema=digital_toir_predict -f backend/docs/seed_monitoring_catalog.example.sql
-- Перед запуском укажите реальные коды, названия и пути.
\set ON_ERROR_STOP on
BEGIN;
SET LOCAL search_path TO :"schema", pg_catalog;

-- Повторите для каждой станции. ID назначит PostgreSQL.
SELECT register_monitoring_station('Н-ИТЭЦ') AS station_id \gset

-- Повторите этот блок для котлов станции.
INSERT INTO boilers(station_id, external_id, name, description)
VALUES (:station_id, 'К-1', 'К-1', 'Котлоагрегат № 1')
ON CONFLICT (station_id,external_id) DO UPDATE
    SET name=EXCLUDED.name,description=EXCLUDED.description
RETURNING id AS boiler_id \gset

INSERT INTO boiler_import_sources(boiler_id,parquet_path,sensor_catalog_path)
VALUES (:boiler_id, 'data/К-1/hourly.parquet', NULL)
ON CONFLICT (boiler_id) DO UPDATE SET
    parquet_path=EXCLUDED.parquet_path,sensor_catalog_path=EXCLUDED.sensor_catalog_path;

INSERT INTO boiler_runtime_settings(boiler_id,options)
VALUES (:boiler_id, '{"alarm_view":"mean::instant","model_unit":"К-1"}')
ON CONFLICT (boiler_id) DO UPDATE SET options=EXCLUDED.options;

SELECT assign_monitoring_package(:boiler_id, 'regressor', 'models/regressors/К-1/model');
SELECT assign_monitoring_package(:boiler_id, 'regressor_history', 'models/regressors/К-1/model_history');
SELECT assign_monitoring_package(
    :boiler_id, 'classifier', 'models/classifiers/К-1/168h',
    '{"unit":"К-1","threshold_rule":"alarm_budget_recall"}'
);
COMMIT;
