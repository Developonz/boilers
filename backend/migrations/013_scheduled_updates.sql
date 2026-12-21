CREATE TABLE warehouse_sync_checkpoints (
    boiler_id bigint PRIMARY KEY REFERENCES boilers(id),
    start_at timestamptz NOT NULL,
    through_at timestamptz NOT NULL CHECK (through_at >= start_at),
    updated_at timestamptz NOT NULL DEFAULT now()
);
COMMENT ON TABLE warehouse_sync_checkpoints IS 'Граница успешно загруженных из КХД часов и начало диапазона, которым управляет синхронизация.';
COMMENT ON COLUMN warehouse_sync_checkpoints.boiler_id IS 'Котёл, для которого ведётся синхронизация OPC.';
COMMENT ON COLUMN warehouse_sync_checkpoints.start_at IS 'Начало диапазона КХД, до которого повторы не меняют прежнюю историю котла.';
COMMENT ON COLUMN warehouse_sync_checkpoints.through_at IS 'Правая граница успешно записанного диапазона, включительно для меток конца часа.';
COMMENT ON COLUMN warehouse_sync_checkpoints.updated_at IS 'Момент последней успешной записи контрольной точки.';

CREATE TABLE monthly_model_updates (
    month date PRIMARY KEY,
    completed_at timestamptz NOT NULL DEFAULT now(),
    manifest jsonb NOT NULL
);
COMMENT ON TABLE monthly_model_updates IS 'Успешно опубликованные месячные обновления и пути пакетов.';
COMMENT ON COLUMN monthly_model_updates.month IS 'Первое число месяца, задающее границу обучающей выборки.';
COMMENT ON COLUMN monthly_model_updates.completed_at IS 'Фактическое время завершения публикации.';
COMMENT ON COLUMN monthly_model_updates.manifest IS 'Назначения, даты активации и относительные пути проверенных пакетов.';
