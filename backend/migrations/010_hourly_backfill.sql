CREATE TABLE hourly_backfill_plans (
    boiler_id bigint PRIMARY KEY REFERENCES boilers(id),
    recipe text NOT NULL,
    start_at timestamptz NOT NULL
);
CREATE TABLE hourly_backfill (
    boiler_id bigint NOT NULL,
    timestamp timestamptz NOT NULL,
    status text NOT NULL CHECK (status IN ('running','retry','complete')),
    attempts integer NOT NULL DEFAULT 1 CHECK (attempts > 0),
    claim_token uuid NOT NULL,
    retry_at timestamptz NOT NULL,
    last_error text,
    PRIMARY KEY (boiler_id,timestamp),
    FOREIGN KEY (boiler_id,timestamp) REFERENCES telemetry_hours(boiler_id,timestamp)
);
COMMENT ON TABLE hourly_backfill_plans IS 'Подпись актуальной конфигурации расчёта истории котла.';
COMMENT ON COLUMN hourly_backfill_plans.boiler_id IS 'Котёл, для которого настроен фоновый расчёт.';
COMMENT ON COLUMN hourly_backfill_plans.recipe IS 'Отпечаток назначений и пакетов моделей.';
COMMENT ON COLUMN hourly_backfill_plans.start_at IS 'Первый час, входящий в план фонового расчёта.';
COMMENT ON TABLE hourly_backfill IS 'Устойчивый к перезапуску журнал предрасчёта почасовой истории.';
COMMENT ON COLUMN hourly_backfill.boiler_id IS 'Котёл, для которого рассчитан или поставлен в очередь час.';
COMMENT ON COLUMN hourly_backfill.timestamp IS 'Час исходной телеметрии.';
COMMENT ON COLUMN hourly_backfill.status IS 'В обработке, ожидает повтора или завершён.';
COMMENT ON COLUMN hourly_backfill.attempts IS 'Число попыток выполнить расчёт этого часа.';
COMMENT ON COLUMN hourly_backfill.claim_token IS 'Маркер текущей попытки, защищает от записи устаревшего результата.';
COMMENT ON COLUMN hourly_backfill.retry_at IS 'Следующая допустимая попытка или окончание срока текущей.';
COMMENT ON COLUMN hourly_backfill.last_error IS 'Последняя ошибка расчёта, если требуется повтор.';

CREATE TABLE telemetry_import_checkpoints (
    boiler_id bigint PRIMARY KEY REFERENCES boilers(id),
    signature text NOT NULL,
    imported_at timestamptz NOT NULL DEFAULT now()
);
COMMENT ON TABLE telemetry_import_checkpoints IS 'Следы успешно импортированных версий файлов источников.';
COMMENT ON COLUMN telemetry_import_checkpoints.boiler_id IS 'Котёл, чьи файлы были загружены.';
COMMENT ON COLUMN telemetry_import_checkpoints.signature IS 'Отпечаток файлов датасета, каналов и конфигурации связей, загруженных вместе.';
COMMENT ON COLUMN telemetry_import_checkpoints.imported_at IS 'Момент успешной записи источника в PostgreSQL.';

CREATE TABLE telemetry_import_batches (
    boiler_id bigint NOT NULL REFERENCES boilers(id),
    batch_number integer NOT NULL CHECK (batch_number >= 0),
    signature text NOT NULL,
    PRIMARY KEY (boiler_id,batch_number)
);
COMMENT ON TABLE telemetry_import_batches IS 'Контрольные суммы порций Parquet для загрузки только изменившихся значений.';
COMMENT ON COLUMN telemetry_import_batches.boiler_id IS 'Котёл, которому принадлежит порция.';
COMMENT ON COLUMN telemetry_import_batches.batch_number IS 'Позиция порции в исходном часовом файле.';
COMMENT ON COLUMN telemetry_import_batches.signature IS 'Хеш значений порции и сопоставления каналов.';

CREATE TABLE telemetry_revision_changes (
    boiler_id bigint NOT NULL REFERENCES boilers(id),
    revision bigint NOT NULL,
    changed_from timestamptz,
    PRIMARY KEY (boiler_id,revision)
);
INSERT INTO telemetry_revision_changes(boiler_id,revision)
SELECT boiler_id,revision FROM telemetry_revisions;
COMMENT ON TABLE telemetry_revision_changes IS 'Журнал границ изменений, по которым проверяется пригодность сохранённых расчётов.';
COMMENT ON COLUMN telemetry_revision_changes.boiler_id IS 'Котёл, для которого обновилась телеметрия.';
COMMENT ON COLUMN telemetry_revision_changes.revision IS 'Новая версия чисел или структуры входных данных.';
COMMENT ON COLUMN telemetry_revision_changes.changed_from IS 'Первый изменённый час. NULL означает изменение каталога или неизвестную границу.';
