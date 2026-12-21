ALTER TABLE sensors ADD COLUMN source_column text;
ALTER TABLE sensors ADD COLUMN source_position integer;
CREATE UNIQUE INDEX sensor_source_column ON sensors (boiler_id, source_column)
    WHERE source_column IS NOT NULL;

CREATE TABLE boiler_runtime_settings (
    boiler_id bigint PRIMARY KEY REFERENCES boilers(id),
    options jsonb NOT NULL CHECK (jsonb_typeof(options) = 'object')
);
CREATE TABLE telemetry_hours (
    boiler_id bigint NOT NULL REFERENCES boilers(id),
    timestamp timestamptz NOT NULL,
    PRIMARY KEY (boiler_id, timestamp)
);
CREATE TABLE sensor_measurements (
    sensor_id bigint NOT NULL REFERENCES sensors(id),
    timestamp timestamptz NOT NULL,
    value_numeric double precision,
    value_text text,
    PRIMARY KEY (sensor_id, timestamp),
    CHECK (num_nonnulls(value_numeric, value_text) = 1),
    CHECK (value_numeric > '-Infinity'::float8 AND value_numeric < 'Infinity'::float8
           OR value_numeric IS NULL)
);
CREATE TABLE telemetry_revisions (
    boiler_id bigint PRIMARY KEY REFERENCES boilers(id),
    revision bigint NOT NULL DEFAULT 1 CHECK (revision > 0)
);

COMMENT ON TABLE boiler_runtime_settings IS 'Назначения пакетов моделей и настройки расчёта котлов, загруженные администратором.';
COMMENT ON TABLE telemetry_hours IS 'Часовые отметки исходного датасета котла, включая строки без измерений.';
COMMENT ON TABLE sensor_measurements IS 'Фактические часовые значения физических датчиков всех котлов. Справочник определяет принадлежность датчика.';
COMMENT ON TABLE telemetry_revisions IS 'Версия входов котла для обновления кэша при импорте.';
COMMENT ON COLUMN sensors.source_column IS 'Точное имя колонки источника, которое ожидает пакет модели.';
COMMENT ON COLUMN sensors.source_position IS 'Порядок колонки в исходной выгрузке.';
COMMENT ON COLUMN boiler_runtime_settings.boiler_id IS 'Ссылка на котёл, которому назначены модели.';
COMMENT ON COLUMN boiler_runtime_settings.options IS 'Пути к пакетам внутри контейнера, схема тревог и параметры инференса.';
COMMENT ON COLUMN telemetry_hours.boiler_id IS 'Котёл, для которого существует строка часовой телеметрии.';
COMMENT ON COLUMN telemetry_hours.timestamp IS 'Время исходного часа с часовым поясом.';
COMMENT ON COLUMN sensor_measurements.sensor_id IS 'Стабильный внутренний идентификатор физического датчика.';
COMMENT ON COLUMN sensor_measurements.timestamp IS 'Час измерения с часовым поясом.';
COMMENT ON COLUMN sensor_measurements.value_numeric IS 'Числовое измерение в единицах датчика.';
COMMENT ON COLUMN sensor_measurements.value_text IS 'Исходное текстовое или дискретное состояние датчика.';
COMMENT ON COLUMN telemetry_revisions.boiler_id IS 'Котёл, чьи входные измерения и список колонок версионируются.';
COMMENT ON COLUMN telemetry_revisions.revision IS 'Номер ревизии, меняется при фактическом обновлении источника.';
