-- PostgreSQL 16+. Executed transactionally in the configured POSTGRES_SCHEMA.
CREATE TABLE IF NOT EXISTS sensor_registry (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tpp_id text NOT NULL,
    tpp_name text NOT NULL,
    boiler_id text NOT NULL,
    boiler_name text NOT NULL,
    sensor_id text NOT NULL,
    sensor_name text NOT NULL,
    equipment_id text,
    equipment_name text,
    UNIQUE NULLS NOT DISTINCT (tpp_id, boiler_id, sensor_id, equipment_id, equipment_name)
);
COMMENT ON TABLE sensor_registry IS 'Текущий реестр датчиков котлов и связей с оборудованием. Один датчик может иметь несколько записей для разных единиц оборудования; без привязки оборудование не заполнено.';
COMMENT ON COLUMN sensor_registry.id IS 'Внутренний идентификатор связи датчика с оборудованием; используется как f_id в наблюдениях и экспертных решениях.';
COMMENT ON COLUMN sensor_registry.tpp_id IS 'Устойчивый идентификатор ТЭЦ из конфигурации дашборда.';
COMMENT ON COLUMN sensor_registry.tpp_name IS 'Название ТЭЦ для отображения и чтения внешними системами.';
COMMENT ON COLUMN sensor_registry.boiler_id IS 'Идентификатор котлоагрегата внутри указанной ТЭЦ.';
COMMENT ON COLUMN sensor_registry.boiler_name IS 'Отображаемое название котлоагрегата.';
COMMENT ON COLUMN sensor_registry.sensor_id IS 'Идентификатор исходного OPC-канала, если известен; иначе назначенный и сохранённый UUID. Не зависит от порядка строк.';
COMMENT ON COLUMN sensor_registry.sensor_name IS 'Отображаемое название измерительного канала.';
COMMENT ON COLUMN sensor_registry.equipment_id IS 'Код связанного оборудования из файла сопоставления; NULL, если код не указан.';
COMMENT ON COLUMN sensor_registry.equipment_name IS 'Название связанного оборудования; NULL при отсутствии привязки.';

CREATE TABLE IF NOT EXISTS sensor_observations (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    f_id bigint NOT NULL REFERENCES sensor_registry(id),
    sensor_deviation double precision CHECK (sensor_deviation >= 0 AND sensor_deviation < 'Infinity'::float8),
    risk boolean,
    timestamp timestamptz NOT NULL,
    UNIQUE (id, f_id)
);
CREATE INDEX IF NOT EXISTS sensor_observations_sensor_time ON sensor_observations (f_id, timestamp DESC, id DESC);
COMMENT ON TABLE sensor_observations IS 'Неизменяемые часовые оценки датчиков. Повторный запрос той же версии расчёта использует существующие записи. При изменении модели или исходных данных создаётся новая запись; последнюю выбирают по id.';
COMMENT ON COLUMN sensor_observations.id IS 'Идентификатор конкретной сохранённой оценки; эксперт ссылается на неё через observation_id.';
COMMENT ON COLUMN sensor_observations.f_id IS 'Связь с sensor_registry.id, определяющая ТЭЦ, котёл, датчик и оборудование.';
COMMENT ON COLUMN sensor_observations.sensor_deviation IS 'Исходный нормированный коэффициент датчика после штатного сглаживания: больше 1 означает превышение нормы. NULL означает отсутствие оценки. Экспертное опровержение не меняет число.';
COMMENT ON COLUMN sensor_observations.risk IS 'Результат сравнения вероятности аварии котла в течение 168 часов с выбранным порогом классификатора. NULL означает отсутствие оценки, а не отсутствие риска; повторяется для датчиков одного котла и часа.';
COMMENT ON COLUMN sensor_observations.timestamp IS 'Время исходного наблюдения, сохранённое с часовым поясом. Это не дата записи в базу и не дата решения эксперта.';

CREATE TABLE IF NOT EXISTS expert_reviews (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    f_id bigint NOT NULL REFERENCES sensor_registry(id),
    observation_id bigint NOT NULL,
    decision text NOT NULL CHECK (decision IN ('confirmed', 'rejected')),
    problem_type text NOT NULL CHECK (problem_type IN ('sensor_fault', 'equipment_fault', 'process_anomaly', 'false_alarm', 'regime_change')),
    comment text NOT NULL DEFAULT '',
    supersedes_id bigint REFERENCES expert_reviews(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (observation_id, f_id) REFERENCES sensor_observations(id, f_id),
    CHECK (supersedes_id IS NULL OR supersedes_id < id),
    CHECK ((decision = 'confirmed' AND problem_type IN ('sensor_fault','equipment_fault','process_anomaly'))
        OR (decision = 'rejected' AND problem_type IN ('false_alarm','regime_change'))),
    CHECK (length(comment) <= 4000)
);
CREATE INDEX IF NOT EXISTS expert_reviews_sensor_latest ON expert_reviews (f_id, id DESC);
COMMENT ON TABLE expert_reviews IS 'История подтверждений и опровержений конкретных наблюдений. Исправление создаёт новую запись; старые решения сохраняются. Само решение не размечает будущие часы для обучения.';
COMMENT ON COLUMN expert_reviews.id IS 'Идентификатор экспертного решения и порядок изменений решения.';
COMMENT ON COLUMN expert_reviews.f_id IS 'Проверенная связь датчика и оборудования из sensor_registry; должна совпадать со связью указанного наблюдения.';
COMMENT ON COLUMN expert_reviews.observation_id IS 'Конкретная проверенная оценка из sensor_observations; её timestamp определяет проверенный час.';
COMMENT ON COLUMN expert_reviews.decision IS 'confirmed — проблема подтверждена; rejected — тревога опровергнута.';
COMMENT ON COLUMN expert_reviews.problem_type IS 'sensor_fault — отказ датчика; equipment_fault — проблема оборудования; process_anomaly — технологическое отклонение; false_alarm — ложная тревога; regime_change — штатная смена режима.';
COMMENT ON COLUMN expert_reviews.comment IS 'Пояснение эксперта; до 4000 символов.';
COMMENT ON COLUMN expert_reviews.supersedes_id IS 'Предыдущее решение по тому же датчику, которое исправляет эта запись; NULL для первого решения в версии модели.';
COMMENT ON COLUMN expert_reviews.created_at IS 'Дата и время принятия решения экспертом по времени сервера PostgreSQL. Не заменяет timestamp наблюдения.';

CREATE TABLE IF NOT EXISTS prediction_cache (
    cache_key text PRIMARY KEY,
    cache_kind text NOT NULL CHECK (cache_kind IN ('classifier','observations','worker')),
    tpp_id text NOT NULL,
    boiler_id text NOT NULL,
    timestamp timestamptz NOT NULL,
    model_key text NOT NULL,
    input_key text NOT NULL,
    payload jsonb NOT NULL,
    observation_ids bigint[] NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS prediction_cache_observations ON prediction_cache USING gin(observation_ids);
CREATE INDEX IF NOT EXISTS prediction_cache_model ON prediction_cache(tpp_id,boiler_id,cache_kind,model_key);
COMMENT ON TABLE prediction_cache IS 'Служебный кэш проверенных расчётов, соответствий наблюдений версиям моделей и позиция фонового обработчика. Не добавляет технические поля в бизнес-таблицы. Связанные с экспертными решениями записи observations необходимо сохранять.';
COMMENT ON COLUMN prediction_cache.cache_key IS 'Уникальный ключ вида расчёта, котла, времени, фактических моделей, настроек и входных данных.';
COMMENT ON COLUMN prediction_cache.cache_kind IS 'classifier — полный результат классификатора; observations — принадлежность сохранённых оценок версии регрессора; worker — последний автоматически обработанный час.';
COMMENT ON COLUMN prediction_cache.tpp_id IS 'Идентификатор ТЭЦ, к которой относится расчёт.';
COMMENT ON COLUMN prediction_cache.boiler_id IS 'Идентификатор котла внутри ТЭЦ.';
COMMENT ON COLUMN prediction_cache.timestamp IS 'Момент расчёта в часовом поясе источника, приведённый к timestamptz; для worker — последний обработанный момент.';
COMMENT ON COLUMN prediction_cache.model_key IS 'Отпечаток фактически применённой модели и её настроек. Для observations определяет срок действия опровержения до смены регрессора.';
COMMENT ON COLUMN prediction_cache.input_key IS 'Отпечаток использованных данных до момента расчёта. Добавление более поздних часов не изменяет ключ исторического расчёта.';
COMMENT ON COLUMN prediction_cache.payload IS 'JSON с полным результатом классификатора, идентификаторами наблюдений или состоянием фонового обработчика; содержит диагностические статусы без подмены отсутствия оценки значением false.';
COMMENT ON COLUMN prediction_cache.observation_ids IS 'Идентификаторы оценок, атомарно созданных вместе с записью observations. Используются для определения версии модели проверенного наблюдения.';
COMMENT ON COLUMN prediction_cache.created_at IS 'Время сохранения технической записи в PostgreSQL.';
