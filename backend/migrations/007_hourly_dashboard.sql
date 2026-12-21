ALTER TABLE regressor_results
    ADD COLUMN dashboard_key text,
    ADD COLUMN dashboard_input_hash text,
    ADD COLUMN dashboard_source_version jsonb,
    ADD COLUMN dashboard_meta jsonb,
    ADD COLUMN dashboard_classifier_id bigint REFERENCES calculations(id);

CREATE INDEX dashboard_hour_lookup
    ON regressor_results(dashboard_key, dashboard_input_hash, calculation_id DESC)
    WHERE dashboard_key IS NOT NULL;
CREATE INDEX dashboard_archive_calculation ON dashboard_cache(regressor_calculation_id)
    WHERE regressor_calculation_id IS NOT NULL;

CREATE TABLE sensor_model_details (
    observation_id bigint PRIMARY KEY REFERENCES sensor_observations(id),
    channel_name text NOT NULL,
    expected double precision,
    norm_low double precision,
    norm_high double precision,
    contribution double precision,
    display jsonb NOT NULL DEFAULT '{}'
);

COMMENT ON TABLE sensor_model_details IS 'Дополнение к одной почасовой оценке датчика для графиков и диагностики. Повторяющиеся окна не сохраняются.';
COMMENT ON COLUMN sensor_model_details.observation_id IS 'Ровно та оценка датчика, для которой рассчитаны значения.';
COMMENT ON COLUMN sensor_model_details.channel_name IS 'Имя физического столбца в телеметрии.';
COMMENT ON COLUMN sensor_model_details.expected IS 'Ожидание модели за час оценки в единицах датчика.';
COMMENT ON COLUMN sensor_model_details.norm_low IS 'Нижняя граница нормы за час оценки.';
COMMENT ON COLUMN sensor_model_details.norm_high IS 'Верхняя граница нормы за час оценки.';
COMMENT ON COLUMN sensor_model_details.contribution IS 'Вклад датчика в общее отклонение, проценты.';
COMMENT ON COLUMN sensor_model_details.display IS 'Роль, направление тренда, наличие данных и результаты диагностики за выбранный час.';
COMMENT ON COLUMN regressor_results.dashboard_key IS 'Идентификатор настроек чтения почасовой сводки.';
COMMENT ON COLUMN regressor_results.dashboard_input_hash IS 'Отпечаток входов по выбранный час для восстановления сводки.';
COMMENT ON COLUMN regressor_results.dashboard_source_version IS 'Версия файла телеметрии для быстрого чтения при совпадении источника.';
COMMENT ON COLUMN regressor_results.dashboard_meta IS 'Режим, служебные признаки и эпизоды тревог для одного часа, без массивов телеметрии и графиков.';
COMMENT ON COLUMN regressor_results.dashboard_classifier_id IS 'Отдельный сохранённый расчёт классификатора для этого часа.';
