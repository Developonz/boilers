-- Only the authoritative OPC importer could assign source_column before this upgrade.
ALTER TABLE sensors RENAME COLUMN external_id TO legacy_identifier;
ALTER TABLE sensors ALTER COLUMN legacy_identifier DROP NOT NULL;
ALTER TABLE sensors ADD COLUMN kod_itemopc text;
UPDATE sensors SET kod_itemopc=legacy_identifier, legacy_identifier=NULL
WHERE source_column IS NOT NULL;
ALTER TABLE sensors
    ADD CONSTRAINT sensor_opc_per_boiler UNIQUE (boiler_id,kod_itemopc),
    ADD CONSTRAINT sensor_has_identity CHECK (
        num_nonnulls(kod_itemopc,legacy_identifier)=1
        AND (kod_itemopc IS NULL OR btrim(kod_itemopc)<>'')
        AND (source_column IS NULL OR kod_itemopc IS NOT NULL)
    );
COMMENT ON COLUMN sensors.kod_itemopc IS 'Код Kod_ItemOPC из импортированного справочника. Текст сохраняет ведущие нули. Уникален внутри котла.';
COMMENT ON COLUMN sensors.legacy_identifier IS 'Старый ItemID OPC, UUID или иной прежний идентификатор, сохранённый для исторических ссылок. Не публикуется как Kod_ItemOPC.';

ALTER TABLE sensor_observations
    ADD COLUMN channel_name text,
    ADD COLUMN expected double precision,
    ADD COLUMN norm_low double precision,
    ADD COLUMN norm_high double precision,
    ADD COLUMN contribution double precision,
    ADD COLUMN display jsonb;

-- Only changing an association requires rechecking the boiler and model kind.
DROP TRIGGER monitoring_observation_check ON sensor_observations;
CREATE TRIGGER monitoring_observation_check BEFORE INSERT OR UPDATE OF sensor_id,calculation_id
ON sensor_observations FOR EACH ROW EXECUTE FUNCTION validate_monitoring_relationship();

UPDATE sensor_observations o
SET channel_name=d.channel_name, expected=d.expected, norm_low=d.norm_low,
    norm_high=d.norm_high, contribution=d.contribution, display=d.display
FROM sensor_model_details d WHERE d.observation_id=o.id;
DROP TABLE sensor_model_details;
CREATE VIEW sensor_model_details AS
SELECT id AS observation_id,channel_name,expected,norm_low,norm_high,contribution,display
FROM sensor_observations WHERE channel_name IS NOT NULL;
COMMENT ON VIEW sensor_model_details IS 'Представление для совместимости. Детали уже хранятся в sensor_observations.';
COMMENT ON COLUMN sensor_observations.channel_name IS 'Имя столбца, использованное для этой оценки. NULL, если деталей нет.';
COMMENT ON COLUMN sensor_observations.expected IS 'Ожидаемое значение модели в единицах датчика.';
COMMENT ON COLUMN sensor_observations.norm_low IS 'Нижняя граница коридора нормы.';
COMMENT ON COLUMN sensor_observations.norm_high IS 'Верхняя граница коридора нормы.';
COMMENT ON COLUMN sensor_observations.contribution IS 'Вклад датчика в отклонение котла, проценты.';
COMMENT ON COLUMN sensor_observations.display IS 'Роль, режим, тренд и диагностика датчика для карточки.';

CREATE TABLE dashboard_hours (
    calculation_id bigint PRIMARY KEY REFERENCES calculations(id),
    dashboard_key text,
    dashboard_input_hash text,
    dashboard_source_version jsonb,
    dashboard_meta jsonb,
    dashboard_classifier_id bigint REFERENCES calculations(id)
);
INSERT INTO dashboard_hours
SELECT calculation_id,dashboard_key,dashboard_input_hash,dashboard_source_version,
       dashboard_meta,dashboard_classifier_id
FROM regressor_results
WHERE num_nonnulls(dashboard_key,dashboard_input_hash,dashboard_source_version,
                   dashboard_meta,dashboard_classifier_id)>0;
ALTER TABLE regressor_results
    DROP COLUMN dashboard_key,
    DROP COLUMN dashboard_input_hash,
    DROP COLUMN dashboard_source_version,
    DROP COLUMN dashboard_meta,
    DROP COLUMN dashboard_classifier_id;
DELETE FROM regressor_results
WHERE num_nonnulls(score,threshold,health_coefficient,is_anomaly)=0;
ALTER TABLE regressor_results ADD CONSTRAINT regressor_has_result
    CHECK (num_nonnulls(score,threshold,health_coefficient,is_anomaly)>0);
CREATE INDEX dashboard_hour_lookup ON dashboard_hours(dashboard_key,dashboard_input_hash,calculation_id DESC)
WHERE dashboard_key IS NOT NULL;
COMMENT ON TABLE dashboard_hours IS 'Почасовое состояние дашборда, в том числе часы без оценки регрессора.';
COMMENT ON COLUMN dashboard_hours.calculation_id IS 'Запись о часе регрессора в calculations.';
COMMENT ON COLUMN dashboard_hours.dashboard_key IS 'Отпечаток настроек часовой сводки.';
COMMENT ON COLUMN dashboard_hours.dashboard_input_hash IS 'Отпечаток входных данных часа.';
COMMENT ON COLUMN dashboard_hours.dashboard_source_version IS 'Версия источника телеметрии.';
COMMENT ON COLUMN dashboard_hours.dashboard_meta IS 'Режим, состояние и диагностические признаки часа.';
COMMENT ON COLUMN dashboard_hours.dashboard_classifier_id IS 'Расчёт классификатора для этого часа при наличии оценки.';
COMMENT ON TABLE regressor_results IS 'Числовой результат регрессора. Статус часа хранится в calculations, состояние дашборда — в dashboard_hours.';
