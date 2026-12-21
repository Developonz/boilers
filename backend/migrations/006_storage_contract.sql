-- Enforce relationships even for direct SQL clients, not just the HTTP API.
CREATE FUNCTION validate_monitoring_relationship() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE sensor_boiler bigint; target_boiler bigint; previous_sensor bigint; current_sensor bigint;
BEGIN
 IF TG_TABLE_NAME='sensor_equipment' THEN
  SELECT boiler_id INTO sensor_boiler FROM sensors WHERE id=NEW.sensor_id;
  SELECT boiler_id INTO target_boiler FROM equipment WHERE id=NEW.equipment_id;
  IF sensor_boiler IS DISTINCT FROM target_boiler THEN RAISE EXCEPTION 'Sensor/equipment boiler mismatch'; END IF;
 ELSIF TG_TABLE_NAME='sensor_observations' THEN
  SELECT boiler_id INTO sensor_boiler FROM sensors WHERE id=NEW.sensor_id;
  SELECT c.boiler_id INTO target_boiler FROM calculations c JOIN model_versions m ON m.id=c.model_version_id
   WHERE c.id=NEW.calculation_id AND m.kind='regressor';
  IF sensor_boiler IS DISTINCT FROM target_boiler THEN RAISE EXCEPTION 'Sensor/calculation boiler or model mismatch'; END IF;
 ELSIF TG_TABLE_NAME IN ('regressor_results','classifier_results') THEN
  IF NOT EXISTS(SELECT 1 FROM calculations c JOIN model_versions m ON m.id=c.model_version_id
   WHERE c.id=NEW.calculation_id AND m.kind=CASE TG_TABLE_NAME WHEN 'regressor_results' THEN 'regressor' ELSE 'classifier' END)
  THEN RAISE EXCEPTION 'Result/model kind mismatch'; END IF;
 ELSIF TG_TABLE_NAME='expert_reviews' THEN
  SELECT sensor_id INTO current_sensor FROM sensor_observations WHERE id=NEW.observation_id;
  IF NEW.equipment_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM sensor_equipment
   WHERE sensor_id=current_sensor AND equipment_id=NEW.equipment_id)
   AND NOT (NEW.decision='withdrawn' AND EXISTS(SELECT 1 FROM expert_reviews previous
    WHERE previous.id=NEW.supersedes_id AND previous.observation_id=NEW.observation_id
    AND previous.equipment_id=NEW.equipment_id AND previous.decision='rejected'))
  THEN RAISE EXCEPTION 'Reviewed equipment is not linked to the sensor'; END IF;
  IF NEW.problem_type='equipment_fault' AND NEW.equipment_id IS NULL
  THEN RAISE EXCEPTION 'Equipment fault requires equipment_id'; END IF;
  IF NEW.supersedes_id IS NOT NULL THEN
   SELECT o.sensor_id INTO previous_sensor FROM expert_reviews r
    JOIN sensor_observations o ON o.id=r.observation_id WHERE r.id=NEW.supersedes_id;
   IF previous_sensor IS DISTINCT FROM current_sensor THEN RAISE EXCEPTION 'Previous review belongs to another sensor'; END IF;
   IF NOT EXISTS(SELECT 1 FROM expert_reviews r JOIN sensor_observations old_o ON old_o.id=r.observation_id
    JOIN calculations old_c ON old_c.id=old_o.calculation_id
    JOIN sensor_observations new_o ON new_o.id=NEW.observation_id
    JOIN calculations new_c ON new_c.id=new_o.calculation_id
    WHERE r.id=NEW.supersedes_id AND old_c.settings->>'review_key'=new_c.settings->>'review_key')
   THEN RAISE EXCEPTION 'Previous review belongs to another model scope'; END IF;
  END IF;
 END IF;
 RETURN NEW;
END $$;
COMMENT ON COLUMN monitoring_current.station_name IS 'Название ТЭЦ для внешнего мониторинга.';
COMMENT ON COLUMN monitoring_current.boiler_name IS 'Название котла внутри указанной ТЭЦ.';
COMMENT ON COLUMN monitoring_current.risk IS 'Риск аварии в течение недели за последний рассчитанный час котла. NULL означает отсутствие оценки за этот час.';
COMMENT ON COLUMN monitoring_current.equipment_names IS 'Уникальные названия оборудования по датчикам с превышением нормы без опровержения эксперта. Подтверждение не требуется. NULL означает недоступную оценку, пустой массив — отсутствие связанных превышений.';
CREATE TRIGGER monitoring_link_check BEFORE INSERT OR UPDATE ON sensor_equipment
 FOR EACH ROW EXECUTE FUNCTION validate_monitoring_relationship();
CREATE TRIGGER monitoring_observation_check BEFORE INSERT OR UPDATE ON sensor_observations
 FOR EACH ROW EXECUTE FUNCTION validate_monitoring_relationship();
CREATE TRIGGER monitoring_review_check BEFORE INSERT OR UPDATE ON expert_reviews
 FOR EACH ROW EXECUTE FUNCTION validate_monitoring_relationship();
CREATE TRIGGER monitoring_regressor_check BEFORE INSERT OR UPDATE ON regressor_results
 FOR EACH ROW EXECUTE FUNCTION validate_monitoring_relationship();
CREATE TRIGGER monitoring_classifier_check BEFORE INSERT OR UPDATE ON classifier_results
 FOR EACH ROW EXECUTE FUNCTION validate_monitoring_relationship();

DO $$
DECLARE item record; col record;
BEGIN
 FOR item IN SELECT * FROM (VALUES
 ('stations','Справочник ТЭЦ. Внешний идентификатор соответствует конфигурации дашборда.'),
 ('boilers','Котлоагрегаты ТЭЦ. Номер котла уникален внутри станции.'),
 ('sensors','Физические измерительные каналы котлов. Один канал хранится один раз независимо от числа связанных механизмов.'),
 ('equipment','Оборудование котлов из файла сопоставления. Не является перечнем подтверждённых отказов.'),
 ('sensor_equipment','Текущие связи датчиков с оборудованием. Отсутствие привязки представлено отсутствием строки.'),
 ('model_versions','Версии полных пакетов моделей по контрольной сумме. Веса остаются в файловом хранилище; перемещение пакета не создаёт новую версию.'),
 ('calculations','Неизменяемые результаты применения версии модели к котлу и моменту. Настройки и входы входят в уникальность расчёта; ошибки выполнения сюда не публикуются.'),
 ('regressor_results','Отклонение котла, фактический порог, КТС и итоговая тревога регрессора. NULL означает отсутствие сохранённой оценки, а не норму.'),
 ('sensor_observations','Исходные нормированные оценки датчиков, по одной на датчик и расчёт. Экспертные решения не меняют коэффициенты.'),
 ('classifier_results','Одна оценка риска котла на расчёт классификатора. Порог и результат сохраняются с исходной точностью.'),
 ('expert_reviews','Неизменяемая история решений экспертов по конкретным оценкам. Отмена и исправление создают новую строку со ссылкой на предыдущее решение.'),
 ('dashboard_cache','Восстанавливаемые снимки интерфейса. Не определяют принадлежность наблюдений модели и область экспертных решений.'),
 ('processing_cursors','Позиция фоновой обработки новых часов каждого котла; просмотр старых часов не перемещает курсор.'),
 ('schema_migrations','Успешно применённые миграции схемы; каждая выполняется транзакционно один раз.'),
 ('legacy_binding_map','Перевод прежнего идентификатора связи в нормализованные справочники при переносе исторических снимков.'),
 ('legacy_observation_map','Перевод прежних дублированных оценок в единственную оценку датчика и расчёта. Сохраняет ссылки исторических экспертных решений.')
 ) v(table_name,description) LOOP
  EXECUTE format('COMMENT ON TABLE %I IS %L',item.table_name,item.description);
 END LOOP;
 FOR col IN SELECT * FROM (VALUES
 ('stations','id','Внутренний идентификатор ТЭЦ.'),('stations','external_id','Идентификатор ТЭЦ из конфигурации.'),('stations','name','Отображаемое название ТЭЦ.'),
 ('boilers','id','Внутренний идентификатор котла.'),('boilers','station_id','Ссылка на ТЭЦ.'),('boilers','external_id','Идентификатор котла внутри ТЭЦ из конфигурации.'),('boilers','name','Отображаемое название котла.'),('boilers','description','Дополнительное описание котла.'),
 ('sensors','id','Внутренний идентификатор физического датчика.'),('sensors','boiler_id','Котёл, которому принадлежит датчик.'),('sensors','external_id','OPC-идентификатор канала либо устойчивый назначенный UUID.'),('sensors','name','Отображаемое название датчика.'),('sensors','unit','Единица измерения; NULL, если не задана.'),('sensors','signal_type','numeric — числовое измерение; categorical — состояние механизма.'),
 ('equipment','id','Внутренний идентификатор оборудования.'),('equipment','boiler_id','Котёл, которому принадлежит оборудование.'),('equipment','external_id','Код оборудования из сопоставления либо устойчивый ключ по названию.'),('equipment','name','Отображаемое название оборудования.'),
 ('sensor_equipment','id','Идентификатор связи.'),('sensor_equipment','sensor_id','Связанный физический датчик.'),('sensor_equipment','equipment_id','Связанное оборудование того же котла.'),
 ('model_versions','id','Идентификатор версии пакета.'),('model_versions','kind','regressor — восстановление нормы; classifier — риск аварии котла.'),('model_versions','method','Метод, например AAKR или CatBoost.'),('model_versions','artifact_hash','Контрольная сумма пакета либо явно обозначенный исторический ключ при миграции.'),('model_versions','available_at','Дата допустимого применения версии; NULL, если у исторической записи неизвестна.'),('model_versions','metadata','Описание признаков, группы обучения и горизонта; не содержит весов.'),('model_versions','created_at','Время регистрации пакета в PostgreSQL.'),
 ('calculations','id','Идентификатор сохранённого расчёта.'),('calculations','calculation_key','Устойчивый ключ модели, котла, момента, настроек и входов; не зависит от файлов приложения.'),('calculations','boiler_id','Оцениваемый котёл.'),('calculations','model_version_id','Фактически применённый пакет модели.'),('calculations','timestamp','Оцениваемый час источника с часовым поясом; не время записи.'),('calculations','input_hash','Отпечаток использованных данных до оцениваемого момента.'),('calculations','settings_hash','Отпечаток фактических настроек расчёта.'),('calculations','settings','Настройки и область экспертных решений review_key. Не используются для хранения массивов измерений.'),('calculations','status','ok — расчёт выполнен; no_estimate — оценка недоступна по указанной причине.'),('calculations','reason','Причина отсутствия оценки.'),('calculations','created_at','Когда результат записан в PostgreSQL.'),
 ('regressor_results','calculation_id','Расчёт регрессора, которому принадлежит результат.'),('regressor_results','score','Агрегированное сглаженное отклонение до деления на порог.'),('regressor_results','threshold','Фактический порог для этого часа, включая адаптивные пороги.'),('regressor_results','health_coefficient','Коэффициент технического состояния котла по настройкам расчёта.'),('regressor_results','is_anomaly','Итоговая тревога после штатной проверки устойчивости; NULL при отсутствии оценки.'),
 ('sensor_observations','id','Идентификатор оценки, на которую ссылается эксперт.'),('sensor_observations','calculation_id','Расчёт регрессора; через него определяются котёл, время и модель.'),('sensor_observations','sensor_id','Физический датчик. Связи с оборудованием хранятся отдельно.'),('sensor_observations','sensor_deviation','Исходный нормированный коэффициент после штатного сглаживания; больше 1 — превышение нормы, NULL — нет оценки.'),
 ('classifier_results','calculation_id','Расчёт классификатора, которому принадлежит оценка.'),('classifier_results','probability','Числовой выход классификатора в диапазоне от 0 до 1; степень калибровки описана в details.'),('classifier_results','threshold','Фактически применённый порог классификации.'),('classifier_results','threshold_rule','Источник или правило выбранного порога.'),('classifier_results','risk','Результат сравнения текущей оценки с порогом; отсутствующая оценка не записывается как false.'),('classifier_results','confirmed','Превышение сохранялось необходимое число часов; отдельный признак устойчивости.'),('classifier_results','details','Дополнительные сведения: горизонт, доступность, статус калибровки и пояснение; основные числовые поля здесь не дублируются.'),
 ('expert_reviews','id','Идентификатор решения эксперта.'),('expert_reviews','observation_id','Проверенная оценка датчика; определяет час и версию расчёта.'),('expert_reviews','equipment_id','Конкретное проверенное оборудование; NULL для решения по датчику или процессу.'),('expert_reviews','decision','confirmed — подтверждение; rejected — опровержение; withdrawn — отмена опровержения.'),('expert_reviews','problem_type','Тип проблемы либо причина опровержения.'),('expert_reviews','comment','Пояснение эксперта, не более 4000 символов.'),('expert_reviews','supersedes_id','Предыдущее решение по тому же датчику и области модели.'),('expert_reviews','created_at','Время принятия решения, не время исходного измерения.'),
 ('dashboard_cache','cache_key','Уникальный ключ снимка интерфейса.'),('dashboard_cache','boiler_id','Отображаемый котёл.'),('dashboard_cache','timestamp','Час отображаемых данных.'),('dashboard_cache','result_key','Отпечаток выбранного результата и настроек снимка для быстрого поиска.'),('dashboard_cache','input_hash','Отпечаток входных данных снимка.'),('dashboard_cache','regressor_calculation_id','Постоянный расчёт регрессора, если доступна ссылка.'),('dashboard_cache','classifier_calculation_id','Постоянный расчёт классификатора, если доступна ссылка.'),('dashboard_cache','presentation_version','Явная версия формата представления; обычные изменения исходников её не меняют.'),('dashboard_cache','payload','JSONB со значениями интерфейса и графиками. Бизнес-связи не должны зависеть от этого JSON.'),('dashboard_cache','created_at','Время сохранения снимка.'),
 ('processing_cursors','boiler_id','Котёл фонового обработчика.'),('processing_cursors','worker_name','Имя процесса обработки; hourly — новые часы.'),('processing_cursors','start_at','Первый час обработки при первоначальном включении.'),('processing_cursors','last_processed_at','Последний успешно сохранённый час; NULL до первого завершения.'),('processing_cursors','updated_at','Время обновления позиции обработчика.'),
 ('schema_migrations','name','Имя успешно применённого файла миграции.'),('schema_migrations','applied_at','Время применения миграции.'),
 ('legacy_binding_map','legacy_id','Прежний sensor_registry.id.'),('legacy_binding_map','sensor_id','Датчик нового справочника.'),('legacy_binding_map','equipment_id','Оборудование нового справочника либо NULL.'),('legacy_observation_map','legacy_id','Прежний sensor_observations.id.'),('legacy_observation_map','observation_id','Единая оценка нового хранилища.')
 ) v(table_name,column_name,description) LOOP
  EXECUTE format('COMMENT ON COLUMN %I.%I IS %L',col.table_name,col.column_name,col.description);
 END LOOP;
END $$;
