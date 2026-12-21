-- Fast restore by boiler/hour without loading telemetry or running a model.
CREATE INDEX IF NOT EXISTS prediction_cache_dashboard_hour
    ON prediction_cache(tpp_id, boiler_id, timestamp, model_key)
    WHERE cache_kind='dashboard';
COMMENT ON INDEX prediction_cache_dashboard_hour IS
    'Поиск сохранённого снимка котла за выбранный час и версию модели. Используется для быстрого восстановления результатов до запуска вычислений; исходные данные проверяются по версии файла, при её изменении — по отпечатку истории.';
