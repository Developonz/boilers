# Бэкенд предиктивной аналитики

`main.py` загружает настройки и создаёт `main:app`. Для Compose используйте сервисы из таблицы ниже. Команда импорта внутри data-service — `python -m data_service.import_monitoring_data`.

| Пакет | Назначение |
| --- | --- |
| `api/` | Публичный шлюз, авторизация, экспорт и экспертные решения |
| `data_service/` | Подготовка данных, импорт Parquet и КХД |
| `ml_service/` | Расчёты и ежемесячное обучение |
| `ml_service/dashboard/` | HTTP API, состав парка котлов, формирование карточек и графиков, применение решений экспертов и выгрузка CSV |
| `ml_service/jobs/` | Очередь интерактивных запросов, фоновый расчёт истории, пакетное выполнение и измерение времени работы |
| `ml_service/regression/` | Выбор версии регрессора, подготовка его входов, вычисление отклонений и КТС |
| `ml_service/risk/` | Загрузка пакетов классификатора, прогноз риска останова и повторное использование сохранённых прогнозов |
| `shared/telemetry/` | Доступ к PostgreSQL и Parquet, импорт, нагрузка котла, состояния механизмов и ремонты |
| `shared/storage/` | Подключение к PostgreSQL, запросы к справочникам и запись результатов, прогресса и экспертных решений |
| `shared/model_packages/` | Контроль версий артефактов и загрузка общего рантайма моделей |
| `shared/auth/` | Вход и обновление сессии Keycloak |
| `shared/migrations/` | Последовательные изменения схемы PostgreSQL |
| `tools/` | Ручная сверка с ноутбуком и проверка пакетов времени до аварии |
| `tests/` | Локальные проверки поведения и интеграция с тестовым PostgreSQL |

## От запроса до оценки котла

1. `ml_service/dashboard/routes.py` принимает запрос. `ml_service/dashboard/runtime.py` передаёт выбранный котёл и час в очередь из `ml_service/jobs/queue.py`.
2. `ml_service/dashboard/snapshot_cache.py` проверяет сохранённую оценку. Для ремонта и резерва применяется правило из `ml_service/regression/operating_policy.py`.
3. При необходимости `ml_service/dashboard/snapshots.py` запускает `RegressorService` из `ml_service/regression/service.py` и классификатор из `ml_service/risk/classifier.py`. `ml_service/regression/artifacts.py` и `ml_service/risk/artifacts.py` проверяют и загружают модели.
4. `ml_service/dashboard/persistence.py` передаёт результаты в `shared/storage/`. `ml_service/dashboard/presentation.py` добавляет режим, состояния механизмов и действующие экспертные решения.
5. `ml_service/dashboard/health_history.py` готовит точки КТС за выбранное окно. Пропущенные часы ставятся на расчёт. Фоновая обработка использует `ml_service/jobs/observation_worker.py` и `ml_service/jobs/history_batch.py`.

## Проверки

Запуск из корня проекта в активированном Python-окружении.

```powershell
python -m unittest discover -s backend -p "test_*.py"
```

`test_calculation_queue.py` и `test_progressive_dashboard.py` проверяют планирование и выдачу частичных результатов. `test_dashboard_cache.py` проверяет, что смена устройства, перенос файлов или перезапуск сервера допускают восстановление оценки. `test_catalog_import.py`, `test_normalized_storage.py` и `test_postgres_persistence.py` покрывают импорт, миграции, экспорт и запись результатов в PostgreSQL.

Для проверок с реальной БД используйте отдельный тестовый PostgreSQL и переменные из [руководства по PostgreSQL](docs/POSTGRES_AND_REVIEWS.md#проверки). Схема и данные проверки создаются автоматически.

## Развёртывание

Для запуска контейнеров используйте корневой `compose.yaml`. Настройка
PostgreSQL, подключения к КХД и перенос каталога описаны в
[инструкции по Docker Compose](../docker/README.md).

В Compose `api.app:app` обслуживает публичный API, а внутренний
`ml_service.app:app` исполняет мониторинг и фоновые расчёты. Подготовленные
ряды датчиков передаются ML из `data_service.app:app` по HTTP в Parquet.
Локальный запуск `main:app` также доступен.
