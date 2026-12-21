# Запуск мониторинга в Docker Compose

| Сервис Compose | Имя контейнера | Dockerfile | Задача |
| --- | --- | --- | --- |
| postgres | digital_toir_predict | postgres/Dockerfile | Справочники, телеметрия, расчёты и экспертные проверки |
| backend | backend-toir | backend/api/Dockerfile | FastAPI, Keycloak, экспорт и экспертные решения |
| frontend | dashboard-toir | frontend/Dockerfile | Собранный React и передача запросов API через Node |
| ml-service | predict-toir | backend/ml_service/Dockerfile | Инференс, фоновая очередь и месячное обучение |
| data-service | data-prepare-toir | backend/data_service/Dockerfile | Миграции, получение часов из КХД и подготовка таблицы входов для ML |

Извне доступен порт фронтенда, по умолчанию 8000. Запросы к API и Keycloak callback идут через тот же адрес.

## Отдельное развёртывание сервисов

Для сборки нужны compose.yaml, .dockerignore, backend, postgres и frontend. Репозиторий обучения, его датасеты и ноутбуки не требуются. На сервере сохраните существующие .env, backend/data.env, backend/ml.env, каталоги моделей и данных и том PostgreSQL. При новой установке создайте .env из .env.compose.example и укажите пути к моделям и данным.

В backend/shared находятся общие модули, включая доступ к БД и миграции. Агрегация OPC находится в backend/data_service, обработка ремонтов для обучения в backend/ml_service/data_tools. backend/ml_service/lib содержит отдельную копию библиотеки для ежемесячного обучения. Изменения в репозитории обучения не попадают в сервисы автоматически. При обновлении версии библиотеки синхронизируйте исходники и JSON-ресурсы, затем проверьте импорты и совместимость пакетов моделей. Пустой MONTHLY_TRAIN_CONFIG отключает планировщик.

## Запуск без КХД на существующей базе

Оставьте `KHD_ENABLED=false` и `MONTHLY_TRAIN_CONFIG=` в корневом .env. В backend/data.env оставьте `TELEMETRY_IMPORT_ENABLED=false`, если не нужен фоновый импорт Parquet. При наличии заполненного каталога, локальной истории и установленных моделей можно запустить все пять сервисов.

~~~sh
docker compose config -q
docker compose up -d --build --wait
docker compose ps
~~~

При обновлении используйте чистый каталог исходников, сохранив прежние COMPOSE_PROJECT_NAME, POSTGRES_VOLUME, настройки, пути к моделям и данным. В новой структуре прежние файлы backend/ml_service.py и backend/data_service.py заменены пакетами. Запускайте Compose из корня. У всех образов общий контекст сборки.

## Подготовка сервера

Команды выполняйте из корня проекта с compose.yaml. Примеры рассчитаны на Linux и Docker Compose v2 с поддержкой необязательного env_file (2.24+). Для сборки нужны доступ к базовым образам, пакетам Debian, Python и корпоративному npm-репозиторию repo.enplus.group из package-lock.json. Доступ из контейнера сборки проверьте отдельно от доступа с хоста.

~~~sh
docker compose version
test -f .env || cp .env.compose.example .env
chmod 600 .env
~~~

Заполните корневой .env перед запуском.

- Укажите POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_SCHEMA и POSTGRES_VOLUME. Для действующего тома нужны существующие учётные данные. Смена переменных в файле пароль базы не меняет.
- Задайте отдельный случайный ML_INTERNAL_TOKEN, например результат openssl rand -hex 32. Один токен получат шлюз и ML.
- Выпустите новый секрет клиента Keycloak взамен ранее записанного в коде. Задайте KEYCLOAK_CLIENT_SECRET, проверьте KEYCLOAK_SERVER_URL, KEYCLOAK_REALM, KEYCLOAK_CLIENT_ID. PUBLIC_URL укажите без завершающего слеша, например https://monitor.example.org. В Keycloak разрешите точный redirect URI https://monitor.example.org/auth/callback для своего домена.
- Если HTTPS завершает обратный прокси на том же хосте, задайте FRONTEND_BIND=127.0.0.1 и направьте весь домен на http://127.0.0.1:8000. По умолчанию порт открыт на всех интерфейсах. Сеть web связывает фронтенд со шлюзом, сеть storage соединяет внутренние сервисы. Порты БД, ML и сервиса данных наружу не публикуются.
- Укажите MONITORING_DATA_DIR и MONITORING_MODELS_DIR. Обеспечьте чтение каталогов из контейнера data-service (UID 65532). Внутри контейнеров файлы доступны по путям /app/data и /app/models. ML нужна запись в каталог моделей для публикации версий.
- Для первого запуска оставьте KHD_ENABLED=false. В необязательном backend/data.env по примеру backend/data.env.example задаются миграции и автоматический импорт Parquet. По умолчанию миграции включены, автоимпорт файлов выключен.

**При обновлении** Compose больше не передаёт backend/.env контейнерам. Перенесите настройки Keycloak в корневой .env, параметры ML (например REPAIRS_FILE, MODEL_HISTORY_DAYS, POSTGRES_BULK_WORKERS) в отдельный backend/ml.env. В него копируйте только нужные параметры ML. Старый backend/.env отслеживается Git, секреты туда не записывайте. Если стек уже работал, сохраните прежнее имя проекта через COMPOSE_PROJECT_NAME в .env, чтобы сохранить привязку к training-state. Для новой установки по умолчанию используется digital-toir.

~~~sh
docker compose config -q
docker compose build
~~~

Проверка с -q не выводит развёрнутые значения секретов. Дальше выберите один сценарий.

## Перенос существующей базы

1. Сделайте резервную копию БД и моделей. Сверьте имя тома, основную версию PostgreSQL и POSTGRES_BASE_IMAGE с прежним сервером. Для postgres:16 используется каталог /var/lib/postgresql/data. При несовместимой версии восстанавливайте дамп в новую БД.
2. Проверьте том через docker volume inspect pgdata, подставив фактическое имя. Остановите старый экземпляр PostgreSQL перед подключением его тома. Если это отдельная установка с занятым именем, переименуйте остановленный контейнер командой docker rename digital_toir_predict digital_toir_predict-old.
3. Выполните docker compose up -d --wait. Сервис данных применит миграции. Проверьте список котлов, последнюю дату телеметрии и доступность прежних результатов.

## Установка с нуля

Создайте внешний том только для новой базы. Замените pgdata на значение POSTGRES_VOLUME. До запуска ML подготовьте data/boilers.json с путями внутри контейнера, часовые Parquet, файл связей и соответствующие пакеты моделей. Подробный формат приведён в [MONITORING_IMPORT.md](../backend/docs/MONITORING_IMPORT.md). Пустой каталог котлов не позволит ML запуститься.

~~~sh
docker volume create pgdata
docker compose up -d --wait postgres data-service
docker compose exec data-service python -m data_service.import_monitoring_data \
  --root /app --init-schema --import-fleet /app/data/boilers.json
docker compose exec data-service python -m data_service.import_monitoring_data \
  --root /app --links /app/data/Связи_элементов_OPC_mapping.csv
docker compose up -d --wait
~~~

## Проверка и обслуживание

~~~sh
docker compose ps
curl -fsS http://127.0.0.1:8000/api/health
docker compose exec -T data-service python -c "from urllib.request import urlopen; print(urlopen('http://127.0.0.1:8002/health').read().decode())"
docker compose logs --tail=100 data-service ml-service backend
~~~

При другом порте скорректируйте URL. Ожидаются пять healthy-контейнеров и число boilers в ответе API. Затем войдите через Keycloak, откройте котёл и проверьте расчёт на известном часе. Лёгкая проверка API не загружает модели. Для штатной остановки используйте docker compose stop, для запуска docker compose up -d --wait. Перед обновлением сохраните БД, models и training-state. После замены исходников выполните docker compose config -q и docker compose up -d --build --wait. При откате с несовместимыми миграциями восстановите согласованные версии БД, кода и моделей из копии.

## Почасовое обновление из КХД

Синхронизацию выполняет только data-service. Поток данных идёт из внешнего PostgreSQL в локальный PostgreSQL. Для отключения установите KHD_ENABLED=false в корневом .env. Для включения заполните параметры ниже и установите KHD_ENABLED=true. В обоих случаях пересоздайте контейнер, обычный restart не перечитывает .env.

~~~sh
docker compose config -q
docker compose up -d --no-deps --force-recreate --wait data-service
docker compose exec -T data-service python -c "from urllib.request import urlopen; print(urlopen('http://127.0.0.1:8002/health').read().decode())"
~~~

При отключении warehouse.state равен disabled, ручная команда --once также пропускает подключение. Локальные данные и контрольные точки сохраняются. Включение продолжает загрузку с контрольной точки каждого котла. Изменение KHD_START_AT уже созданную точку не сбрасывает. Время без смещения в KHD_START_AT трактуется по DASHBOARD_TIMEZONE.

Значения warehouse.state при включении

| Состояние | Что происходит |
| --- | --- |
| starting, running | Запуск или обработка данных |
| pending | Источник отстаёт, занята блокировка или остались пакеты. Повтор через минуту |
| retrying | Ошибка, проверьте журнал data-service. Повтор через минуту |
| current | Достигнут целевой час по котлам с совпавшими кодами. Проверьте предупреждения о пропущенных котлах |

target и completed указываются в UTC. Недоступность внешней БД не мешает читать местную историю. Проверьте доступ из сети контейнера к DNS-имени и порту удалённой БД. Укажите сервер КХД в KHD_HOST, не localhost. Выдайте отдельному пользователю только чтение. Настройте KHD_SSLMODE по требованиям сервера, для verify-full смонтируйте доверенный корневой сертификат и задайте PGSSLROOTCERT в backend/data.env.


В корневом .env поставьте KHD_ENABLED=true и заполните KHD_HOST, KHD_PORT, KHD_USER, KHD_PASSWORD. KHD_DB по умолчанию dw, KHD_SCHEMA — dw_gen. Логину источника нужен доступ на чтение таблиц. Для исходного времени без часового пояса укажите KHD_TIMEZONE.

Загрузчик берёт Kod_ItemOPC из item_opc, сопоставляет его с локальным справочником и читает в value_opc время TimeValue, качество CurrStatus и значение CurrValue. Имена колонок распознаются без учёта регистра и подчёркиваний. Для дискретных сигналов используется текстовая колонка CurrText, ValueText или Txt, при её отсутствии — числовой код состояния. Если в КХД есть справочник дискретных состояний, его имя можно указать в KHD_DISCRETE_TABLE для преобразования к тем же подписям, которые видела модель.

Правила часовой агрегации общие с opc_to_wide_db. Учитываются записи с качеством 192. Для чисел берётся среднее, взвешенное по длительности. Для состояний выбирается то, которое держалось дольше всего. При покрытии меньше 30 минут ячейка остаётся пустой. Метка 11:00 означает час 10:00–11:00. Максимальный перенос последнего значения без обновления задаёт KHD_MAX_CARRY_HOURS, по умолчанию 24 часа.

Синхронизация выполняется при старте и затем каждый час. По умолчанию берутся закрытые часы с задержкой 10 минут, а последние 2 часа проверяются повторно для поздних записей. Точка остановки хранится в warehouse_sync_checkpoints. При новой установке без телеметрии укажите KHD_START_AT. Если дата опущена, загрузка продолжится от последнего часа каждого котла. KHD_STATION_ID ограничивает импорт одной ТЭЦ, если в локальной базе их несколько. Автоимпорт Parquet из backend/data.env и почасовой импорт из КХД используют одни таблицы. Для работы с КХД оставьте TELEMETRY_IMPORT_ENABLED=false.

~~~sh
docker compose logs -f data-service
docker compose exec data-service python -m data_service.warehouse --once
~~~

Пока таблицы diskret_status нет, оставьте KHD_DISCRETE_TABLE пустым. Если у измерения нет текстовой подписи, дискретное состояние сохраняется числом в текстовом поле. Для моделей, ожидающих подписи, категории могут не совпасть. После появления таблицы задайте KHD_DISCRETE_TABLE=diskret_status и пересоздайте data-service. История за пределами KHD_LOOKBACK_HOURS автоматически не обновляется.

## Ежемесячное обновление моделей

Возьмите monthly-training.example.json из папки docker, сохраните копию в смонтированной папке data и задайте MONTHLY_TRAIN_CONFIG=/app/data/monthly-training.json в корневом .env. Пока настройка пуста, ML обслуживает ранее обученные модели. В поле `training` этого JSON перенесите рабочие параметры обучения, а в units — соответствие имён котлов из обучения внешним идентификаторам станции и котла в PostgreSQL. Понадобятся действующие sensor_roles.xlsx, sensor_rules.json и актуальный файл заявок. Отсутствующие метки аварий код не подменяет.

- Регрессоры в regressors указываются по котлам. Если у котла несколько экспериментов, укажите точное имя выбранного эксперимента из models.csv. При одном подходящем эксперименте ставится null.
- Классификатор задаётся для котла или группы и выбранного горизонта. Для группового пакета у каждого получателя требуется его unit в назначении классификатора. Если назначений на один горизонт несколько, укажите position в задании.
- При validation_days=0 классификатор обучается для эксплуатации по известным исходам и сохраняется с порогом 0,5. Для отдельной калибровки задайте число дней в validation_days. Если за этот срок нет обоих классов, обновление останется незавершённым до исправления входов.

По умолчанию запуск становится доступен второго числа в 02:00 по DASHBOARD_TIMEZONE. MONTHLY_TRAIN_DAY и MONTHLY_TRAIN_HOUR меняют расписание. После старта с опозданием сервис выполнит пропущенный запуск текущего месяца. Для регрессоров сохраняются контрольные точки, которые использует штатное помесячное дообучение. Классификатор обучается на исходах, известных к границе месяца. Исходные измерения берутся из PostgreSQL, разметка — из файла заявок.

Новые пакеты проходят библиотечную публикацию, затем добавляются в каталог моделей отдельными версиями. В один момент переключаются все указанные получатели. При ошибке подготовки или обучения текущие пакеты продолжают действовать. Архивные часы остаются привязаны к версии, доступной в тот час. Успешный запуск фиксируется в monthly_model_updates.

~~~sh
docker compose logs -f ml-service
docker compose exec ml-service python -m ml_service.jobs.monthly_training --once
~~~

Запись scheduled-пакетов требует свободного места на файловой системе models. Том training-state хранит контрольные точки, аудиты и данные для продолжения обучения после перезапуска.
