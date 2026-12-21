CREATE TABLE model_packages (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind text NOT NULL CHECK (kind IN ('regressor','regressor_history','classifier')),
    path text NOT NULL CHECK (btrim(path) <> ''),
    UNIQUE (kind, path),
    UNIQUE (id, kind)
);

CREATE TABLE boiler_model_assignments (
    boiler_id bigint NOT NULL REFERENCES boilers(id),
    package_kind text NOT NULL,
    position integer NOT NULL DEFAULT 1 CHECK (position >= 1),
    package_id bigint NOT NULL,
    options jsonb NOT NULL DEFAULT '{}' CHECK (
        jsonb_typeof(options) = 'object' AND NOT options ?| ARRAY['model_dir','history_dir','models']
    ),
    PRIMARY KEY (boiler_id, package_kind, position),
    FOREIGN KEY (package_id, package_kind) REFERENCES model_packages(id, kind),
    CHECK (position = 1 OR package_kind = 'classifier')
);

CREATE TABLE boiler_import_sources (
    boiler_id bigint PRIMARY KEY REFERENCES boilers(id),
    parquet_path text NOT NULL CHECK (btrim(parquet_path) <> ''),
    sensor_catalog_path text CHECK (btrim(sensor_catalog_path) <> '')
);

-- Preserve deployments already bootstrapped by the first database importer.
CREATE TEMP TABLE package_paths_upgrade ON COMMIT DROP AS
SELECT r.boiler_id, x.kind, 1 AS position, btrim(x.path) AS path, '{}'::jsonb AS options
FROM boiler_runtime_settings r
CROSS JOIN LATERAL (VALUES ('regressor', r.options->>'model_dir'),
                           ('regressor_history', r.options->>'history_dir')) AS x(kind, path)
WHERE NULLIF(btrim(x.path), '') IS NOT NULL
UNION ALL
SELECT r.boiler_id, 'classifier', h.position::integer, btrim(p.options->>'model_dir'),
       p.options - 'model_dir' - 'models' - 'primary_horizon'
FROM boiler_runtime_settings r
CROSS JOIN LATERAL jsonb_array_elements(
    CASE WHEN jsonb_typeof(r.options#>'{classifier,models}') = 'array'
         THEN r.options#>'{classifier,models}'
         ELSE jsonb_build_array(r.options->'classifier') END
) WITH ORDINALITY AS h(value, position)
CROSS JOIN LATERAL (SELECT
    ((r.options->'classifier') - 'models') || h.value AS options
) p
WHERE jsonb_typeof(h.value) = 'object'
  AND NULLIF(btrim(p.options->>'model_dir'), '') IS NOT NULL;

INSERT INTO model_packages(kind, path)
SELECT DISTINCT kind, path FROM package_paths_upgrade ORDER BY kind, path;
INSERT INTO boiler_model_assignments(boiler_id, package_kind, position, package_id, options)
SELECT x.boiler_id, x.kind, x.position, p.id, x.options
FROM package_paths_upgrade x JOIN model_packages p USING (kind, path);
UPDATE boiler_runtime_settings SET options = options - 'model_dir' - 'history_dir' - 'classifier'
WHERE options ?| ARRAY['model_dir','history_dir','classifier'];
ALTER TABLE boiler_runtime_settings ADD CONSTRAINT boiler_options_without_model_paths
    CHECK (NOT options ?| ARRAY['model_dir','history_dir','classifier']);

CREATE FUNCTION monitoring_station_name_key(station_name text) RETURNS text
LANGUAGE sql IMMUTABLE STRICT AS $$
    SELECT lower(translate(
        regexp_replace(btrim(station_name), '[[:space:]]+', ' ', 'g'),
        'АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ', 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя'
    ));
$$;

CREATE FUNCTION register_monitoring_station(station_name text) RETURNS bigint
LANGUAGE plpgsql AS $$
DECLARE
    candidate bigint;
    matches bigint[];
    name_key text := monitoring_station_name_key(station_name);
BEGIN
    IF COALESCE(name_key, '') = '' THEN RAISE EXCEPTION 'Station name is required'; END IF;
    PERFORM pg_advisory_xact_lock(hashtext('monitoring/station-catalog'));
    SELECT array_agg(id) INTO matches FROM stations
    WHERE monitoring_station_name_key(name) = name_key;
    IF cardinality(matches) > 1 THEN RAISE EXCEPTION 'Ambiguous station name: %', station_name; END IF;
    IF cardinality(matches) = 1 THEN RETURN matches[1]; END IF;
    LOOP
        WITH generated AS (SELECT nextval(pg_get_serial_sequence('stations','id')) AS id)
        INSERT INTO stations(id, external_id, name) OVERRIDING SYSTEM VALUE
        SELECT id, id::text, btrim(station_name) FROM generated
        ON CONFLICT (external_id) DO NOTHING RETURNING id INTO candidate;
        IF FOUND THEN RETURN candidate; END IF;
    END LOOP;
END $$;

CREATE FUNCTION assign_monitoring_package(
    target_boiler bigint, package_type text, package_path text,
    assignment_options jsonb DEFAULT '{}', assignment_position integer DEFAULT 1
) RETURNS bigint LANGUAGE plpgsql AS $$
DECLARE selected_package bigint;
BEGIN
    INSERT INTO model_packages(kind,path) VALUES (package_type, btrim(package_path))
        ON CONFLICT (kind,path) DO NOTHING;
    SELECT id INTO STRICT selected_package FROM model_packages
        WHERE kind=package_type AND path=btrim(package_path);
    INSERT INTO boiler_model_assignments(boiler_id,package_kind,position,package_id,options)
    VALUES (target_boiler,package_type,assignment_position,selected_package,assignment_options)
    ON CONFLICT (boiler_id,package_kind,position) DO UPDATE SET
        package_id=EXCLUDED.package_id,options=EXCLUDED.options;
    RETURN selected_package;
END $$;

COMMENT ON TABLE model_packages IS 'Единый реестр путей к пакетам в контейнере. Один каталог может использоваться несколькими котлами.';
COMMENT ON TABLE boiler_model_assignments IS 'Назначения пакетов по котлу и назначению. Настройки получателя хранятся отдельно от пути.';
COMMENT ON TABLE boiler_import_sources IS 'Пути к историческим файлам на машине импортёра. Дашборд читает измерения из PostgreSQL.';
COMMENT ON COLUMN model_packages.id IS 'Внутренний идентификатор записи реестра пакетов.';
COMMENT ON COLUMN model_packages.kind IS 'Назначение каталога: регрессор, его история или классификатор.';
COMMENT ON COLUMN model_packages.path IS 'Абсолютный путь внутри контейнера или путь относительно /app.';
COMMENT ON COLUMN boiler_model_assignments.boiler_id IS 'Котёл, для которого пакет используется при расчёте.';
COMMENT ON COLUMN boiler_model_assignments.package_kind IS 'Назначение пакета; совпадает с типом в реестре.';
COMMENT ON COLUMN boiler_model_assignments.position IS 'Порядок пакета среди классификаторов котла; для регрессора равен 1.';
COMMENT ON COLUMN boiler_model_assignments.package_id IS 'Ссылка на единственную запись пакета в общем реестре.';
COMMENT ON COLUMN boiler_model_assignments.options IS 'Параметры конкретного назначения, например получатель и порог классификатора.';
COMMENT ON COLUMN boiler_import_sources.boiler_id IS 'Котёл, которому принадлежат исторические измерения.';
COMMENT ON COLUMN boiler_import_sources.parquet_path IS 'Путь к часовому Parquet, абсолютный или относительно --root.';
COMMENT ON COLUMN boiler_import_sources.sensor_catalog_path IS 'Путь к реестру каналов; NULL означает sensors.csv рядом с Parquet.';
COMMENT ON COLUMN boiler_runtime_settings.options IS 'Параметры инференса котла без путей к пакетам. Пакеты назначаются через boiler_model_assignments.';
COMMENT ON COLUMN stations.external_id IS 'Строковое представление автоматически выданного ID для новых станций; для старых сохраняет прежний идентификатор.';
