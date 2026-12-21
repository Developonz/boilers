ALTER TABLE stations ADD COLUMN legacy_external_id text UNIQUE
    CHECK (btrim(legacy_external_id) <> '');

COMMENT ON COLUMN stations.legacy_external_id IS
    'Прежний код ТЭЦ из конфигурации до перевода на PostgreSQL, используется для импорта старых привязок.';
