CREATE TABLE diagnostic_catalogs (
    version text PRIMARY KEY,
    engine text NOT NULL,
    rules jsonb NOT NULL CHECK (jsonb_typeof(rules) = 'array'),
    imported_at timestamptz NOT NULL DEFAULT now()
);
COMMENT ON TABLE diagnostic_catalogs IS 'Снимки справочника диагностики по номеру КА. Ключ catalogVersion в diagnostic_hours.result.';
COMMENT ON COLUMN diagnostic_catalogs.version IS 'SHA-256 правил котла и версии движка.';
COMMENT ON COLUMN diagnostic_catalogs.engine IS 'Версия вычислителя.';
COMMENT ON COLUMN diagnostic_catalogs.rules IS 'Правила, формулы, деревья выражений и ItemID.';
COMMENT ON COLUMN diagnostic_catalogs.imported_at IS 'Время первого импорта версии.';
