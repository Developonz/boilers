CREATE TABLE kos_hourly (
    boiler_id bigint NOT NULL REFERENCES boilers(id) ON DELETE CASCADE,
    source_key text NOT NULL,
    at_hour timestamptz NOT NULL,
    alpha double precision,
    leakage double precision,
    PRIMARY KEY (boiler_id,source_key,at_hour)
);
COMMENT ON TABLE kos_hourly IS 'Почасовые показатели КОС КА-1 из КХД.';
COMMENT ON COLUMN kos_hourly.boiler_id IS 'Локальный котёл КА-1.';
COMMENT ON COLUMN kos_hourly.source_key IS 'Версия источника и названий показателей.';
COMMENT ON COLUMN kos_hourly.at_hour IS 'Конец часа в UTC.';
COMMENT ON COLUMN kos_hourly.alpha IS 'Избыток воздуха за пароперегревателем.';
COMMENT ON COLUMN kos_hourly.leakage IS 'Присосы воздуха в конвективную шахту.';
