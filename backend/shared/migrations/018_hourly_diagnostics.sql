CREATE TABLE diagnostic_bindings (
    sensor_id bigint PRIMARY KEY REFERENCES sensors(id) ON DELETE CASCADE,
    item_id text NOT NULL,
    kod_itemopc text NOT NULL,
    source_system_id text,
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE diagnostic_hours (
    boiler_id bigint NOT NULL REFERENCES boilers(id) ON DELETE CASCADE,
    at_hour timestamptz NOT NULL,
    version text NOT NULL,
    revision bigint NOT NULL,
    result jsonb NOT NULL,
    PRIMARY KEY (boiler_id, at_hour)
);
COMMENT ON TABLE diagnostic_hours IS 'Часовой скрининг по формулам. Выдержки внутри часа не проверяются.';
COMMENT ON TABLE diagnostic_bindings IS 'Сверенные связи ItemID с датчиками конкретного котла.';
COMMENT ON COLUMN diagnostic_bindings.sensor_id IS 'Внутренний идентификатор датчика.';
COMMENT ON COLUMN diagnostic_bindings.item_id IS 'Идентификатор из формулы Excel и справочника OPC.';
COMMENT ON COLUMN diagnostic_bindings.kod_itemopc IS 'Код OPC на момент привязки.';
COMMENT ON COLUMN diagnostic_bindings.source_system_id IS 'Источник пары котлов в КХД, если доступен.';
COMMENT ON COLUMN diagnostic_bindings.updated_at IS 'Время последней сверки.';
COMMENT ON COLUMN diagnostic_hours.boiler_id IS 'Котёл из локального справочника.';
COMMENT ON COLUMN diagnostic_hours.at_hour IS 'Конец проверенного часа.';
COMMENT ON COLUMN diagnostic_hours.version IS 'Версия алгоритма, книги и привязок.';
COMMENT ON COLUMN diagnostic_hours.revision IS 'Ревизия телеметрии на момент расчёта.';
COMMENT ON COLUMN diagnostic_hours.result IS 'Часовые признаки, доступность, история и условия проверок.';
