CREATE TABLE warehouse_gap_progress (
    boiler_id bigint PRIMARY KEY REFERENCES boilers(id) ON DELETE CASCADE,
    first_hour timestamptz NOT NULL,
    next_hour timestamptz NOT NULL,
    pass_end timestamptz NOT NULL,
    CHECK (first_hour <= pass_end AND next_hour >= first_hour)
);
COMMENT ON TABLE warehouse_gap_progress IS 'Позиция обхода пропусков по котлам, независимая от основной синхронизации.';
COMMENT ON COLUMN warehouse_gap_progress.boiler_id IS 'Котёл, для которого проверяется история.';
COMMENT ON COLUMN warehouse_gap_progress.first_hour IS 'Первая проверяемая часовая отметка включительно.';
COMMENT ON COLUMN warehouse_gap_progress.next_hour IS 'Следующая отметка. После окончания прохода начинается новый обход.';
COMMENT ON COLUMN warehouse_gap_progress.pass_end IS 'Последняя отметка текущего прохода включительно.';
