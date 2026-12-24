ALTER TABLE hourly_backfill_plans
    ADD COLUMN repairs_seen_at timestamptz,
    ADD COLUMN repairs_config text;
COMMENT ON COLUMN hourly_backfill_plans.repairs_config IS
    'Настройки привязки снимков станции к часам дашборда.';
COMMENT ON COLUMN hourly_backfill_plans.repairs_seen_at IS
    'Последняя версия снимков заявок, учтённая при планировании фоновых расчётов.';

-- Independent from the synchronization watermark and the completion receipts.
CREATE TABLE hourly_recalculation_requests (
    boiler_id bigint PRIMARY KEY REFERENCES boilers(id) ON DELETE CASCADE,
    first_hour timestamptz NOT NULL
);
COMMENT ON TABLE hourly_recalculation_requests IS 'Нижняя граница пересчёта после восстановления истории.';
COMMENT ON COLUMN hourly_recalculation_requests.boiler_id IS 'Котёл с восстановленными измерениями.';
COMMENT ON COLUMN hourly_recalculation_requests.first_hour IS 'Первая изменённая часовая отметка до обработки планировщиком.';
