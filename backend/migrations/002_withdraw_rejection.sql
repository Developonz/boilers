-- A withdrawal restores model alerts without asserting that a fault exists.
-- Keep the nine business columns and the complete history of expert decisions.
DO $$
DECLARE rule record;
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'expert_reviews'::regclass
          AND conname = 'expert_reviews_decision_values_v2'
    ) THEN
        FOR rule IN
            SELECT conname FROM pg_constraint
            WHERE conrelid = 'expert_reviews'::regclass AND contype = 'c'
              AND pg_get_constraintdef(oid) LIKE '%decision%'
        LOOP
            EXECUTE format('ALTER TABLE expert_reviews DROP CONSTRAINT %I', rule.conname);
        END LOOP;
        ALTER TABLE expert_reviews ADD CONSTRAINT expert_reviews_decision_values_v2
            CHECK (decision IN ('confirmed', 'rejected', 'withdrawn'));
        ALTER TABLE expert_reviews ADD CONSTRAINT expert_reviews_decision_problem_v2
            CHECK ((decision = 'confirmed' AND problem_type IN ('sensor_fault','equipment_fault','process_anomaly'))
                OR (decision IN ('rejected','withdrawn') AND problem_type IN ('false_alarm','regime_change')));
        ALTER TABLE expert_reviews ADD CONSTRAINT expert_reviews_withdraw_previous_v2
            CHECK (decision <> 'withdrawn' OR supersedes_id IS NOT NULL);
    END IF;
END $$;
COMMENT ON COLUMN expert_reviews.decision IS 'confirmed — проблема подтверждена; rejected — тревога опровергнута; withdrawn — последнее опровержение отменено, датчик возвращён в мониторинг без присвоения класса неисправности.';
COMMENT ON TABLE expert_reviews IS 'Неизменяемая история экспертных решений по наблюдениям. Изменение и отмена опровержения создают новую запись со ссылкой supersedes_id; прежние записи сохраняются. withdrawn не является новой меткой нормы или неисправности.';
