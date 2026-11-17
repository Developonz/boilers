-- Full model output is shared by browsers and survives application restarts.
DO $$
DECLARE rule record;
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint
        WHERE conrelid='prediction_cache'::regclass AND conname='prediction_cache_kind_values_v2') THEN
        FOR rule IN SELECT conname FROM pg_constraint WHERE conrelid='prediction_cache'::regclass
            AND contype='c' AND pg_get_constraintdef(oid) LIKE '%cache_kind%'
        LOOP
            EXECUTE format('ALTER TABLE prediction_cache DROP CONSTRAINT %I',rule.conname);
        END LOOP;
        ALTER TABLE prediction_cache ADD CONSTRAINT prediction_cache_kind_values_v2
            CHECK (cache_kind IN ('classifier','observations','worker','dashboard'));
    END IF;
END $$;
COMMENT ON COLUMN prediction_cache.cache_kind IS 'classifier — оценка классификатора; observations — принадлежность наблюдений версии модели; worker — позиция фонового обработчика; dashboard — полный исходный результат моделей за час, включая КТС, параметры и ряды графиков. Экспертные решения применяются при чтении и не заменяют исходный результат.';
