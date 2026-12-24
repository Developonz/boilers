COMMENT ON COLUMN repair_snapshots.station IS 'Имя станции из поля ОбъектПУ в КХД.';
COMMENT ON COLUMN repair_snapshots.snapshot_at IS 'Дата снимка в часовой шкале источника до применения REPAIRS_SHIFT_H.';
COMMENT ON COLUMN repair_snapshots.equipment IS 'Массив оборудования, состояний и заявок из КХД на момент снимка.';
COMMENT ON COLUMN repair_snapshots.updated_at IS 'Время записи или последнего изменения снимка в локальной БД.';
