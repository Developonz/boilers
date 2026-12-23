CREATE TABLE repair_snapshots (
    station text NOT NULL,
    snapshot_at timestamp NOT NULL,
    equipment jsonb NOT NULL CHECK (jsonb_typeof(equipment) = 'array'),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (station, snapshot_at)
);
CREATE INDEX repair_snapshots_revision ON repair_snapshots(updated_at DESC);
COMMENT ON TABLE repair_snapshots IS 'Снимки состояний и заявок КХД. Время в шкале источника до применения REPAIRS_SHIFT_H.';
