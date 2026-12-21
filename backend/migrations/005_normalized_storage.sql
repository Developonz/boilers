-- Keep original business rows and caches for audit/recovery. Migration tracking
-- ensures that the original schema migrations are not run over the new tables.
ALTER TABLE sensor_registry RENAME TO legacy_sensor_registry;
ALTER TABLE sensor_observations RENAME TO legacy_sensor_observations;
ALTER TABLE expert_reviews RENAME TO legacy_expert_reviews;
ALTER TABLE prediction_cache RENAME TO legacy_prediction_cache;

CREATE TABLE stations (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    external_id text NOT NULL UNIQUE,
    name text NOT NULL
);
CREATE TABLE boilers (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    station_id bigint NOT NULL REFERENCES stations(id),
    external_id text NOT NULL,
    name text NOT NULL,
    description text NOT NULL DEFAULT '',
    UNIQUE(station_id, external_id)
);
CREATE TABLE sensors (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    boiler_id bigint NOT NULL REFERENCES boilers(id),
    external_id text NOT NULL,
    name text NOT NULL,
    unit text,
    signal_type text NOT NULL DEFAULT 'numeric' CHECK(signal_type IN ('numeric','categorical')),
    UNIQUE(boiler_id, external_id)
);
CREATE INDEX sensors_name_lookup ON sensors(boiler_id, name);
CREATE TABLE equipment (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    boiler_id bigint NOT NULL REFERENCES boilers(id),
    external_id text NOT NULL,
    name text NOT NULL,
    UNIQUE(boiler_id, external_id)
);
CREATE TABLE sensor_equipment (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    sensor_id bigint NOT NULL REFERENCES sensors(id),
    equipment_id bigint NOT NULL REFERENCES equipment(id),
    UNIQUE(sensor_id,equipment_id)
);
CREATE TABLE model_versions (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind text NOT NULL CHECK(kind IN ('regressor','classifier')),
    method text NOT NULL,
    artifact_hash text NOT NULL UNIQUE,
    available_at timestamptz,
    metadata jsonb NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE calculations (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    calculation_key text NOT NULL UNIQUE,
    boiler_id bigint NOT NULL REFERENCES boilers(id),
    model_version_id bigint NOT NULL REFERENCES model_versions(id),
    timestamp timestamptz NOT NULL,
    input_hash text NOT NULL,
    settings_hash text NOT NULL,
    settings jsonb NOT NULL,
    status text NOT NULL CHECK(status IN ('ok','no_estimate')),
    reason text,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE(boiler_id,model_version_id,timestamp,input_hash,settings_hash)
);
CREATE INDEX calculations_latest ON calculations(boiler_id,timestamp DESC,id DESC);
CREATE INDEX calculations_review_scope ON calculations(boiler_id,(settings->>'review_key'));
CREATE TABLE regressor_results (
    calculation_id bigint PRIMARY KEY REFERENCES calculations(id),
    score double precision,
    threshold double precision,
    health_coefficient double precision,
    is_anomaly boolean
);
CREATE TABLE sensor_observations (
    id bigint GENERATED ALWAYS AS IDENTITY,
    calculation_id bigint NOT NULL REFERENCES calculations(id),
    sensor_id bigint NOT NULL REFERENCES sensors(id),
    sensor_deviation double precision CHECK(sensor_deviation>=0 AND sensor_deviation<'Infinity'::float8),
    CONSTRAINT normalized_observations_pk PRIMARY KEY(id),
    CONSTRAINT normalized_sensor_per_calculation UNIQUE(calculation_id,sensor_id)
);
CREATE INDEX normalized_observations_sensor ON sensor_observations(sensor_id,calculation_id DESC);
CREATE TABLE classifier_results (
    calculation_id bigint PRIMARY KEY REFERENCES calculations(id),
    probability double precision NOT NULL CHECK(probability BETWEEN 0 AND 1),
    threshold double precision NOT NULL CHECK(threshold BETWEEN 0 AND 1),
    threshold_rule text,
    risk boolean NOT NULL,
    confirmed boolean,
    details jsonb NOT NULL DEFAULT '{}'
);
CREATE TABLE expert_reviews (
    id bigint GENERATED ALWAYS AS IDENTITY,
    observation_id bigint NOT NULL REFERENCES sensor_observations(id),
    equipment_id bigint REFERENCES equipment(id),
    decision text NOT NULL CHECK(decision IN ('confirmed','rejected','withdrawn')),
    problem_type text NOT NULL CHECK(problem_type IN
        ('sensor_fault','equipment_fault','process_anomaly','false_alarm','regime_change')),
    comment text NOT NULL DEFAULT '' CHECK(length(comment)<=4000),
    supersedes_id bigint,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT normalized_reviews_pk PRIMARY KEY(id),
    CONSTRAINT normalized_review_previous FOREIGN KEY(supersedes_id) REFERENCES expert_reviews(id),
    CHECK(supersedes_id IS NULL OR supersedes_id<id),
    CHECK(decision<>'withdrawn' OR supersedes_id IS NOT NULL),
    CHECK((decision='confirmed' AND problem_type IN ('sensor_fault','equipment_fault','process_anomaly'))
       OR (decision IN ('rejected','withdrawn') AND problem_type IN ('false_alarm','regime_change')))
);
CREATE INDEX normalized_reviews_observation ON expert_reviews(observation_id,id DESC);
CREATE TABLE dashboard_cache (
    cache_key text PRIMARY KEY,
    boiler_id bigint NOT NULL REFERENCES boilers(id),
    timestamp timestamptz NOT NULL,
    result_key text NOT NULL,
    input_hash text NOT NULL,
    regressor_calculation_id bigint REFERENCES calculations(id),
    classifier_calculation_id bigint REFERENCES calculations(id),
    presentation_version text NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX normalized_dashboard_lookup ON dashboard_cache(boiler_id,timestamp,result_key);
CREATE TABLE processing_cursors (
    boiler_id bigint NOT NULL REFERENCES boilers(id),
    worker_name text NOT NULL,
    start_at timestamptz NOT NULL,
    last_processed_at timestamptz,
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY(boiler_id,worker_name)
);

-- Maps exist solely for translating archived IDs; runtime business joins use
-- calculations, sensor_observations and expert_reviews, never these maps/cache.
CREATE TABLE legacy_binding_map (
    legacy_id bigint PRIMARY KEY,
    sensor_id bigint NOT NULL REFERENCES sensors(id),
    equipment_id bigint REFERENCES equipment(id)
);
CREATE TABLE legacy_observation_map (
    legacy_id bigint PRIMARY KEY,
    observation_id bigint NOT NULL REFERENCES sensor_observations(id)
);

INSERT INTO stations(external_id,name)
SELECT DISTINCT ON(tpp_id) tpp_id,tpp_name FROM legacy_sensor_registry ORDER BY tpp_id,id DESC;
INSERT INTO stations(external_id,name)
SELECT DISTINCT tpp_id,tpp_id FROM legacy_prediction_cache ON CONFLICT DO NOTHING;
INSERT INTO boilers(station_id,external_id,name)
SELECT DISTINCT ON(st.id,r.boiler_id) st.id,r.boiler_id,r.boiler_name
FROM legacy_sensor_registry r JOIN stations st ON st.external_id=r.tpp_id
ORDER BY st.id,r.boiler_id,r.id DESC;
INSERT INTO boilers(station_id,external_id,name)
SELECT DISTINCT st.id,c.boiler_id,c.boiler_id FROM legacy_prediction_cache c
JOIN stations st ON st.external_id=c.tpp_id ON CONFLICT DO NOTHING;
INSERT INTO sensors(boiler_id,external_id,name)
SELECT DISTINCT ON(b.id,r.sensor_id) b.id,r.sensor_id,r.sensor_name
FROM legacy_sensor_registry r JOIN stations st ON st.external_id=r.tpp_id
JOIN boilers b ON b.station_id=st.id AND b.external_id=r.boiler_id
ORDER BY b.id,r.sensor_id,r.id DESC;
INSERT INTO equipment(boiler_id,external_id,name)
SELECT DISTINCT ON(b.id,COALESCE(r.equipment_id,'name:'||md5(r.equipment_name)))
 b.id,COALESCE(r.equipment_id,'name:'||md5(r.equipment_name)),COALESCE(r.equipment_name,r.equipment_id)
FROM legacy_sensor_registry r JOIN stations st ON st.external_id=r.tpp_id
JOIN boilers b ON b.station_id=st.id AND b.external_id=r.boiler_id
WHERE r.equipment_id IS NOT NULL OR r.equipment_name IS NOT NULL
ORDER BY b.id,COALESCE(r.equipment_id,'name:'||md5(r.equipment_name)),r.id DESC;
INSERT INTO legacy_binding_map
SELECT r.id,s.id,e.id FROM legacy_sensor_registry r
JOIN stations st ON st.external_id=r.tpp_id
JOIN boilers b ON b.station_id=st.id AND b.external_id=r.boiler_id
JOIN sensors s ON s.boiler_id=b.id AND s.external_id=r.sensor_id
LEFT JOIN equipment e ON e.boiler_id=b.id
 AND e.external_id=COALESCE(r.equipment_id,'name:'||md5(r.equipment_name));
INSERT INTO sensor_equipment(sensor_id,equipment_id)
SELECT DISTINCT sensor_id,equipment_id FROM legacy_binding_map WHERE equipment_id IS NOT NULL;

INSERT INTO model_versions(kind,method,artifact_hash,metadata)
SELECT DISTINCT CASE WHEN cache_kind='classifier' THEN 'classifier' ELSE 'regressor' END,
 'legacy','legacy:'||cache_kind||':'||model_key,jsonb_build_object('legacy',true)
FROM legacy_prediction_cache WHERE cache_kind IN ('classifier','observations');
INSERT INTO calculations(calculation_key,boiler_id,model_version_id,timestamp,input_hash,
 settings_hash,settings,status,created_at)
SELECT 'legacy:'||c.cache_key,b.id,m.id,c.timestamp,c.input_key,c.model_key,
 jsonb_build_object('review_key',c.model_key,'legacy_cache_kind',c.cache_kind),'ok',c.created_at
FROM legacy_prediction_cache c JOIN stations st ON st.external_id=c.tpp_id
JOIN boilers b ON b.station_id=st.id AND b.external_id=c.boiler_id
JOIN model_versions m ON m.artifact_hash='legacy:'||c.cache_kind||':'||c.model_key
WHERE c.cache_kind IN ('classifier','observations');

INSERT INTO sensor_observations(id,calculation_id,sensor_id,sensor_deviation) OVERRIDING SYSTEM VALUE
SELECT DISTINCT ON(c.id,bm.sensor_id) o.id,c.id,bm.sensor_id,o.sensor_deviation
FROM legacy_prediction_cache pc
JOIN calculations c ON c.calculation_key='legacy:'||pc.cache_key
CROSS JOIN LATERAL unnest(pc.observation_ids) ids(id)
JOIN legacy_sensor_observations o ON o.id=ids.id JOIN legacy_binding_map bm ON bm.legacy_id=o.f_id
WHERE pc.cache_kind='observations' ORDER BY c.id,bm.sensor_id,o.id DESC;
INSERT INTO legacy_observation_map
SELECT DISTINCT o.id,n.id FROM legacy_prediction_cache pc
JOIN calculations c ON c.calculation_key='legacy:'||pc.cache_key
CROSS JOIN LATERAL unnest(pc.observation_ids) ids(id)
JOIN legacy_sensor_observations o ON o.id=ids.id JOIN legacy_binding_map bm ON bm.legacy_id=o.f_id
JOIN sensor_observations n ON n.calculation_id=c.id AND n.sensor_id=bm.sensor_id
WHERE pc.cache_kind='observations';
-- Old installations sometimes cleared technical cache rows manually. Preserve
-- orphaned business estimates too, explicitly marking their unknown provenance.
INSERT INTO model_versions(kind,method,artifact_hash,metadata)
SELECT 'regressor','legacy','legacy:unattributed','{"legacy":true,"provenance":"unknown"}'::jsonb
WHERE EXISTS(SELECT 1 FROM legacy_sensor_observations o
 LEFT JOIN legacy_observation_map om ON om.legacy_id=o.id WHERE om.legacy_id IS NULL);
INSERT INTO calculations(calculation_key,boiler_id,model_version_id,timestamp,input_hash,
 settings_hash,settings,status,reason)
SELECT 'legacy:orphan:'||o.id,s.boiler_id,m.id,o.timestamp,'unknown:'||o.id,'unknown',
 jsonb_build_object('review_key','legacy:unattributed:'||o.id),'no_estimate',
 'Историческая оценка сохранена без доступных метаданных версии'
FROM legacy_sensor_observations o JOIN legacy_binding_map bm ON bm.legacy_id=o.f_id
JOIN sensors s ON s.id=bm.sensor_id JOIN model_versions m ON m.artifact_hash='legacy:unattributed'
LEFT JOIN legacy_observation_map om ON om.legacy_id=o.id WHERE om.legacy_id IS NULL;
INSERT INTO sensor_observations(id,calculation_id,sensor_id,sensor_deviation) OVERRIDING SYSTEM VALUE
SELECT o.id,c.id,bm.sensor_id,o.sensor_deviation FROM legacy_sensor_observations o
JOIN legacy_binding_map bm ON bm.legacy_id=o.f_id
JOIN calculations c ON c.calculation_key='legacy:orphan:'||o.id;
INSERT INTO legacy_observation_map
SELECT o.id,o.id FROM legacy_sensor_observations o
JOIN calculations c ON c.calculation_key='legacy:orphan:'||o.id;
INSERT INTO regressor_results(calculation_id)
SELECT c.id FROM calculations c JOIN model_versions m ON m.id=c.model_version_id WHERE m.kind='regressor';
INSERT INTO classifier_results(calculation_id,probability,threshold,threshold_rule,risk,confirmed,details)
SELECT c.id,(pc.payload->>'score')::float8,(pc.payload->>'threshold')::float8,
 pc.payload->>'thresholdSource',(pc.payload->>'risk')::boolean,
 (pc.payload->>'confirmed')::boolean,
 pc.payload-ARRAY['score','threshold','thresholdSource','risk','confirmed','cacheSource','_persistentCacheKey']
FROM legacy_prediction_cache pc JOIN calculations c ON c.calculation_key='legacy:'||pc.cache_key
WHERE pc.cache_kind='classifier' AND pc.payload->>'status'='ok';
INSERT INTO expert_reviews(id,observation_id,equipment_id,decision,problem_type,comment,supersedes_id,created_at)
OVERRIDING SYSTEM VALUE
SELECT r.id,om.observation_id,bm.equipment_id,r.decision,r.problem_type,r.comment,r.supersedes_id,r.created_at
FROM legacy_expert_reviews r JOIN legacy_observation_map om ON om.legacy_id=r.observation_id
JOIN legacy_binding_map bm ON bm.legacy_id=r.f_id ORDER BY r.id;
INSERT INTO dashboard_cache(cache_key,boiler_id,timestamp,result_key,input_hash,presentation_version,payload,created_at)
SELECT pc.cache_key,b.id,pc.timestamp,pc.model_key,pc.input_key,'legacy',
 pc.payload||'{"_legacy_ids":true}'::jsonb,pc.created_at
FROM legacy_prediction_cache pc JOIN stations st ON st.external_id=pc.tpp_id
JOIN boilers b ON b.station_id=st.id AND b.external_id=pc.boiler_id WHERE pc.cache_kind='dashboard';
INSERT INTO processing_cursors(boiler_id,worker_name,start_at,last_processed_at)
SELECT b.id,'hourly',pc.timestamp,CASE WHEN pc.payload->>'last' IS NOT NULL THEN pc.timestamp END
FROM legacy_prediction_cache pc JOIN stations st ON st.external_id=pc.tpp_id
JOIN boilers b ON b.station_id=st.id AND b.external_id=pc.boiler_id WHERE pc.cache_kind='worker';
SELECT setval(pg_get_serial_sequence('sensor_observations','id'),COALESCE(max(id),1),max(id) IS NOT NULL)
FROM sensor_observations;
SELECT setval(pg_get_serial_sequence('expert_reviews','id'),COALESCE(max(id),1),max(id) IS NOT NULL)
FROM expert_reviews;

CREATE VIEW monitoring_current AS
WITH moments AS (SELECT boiler_id,max(timestamp) AS timestamp FROM calculations GROUP BY boiler_id),
chosen AS (
 SELECT p.boiler_id,p.timestamp,
  (SELECT c.id FROM calculations c JOIN model_versions m ON m.id=c.model_version_id
    WHERE c.boiler_id=p.boiler_id AND c.timestamp=p.timestamp AND m.kind='regressor'
    ORDER BY c.id DESC LIMIT 1) AS regressor_id,
  (SELECT c.id FROM calculations c JOIN classifier_results r ON r.calculation_id=c.id
    WHERE c.boiler_id=p.boiler_id AND c.timestamp=p.timestamp
      AND COALESCE((r.details->>'horizonHours')::int,168)=168
    ORDER BY c.id DESC LIMIT 1) AS classifier_id FROM moments p
)
SELECT st.name AS station_name,b.name AS boiler_name,cr.risk,
 CASE WHEN p.regressor_id IS NULL OR NOT EXISTS(SELECT 1 FROM sensor_observations valid_o
  WHERE valid_o.calculation_id=p.regressor_id AND valid_o.sensor_deviation IS NOT NULL)
 THEN NULL ELSE array_remove(array_agg(DISTINCT e.name ORDER BY e.name),NULL) END AS equipment_names
FROM chosen p JOIN boilers b ON b.id=p.boiler_id JOIN stations st ON st.id=b.station_id
LEFT JOIN classifier_results cr ON cr.calculation_id=p.classifier_id
LEFT JOIN sensor_observations o ON o.calculation_id=p.regressor_id AND o.sensor_deviation>1
LEFT JOIN LATERAL (
 SELECT r.decision FROM expert_reviews r
 JOIN sensor_observations ro ON ro.id=r.observation_id JOIN calculations rc ON rc.id=ro.calculation_id
 JOIN calculations current_c ON current_c.id=p.regressor_id
 WHERE ro.sensor_id=o.sensor_id AND rc.settings->>'review_key'=current_c.settings->>'review_key'
 ORDER BY r.id DESC LIMIT 1
) review ON true
LEFT JOIN sensor_equipment se ON se.sensor_id=o.sensor_id AND review.decision IS DISTINCT FROM 'rejected'
LEFT JOIN equipment e ON e.id=se.equipment_id
GROUP BY st.id,st.name,b.id,b.name,cr.risk,p.regressor_id;
COMMENT ON VIEW monitoring_current IS 'Последний рассчитанный час каждого котла: ТЭЦ, котёл, риск аварии в течение 168 ч и оборудование по не опровергнутым превышениям датчиков. Это признаки проблемы, а не подтверждённый прогноз отказа конкретного механизма. NULL risk означает отсутствие оценки за этот час; старый риск не подставляется.';
