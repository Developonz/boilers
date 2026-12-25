"""Station and boiler metadata and sensor catalog lookups."""

from __future__ import annotations


class CatalogQueries:
    def catalog_fleet(self):
        with self.connection() as conn:
            fleet = conn.execute(
                """SELECT b.id AS registry_id,b.external_id AS ka_id,b.name,b.description,
                          st.external_id AS tpp_id,st.name AS tpp_name,
                          COALESCE(r.options,'{}') AS options, model.packages
                   FROM boilers b JOIN stations st ON st.id=b.station_id
                   LEFT JOIN boiler_runtime_settings r ON r.boiler_id=b.id
                   JOIN LATERAL (
                     SELECT jsonb_agg(jsonb_build_object('kind',p.kind,'path',p.path,'options',a.options)
                                     ORDER BY a.package_kind,a.position) AS packages
                     FROM boiler_model_assignments a JOIN model_packages p ON p.id=a.package_id
                     WHERE a.boiler_id=b.id
                     HAVING bool_or(a.package_kind='regressor')
                   ) model ON true ORDER BY st.id,b.id"""
            ).fetchall()
        for row in fleet:
            classifiers = []
            for package in row.pop("packages"):
                kind, path = package["kind"], package["path"]
                if kind == "classifier":
                    classifiers.append({**package["options"], "model_dir": path})
                else:
                    row["options"]["model_dir" if kind == "regressor" else "history_dir"] = path
            if classifiers:
                row["options"]["classifier"] = {"models": classifiers}
        return fleet

    def catalog_import_sources(self, boiler_ids=()):
        with self.connection() as conn:
            return conn.execute(
                """SELECT b.id AS registry_id,b.external_id AS ka_id,b.name,
                          st.external_id AS tpp_id,st.name AS tpp_name,
                          src.parquet_path,src.sensor_catalog_path,st.legacy_external_id AS legacy_station_id
                   FROM boiler_import_sources src JOIN boilers b ON b.id=src.boiler_id
                   JOIN stations st ON st.id=b.station_id
                   WHERE (%s OR b.id=ANY(%s)) ORDER BY st.id,b.id""",
                (not boiler_ids, list(boiler_ids)),
            ).fetchall()

    def catalog_channels(self, boiler_id):
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT s.source_column,s.name,s.kod_itemopc AS external_id,s.signal_type,
                       COALESCE(jsonb_agg(jsonb_build_object('code',e.external_id,'name',e.name)
                                   ORDER BY e.id) FILTER (WHERE e.id IS NOT NULL),'[]') AS equipment
                   FROM sensors s LEFT JOIN sensor_equipment se ON se.sensor_id=s.id
                   LEFT JOIN equipment e ON e.id=se.equipment_id
                   WHERE s.boiler_id=%s AND s.source_column IS NOT NULL
                   GROUP BY s.id ORDER BY s.source_position,s.id""",
                (boiler_id,),
            ).fetchall()
        return {row["source_column"]: dict(row) for row in rows}

    def _boiler(self, conn, scope, names=None):
        if self.settings.catalog_required:
            row = conn.execute(
                """SELECT b.id FROM boilers b JOIN stations s ON s.id=b.station_id
                   WHERE s.external_id=%s AND b.external_id=%s""",
                scope,
            ).fetchone()
            if row is None:
                raise ValueError(f"Котёл {scope} отсутствует в импортированном справочнике")
            return row["id"]
        station, boiler = (names or scope)[:2]
        if names is None:
            conn.execute(
                "INSERT INTO stations(external_id,name) VALUES (%s,%s) ON CONFLICT DO NOTHING",
                (scope[0], station),
            )
        else:
            conn.execute(
                """INSERT INTO stations(external_id,name) VALUES (%s,%s)
                ON CONFLICT(external_id) DO UPDATE SET name=EXCLUDED.name
                WHERE stations.name IS DISTINCT FROM EXCLUDED.name""",
                (scope[0], station),
            )
        station_id = conn.execute("SELECT id FROM stations WHERE external_id=%s", (scope[0],)).fetchone()[
            "id"
        ]
        if names is None:
            conn.execute(
                """INSERT INTO boilers(station_id,external_id,name) VALUES (%s,%s,%s)
                ON CONFLICT DO NOTHING""",
                (station_id, scope[1], boiler),
            )
        else:
            description = names[2] if len(names) > 2 else None
            conn.execute(
                """INSERT INTO boilers(station_id,external_id,name,description)
                VALUES (%s,%s,%s,COALESCE(%s,''))
                ON CONFLICT(station_id,external_id) DO UPDATE SET name=EXCLUDED.name,
                    description=COALESCE(%s,boilers.description)
                WHERE boilers.name IS DISTINCT FROM EXCLUDED.name
                    OR (%s::text IS NOT NULL AND boilers.description IS DISTINCT FROM %s)""",
                (station_id, scope[1], boiler, description, description, description, description),
            )
        return conn.execute(
            "SELECT id FROM boilers WHERE station_id=%s AND external_id=%s", (station_id, scope[1])
        ).fetchone()["id"]
