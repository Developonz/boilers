"""One-time transfer of the previous fleet configuration to PostgreSQL."""

import json
import logging
import os
from pathlib import Path, PurePosixPath, PureWindowsPath

logger = logging.getLogger(__name__)


def read_fleet_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}:{exc.lineno}:{exc.colno}: ошибка в JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: ожидается объект JSON.")
    boilers, defaults = data.get("boilers"), data.get("defaults", {})
    if not isinstance(boilers, list) or not isinstance(defaults, dict):
        raise ValueError(f"{path}: нужны список boilers и объект defaults.")
    if any(not isinstance(row, dict) for row in boilers):
        raise ValueError(f"{path}: каждый котёл должен быть объектом JSON.")
    return boilers, defaults


def required_text(config, name):
    value = config.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Для котла обязательно поле {name}.")
    return value.strip()


def mounted_path(root, value, folder, *, check=None):
    """Keep container paths or match an old host path to a mounted file."""
    path = Path(value)
    portable = PurePosixPath(value.replace("\\", "/"))
    host_absolute = portable.is_absolute() or bool(PureWindowsPath(value).drive)
    if path.is_absolute() and path.exists():
        selected = path
    elif not host_absolute:
        selected = root / portable
    else:
        matches = {
            root.joinpath(folder, *portable.parts[index + 1:])
            for index, name in enumerate(portable.parts)
            if name.casefold() == folder and root.joinpath(folder, *portable.parts[index + 1:]).exists()
        }
        if len(matches) > 1:
            raise ValueError(f"Пути для {value!r} неоднозначны: {sorted(map(str, matches))}")
        selected = next(iter(matches), path)
    if (check == "file" and not selected.is_file()) or (check == "dir" and not selected.is_dir()):
        raise ValueError(
            f"{value!r}: путь недоступен в контейнере. Проверьте монтирование {root / folder}."
        )
    try:
        return selected.relative_to(root).as_posix()
    except ValueError:
        return selected.as_posix()


def fleet_entries(path, root):
    from shared.classifier_config import classifier_configs, validate_head

    rows, defaults = read_fleet_json(path)
    entries = []
    stations, scopes = {}, set()
    for number, row in enumerate(rows, 1):
        if row.get("enabled", True) is False:
            continue
        config = {**defaults, **row}
        title = f"{path}: boilers[{number - 1}] ({config.get('ka_id', '?')})"
        try:
            station_code = required_text(config, "tpp_id")
            station = required_text(config, "tpp_name") if "tpp_name" in config else station_code
            unit = required_text(config, "ka_id")
            name = required_text(config, "name")
            station_key = " ".join(station.split()).casefold()
            if stations.setdefault(station_code, station_key) != station_key:
                raise ValueError("Для одной ТЭЦ указаны разные названия.")
            scope = (station_key, unit)
            if scope in scopes:
                raise ValueError("Пара ТЭЦ / котёл повторяется.")
            scopes.add(scope)

            data = mounted_path(root, required_text(config, "data_path"), "data", check="file")
            sensor_file = config.get("sensor_catalog_path")
            sensors = mounted_path(root, sensor_file, "data", check="file") if sensor_file else None
            regressor = mounted_path(root, required_text(config, "model_dir"), "models", check="dir")
            history_dir = config.get("history_dir")
            history = mounted_path(root, history_dir, "models", check="dir") if history_dir else None
            packages = [("regressor", 1, regressor, {})]
            if history:
                packages.append(("regressor_history", 1, history, {}))
            if config.get("classifier"):
                _, heads = classifier_configs(config["classifier"])
                for position, head in enumerate(heads, 1):
                    validate_head(head)
                    options = dict(head)
                    classifier_path = options.pop("model_dir", None)
                    if not options.get("enabled", True) and not classifier_path:
                        continue
                    model = mounted_path(root, classifier_path or required_text(head, "model_dir"), "models")
                    if head.get("enabled", True) and not (root / model).is_dir():
                        logger.warning("%s: папка классификатора пока недоступна: %s", title, model)
                    packages.append(("classifier", position, model, options))

            options = {field: config[field] for field in (
                "view", "alarm_view", "model_unit", "history_days", "window_hours", "health_good", "health_zero",
                "levels", "repair_station", "repair_unit", "load_sources", "model_accuracy", "model_accuracy_metric",
            ) if field in config}
            options.setdefault("view", os.getenv("MODEL_VIEW", "Аналоги+: несколько датчиков").strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{title}: {exc}") from exc
        entries.append((station_code, station, unit, name, config.get("description") or "",
                        data, sensors, options, packages))
    if not entries:
        raise ValueError(f"{path}: в конфигурации нет включённых котлов.")
    return entries


def import_fleet(store, path, root):
    from psycopg.types.json import Jsonb

    entries = fleet_entries(path, root)
    with store.connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('monitoring/station-catalog'))")
        for station_code, station, unit, name, description, data, sensors, options, packages in entries:
            station_id = register_station(conn, station_code, station)
            boiler_id = conn.execute(
                """INSERT INTO boilers(station_id,external_id,name,description) VALUES (%s,%s,%s,%s)
                   ON CONFLICT (station_id,external_id) DO UPDATE SET
                       name=EXCLUDED.name,description=EXCLUDED.description RETURNING id""",
                (station_id, unit, name, description),
            ).fetchone()["id"]
            conn.execute(
                """INSERT INTO boiler_import_sources(boiler_id,parquet_path,sensor_catalog_path) VALUES (%s,%s,%s)
                   ON CONFLICT (boiler_id) DO UPDATE SET parquet_path=EXCLUDED.parquet_path,
                       sensor_catalog_path=EXCLUDED.sensor_catalog_path""",
                (boiler_id, data, sensors),
            )
            conn.execute(
                """INSERT INTO boiler_runtime_settings(boiler_id,options) VALUES (%s,%s)
                   ON CONFLICT (boiler_id) DO UPDATE SET options=EXCLUDED.options""",
                (boiler_id, Jsonb(options)),
            )
            conn.execute("DELETE FROM boiler_model_assignments WHERE boiler_id=%s", (boiler_id,))
            for kind, position, package, settings in packages:
                conn.execute("SELECT assign_monitoring_package(%s,%s,%s,%s,%s)",
                             (boiler_id, kind, package, Jsonb(settings), position))
    return len(entries)


def register_station(conn, station_code, station):
    existing = conn.execute(
        """SELECT id FROM stations
           WHERE legacy_external_id=%s OR (external_id=%s AND external_id<>id::text)
           ORDER BY (legacy_external_id=%s) DESC NULLS LAST LIMIT 1""",
        (station_code, station_code, station_code),
    ).fetchone()
    if existing and conn.execute(
        "SELECT 1 FROM stations WHERE id<>%s AND monitoring_station_name_key(name)=monitoring_station_name_key(%s)",
        (existing["id"], station),
    ).fetchone():
        raise ValueError(f"{station}: прежний код {station_code!r} и название указывают на разные ТЭЦ.")
    station_id = (existing or conn.execute(
        "SELECT register_monitoring_station(%s) AS id", (station,)
    ).fetchone())["id"]
    updated = conn.execute(
        """UPDATE stations SET legacy_external_id=%s, name=%s
           WHERE id=%s AND (legacy_external_id IS NULL OR legacy_external_id=%s)""",
        (station_code, station, station_id, station_code),
    )
    if updated.rowcount != 1:
        raise ValueError(f"{station}: прежний код ТЭЦ {station_code!r} не совпадает с уже перенесённым.")
    return station_id
