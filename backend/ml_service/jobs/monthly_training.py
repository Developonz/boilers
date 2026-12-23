"""Train and deploy the configured models once per calendar month."""

import argparse
import json
import logging
import os
import re
import signal
import threading
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from psycopg.types.json import Jsonb

from shared.model_packages.scheduled import index_contents, models_root, release_key, write_index
from shared.storage.database import PostgresStore
from shared.storage.keys import digest, lock_number

from .monthly_inputs import RepairLabels, write_snapshot

logger = logging.getLogger(__name__)
APP_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Deployment:
    kind: str
    boiler_id: int
    assigned: Path
    bundle: Path


def app_path(value):
    return APP_ROOT / value


def selected_boilers(store, plan):
    fleet = {(b["tpp_id"], b["ka_id"]): b for b in store.catalog_fleet()
             if b["options"].get("enabled", True)}
    boilers = {}
    for unit, scope in plan["units"].items():
        if (not re.fullmatch(r"К-\d+", unit) or not isinstance(scope, list) or len(scope) != 2
                or not all(isinstance(item, str) for item in scope)):
            raise ValueError("units: ожидается «К-5»: [ID ТЭЦ, ID котла] из справочника")
        boiler = fleet.get(tuple(scope))
        if boiler is None:
            raise ValueError(f"{unit}: котёл {scope} с действующим назначением не найден в PostgreSQL")
        boilers[unit] = boiler
    if not boilers or len({b["registry_id"] for b in boilers.values()}) != len(boilers):
        raise ValueError("units: нужен непустой список разных котлов")
    configured_units = {u for units in plan["training"]["groups"].values() for u in units}
    if configured_units != set(boilers):
        raise ValueError("training.groups и units должны содержать один набор котлов")
    return boilers


def detector_deployments(config, selected, boilers, cutoff):
    from lib.artifacts.publication import export_ready
    from lib.training.pipeline import run

    run(config, train_classifiers=False)
    records = pd.read_csv(Path(config["output"]) / "models.csv")
    for unit, experiment in selected.items():
        matches = records.loc[records.status.eq("ready") & records.unit.eq(unit)
                              & pd.to_datetime(records.model_cutoff).eq(cutoff)]
        if experiment is not None:
            matches = matches.loc[matches.experiment.eq(experiment)]
        if len(matches) != 1:
            raise ValueError(f"{unit}: на {cutoff:%Y-%m} найдено {len(matches)} подходящих пакетов "
                             f"регрессора. Проверьте models.csv и имя эксперимента.")
        bundle = Path(matches.iloc[0].history_dir)
        meta = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
        if not export_ready(bundle, meta["checkpoint_fingerprint"]):
            raise ValueError(f"{unit}: пакет регрессора неполный")
        boiler = boilers[unit]
        view = boiler["options"].get("alarm_view") or boiler["options"].get("view", "mean::instant")
        views = {v["name"] for v in meta["views"]}
        if view not in views:
            raise ValueError(f"{unit}: в обновлении отсутствует заданная схема тревоги {view}")
        yield Deployment("regressor", boiler["registry_id"], app_path(boiler["options"]["model_dir"]), bundle)


def classifier_deployments(config, plan, boilers, cutoff, directory, work):
    from lib.preprocessing.catalog import load_sources
    from lib.risk.cache import cached_direct_labels, load_experiment_features, prepare_direct_cache
    from lib.risk.experiments import experiment_families
    from lib.risk.export import classifier_export_ready
    from lib.risk.options import direct_options
    from lib.risk.training import DirectRiskClassifier

    contexts, _ = load_sources(config)
    families = {(f["method"], f["name"]): f
                for f in experiment_families(contexts, config, ("unit", "group"))}
    base = direct_options({**plan.get("classifier_options", {}), "threads": config["threads"]})
    entries, _ = prepare_direct_cache(contexts, config, base, work / "classifier-features")
    for task in plan["classifiers"]:
        family = families[task["scope"], task["name"]]
        variant = task.get("variant", "numeric")
        horizon = int(task.get("horizon_hours", 168))
        units = family["units"]
        recipients = task.get("recipients", units)
        if not recipients or not set(recipients).issubset(units):
            raise ValueError("Получатели должны входить в обучаемую группу")
        assigned = {}
        for unit in recipients:
            heads = boilers[unit]["options"].get("classifier", {}).get("models", [])
            matches = [head for position, head in enumerate(heads, 1) if head.get("enabled", True) and
                       int(head.get("horizon_hours") or 168) == horizon and
                       (head.get("unit") in (None, "", unit)) and
                       task.get("position", position) == position]
            if len(matches) != 1 or (len(units) > 1 and matches[0].get("unit") != unit):
                raise ValueError(f"{unit}: требуется однозначно назначенный классификатор {horizon} ч "
                                 "с указанием unit для группового пакета")
            assigned[unit] = app_path(matches[0]["model_dir"])
        val_days = int(task.get("validation_days", 0))
        if val_days < 0:
            raise ValueError("validation_days: число дней >= 0")
        options = direct_options({
            **base, "horizon_hours": horizon, "deployment_only": val_days == 0,
            "train_end": str(cutoff - pd.Timedelta(days=val_days)),
            "validation_end": str(cutoff), "test_end": str(cutoff),
            "allow_single_class_evaluation": True,
        })
        features, schema, _ = load_experiment_features(
            entries, units, variant, plan.get("max_classifier_mb", 2048),
        )
        meta = pd.concat({
            u: cached_direct_labels(contexts[u], entries[u], config, options)[0] for u in units
        }, names=["unit", "time"]).swaplevel().sort_index(kind="stable").reindex(features.index)
        if val_days:
            from lib.risk.splitting import direct_split

            masks, _, _ = direct_split(meta, options)
            if meta.loc[masks["validation"], "label"].nunique() < 2:
                raise ValueError(f"{family['name']}: в периоде калибровки классификатора нужен фон и аварии")
        folder = directory / "classifiers" / digest([family, variant, horizon])[:20]
        package, *_ = DirectRiskClassifier(options).fit(
            features, meta, schema, folder, contexts={u: contexts[u] for u in units}, cfg=config,
            experiment={**family, "variant": variant, "horizon_hours": horizon, "fold": "monthly"},
        )
        deployment = package["deployment"]
        bundle = Path(deployment["model_dir"])
        if not classifier_export_ready(bundle, deployment["export_fingerprint"]):
            raise ValueError(f"{family['name']}: пакет классификатора неполный")
        for unit, target in assigned.items():
            yield Deployment("classifier", boilers[unit]["registry_id"], target, bundle)


def train_month(store, plan, work, cutoff):
    from lib.config import load

    boilers = selected_boilers(store, plan)
    config = dict(plan["training"])
    for key in ("sensor_file", "sensor_rules"):
        config[key] = str(app_path(config[key]))
    if os.getenv("KHD_REPAIRS_TABLE", "").strip():
        labels = RepairLabels.from_store(store, os.environ["KHD_REPAIRS_STATION"].strip(), cutoff,
                                         float(os.getenv("REPAIRS_SHIFT_H", "5")))
    else:
        labels = RepairLabels(app_path(plan["repairs"]), cutoff,
                              float(plan.get("repairs_shift_hours", os.getenv("REPAIRS_SHIFT_H", "5"))))
    paths = {}
    for unit, boiler in boilers.items():
        path = work / "inputs" / unit / "hourly.parquet"
        logger.info("Месячное обучение %s: снимок телеметрии %s", cutoff.date(), unit)
        write_snapshot(store, boiler, unit, cutoff, path, labels, plan.get("training_start"))
        paths[unit] = str(path)
    config = load(overrides={**config, "data_paths": paths, "output": str(work / "detectors")})
    if pd.Timestamp(config["first_test"]) > cutoff:
        raise ValueError("training.first_test должен быть не позже месяца обновления")
    directory = work / "months" / cutoff.strftime("%Y-%m")
    result = []
    if plan.get("regressors"):
        result.extend(detector_deployments(config, plan["regressors"], boilers, cutoff))
    if plan.get("classifiers"):
        result.extend(classifier_deployments(config, plan, boilers, cutoff, directory, work))
    if not result:
        raise ValueError("Укажите настройки regressors и/или classifiers для обновления")
    return result


def publish_month(root, packages, cutoff, timezone):
    from lib.artifacts.bundles import file_digest
    from lib.artifacts.shared_runtime import convert_package

    if root is None or not root.is_dir():
        raise ValueError("MONTHLY_MODELS_ROOT должен указывать на смонтированную папку моделей")
    index = index_contents(root)
    month = cutoff.strftime("%Y-%m")
    by_key = {}
    for package in packages:
        key = release_key(root, package.assigned, package.kind)
        if key in by_key and by_key[key][0].bundle != package.bundle:
            raise ValueError(f"Два разных результата назначены одному пути модели {key}")
        by_key.setdefault(key, (package, set()))[1].add(package.boiler_id)
    new_index = dict(index)
    staged = []
    for key, (package, boilers) in by_key.items():
        manifest = file_digest(package.bundle / "manifest.json")
        version = digest([key, manifest])[:24]
        destination = root / ".monthly" / month / version
        convert_package(package.bundle, destination, root / "runtimes")
        staged.append((key, destination, sorted(boilers)))

    # All packages and all group recipients are staged before one atomic switch.
    activation = pd.Timestamp.now(tz=timezone).tz_localize(None).ceil("h").isoformat()
    records = []
    for key, destination, boilers in staged:
        folder = destination.relative_to(root).as_posix()
        prior = next((r for r in index.get(key, []) if r["folder"] == folder), None)
        record = dict(folder=folder, active_from=prior["active_from"] if prior else activation,
                      month=month, boilers=boilers)
        new_index[key] = [r for r in index.get(key, []) if r["month"] != month] + [record]
        records.append({"assigned": key, **record})
    write_index(root, new_index)
    return records


def run_once(store, plan_path, work, cutoff):
    key = lock_number("monitoring/monthly_training")
    with store.connection() as conn:
        if not conn.execute("SELECT pg_try_advisory_lock(%s) AS locked", (key,)).fetchone()["locked"]:
            return
        try:
            existing = conn.execute("SELECT 1 FROM monthly_model_updates WHERE month=%s",
                                    (cutoff.date(),)).fetchone()
            conn.commit()
            if existing:
                return
            root = models_root()
            if root is None or not root.is_dir():
                raise ValueError("MONTHLY_MODELS_ROOT должен указывать на смонтированную папку моделей")
            published = [
                {"assigned": assignment, **record}
                for assignment, records in index_contents(root).items()
                for record in records if record["month"] == cutoff.strftime("%Y-%m")
            ]
            if not published:
                plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
                packages = train_month(store, plan, work, cutoff)
                published = publish_month(root, packages, cutoff, store.settings.timezone)
            with conn.transaction():
                for row in published:
                    conn.execute("DELETE FROM hourly_backfill WHERE boiler_id=ANY(%s) AND timestamp>=%s",
                                 (row["boilers"], store.timestamp(row["active_from"])))
                conn.execute("INSERT INTO monthly_model_updates(month,manifest) VALUES (%s,%s)",
                             (cutoff.date(), Jsonb(published)))
            logger.info("Месячное обучение %s: опубликовано пакетов %s", cutoff.date(), len(published))
        finally:
            conn.rollback()
            conn.execute("SELECT pg_advisory_unlock(%s)", (key,))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Проверить и выполнить обновление текущего месяца")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = os.getenv("MONTHLY_TRAIN_CONFIG")
    if not config:
        parser.error("Укажите MONTHLY_TRAIN_CONFIG")
    work = app_path(os.getenv("MONTHLY_TRAIN_WORKDIR", "/app/training-state"))
    day = int(os.getenv("MONTHLY_TRAIN_DAY", "2"))
    hour = int(os.getenv("MONTHLY_TRAIN_HOUR", "2"))
    if not (1 <= day <= 28 and 0 <= hour <= 23):
        parser.error("MONTHLY_TRAIN_DAY: 1–28. MONTHLY_TRAIN_HOUR: 0–23")
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    store = PostgresStore()
    try:
        while not stop.is_set():
            now = pd.Timestamp.now(tz=store.settings.timezone).tz_localize(None)
            cutoff = now.to_period("M").start_time
            if args.once or now >= cutoff + pd.Timedelta(days=day - 1, hours=hour):
                try:
                    run_once(store, app_path(config), work, cutoff)
                except Exception:
                    logger.exception("Месячное обучение %s не завершено", cutoff.date())
                    if args.once:
                        return 1
            if args.once:
                return 0
            stop.wait(3600)
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
