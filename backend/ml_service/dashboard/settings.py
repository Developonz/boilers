"""Environment configuration and the legacy single-boiler catalog."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from ml_service.regression.telemetry import resolve_hourly_path
from shared.telemetry.period import dashboard_start

BASE_DIR = Path(__file__).resolve().parents[3]
TIME_COLUMN = "TimeValue"


def configured_data_source():
    return os.getenv("DATA_SOURCE", "hourly").strip().lower()


def load_local_env(base_dir):
    """Process environment takes precedence over the deployment file."""
    env_file = base_dir / "backend" / ".env"
    if env_file.exists():
        from dotenv import load_dotenv

        load_dotenv(env_file, override=False, encoding="utf-8-sig")


@dataclass(frozen=True)
class DashboardSettings:
    base_dir: Path
    mapping_path: Path
    database_catalog: bool
    fleet_config: str
    hourly_path: str
    model_dir: str
    model_months_dir: str
    unit_name: str
    unit_tpp_id: str
    service_defaults: dict
    timezone: str
    repair_file: str
    repair_shift: float
    repair_max_age: float
    bulk_history: bool
    bulk_workers: int
    recompute: bool = False

    @property
    def dist_dir(self):
        return self.base_dir / "frontend" / "dist"

    @classmethod
    def from_environment(cls, base_dir, store):
        dashboard_start()
        recompute = os.getenv("ML_RECOMPUTE", "false").strip().lower()
        if recompute not in {"true", "false", "1", "0"}:
            raise ValueError("ML_RECOMPUTE должен быть true или false")
        database_catalog = store.enabled and store.settings.catalog_required
        history = os.getenv("MODEL_HISTORY_DAYS", "11").strip()
        service_defaults = dict(
            view=os.getenv("MODEL_VIEW", "Аналоги+: несколько датчиков").strip(),
            history_days=None if history.lower() in ("all", "none", "null") else int(history),
            window_hours=int(os.getenv("WINDOW_HOURS", "24")),
            health_good=float(os.getenv("HEALTH_RATIO_GOOD", "0.5")),
            health_zero=float(os.getenv("HEALTH_RATIO_ZERO", "3.0")),
            levels=tuple(
                float(os.getenv(f"LEVEL_{key}", default)) for key, default in zip("VBA", ("1", "2", "3"))
            ),
        )
        return cls(
            base_dir=base_dir,
            recompute=recompute in {"true", "1"},
            mapping_path=base_dir / "data" / "Связи_элементов_OPC_mapping.csv",
            database_catalog=database_catalog,
            fleet_config=os.getenv("FLEET_CONFIG", "").strip(),
            hourly_path=os.getenv("HOURLY_PATH", "").strip(),
            model_dir=os.getenv("MODEL_DIR", "models").strip() or "models",
            model_months_dir=os.getenv("MODEL_MONTHS_DIR", "").strip(),
            unit_name=os.getenv("UNIT_NAME", "КА-2").strip(),
            unit_tpp_id=os.getenv("UNIT_TPP_ID", "").strip(),
            service_defaults=service_defaults,
            timezone=os.getenv("DASHBOARD_TIMEZONE", "Asia/Irkutsk"),
            repair_file=os.getenv("REPAIRS_FILE", "").strip(),
            repair_shift=float(os.getenv("REPAIRS_SHIFT_H", "5")),
            repair_max_age=float(os.getenv("REPAIRS_MAX_AGE_HOURS", "24")),
            bulk_history=database_catalog
            and os.getenv("POSTGRES_BULK_HISTORY", "true").strip().lower() not in ("0", "false"),
            bulk_workers=int(os.getenv("POSTGRES_BULK_WORKERS", "1")),
        )


def legacy_catalog(settings) -> Dict[str, Dict[str, str]]:
    """Станция и агрегат из data/tpp_ka_config.json: агрегат UNIT_NAME, станция UNIT_TPP_ID
    (по умолчанию — первая, где такой агрегат есть)."""
    catalog_path = settings.base_dir / "data" / "tpp_ka_config.json"
    tpp = {"id": "tpp-1", "name": "ТЭЦ"}
    unit = {
        "id": settings.unit_name.lower(),
        "name": settings.unit_name,
        "description": f"Котлоагрегат {settings.unit_name}",
    }
    if catalog_path.exists():
        config = json.loads(catalog_path.read_text(encoding="utf-8"))
        for station in config.get("tpps", []):
            if settings.unit_tpp_id and station.get("id") != settings.unit_tpp_id:
                continue
            ka = next((k for k in station.get("kas", []) if k.get("name") == settings.unit_name), None)
            if ka or settings.unit_tpp_id:
                tpp = {"id": str(station["id"]), "name": str(station.get("name", station["id"]))}
                if ka:
                    unit = {
                        "id": str(ka["id"]),
                        "name": str(ka["name"]),
                        "description": str(ka.get("description", "") or ""),
                    }
                break
    return {"tpp": tpp, "unit": unit}


def legacy_fleet_defaults(settings):
    single = legacy_catalog(settings)
    return dict(
        tpp_id=single["tpp"]["id"],
        tpp_name=single["tpp"]["name"],
        ka_id=single["unit"]["id"],
        name=single["unit"]["name"],
        description=single["unit"]["description"],
        data_path=str(resolve_hourly_path(settings.base_dir, settings.hourly_path)),
        model_dir=settings.model_dir,
        classifier=(
            dict(
                model_dir=os.getenv("CLASSIFIER_MODEL_DIR"),
                unit=os.getenv("CLASSIFIER_UNIT") or None,
                threshold_rule=os.getenv("CLASSIFIER_THRESHOLD_RULE", "alarm_budget_recall"),
                threshold=os.getenv("CLASSIFIER_THRESHOLD") or None,
            )
            if os.getenv("CLASSIFIER_MODEL_DIR")
            else None
        ),
        history_dir=settings.model_months_dir,
        model_unit=os.getenv("MODEL_UNIT", "").strip(),
    )
