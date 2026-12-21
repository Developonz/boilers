"""ASGI entry point for the predictive-maintenance dashboard."""

import os

from ml_service.dashboard.settings import BASE_DIR, load_local_env

load_local_env(BASE_DIR)

from ml_service.dashboard.application import create_app
from ml_service.dashboard.runtime import DashboardRuntime

runtime = DashboardRuntime.from_environment(BASE_DIR)
app = create_app(runtime)


if __name__ == "__main__":
    import uvicorn

    from ml_service.regression.types import DataUnavailable

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    line = "=" * 62
    print(line)
    print("Предиктивный дашборд — Backend API")
    print(line)
    for boiler in runtime.fleet.boilers:
        service = boiler.service
        print(f"{boiler.tpp['name']} / {boiler.unit['name']}")
        print(f"  Данные: {service.hourly_path}")
        print(f"  Модель: {service.model_root}; вид: {service.view_name}")
        print(f"  История: {service.history_h or 'вся доступная'} ч; окно: {service.window_h} ч")
        try:
            months = sorted(service.months())
            print(f"  Модели месяцев: {len(months)} (без них прошлые месяцы не оцениваются)")
        except DataUnavailable as exc:
            print(f"  Модель недоступна: {exc}")
    print(f"SPA (dist):  {'найден' if (runtime.settings.dist_dir / 'index.html').exists() else 'не собран'}")
    print(f"Дашборд:    http://localhost:{port}")
    print(f"API-доки:   http://localhost:{port}/docs")
    print(line)
    uvicorn.run(app, host=host, port=port, log_level="info")
