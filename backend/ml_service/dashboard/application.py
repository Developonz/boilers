"""Mount monitoring, authentication, downloads and the SPA."""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from shared.auth import require_authentication
from shared.auth.security import require_export_authentication
from ml_service.jobs.queue import CalculationBusy, SelectionSuperseded

from .routes import monitoring_router
from .web import spa_router


def create_app(runtime, *, serve_web=True, manage_api=True, lifespan=None):
    app = FastAPI(
        lifespan=lifespan or runtime.dashboard_lifespan,
        title="Предиктивный дашборд API",
        version="4.0.0",
        description="Мониторинг котлоагрегата: часовые данные и модель аномалий",
    )

    @app.exception_handler(CalculationBusy)
    async def calculation_busy(request: Request, exc: CalculationBusy):
        return JSONResponse(status_code=429, content={"detail": str(exc)}, headers={"Retry-After": "3"})

    @app.exception_handler(SelectionSuperseded)
    async def selection_superseded(request: Request, exc: SelectionSuperseded):
        return JSONResponse(status_code=410, content={"detail": str(exc)}, headers={"Cache-Control": "no-store"})

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if serve_web:
        from api.auth_routes import router as auth_router
        app.include_router(auth_router)
    if manage_api:
        from api.review_routes import review_router
        from api.export_routes import export_router
        app.include_router(review_router(runtime.presenter.store, runtime.fleet, require_authentication))
        app.include_router(export_router(runtime.presenter.store, require_export_authentication))
    app.include_router(monitoring_router(runtime))
    if serve_web:
        dist_dir = runtime.settings.dist_dir
        if (dist_dir / "assets").exists():
            app.mount("/assets", StaticFiles(directory=dist_dir / "assets"), name="assets")
        app.include_router(spa_router(dist_dir, app.version))
    return app
