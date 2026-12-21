"""Serve the compiled application and client-side navigation."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import FileResponse


def spa_router(dist_dir, version):
    router = APIRouter()

    @router.get("/", include_in_schema=False)
    async def serve_index():
        """Отдаёт собранный SPA либо справочную информацию об API."""
        index_file = dist_dir / "index.html"
        if index_file.exists():
            return FileResponse(index_file, headers={"Cache-Control": "no-cache, max-age=0, must-revalidate"})
        return {
            "name": "Предиктивный дашборд API",
            "version": version,
            "status": "running",
            "docs": "/docs",
            "hint": "Сборка фронтенда не найдена. Выполните: cd predictive_maintenance_dashboard && npm run build",
        }

    @router.get("/{path:path}", include_in_schema=False)
    async def serve_spa(path: str):
        """SPA fallback — отдаёт index.html для всех фронтенд-роутов (/login, /dashboard и т.д.)."""
        # Исключаем API-роуты и статику — они обрабатываются раньше
        if path.startswith("api/") or path.startswith("docs") or path.startswith("auth/"):
            # API и docs — вернуть 404 вместо index.html
            from fastapi.responses import PlainTextResponse

            return PlainTextResponse("Not Found", status_code=404)
        index_file = dist_dir / "index.html"
        if index_file.exists():
            return FileResponse(index_file, headers={"Cache-Control": "no-cache, max-age=0, must-revalidate"})
        return PlainTextResponse("Not Found", status_code=404)

    return router
