"""Container boundary for the existing regression, risk and history runtime."""

import asyncio
import hmac
import logging
import os
import sys
from contextlib import asynccontextmanager, suppress

from fastapi import Header, HTTPException

from shared.auth import require_authentication
from ml_service.dashboard.application import create_app
from ml_service.dashboard.runtime import DashboardRuntime
from ml_service.dashboard.settings import BASE_DIR

runtime = DashboardRuntime.from_environment(BASE_DIR)
logger = logging.getLogger("uvicorn.error")


async def supervise_training():
    while True:
        trainer = await asyncio.create_subprocess_exec(sys.executable, "-m", "ml_service.jobs.monthly_training")
        try:
            code = await trainer.wait()
        except asyncio.CancelledError:
            with suppress(ProcessLookupError):
                trainer.terminate()
            try:
                await asyncio.wait_for(trainer.wait(), 10)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    trainer.kill()
                await trainer.wait()
            raise
        logger.warning("Процесс месячного обучения завершился с кодом %s; перезапуск через минуту", code)
        await asyncio.sleep(60)


@asynccontextmanager
async def lifespan(app):
    async with runtime.inference_lifespan():
        trainer = None
        if os.getenv("MONTHLY_TRAIN_CONFIG"):
            trainer = asyncio.create_task(supervise_training())
        try:
            yield
        finally:
            if trainer is not None:
                trainer.cancel()
                with suppress(asyncio.CancelledError):
                    await trainer


async def require_backend(x_ml_token: str = Header(default="")):
    expected = os.environ["ML_INTERNAL_TOKEN"].encode()
    if not expected or not hmac.compare_digest(x_ml_token.encode(), expected):
        raise HTTPException(403, "Internal ML service")


app = create_app(runtime, serve_web=False, manage_api=False, lifespan=lifespan)
app.dependency_overrides[require_authentication] = require_backend
