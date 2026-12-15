"""FastAPI application factory. In production it also serves the built React app."""

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from ai.copilot import Copilot
from app.config import Settings, get_settings
from app.persistence import persist_twin_summaries
from app.routers import analysis, copilot, history, meta, twin
from app.twin_manager import TwinManager
from db.database import Database

logger = logging.getLogger(__name__)
CLEANUP_PERIOD_S = 60.0


async def _cleanup_loop(app: FastAPI) -> None:
    while True:
        await asyncio.sleep(CLEANUP_PERIOD_S)
        await persist_twin_summaries(app.state.db, app.state.twins.evict_idle())


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.db = Database(settings.database_url)
        await app.state.db.create_schema()
        app.state.twins = TwinManager(settings)
        app.state.copilot = Copilot(settings)
        logger.info("copilot: %s", app.state.copilot.info())
        warm_up = asyncio.create_task(asyncio.to_thread(app.state.twins.warm_up))
        cleanup = asyncio.create_task(_cleanup_loop(app))
        try:
            yield
        finally:
            cleanup.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await cleanup
            await warm_up
            await app.state.db.dispose()

    app = FastAPI(
        title=settings.app_name,
        version=meta.VERSION,
        description="Data-center liquid cooling & heat-recovery digital twin: RK45 physics, PID vs MPC, copilot.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    for router in (meta.router, twin.router, analysis.router, copilot.router, history.router):
        app.include_router(router)

    if settings.static_dir and Path(settings.static_dir).is_dir():
        app.mount("/", StaticFiles(directory=settings.static_dir, html=True), name="frontend")
        logger.info("serving frontend from %s", settings.static_dir)
    return app


app = create_app()
