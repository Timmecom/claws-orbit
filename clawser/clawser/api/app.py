from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from clawser.clawser.config import WEB_ROOT, ensure_dirs
from . import routes_board, routes_derived, routes_metrics_admin, routes_model, routes_replays, routes_summary, routes_trends


def create_app() -> FastAPI:
    ensure_dirs()
    app = FastAPI(title="Clawser", version="0.1.0")
    app.include_router(routes_replays.router)
    app.include_router(routes_board.router)
    app.include_router(routes_trends.router)
    app.include_router(routes_metrics_admin.router)
    app.include_router(routes_derived.router)
    app.include_router(routes_model.router)
    app.include_router(routes_summary.router)
    app.mount("/", StaticFiles(directory=WEB_ROOT, html=True), name="web")
    return app
