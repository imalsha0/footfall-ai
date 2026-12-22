"""Footfall API application factory and stable error responses."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import create_router
from app.api.upload_limit import UploadLimitMiddleware
from app.services.errors import APIError
from app.services.job_manager import JobManager
from app.services.settings import AppSettings
from app.vision.video_processor import VideoProcessor


def create_app(
    settings: AppSettings | None = None,
    processor_factory: Callable[[], Any] | None = None,
) -> FastAPI:
    resolved = settings or AppSettings()
    factory = processor_factory or (
        lambda: VideoProcessor(
            resolved.model_weights,
            ffmpeg=resolved.ffmpeg_path,
            timeout_seconds=resolved.encoding_timeout_seconds,
        )
    )
    manager = JobManager(
        resolved.data_dir,
        factory,
        max_concurrent_jobs=resolved.max_concurrent_jobs,
        ttl_seconds=resolved.ttl_seconds,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        manager.close()

    app = FastAPI(
        title="Footfall AI API",
        version="1.0.0",
        description="Local MP4 validation, CPU person tracking, and footfall crossing analysis.",
        lifespan=lifespan,
    )
    app.state.settings = resolved
    app.state.job_manager = manager
    app.add_middleware(UploadLimitMiddleware, max_body_bytes=resolved.max_request_bytes)
    app.include_router(create_router(manager, resolved))

    @app.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.exception_handler(APIError)
    async def api_error_handler(_: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(_: Request, __: Exception) -> JSONResponse:
        return JSONResponse(status_code=422, content={"error": {"code": "INVALID_CONFIGURATION", "message": "Request fields failed validation."}})

    @app.exception_handler(Exception)
    async def unexpected_error_handler(_: Request, __: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"error": {"code": "INTERNAL_ERROR", "message": "Request could not be completed."}})

    # Serve the built frontend from the same origin in production containers.
    web_dist = Path(__file__).resolve().parents[2] / "web" / "dist"
    if web_dist.is_dir():
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="web")

    # A production container can serve the built Vite app from the same origin
    # as the API. During local development Vite serves the frontend instead.
    web_dist = Path(__file__).resolve().parents[2] / "web" / "dist"
    if web_dist.is_dir():
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="web")

    return app


app = create_app()
