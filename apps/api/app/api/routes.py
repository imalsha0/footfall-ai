"""Versioned FastAPI routes for video upload, processing and retrieval."""

from __future__ import annotations

import platform
import shutil
import uuid
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from app.schemas.api import CreateJobRequest, JobAcceptedResponse, JobStatusResponse, ResultResponse, UploadLimitsResponse, UploadResponse
from app.services.errors import APIError
from app.services.job_manager import JobManager
from app.services.settings import AppSettings
from app.services.video_validation import VideoValidationError, validate_mp4
from app.vision.video_processor import BoundaryConfig


def create_router(manager: JobManager, settings: AppSettings) -> APIRouter:
    router = APIRouter(prefix="/api/v1")

    @router.get("/config", response_model=UploadLimitsResponse)
    def get_config() -> UploadLimitsResponse:
        return UploadLimitsResponse(
            max_upload_bytes=settings.max_upload_bytes,
            max_request_bytes=settings.max_request_bytes,
            max_duration_seconds=settings.max_duration_seconds,
            max_width=settings.max_width,
            max_height=settings.max_height,
        )

    @router.post(
        "/videos",
        response_model=UploadResponse,
        status_code=201,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["file"],
                            "properties": {"file": {"type": "string", "format": "binary"}},
                        }
                    }
                },
            }
        },
    )
    async def upload_video(request: Request) -> UploadResponse:
        content_type = request.headers.get("content-type", "")
        if not content_type.lower().startswith("multipart/form-data"):
            raise APIError(415, "UNSUPPORTED_MEDIA", "Upload must use multipart/form-data with an MP4 file.")
        body = await request.body()
        filename, media_type, content = await run_in_threadpool(_parse_upload_part, content_type, body)
        if not filename.lower().endswith(".mp4"):
            raise APIError(415, "UNSUPPORTED_MEDIA", "Only MP4 uploads are accepted.")
        if media_type not in {"video/mp4", "application/octet-stream"}:
            raise APIError(415, "UNSUPPORTED_MEDIA", "Uploaded file must be an MP4 video.")
        if len(content) > settings.max_upload_bytes:
            limit_mb = settings.max_upload_bytes / 1_000_000
            raise APIError(413, "FILE_TOO_LARGE", f"Video exceeds the {limit_mb:g} MB upload limit.")

        video_id = uuid.uuid4().hex
        try:
            metadata = await run_in_threadpool(_persist_and_validate, manager, settings, video_id, content)
        except VideoValidationError as exc:
            raise APIError(exc.status_code, exc.code, str(exc)) from exc
        return UploadResponse(
            video_id=video_id,
            width=metadata.width,
            height=metadata.height,
            duration_ms=metadata.duration_ms,
            size_bytes=len(content),
            preview_url=f"/api/v1/videos/{video_id}/preview",
        )

    @router.get("/videos/{video_id}/preview")
    def get_preview(video_id: str) -> FileResponse:
        video = manager.get_video(video_id)
        if not video.preview_path.is_file():
            raise APIError(404, "VIDEO_NOT_FOUND", "Video preview was not found or has expired.")
        return FileResponse(video.preview_path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @router.post("/jobs", response_model=JobAcceptedResponse, status_code=202)
    def create_job(payload: CreateJobRequest) -> JobAcceptedResponse:
        boundary = BoundaryConfig(
            start=(payload.boundary.a.x, payload.boundary.a.y),
            end=(payload.boundary.b.x, payload.boundary.b.y),
            deadband_fraction_of_height=0,
            positive_to_negative_is_in=payload.boundary.entry_direction == "positive_to_negative",
            deadband_px=payload.boundary.buffer_px,
        )
        job = manager.submit(payload.video_id, boundary)
        return JobAcceptedResponse(job_id=job.job_id, status="queued")

    @router.get("/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job_status(job_id: str) -> JobStatusResponse:
        return JobStatusResponse(**manager.status(job_id))

    @router.get("/jobs/{job_id}/result", response_model=ResultResponse)
    def get_job_result(job_id: str) -> ResultResponse:
        job = manager.get_job(job_id)
        if job.status == "failed":
            raise APIError(409, "JOB_FAILED", "Video processing failed.")
        if job.status != "completed" or job.summary is None:
            raise APIError(409, "JOB_NOT_COMPLETE", "Processing result is available after the job completes.")
        summary = job.summary
        events = sorted(summary.events, key=lambda event: (event.timestamp_seconds, event.frame_index, event.track_id, event.direction.value))
        return ResultResponse(
            video_url=f"/api/v1/jobs/{job_id}/video",
            duration_ms=round(summary.frame_count / summary.fps * 1000),
            processing_ms=job.processing_ms or 0,
            environment={
                "device": "cpu",
                "model": Path(summary.weights).name,
                "runtime": f"Python {platform.python_version()}",
                "host": platform.platform(),
            },
            events=[
                {
                    "time_ms": round(event.timestamp_seconds * 1000),
                    "frame_index": event.frame_index,
                    "track_id": event.track_id,
                    "direction": event.direction.value.upper(),
                }
                for event in events
            ],
            totals={"in": summary.in_count, "out": summary.out_count},
            frame_count=summary.frame_count,
            fps=summary.fps,
            width=summary.width,
            height=summary.height,
            person_detections=summary.person_detections,
            unique_track_ids=list(summary.unique_track_ids),
        )

    @router.get("/jobs/{job_id}/video")
    def get_job_video(job_id: str) -> FileResponse:
        job = manager.get_job(job_id)
        if job.status != "completed":
            raise APIError(409, "JOB_NOT_COMPLETE", "Annotated video is available after the job completes.")
        path = job.directory / "annotated.mp4"
        if not path.is_file():
            raise APIError(404, "RESULT_NOT_FOUND", "Annotated video was not found or has expired.")
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "no-store"})

    return router


def _persist_and_validate(manager: JobManager, settings: AppSettings, video_id: str, content: bytes):
    directory = manager.video_root / video_id
    directory.mkdir(parents=False, exist_ok=False)
    source_path = directory / "source.mp4"
    preview_path = directory / "preview.jpg"
    try:
        with source_path.open("xb") as output:
            output.write(content)
        if settings.ffprobe_path is None:
            raise VideoValidationError("VIDEO_VALIDATOR_UNAVAILABLE", "Video validation service is unavailable.", 503)
        metadata = validate_mp4(
            source_path,
            preview_path,
            ffprobe=settings.ffprobe_path,
            max_duration_seconds=settings.max_duration_seconds,
            max_frame_count=settings.max_frame_count,
            max_width=settings.max_width,
            max_height=settings.max_height,
        )
        manager.register_video(
            video_id,
            directory,
            source_path,
            preview_path,
            metadata.width,
            metadata.height,
            metadata.duration_ms,
            len(content),
        )
        return metadata
    except Exception:
        _remove_directory(directory)
        raise


def _parse_upload_part(content_type: str, body: bytes) -> tuple[str, str, bytes]:
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii", errors="ignore")
    try:
        message = BytesParser(policy=policy.default).parsebytes(header + body)
    except Exception as exc:
        raise APIError(400, "INVALID_MULTIPART", "Multipart upload could not be parsed.") from exc
    if not message.is_multipart():
        raise APIError(400, "INVALID_MULTIPART", "Multipart upload has no file part.")
    parts = list(message.iter_parts())
    if len(parts) != 1:
        raise APIError(400, "INVALID_MULTIPART", "Upload must contain exactly one file part named file.")
    part = parts[0]
    if part.get_content_disposition() != "form-data" or part.get_param("name", header="content-disposition") != "file":
        raise APIError(400, "INVALID_MULTIPART", "Multipart file field must be named file.")
    filename = part.get_filename()
    content = part.get_payload(decode=True)
    if not filename or not isinstance(content, bytes):
        raise APIError(400, "INVALID_MULTIPART", "Multipart file part is empty or malformed.")
    return filename, part.get_content_type().lower(), content


def _remove_directory(path: Path) -> None:
    # The caller constructs this path under JobManager.video_root from a fresh opaque ID.
    shutil.rmtree(path, ignore_errors=True)
