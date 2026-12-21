"""In-memory, bounded asynchronous job manager with TTL cleanup."""

from __future__ import annotations

import shutil
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from app.services.errors import APIError
from app.vision.video_processor import BoundaryConfig, ProcessingSummary


@dataclass(frozen=True, slots=True)
class VideoRecord:
    video_id: str
    directory: Path
    source_path: Path
    preview_path: Path
    width: int
    height: int
    duration_ms: int
    size_bytes: int
    created_at: float


@dataclass(slots=True)
class JobRecord:
    job_id: str
    video_id: str
    directory: Path
    boundary: BoundaryConfig
    created_at: float
    finished_at: float | None = None
    status: str = "queued"
    progress: float | None = 0.0
    stage: str = "queued"
    error: dict[str, str] | None = None
    summary: ProcessingSummary | Any | None = None
    processing_ms: int | None = None
    future: Future[Any] | None = None


class JobManager:
    def __init__(
        self,
        data_root: Path,
        processor_factory: Callable[[], Any],
        *,
        max_concurrent_jobs: int = 1,
        ttl_seconds: int = 3600,
    ) -> None:
        if max_concurrent_jobs < 1 or ttl_seconds < 1:
            raise ValueError("job concurrency and TTL must be positive")
        self.data_root = data_root.resolve()
        self.video_root = self.data_root / "videos"
        self.job_root = self.data_root / "jobs"
        self.video_root.mkdir(parents=True, exist_ok=True)
        self.job_root.mkdir(parents=True, exist_ok=True)
        self.processor_factory = processor_factory
        self.max_concurrent_jobs = max_concurrent_jobs
        self.ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._videos: dict[str, VideoRecord] = {}
        self._jobs: dict[str, JobRecord] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_concurrent_jobs, thread_name_prefix="footfall-job")
        self._closed = False

    def register_video(
        self,
        video_id: str,
        directory: Path,
        source_path: Path,
        preview_path: Path,
        width: int,
        height: int,
        duration_ms: int,
        size_bytes: int,
    ) -> VideoRecord:
        record = VideoRecord(video_id, directory, source_path, preview_path, width, height, duration_ms, size_bytes, time.time())
        with self._lock:
            self._videos[video_id] = record
        return record

    def get_video(self, video_id: str) -> VideoRecord:
        self.cleanup_expired()
        with self._lock:
            record = self._videos.get(video_id)
        if record is None:
            raise APIError(404, "VIDEO_NOT_FOUND", "Video upload was not found or has expired.")
        return record

    def submit(self, video_id: str, boundary: BoundaryConfig) -> JobRecord:
        self.cleanup_expired()
        with self._lock:
            video = self._videos.get(video_id)
            if video is None:
                raise APIError(404, "VIDEO_NOT_FOUND", "Video upload was not found or has expired.")
            if self._closed:
                raise APIError(503, "SERVICE_UNAVAILABLE", "Processing service is shutting down.")
            active = sum(job.status in {"queued", "processing", "encoding"} for job in self._jobs.values())
            if active >= self.max_concurrent_jobs:
                raise APIError(503, "CAPACITY_REACHED", "A video is already being processed. Try again after it finishes.")
            job_id = uuid.uuid4().hex
            directory = self.job_root / job_id
            directory.mkdir(parents=False, exist_ok=False)
            job = JobRecord(job_id, video_id, directory, boundary, time.time())
            self._jobs[job_id] = job
            job.future = self._executor.submit(self._run, job_id, video)
            return job

    def get_job(self, job_id: str) -> JobRecord:
        self.cleanup_expired()
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise APIError(404, "JOB_NOT_FOUND", "Processing job was not found or has expired.")
        return job

    def status(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        with self._lock:
            return {
                "job_id": job.job_id,
                "status": job.status,
                "progress": job.progress,
                "stage": job.stage,
                "error": dict(job.error) if job.error else None,
            }

    def wait_for_test(self, job_id: str, timeout: float = 30) -> None:
        job = self.get_job(job_id)
        if job.future is not None:
            job.future.result(timeout=timeout)

    def cleanup_expired(self, now: float | None = None) -> None:
        current = time.time() if now is None else now
        expired_dirs: list[Path] = []
        with self._lock:
            active_video_ids = {job.video_id for job in self._jobs.values() if job.status in {"queued", "processing", "encoding"}}
            expired_jobs = [
                job_id for job_id, job in self._jobs.items()
                if job.status not in {"queued", "processing", "encoding"}
                and current - (job.finished_at if job.finished_at is not None else job.created_at) > self.ttl_seconds
            ]
            for job_id in expired_jobs:
                expired_dirs.append(self._jobs.pop(job_id).directory)
            expired_videos = [
                video_id for video_id, video in self._videos.items()
                if video_id not in active_video_ids and current - video.created_at > self.ttl_seconds
            ]
            for video_id in expired_videos:
                expired_dirs.append(self._videos.pop(video_id).directory)
        for directory in expired_dirs:
            shutil.rmtree(directory, ignore_errors=True)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _run(self, job_id: str, video: VideoRecord) -> None:
        started = time.perf_counter()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = "processing"
            job.stage = "processing"
            job.progress = 0.0
        try:
            processor = self.processor_factory()
            summary = processor.process(
                video.source_path,
                job.directory / "annotated.mp4",
                job.boundary,
                job.directory / "events.json",
                progress_callback=lambda stage, progress: self._update_progress(job_id, stage, progress),
            )
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None:
                    return
                job.summary = summary
                job.processing_ms = round((time.perf_counter() - started) * 1000)
                job.status = "completed"
                job.progress = 1.0
                job.stage = "completed"
                job.finished_at = time.time()
        except Exception:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None:
                    return
                job.processing_ms = round((time.perf_counter() - started) * 1000)
                job.status = "failed"
                job.progress = None
                job.stage = "failed"
                job.error = {"code": "PROCESSING_FAILED", "message": "Video processing failed. Check the input and try another upload."}
                job.finished_at = time.time()

    def _update_progress(self, job_id: str, stage: str, progress: float | None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status in {"completed", "failed"}:
                return
            job.stage = stage
            job.status = "encoding" if stage == "encoding" else "processing"
            job.progress = min(1.0, max(0.0, progress)) if progress is not None else None
