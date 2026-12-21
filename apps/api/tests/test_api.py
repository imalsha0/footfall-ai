"""Mocked REST API tests; inference itself is covered by Phase 03 smoke verification."""

from __future__ import annotations

from pathlib import Path
import os
import shutil
import threading
import time
import uuid
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas.api import BoundarySchema
from app.services.settings import AppSettings
from app.vision.counter import CrossingEvent, Direction, Side


def test_boundary_schema_uses_only_counting_line_settings() -> None:
    payload = {
        "a": {"x": 0.1, "y": 0.5},
        "b": {"x": 0.9, "y": 0.5},
        "entry_direction": "negative_to_positive",
    }
    assert BoundarySchema(**payload).buffer_px == 6


class FakeProcessor:
    def __init__(self, entered: threading.Event | None = None, release: threading.Event | None = None, *, fail: bool = False) -> None:
        self.entered = entered
        self.release = release
        self.fail = fail

    def process(self, source, output, boundary, events_json, progress_callback=None):
        self.received_boundary = boundary
        if self.entered:
            self.entered.set()
        if progress_callback:
            progress_callback("processing", 0.5)
            progress_callback("encoding", None)
        if self.release and not self.release.wait(10):
            raise RuntimeError("test processor timed out")
        if self.fail:
            raise RuntimeError("private file path must not reach response")
        shutil.copyfile(source, output)
        event = CrossingEvent(3, Direction.IN, 1, 0.2, Side.NEGATIVE, Side.POSITIVE)
        return SimpleNamespace(
            frame_count=3,
            fps=5.0,
            width=32,
            height=24,
            person_detections=3,
            unique_track_ids=(3,),
            in_count=1,
            out_count=0,
            events=(event,),
            total_seconds=0.05,
            weights="yolo11n.pt",
        )


@pytest.fixture
def work_dir() -> Path:
    path = Path(__file__).with_name(".test-work") / uuid.uuid4().hex
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def ffmpeg_tools() -> tuple[Path, Path]:
    value = os.environ.get("FFMPEG_PATH") or shutil.which("ffmpeg")
    if not value:
        pytest.skip("Set FFMPEG_PATH or add FFmpeg to PATH")
    ffmpeg = Path(value)
    ffprobe = ffmpeg.with_name("ffprobe.exe" if ffmpeg.suffix.lower() == ".exe" else "ffprobe")
    if not ffmpeg.is_file() or not ffprobe.is_file():
        pytest.skip("FFmpeg and ffprobe executables are required")
    return ffmpeg, ffprobe


def settings(work_dir: Path, *, max_upload_bytes: int = 50_000_000, max_request_bytes: int = 50_131_072, max_duration_seconds: float = 180, max_width: int = 1280, max_height: int = 720, max_frame_count: int = 10_800, ttl_seconds: int = 3600) -> AppSettings:
    ffmpeg, ffprobe = ffmpeg_tools()
    return AppSettings(
        data_dir=work_dir / "data",
        model_weights=Path("yolo11n.pt"),
        ffmpeg_path=ffmpeg,
        ffprobe_path=ffprobe,
        max_upload_bytes=max_upload_bytes,
        max_request_bytes=max_request_bytes,
        max_duration_seconds=max_duration_seconds,
        max_width=max_width,
        max_height=max_height,
        max_frame_count=max_frame_count,
        max_concurrent_jobs=1,
        ttl_seconds=ttl_seconds,
    )


def make_video(path: Path, *, frames: int = 3, fps: float = 5, size: tuple[int, int] = (32, 24)) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 fixture writer unavailable")
    try:
        for index in range(frames):
            image = np.full((size[1], size[0], 3), (index * 17) % 256, dtype=np.uint8)
            writer.write(image)
    finally:
        writer.release()
    return path


def upload(client: TestClient, video_path: Path, filename: str = "clip.mp4"):
    return client.post(
        "/api/v1/videos",
        files={"file": (filename, video_path.read_bytes(), "video/mp4")},
    )


def test_health_upload_metadata_preview_and_interactive_docs(work_dir: Path) -> None:
    source = make_video(work_dir / "source.mp4")
    app = create_app(settings(work_dir), processor_factory=FakeProcessor)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = upload(client, source)
        assert response.status_code == 201
        payload = response.json()
        assert payload["width"] == 32 and payload["height"] == 24
        assert payload["duration_ms"] == 600
        assert payload["size_bytes"] == source.stat().st_size
        preview = client.get(payload["preview_url"])
        assert preview.status_code == 200
        assert preview.headers["content-type"].startswith("image/jpeg")
        assert cv2.imdecode(np.frombuffer(preview.content, dtype=np.uint8), cv2.IMREAD_COLOR) is not None
        assert client.get("/docs").status_code == 200
        upload_schema = client.get("/openapi.json").json()["paths"]["/api/v1/videos"]["post"]
        assert upload_schema["requestBody"]["content"]["multipart/form-data"]


def test_default_upload_limits_allow_50mb_with_multipart_overhead(work_dir: Path) -> None:
    configured = settings(work_dir)
    assert configured.max_upload_bytes == 50_000_000
    assert configured.max_request_bytes == 50_131_072
    assert configured.max_request_bytes > configured.max_upload_bytes
    assert configured.max_duration_seconds == 180
    assert configured.max_frame_count == 10_800
    assert configured.encoding_timeout_seconds >= 1800
    app = create_app(configured, processor_factory=FakeProcessor)
    with TestClient(app) as client:
        assert client.get("/api/v1/config").json() == {
            "max_upload_bytes": 50_000_000,
            "max_request_bytes": 50_131_072,
            "max_duration_seconds": 180,
            "max_width": 1280,
            "max_height": 720,
        }


def test_accepts_exactly_50mb_and_rejects_one_byte_over(work_dir: Path) -> None:
    valid = make_video(work_dir / "small-valid.mp4")
    original = valid.read_bytes()
    exact = work_dir / "exactly-50mb.mp4"
    exact.write_bytes(original + bytes(50_000_000 - len(original)))
    oversized = work_dir / "over-50mb.mp4"
    oversized.write_bytes(original + bytes(50_000_001 - len(original)))
    app = create_app(settings(work_dir), processor_factory=FakeProcessor)
    with TestClient(app) as client:
        accepted = upload(client, exact)
        assert accepted.status_code == 201, accepted.text
        assert accepted.json()["size_bytes"] == 50_000_000
        rejected = upload(client, oversized)
        assert rejected.status_code == 413
        assert rejected.json()["error"]["code"] == "FILE_TOO_LARGE"


def test_duration_frame_and_encoding_limits_are_configurable(work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FOOTFALL_MAX_DURATION_SECONDS", "120")
    monkeypatch.setenv("FOOTFALL_MAX_FRAME_COUNT", "7200")
    monkeypatch.setenv("FOOTFALL_ENCODING_TIMEOUT_SECONDS", "2400")
    monkeypatch.setenv("FOOTFALL_MAX_UPLOAD_BYTES", "30000000")
    monkeypatch.setenv("FOOTFALL_MAX_WIDTH", "1920")
    monkeypatch.setenv("FOOTFALL_MAX_HEIGHT", "1080")
    configured = AppSettings(data_dir=work_dir / "config-data", model_weights=work_dir / "weights.pt")
    assert configured.max_duration_seconds == 120
    assert configured.max_frame_count == 7200
    assert configured.encoding_timeout_seconds == 2400
    assert configured.max_upload_bytes == 30_000_000
    assert configured.max_request_bytes == 30_131_072
    assert configured.max_width == 1920 and configured.max_height == 1080


def test_rejects_wrong_type_corrupt_video_duration_and_large_upload(work_dir: Path) -> None:
    valid = make_video(work_dir / "valid.mp4")
    corrupt = work_dir / "corrupt.mp4"
    corrupt.write_bytes(b"not a video")
    long_video = make_video(work_dir / "long.mp4", frames=181, fps=1)
    app = create_app(settings(work_dir), processor_factory=FakeProcessor)
    with TestClient(app) as client:
        wrong_extension = upload(client, valid, "clip.avi")
        assert wrong_extension.status_code == 415
        assert wrong_extension.json()["error"]["code"] == "UNSUPPORTED_MEDIA"
        bad_file = upload(client, corrupt)
        assert bad_file.status_code == 400
        assert bad_file.json()["error"]["code"] == "INVALID_VIDEO"
        too_long = upload(client, long_video)
        assert too_long.status_code == 400
        assert too_long.json()["error"]["code"] == "VIDEO_DURATION_EXCEEDED"

    limited = create_app(settings(work_dir / "size", max_upload_bytes=100, max_request_bytes=1000), processor_factory=FakeProcessor)
    with TestClient(limited) as client:
        too_large = upload(client, valid)
        assert too_large.status_code == 413
        assert too_large.json()["error"]["code"] == "FILE_TOO_LARGE"


def test_boundary_schema_rejects_invalid_configuration(work_dir: Path) -> None:
    source = make_video(work_dir / "source.mp4")
    app = create_app(settings(work_dir), processor_factory=FakeProcessor)
    with TestClient(app) as client:
        video_id = upload(client, source).json()["video_id"]
        bad_direction = client.post("/api/v1/jobs", json={"video_id": video_id, "boundary": {
            "a": {"x": 0, "y": 0.5}, "b": {"x": 1, "y": 0.5}, "entry_direction": "sideways"
        }})
        assert bad_direction.status_code == 422
        assert bad_direction.json()["error"]["code"] == "INVALID_CONFIGURATION"
        same_point = client.post("/api/v1/jobs", json={"video_id": video_id, "boundary": {
            "a": {"x": 0.5, "y": 0.5}, "b": {"x": 0.5, "y": 0.5}, "entry_direction": "negative_to_positive"
        }})
        assert same_point.status_code == 422
        assert client.post("/api/v1/jobs", json={"video_id": "../bad", "boundary": {}}).status_code == 422


def test_job_lifecycle_result_range_and_bounded_concurrency(work_dir: Path) -> None:
    source = make_video(work_dir / "source.mp4")
    entered, release = threading.Event(), threading.Event()
    processors: list[FakeProcessor] = []

    def factory() -> FakeProcessor:
        processor = FakeProcessor(entered, release)
        processors.append(processor)
        return processor

    app = create_app(settings(work_dir), processor_factory=factory)
    with TestClient(app) as client:
        video_id = upload(client, source).json()["video_id"]
        payload = {"video_id": video_id, "boundary": {
            "a": {"x": 0, "y": 0.5}, "b": {"x": 1, "y": 0.5}, "entry_direction": "negative_to_positive", "buffer_px": 12
        }}
        accepted = client.post("/api/v1/jobs", json=payload)
        assert accepted.status_code == 202
        job_id = accepted.json()["job_id"]
        assert client.get(f"/api/v1/jobs/{job_id}/result").status_code == 409
        assert entered.wait(5)
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        assert status["status"] == "encoding" and status["progress"] is None
        busy = client.post("/api/v1/jobs", json=payload)
        assert busy.status_code == 503
        assert busy.json()["error"]["code"] == "CAPACITY_REACHED"

        release.set()
        app.state.job_manager.wait_for_test(job_id)
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        assert status["status"] == "completed" and status["progress"] == 1
        result = client.get(f"/api/v1/jobs/{job_id}/result")
        assert result.status_code == 200
        data = result.json()
        assert data["totals"] == {"in": 1, "out": 0}
        assert data["events"] == [{"time_ms": 200, "frame_index": 1, "track_id": 3, "direction": "IN"}]
        assert data["processing_ms"] >= 0
        assert data["environment"]["device"] == "cpu"
        video = client.get(data["video_url"], headers={"Range": "bytes=0-15"})
        assert video.status_code == 206
        assert video.headers["content-range"].startswith("bytes 0-15/")
        assert len(processors) == 1
        assert processors[0].received_boundary.deadband_px == 12
        assert processors[0].received_boundary.positive_to_negative_is_in is False


def test_long_running_job_ttl_starts_after_completion(work_dir: Path) -> None:
    source = make_video(work_dir / "source.mp4")
    app = create_app(settings(work_dir, ttl_seconds=5), processor_factory=FakeProcessor)
    with TestClient(app) as client:
        video_id = upload(client, source).json()["video_id"]
        accepted = client.post("/api/v1/jobs", json={"video_id": video_id, "boundary": {
            "a": {"x": 0, "y": 0.5}, "b": {"x": 1, "y": 0.5}, "entry_direction": "positive_to_negative"
        }})
        job_id = accepted.json()["job_id"]
        app.state.job_manager.wait_for_test(job_id)
        job = app.state.job_manager.get_job(job_id)
        job.created_at -= 6  # simulate a process lasting longer than its configured retention interval
        app.state.job_manager.cleanup_expired(now=time.time())
        assert app.state.job_manager.get_job(job_id).status == "completed"


def test_job_failure_and_unknown_ids_have_stable_errors(work_dir: Path) -> None:
    source = make_video(work_dir / "source.mp4")
    app = create_app(settings(work_dir), processor_factory=lambda: FakeProcessor(fail=True))
    with TestClient(app) as client:
        assert client.get("/api/v1/jobs/" + "a" * 32).status_code == 404
        assert client.get("/api/v1/videos/" + "b" * 32 + "/preview").status_code == 404
        video_id = upload(client, source).json()["video_id"]
        accepted = client.post("/api/v1/jobs", json={"video_id": video_id, "boundary": {
            "a": {"x": 0, "y": 0.5}, "b": {"x": 1, "y": 0.5}, "entry_direction": "positive_to_negative"
        }}).json()
        app.state.job_manager.wait_for_test(accepted["job_id"])
        failed = client.get(f"/api/v1/jobs/{accepted['job_id']}").json()
        assert failed["status"] == "failed"
        assert failed["error"]["code"] == "PROCESSING_FAILED"
        assert "private file path" not in failed["error"]["message"]
        assert client.get(f"/api/v1/jobs/{accepted['job_id']}/result").status_code == 409


def test_fresh_uploads_receive_independent_jobs_and_results(work_dir: Path) -> None:
    source_a = make_video(work_dir / "a.mp4")
    source_b = make_video(work_dir / "b.mp4")
    factory_calls = 0

    def factory() -> FakeProcessor:
        nonlocal factory_calls
        factory_calls += 1
        return FakeProcessor()

    app = create_app(settings(work_dir), processor_factory=factory)
    with TestClient(app) as client:
        id_a = upload(client, source_a).json()["video_id"]
        id_b = upload(client, source_b).json()["video_id"]
        assert id_a != id_b
        request = lambda video_id: {"video_id": video_id, "boundary": {
            "a": {"x": 0, "y": 0.5}, "b": {"x": 1, "y": 0.5}, "entry_direction": "negative_to_positive"
        }}
        job_a = client.post("/api/v1/jobs", json=request(id_a)).json()["job_id"]
        app.state.job_manager.wait_for_test(job_a)
        job_b = client.post("/api/v1/jobs", json=request(id_b)).json()["job_id"]
        app.state.job_manager.wait_for_test(job_b)
        result_a = client.get(f"/api/v1/jobs/{job_a}/result").json()
        result_b = client.get(f"/api/v1/jobs/{job_b}/result").json()
        assert job_a != job_b
        assert result_a["totals"] == result_b["totals"] == {"in": 1, "out": 0}
        assert result_a["events"] == result_b["events"]
        assert factory_calls == 2


def test_resolution_and_request_body_limits_are_enforced(work_dir: Path) -> None:
    oversized_frame = make_video(work_dir / "wide.mp4", frames=1, size=(1282, 722))
    app = create_app(settings(work_dir), processor_factory=FakeProcessor)
    with TestClient(app) as client:
        response = upload(client, oversized_frame)
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "VIDEO_RESOLUTION_EXCEEDED"

    body_limited = create_app(settings(work_dir / "body", max_upload_bytes=100, max_request_bytes=300), processor_factory=FakeProcessor)
    with TestClient(body_limited) as client:
        response = upload(client, make_video(work_dir / "small.mp4"))
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "FILE_TOO_LARGE"


def test_expired_upload_is_cleaned_and_returns_not_found(work_dir: Path) -> None:
    import time

    source = make_video(work_dir / "source.mp4")
    app_settings = settings(work_dir)
    app = create_app(app_settings, processor_factory=FakeProcessor)
    with TestClient(app) as client:
        video_id = upload(client, source).json()["video_id"]
        record = app.state.job_manager.get_video(video_id)
        app.state.job_manager.cleanup_expired(now=time.time() + app_settings.ttl_seconds + 1)
        assert not record.directory.exists()
        missing = client.get(f"/api/v1/videos/{video_id}/preview")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "VIDEO_NOT_FOUND"


def test_configured_frame_limit_bounds_decode_work(work_dir: Path) -> None:
    source = make_video(work_dir / "three-frames.mp4", frames=3, fps=5)
    app = create_app(settings(work_dir, max_frame_count=2), processor_factory=FakeProcessor)
    with TestClient(app) as client:
        response = upload(client, source)
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "VIDEO_FRAME_LIMIT"


def test_accepts_assessment_max_duration_and_720p(work_dir: Path) -> None:
    source = make_video(work_dir / "assessment-limit.mp4", frames=75, fps=5, size=(1280, 720))
    app = create_app(settings(work_dir), processor_factory=FakeProcessor)
    with TestClient(app) as client:
        response = upload(client, source)
        assert response.status_code == 201, response.text
        payload = response.json()
        assert payload["width"] == 1280 and payload["height"] == 720
        assert payload["duration_ms"] == 15000


def test_accepts_full_180_second_video_without_frame_skipping(work_dir: Path) -> None:
    source = make_video(work_dir / "three-minutes.mp4", frames=900, fps=5)
    app = create_app(settings(work_dir), processor_factory=FakeProcessor)
    with TestClient(app) as client:
        response = upload(client, source)
        assert response.status_code == 201, response.text
        payload = response.json()
        assert payload["duration_ms"] == 180_000
        video = app.state.job_manager.get_video(payload["video_id"])
        assert video.duration_ms == 180_000


def test_rejects_video_over_180_second_limit(work_dir: Path) -> None:
    source = make_video(work_dir / "over-three-minutes.mp4", frames=905, fps=5)
    app = create_app(settings(work_dir), processor_factory=FakeProcessor)
    with TestClient(app) as client:
        response = upload(client, source)
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "VIDEO_DURATION_EXCEEDED"
        assert "180 seconds" in response.json()["error"]["message"]
