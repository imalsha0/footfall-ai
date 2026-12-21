"""Run actual CPU YOLO/ByteTrack on a generated 120-second synthetic clip.

This measures processing reliability only. The static input is not assessment
footage and cannot establish crossing accuracy.
Run as `python -m scripts.long_video_smoke` from `apps/api`.
Temporary artifacts are written under the ignored tests/.test-work directory.
"""

from __future__ import annotations

import platform
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.settings import AppSettings


def main() -> None:
    temp_root = Path("tests/.test-work") / f"phase06-long-smoke-{uuid.uuid4().hex}"
    temp_root.mkdir(parents=True)
    source = temp_root / "synthetic-two-minute.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (32, 24))
    if not writer.isOpened():
        raise RuntimeError("OpenCV MP4 fixture writer unavailable")
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    for _ in range(600):
        writer.write(frame)
    writer.release()

    settings = AppSettings(data_dir=temp_root / "service-data")
    if settings.ffmpeg_path is None or settings.ffprobe_path is None:
        raise RuntimeError("FFmpeg and ffprobe must be configured for this smoke")
    app = create_app(settings)
    started = time.perf_counter()
    with TestClient(app) as client:
        with source.open("rb") as input_file:
            uploaded = client.post("/api/v1/videos", files={"file": (source.name, input_file, "video/mp4")})
        uploaded.raise_for_status()
        metadata = uploaded.json()
        accepted = client.post(
            "/api/v1/jobs",
            json={
                "video_id": metadata["video_id"],
                "boundary": {
                    "a": {"x": 0.1, "y": 0.5},
                    "b": {"x": 0.9, "y": 0.5},
                    "entry_direction": "positive_to_negative",
                    "buffer_px": 12,
                },
            },
        )
        accepted.raise_for_status()
        job_id = accepted.json()["job_id"]
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            status = client.get(f"/api/v1/jobs/{job_id}").json()
            if status["status"] in {"completed", "failed"}:
                break
            time.sleep(0.5)
        else:
            raise TimeoutError("Long-video smoke exceeded its one-hour safety limit")
        if status["status"] != "completed":
            raise RuntimeError(f"Long-video processing failed: {status}")
        result_response = client.get(f"/api/v1/jobs/{job_id}/result")
        result_response.raise_for_status()
        result = result_response.json()
        video_response = client.get(result["video_url"], headers={"Range": "bytes=0-15"})
        if video_response.status_code != 206:
            raise RuntimeError(f"Annotated video range request returned {video_response.status_code}")
        processing_seconds = result["processing_ms"] / 1000
        print(
            {
                "classification": "synthetic integration smoke; not assessment footage",
                "input_bytes": source.stat().st_size,
                "duration_ms": result["duration_ms"],
                "source_fps": result["fps"],
                "processed_frames": result["frame_count"],
                "person_detections": result["person_detections"],
                "totals": result["totals"],
                "processing_ms": result["processing_ms"],
                "average_processing_fps": round(result["frame_count"] / processing_seconds, 2),
                "wall_seconds_including_upload_validation": round(time.perf_counter() - started, 2),
                "range_delivery_status": video_response.status_code,
                "cpu_device": result["environment"]["device"],
                "runtime": result["environment"]["runtime"],
                "host": result["environment"]["host"],
                "platform_processor": platform.processor() or "not reported by Python",
                "model": result["environment"]["model"],
                "tracker": "ByteTrack",
            }
        )


if __name__ == "__main__":
    main()
