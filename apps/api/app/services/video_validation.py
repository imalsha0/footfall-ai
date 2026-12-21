"""MP4 content validation and first-frame preview generation."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    width: int
    height: int
    duration_ms: int
    fps: float
    frame_count: int


class VideoValidationError(ValueError):
    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def validate_mp4(
    path: Path,
    preview_path: Path,
    *,
    ffprobe: Path,
    max_duration_seconds: float,
    max_frame_count: int = 10_800,
    max_width: int = 1280,
    max_height: int = 720,
) -> VideoMetadata:
    probe = _probe_mp4(path, ffprobe)
    if not probe:
        raise VideoValidationError("UNSUPPORTED_VIDEO", "File is not a supported MP4 video.", 415)

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoValidationError("INVALID_VIDEO", "Video could not be decoded.")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        reported_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        reported_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0 or reported_width < 2 or reported_height < 2:
            raise VideoValidationError("INVALID_VIDEO", "Video metadata is missing or invalid.")

        landscape_ok = reported_width <= max_width and reported_height <= max_height
        portrait_ok = reported_width <= max_height and reported_height <= max_width
        if not (landscape_ok or portrait_ok):
            raise VideoValidationError("VIDEO_RESOLUTION_EXCEEDED", "Video resolution must be at most 1280x720 (portrait 720x1280 is accepted).", 400)

        frame_count = 0
        first_frame = None
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[1] != reported_width or frame.shape[0] != reported_height:
                raise VideoValidationError("INVALID_VIDEO", "Video frame dimensions are inconsistent.")
            if first_frame is None:
                first_frame = frame
            frame_count += 1
            if frame_count > max_frame_count:
                raise VideoValidationError("VIDEO_FRAME_LIMIT", "Video contains too many frames for the configured processing limit.", 400)
            if frame_count / fps > max_duration_seconds + (1 / fps):
                raise VideoValidationError("VIDEO_DURATION_EXCEEDED", f"Video duration must not exceed {max_duration_seconds:g} seconds.", 400)

        if frame_count == 0 or first_frame is None:
            raise VideoValidationError("INVALID_VIDEO", "Video contains no decodable frames.")
        duration_seconds = frame_count / fps
        if duration_seconds > max_duration_seconds + 1e-6:
            raise VideoValidationError("VIDEO_DURATION_EXCEEDED", f"Video duration must not exceed {max_duration_seconds:g} seconds.", 400)
        encoded_ok, encoded = cv2.imencode(".jpg", first_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not encoded_ok:
            raise VideoValidationError("PREVIEW_FAILED", "Could not generate a preview frame.")
        preview_path.write_bytes(encoded.tobytes())
        return VideoMetadata(reported_width, reported_height, round(duration_seconds * 1000), fps, frame_count)
    finally:
        capture.release()


def _probe_mp4(path: Path, ffprobe: Path) -> bool:
    if not ffprobe.is_file():
        raise VideoValidationError("VIDEO_VALIDATOR_UNAVAILABLE", "Video validation service is unavailable.", 503)
    try:
        result = subprocess.run(
            [str(ffprobe), "-v", "error", "-show_entries", "format=format_name", "-show_entries", "stream=codec_type", "-of", "json", str(path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise VideoValidationError("VIDEO_VALIDATION_TIMEOUT", "Video validation timed out.") from exc
    if result.returncode != 0:
        raise VideoValidationError("INVALID_VIDEO", "Video container could not be read.")
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise VideoValidationError("INVALID_VIDEO", "Video metadata could not be read.") from exc
    format_names = str(data.get("format", {}).get("format_name", "")).split(",")
    has_video = any(stream.get("codec_type") == "video" for stream in data.get("streams", []))
    return "mp4" in format_names and has_video
