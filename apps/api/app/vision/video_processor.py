"""CPU YOLO + ByteTrack processing for one video per processor call."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable, Mapping

import cv2
import numpy as np
from ultralytics import YOLO

from app.vision.counter import CountingLine, CrossingEvent, Direction, LineCounter

CROSSING_HIGHLIGHT_SECONDS = 1.5


class VideoProcessingError(RuntimeError):
    """Raised when a source cannot be processed into a valid annotated video."""


@dataclass(frozen=True, slots=True)
class BoundaryConfig:
    """Counting boundary in normalized source-frame coordinates."""

    start: tuple[float, float]
    end: tuple[float, float]
    deadband_fraction_of_height: float = 6 / 720
    positive_to_negative_is_in: bool = True
    deadband_px: float | None = None
    same_direction_cooldown_seconds: float = 0.0

    def __post_init__(self) -> None:
        for name, point in (("start", self.start), ("end", self.end)):
            if len(point) != 2 or not all(math.isfinite(value) and 0 <= value <= 1 for value in point):
                raise ValueError(f"{name} must contain two normalized coordinates in [0, 1]")
        if self.start == self.end:
            raise ValueError("boundary endpoints must be distinct")
        if not math.isfinite(self.deadband_fraction_of_height) or self.deadband_fraction_of_height < 0:
            raise ValueError("deadband_fraction_of_height must be finite and non-negative")
        if self.deadband_px is not None and (not math.isfinite(self.deadband_px) or self.deadband_px < 0):
            raise ValueError("deadband_px must be finite and non-negative")
        if not math.isfinite(self.same_direction_cooldown_seconds) or self.same_direction_cooldown_seconds < 0:
            raise ValueError("same_direction_cooldown_seconds must be finite and non-negative")

    def to_pixel_line(self, width: int, height: int) -> CountingLine:
        if width < 2 or height < 2:
            raise ValueError("source frame must be at least 2 by 2 pixels")
        return CountingLine(
            start=(self.start[0] * (width - 1), self.start[1] * (height - 1)),
            end=(self.end[0] * (width - 1), self.end[1] * (height - 1)),
            deadband=self.deadband_px if self.deadband_px is not None else self.deadband_fraction_of_height * height,
            positive_to_negative_is_in=self.positive_to_negative_is_in,
        )

    @property
    def in_direction_label(self) -> str:
        return "+ to -" if self.positive_to_negative_is_in else "- to +"


@dataclass(frozen=True, slots=True)
class ProcessingSummary:
    input_video: str
    annotated_video: str
    events_json: str
    frame_count: int
    person_detections: int
    tracked_person_detections: int
    unique_track_ids: tuple[int, ...]
    fps: float
    width: int
    height: int
    in_count: int
    out_count: int
    events: tuple[CrossingEvent, ...]
    model_load_seconds: float
    inference_tracking_seconds: float
    frame_loop_seconds: float
    encoding_seconds: float
    total_seconds: float
    effective_fps: float
    weights: str
    tracker: str
    device: str = "cpu"


class VideoProcessor:
    """Process a video with fresh model/tracker/counter state for every call."""

    def __init__(
        self,
        weights: str | Path,
        *,
        ffmpeg: str | Path | None = None,
        model_factory: Callable[[str], Any] = YOLO,
        tracker: str = "bytetrack.yaml",
        image_size: int = 640,
        confidence: float = 0.25,
        max_gap_frames: int = 12,
        timeout_seconds: float = 1800,
    ) -> None:
        self.weights = Path(weights).resolve()
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be in [0, 1]")
        if max_gap_frames < 0:
            raise ValueError("max_gap_frames must be non-negative")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.ffmpeg = str(ffmpeg) if ffmpeg is not None else shutil.which("ffmpeg")
        self.model_factory = model_factory
        self.tracker = tracker
        self.image_size = image_size
        self.confidence = confidence
        self.max_gap_frames = max_gap_frames
        self.timeout_seconds = timeout_seconds

    def process(
        self,
        input_video: str | Path,
        annotated_video: str | Path,
        boundary: BoundaryConfig,
        events_json: str | Path | None = None,
        progress_callback: Callable[[str, float | None], None] | None = None,
    ) -> ProcessingSummary:
        started = time.perf_counter()
        source_path = Path(input_video).resolve()
        output_path = Path(annotated_video).resolve()
        event_path = Path(events_json).resolve() if events_json else output_path.with_suffix(".events.json")
        if source_path == output_path or source_path == event_path or output_path == event_path:
            raise ValueError("input, video output and event output paths must be distinct")
        if not source_path.is_file():
            raise VideoProcessingError(f"input video does not exist: {source_path}")
        if not self.weights.is_file():
            raise VideoProcessingError(f"YOLO weights do not exist: {self.weights}")
        if not self.ffmpeg or not Path(self.ffmpeg).is_file():
            raise VideoProcessingError("FFmpeg executable was not found; pass its path or add it to PATH")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        event_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = uuid.uuid4().hex
        raw_path = output_path.with_name(f".{output_path.stem}.{suffix}.raw.mp4")
        partial_path = output_path.with_name(f".{output_path.stem}.{suffix}.partial.mp4")
        partial_events = event_path.with_name(f".{event_path.name}.{suffix}.partial")

        capture = cv2.VideoCapture(str(source_path))
        if not capture.isOpened():
            capture.release()
            raise VideoProcessingError("OpenCV could not open the input video")

        writer: cv2.VideoWriter | None = None
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            frame_count_hint = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not math.isfinite(fps) or fps <= 0 or width < 2 or height < 2:
                raise VideoProcessingError("input video has invalid frame size or frame rate")
            pixel_line = boundary.to_pixel_line(width, height)
            counter = LineCounter(
                pixel_line,
                max_gap_frames=self.max_gap_frames,
                same_direction_cooldown_seconds=boundary.same_direction_cooldown_seconds,
            )

            writer = cv2.VideoWriter(
                str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )
            if not writer.isOpened():
                raise VideoProcessingError("OpenCV could not open its temporary MP4 writer")

            load_started = time.perf_counter()
            # A fresh YOLO object creates fresh Ultralytics tracker state for every video.
            model = self.model_factory(str(self.weights))
            model_load_seconds = time.perf_counter() - load_started
            if progress_callback is not None:
                progress_callback("processing", 0.0)

            events: list[CrossingEvent] = []
            track_ids_seen: set[int] = set()
            person_detections = 0
            tracked_person_detections = 0
            frame_index = 0
            # Per-video display state, driven only by completed LineCounter events.
            highlighted_tracks: dict[int, tuple[Direction, int]] = {}
            highlight_frame_count = max(1, math.ceil(CROSSING_HIGHLIGHT_SECONDS * fps))
            inference_tracking_seconds = 0.0
            loop_started = time.perf_counter()
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame.shape[:2] != (height, width):
                    raise VideoProcessingError("video frame size changed during processing")

                inference_started = time.perf_counter()
                result = model.track(
                    frame,
                    persist=True,
                    tracker=self.tracker,
                    classes=[0],
                    device="cpu",
                    imgsz=self.image_size,
                    conf=self.confidence,
                    verbose=False,
                )[0]
                inference_tracking_seconds += time.perf_counter() - inference_started

                boxes = getattr(result, "boxes", None)
                anchors: dict[int, tuple[float, float]] = {}
                tracked: list[tuple[np.ndarray, int | None, float]] = []
                if boxes is not None and len(boxes) > 0:
                    coordinates = _as_numpy(boxes.xyxy).reshape(-1, 4)
                    classes = _as_numpy(boxes.cls).reshape(-1).astype(int)
                    confidences = _as_numpy(boxes.conf).reshape(-1)
                    id_values = _as_numpy(boxes.id).reshape(-1) if boxes.id is not None else None
                    for idx, (xyxy, class_id, confidence) in enumerate(zip(coordinates, classes, confidences)):
                        if int(class_id) != 0:
                            continue
                        track_id = int(id_values[idx]) if id_values is not None else None
                        tracked.append((xyxy, track_id, float(confidence)))
                        person_detections += 1
                        if track_id is not None:
                            tracked_person_detections += 1
                            track_ids_seen.add(track_id)
                            x1, _, x2, y2 = (float(value) for value in xyxy)
                            anchors[track_id] = ((x1 + x2) / 2, y2)

                timestamp = frame_index / fps
                frame_events = counter.update(frame_index, timestamp, anchors)
                events.extend(frame_events)
                for event in frame_events:
                    highlighted_tracks[event.track_id] = (
                        event.direction,
                        frame_index + highlight_frame_count,
                    )
                active_highlights = {
                    track_id: direction
                    for track_id, (direction, until_frame) in highlighted_tracks.items()
                    if frame_index < until_frame
                }
                highlighted_tracks = {
                    track_id: state
                    for track_id, state in highlighted_tracks.items()
                    if frame_index < state[1]
                }
                annotated = _annotate_frame(
                    frame,
                    tracked,
                    pixel_line,
                    boundary.in_direction_label,
                    counter.in_count,
                    counter.out_count,
                    active_highlights,
                )
                writer.write(annotated)
                frame_index += 1
                if progress_callback is not None:
                    progress = min(0.9, frame_index / frame_count_hint * 0.9) if frame_count_hint > 0 else None
                    progress_callback("processing", progress)

            frame_loop_seconds = time.perf_counter() - loop_started
            if frame_index == 0:
                raise VideoProcessingError("input video contains no decodable frames")
        except Exception:
            raw_path.unlink(missing_ok=True)
            raise
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        if progress_callback is not None:
            progress_callback("encoding", None)
        encoding_started = time.perf_counter()
        try:
            conversion = subprocess.run(
                [
                    self.ffmpeg,
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(raw_path),
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(partial_path),
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            if conversion.returncode != 0:
                detail = conversion.stderr.strip()[-1200:]
                raise VideoProcessingError(f"FFmpeg H.264 encoding failed: {detail}")
            if not partial_path.is_file() or partial_path.stat().st_size == 0:
                raise VideoProcessingError("FFmpeg did not produce an annotated MP4")
            os.replace(partial_path, output_path)
        except subprocess.TimeoutExpired as exc:
            raise VideoProcessingError("FFmpeg encoding timed out") from exc
        finally:
            raw_path.unlink(missing_ok=True)
            partial_path.unlink(missing_ok=True)
        encoding_seconds = time.perf_counter() - encoding_started

        total_seconds = time.perf_counter() - started
        summary = ProcessingSummary(
            input_video=str(source_path),
            annotated_video=str(output_path),
            events_json=str(event_path),
            frame_count=frame_index,
            person_detections=person_detections,
            tracked_person_detections=tracked_person_detections,
            unique_track_ids=tuple(sorted(track_ids_seen)),
            fps=fps,
            width=width,
            height=height,
            in_count=counter.in_count,
            out_count=counter.out_count,
            events=tuple(events),
            model_load_seconds=model_load_seconds,
            inference_tracking_seconds=inference_tracking_seconds,
            frame_loop_seconds=frame_loop_seconds,
            encoding_seconds=encoding_seconds,
            total_seconds=total_seconds,
            effective_fps=frame_index / total_seconds if total_seconds > 0 else 0.0,
            weights=str(self.weights),
            tracker=self.tracker,
        )
        _write_summary(partial_events, summary)
        os.replace(partial_events, event_path)
        return summary


def _as_numpy(value: Any) -> np.ndarray:
    if value is None:
        return np.empty((0,), dtype=np.float32)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _annotate_frame(
    frame: np.ndarray,
    tracked: list[tuple[np.ndarray, int | None, float]],
    line: CountingLine,
    in_direction: str,
    in_count: int,
    out_count: int,
    crossing_highlights: Mapping[int, Direction],
) -> np.ndarray:
    annotated = frame.copy()
    start = tuple(int(round(value)) for value in line.start)
    end = tuple(int(round(value)) for value in line.end)
    cv2.line(annotated, start, end, (0, 220, 255), 3, cv2.LINE_AA)

    dx = line.end[0] - line.start[0]
    dy = line.end[1] - line.start[1]
    length = math.hypot(dx, dy)
    if length > 0:
        nx, ny = -dy / length, dx / length
        middle = ((line.start[0] + line.end[0]) / 2, (line.start[1] + line.end[1]) / 2)
        offset = max(18.0, line.deadband * 2.0)
        positive = (middle[0] + nx * offset, middle[1] + ny * offset)
        negative = (middle[0] - nx * offset, middle[1] - ny * offset)
        source, destination = (positive, negative) if in_direction == "+ to -" else (negative, positive)
        cv2.arrowedLine(
            annotated,
            tuple(int(round(value)) for value in source),
            tuple(int(round(value)) for value in destination),
            (255, 80, 40),
            3,
            cv2.LINE_AA,
            tipLength=0.35,
        )

    for detection in tracked:
        xyxy, track_id, confidence = detection[:3]
        x1, y1, x2, y2 = (int(round(float(value))) for value in xyxy)
        crossing_direction = crossing_highlights.get(track_id) if track_id is not None else None
        if crossing_direction is Direction.IN:
            color = (0, 0, 255)
        elif crossing_direction is Direction.OUT:
            color = (255, 0, 0)
        else:
            color = (60, 220, 80) if track_id is not None else (0, 165, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        if track_id is None:
            label = f"person untracked {confidence:.2f}"
        elif crossing_direction is not None:
            label = f"person #{track_id} {crossing_direction.value.upper()} +1"
        else:
            label = f"person #{track_id} {confidence:.2f}"
        cv2.putText(annotated, label, (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
    direction = f"IN direction: {in_direction}"
    cv2.putText(annotated, direction, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(annotated, f"IN {in_count}   OUT {out_count}", (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return annotated


def _write_summary(path: Path, summary: ProcessingSummary) -> None:
    content = {
        "input_video": summary.input_video,
        "annotated_video": summary.annotated_video,
        "frame_count": summary.frame_count,
        "person_detections": summary.person_detections,
        "tracked_person_detections": summary.tracked_person_detections,
        "unique_track_ids": list(summary.unique_track_ids),
        "fps": summary.fps,
        "width": summary.width,
        "height": summary.height,
        "counts": {"in": summary.in_count, "out": summary.out_count},
        "timing_seconds": {
            "model_load": summary.model_load_seconds,
            "inference_and_tracking": summary.inference_tracking_seconds,
            "frame_loop": summary.frame_loop_seconds,
            "encoding": summary.encoding_seconds,
            "total": summary.total_seconds,
        },
        "effective_fps": summary.effective_fps,
        "device": summary.device,
        "weights": summary.weights,
        "tracker": summary.tracker,
        "events": [
            {
                "track_id": event.track_id,
                "direction": event.direction.value,
                "frame_index": event.frame_index,
                "timestamp_seconds": event.timestamp_seconds,
                "from_side": event.from_side.value,
                "to_side": event.to_side.value,
            }
            for event in summary.events
        ],
    }
    path.write_text(json.dumps(content, indent=2), encoding="utf-8")
