"""Tests for frame processing; model outputs are synthetic except in manual smoke runs."""

from pathlib import Path
import math
import os
import shutil
import uuid
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.vision.counter import Direction
from app.vision.video_processor import BoundaryConfig, VideoProcessor, _annotate_frame


class FakeBoxes(SimpleNamespace):
    def __len__(self) -> int:
        return len(self.cls)


class FakeModel:
    def __init__(self, anchor_positions: list[float]) -> None:
        self.anchor_positions = anchor_positions
        self.frame_number = 0

    def track(self, frame, **kwargs):
        assert kwargs["classes"] == [0]
        assert kwargs["persist"] is True
        assert kwargs["tracker"] == "bytetrack.yaml"
        assert kwargs["device"] == "cpu"
        anchor_y = self.anchor_positions[self.frame_number]
        self.frame_number += 1
        boxes = FakeBoxes(
            xyxy=np.array([[12.0, anchor_y - 3, 20.0, anchor_y]], dtype=float),
            cls=np.array([0], dtype=float),
            conf=np.array([0.9], dtype=float),
            id=np.array([7], dtype=float),
        )
        return [SimpleNamespace(boxes=boxes)]


@pytest.fixture
def work_dir() -> Path:
    path = Path(__file__).with_name(".test-work") / uuid.uuid4().hex
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def source_video(work_dir: Path, frame_count: int = 3) -> Path:
    path = work_dir / "source.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 24))
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 test writer unavailable")
    try:
        for _ in range(frame_count):
            writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
    finally:
        writer.release()
    return path


def ffmpeg_path() -> Path:
    value = os.environ.get("FFMPEG_PATH") or shutil.which("ffmpeg")
    if not value:
        pytest.skip("Set FFMPEG_PATH or add FFmpeg to PATH")
    path = Path(value)
    if not path.is_file():
        pytest.skip("FFmpeg executable is unavailable")
    return path


def test_boundary_normalization_and_validation() -> None:
    boundary = BoundaryConfig((0.1, 0.5), (0.9, 0.5), deadband_fraction_of_height=0.1)
    line = boundary.to_pixel_line(100, 50)
    assert line.start == pytest.approx((9.9, 24.5))
    assert line.end == pytest.approx((89.1, 24.5))
    assert line.deadband == pytest.approx(5.0)
    assert boundary.in_direction_label == "+ to -"
    with pytest.raises(ValueError):
        BoundaryConfig((-0.1, 0.5), (0.9, 0.5))


def test_video_processing_writes_h264_events_and_resets_state(work_dir: Path) -> None:
    model_instances: list[FakeModel] = []

    def new_model(_weights: str) -> FakeModel:
        positions = [4.0, 12.0, *([20.0] * 24), 12.0, 4.0, *([4.0] * 3)] if not model_instances else [4.0] * 30
        model = FakeModel(positions)
        model_instances.append(model)
        return model

    source = source_video(work_dir, frame_count=30)
    weights = work_dir / "weights.pt"
    weights.write_bytes(b"synthetic model placeholder for injected test model")
    processor = VideoProcessor(weights, ffmpeg=ffmpeg_path(), model_factory=new_model)
    boundary = BoundaryConfig(
        (0, 0.5), (1, 0.5), 0.1, positive_to_negative_is_in=False,
    )

    first_video = work_dir / "annotated-one.mp4"
    first = processor.process(source, first_video, boundary)
    second_video = work_dir / "annotated-two.mp4"
    second = processor.process(source, second_video, boundary)

    assert len(model_instances) == 2
    assert first.frame_count == 30
    assert first.person_detections == 30
    assert first.tracked_person_detections == 30
    assert first.unique_track_ids == (7,)
    assert first.in_count == 1 and first.out_count == 1
    assert len(first.events) == 2
    assert first.events[0].frame_index == 2
    assert first.events[0].timestamp_seconds == pytest.approx(0.2)
    assert first.events[1].direction is Direction.OUT
    assert first.events[1].frame_index == 27
    assert second.in_count == 0 and second.out_count == 0
    assert second.events == ()
    assert first_video.is_file() and first_video.stat().st_size > 0
    assert Path(first.events_json).is_file()

    capture = cv2.VideoCapture(str(first_video))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 30
    # Frame 1's box touches the boundary but no completed event exists yet.
    assert _read_output_frame(capture, 1)[9, 15, 1] > _read_output_frame(capture, 1)[9, 15, 2] + 40
    assert _read_output_frame(capture, 2)[18, 12, 2] > _read_output_frame(capture, 2)[18, 12, 0] + 80
    assert _read_output_frame(capture, 16)[18, 12, 2] > _read_output_frame(capture, 16)[18, 12, 0] + 80
    assert _read_output_frame(capture, 17)[18, 12, 1] > _read_output_frame(capture, 17)[18, 12, 2] + 40
    assert _read_output_frame(capture, 27)[2, 12, 0] > _read_output_frame(capture, 27)[2, 12, 2] + 80
    capture.release()


def _read_output_frame(capture: cv2.VideoCapture, frame_index: int) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    assert ok
    return frame


def test_annotation_colors_labels_and_independent_simultaneous_highlights(monkeypatch) -> None:
    labels: list[str] = []
    original_put_text = cv2.putText

    def capture_text(image, text, *args, **kwargs):
        labels.append(text)
        return original_put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", capture_text)
    frame = np.zeros((32, 40, 3), dtype=np.uint8)
    line = BoundaryConfig((0, 0.05), (1, 0.05)).to_pixel_line(40, 32)
    annotated = _annotate_frame(
        frame,
        [
            (np.array([3, 10, 12, 27], dtype=float), 7, 0.95),
            (np.array([25, 10, 35, 27], dtype=float), 8, 0.91),
        ],
        line,
        "+ to -",
        1,
        1,
        {7: Direction.IN, 8: Direction.OUT},
    )

    assert tuple(annotated[18, 3]) == (0, 0, 255)
    assert tuple(annotated[24, 35]) == (255, 0, 0)
    assert "person #7 IN +1" in labels
    assert "person #8 OUT +1" in labels

    normal = _annotate_frame(
        frame,
        [(np.array([3, 10, 12, 27], dtype=float), 7, 0.95)],
        line,
        "+ to -",
        0,
        0,
        {},
    )
    assert tuple(normal[18, 3]) == (60, 220, 80)
