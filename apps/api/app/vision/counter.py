"""Deterministic finite-line footfall crossing counter."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import hypot, isfinite
from typing import Hashable, Mapping, TypeAlias

Point: TypeAlias = tuple[float, float]


class Side(StrEnum):
    NEGATIVE = "negative"
    POSITIVE = "positive"


class Direction(StrEnum):
    IN = "in"
    OUT = "out"


@dataclass(frozen=True, slots=True)
class CountingLine:
    start: Point
    end: Point
    deadband: float
    positive_to_negative_is_in: bool = True

    def __post_init__(self) -> None:
        _validate_point(self.start, "start")
        _validate_point(self.end, "end")
        if hypot(self.end[0] - self.start[0], self.end[1] - self.start[1]) == 0:
            raise ValueError("counting line endpoints must be distinct")
        if not isfinite(self.deadband) or self.deadband < 0:
            raise ValueError("deadband must be a finite, non-negative distance")

    def signed_distance(self, point: Point) -> float:
        _validate_point(point, "anchor")
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        return (dx * (point[1] - self.start[1]) - dy * (point[0] - self.start[0])) / hypot(dx, dy)

    def stable_side(self, point: Point) -> Side | None:
        distance = self.signed_distance(point)
        if distance < -self.deadband:
            return Side.NEGATIVE
        if distance > self.deadband:
            return Side.POSITIVE
        return None

    def intersects_finite_segment(self, first: Point, second: Point) -> bool:
        """Return whether motion intersects the closed counting segment."""
        d1 = self.signed_distance(first)
        d2 = self.signed_distance(second)
        if d1 == d2:
            return False
        motion_fraction = d1 / (d1 - d2)
        if not 0 <= motion_fraction <= 1:
            return False
        cross_x = first[0] + motion_fraction * (second[0] - first[0])
        cross_y = first[1] + motion_fraction * (second[1] - first[1])
        line_x = self.end[0] - self.start[0]
        line_y = self.end[1] - self.start[1]
        line_length_squared = line_x * line_x + line_y * line_y
        along_fraction = ((cross_x - self.start[0]) * line_x + (cross_y - self.start[1]) * line_y) / line_length_squared
        return 0 <= along_fraction <= 1


@dataclass(frozen=True, slots=True)
class CrossingEvent:
    track_id: Hashable
    direction: Direction
    frame_index: int
    timestamp_seconds: float
    from_side: Side
    to_side: Side


@dataclass(slots=True)
class _TrackState:
    anchor: Point
    stable_side: Side | None
    last_seen_frame: int
    pending_crossing: bool = False


class LineCounter:
    """Count confirmed side changes per track, with isolated state per instance.

    A track starts without an event. Points inside the deadband retain the last
    stable side. A later point beyond the opposite edge counts only when the
    observed motion intersects the finite line segment. A long ID gap resets
    that track to avoid inferring crossings through an occlusion. An optional
    cooldown suppresses repeated events with the same track ID and direction
    while leaving opposite-direction events eligible.
    """

    def __init__(
        self,
        line: CountingLine,
        *,
        max_gap_frames: int = 12,
        same_direction_cooldown_seconds: float = 0.0,
    ) -> None:
        if max_gap_frames < 0:
            raise ValueError("max_gap_frames must be non-negative")
        if not isfinite(same_direction_cooldown_seconds) or same_direction_cooldown_seconds < 0:
            raise ValueError("same_direction_cooldown_seconds must be finite and non-negative")
        self.line = line
        self.max_gap_frames = max_gap_frames
        self.same_direction_cooldown_seconds = same_direction_cooldown_seconds
        self._tracks: dict[Hashable, _TrackState] = {}
        self._recent_crossings: dict[tuple[Hashable, Direction], float] = {}
        self._last_frame = -1
        self._last_timestamp = -1.0
        self.in_count = 0
        self.out_count = 0

    def update(
        self,
        frame_index: int,
        timestamp_seconds: float,
        anchors: Mapping[Hashable, Point],
    ) -> tuple[CrossingEvent, ...]:
        if frame_index < 0 or frame_index <= self._last_frame:
            raise ValueError("frame_index must increase on every update")
        if not isfinite(timestamp_seconds) or timestamp_seconds < self._last_timestamp:
            raise ValueError("timestamp_seconds must be finite and non-decreasing")
        if len(anchors) != len(set(anchors)):
            raise ValueError("track IDs must be unique within a frame")

        if self.same_direction_cooldown_seconds > 0:
            expired_crossings = [
                key
                for key, counted_at in self._recent_crossings.items()
                if timestamp_seconds - counted_at >= self.same_direction_cooldown_seconds
            ]
            for key in expired_crossings:
                del self._recent_crossings[key]

        for track_id, anchor in anchors.items():
            try:
                hash(track_id)
            except TypeError as exc:
                raise ValueError("track IDs must be hashable") from exc
            _validate_point(anchor, "anchor")

        expired = [
            track_id
            for track_id, state in self._tracks.items()
            if frame_index - state.last_seen_frame > self.max_gap_frames
        ]
        for track_id in expired:
            del self._tracks[track_id]

        events: list[CrossingEvent] = []
        for track_id, anchor in anchors.items():
            state = self._tracks.get(track_id)
            if state is None or frame_index - state.last_seen_frame > self.max_gap_frames:
                self._tracks[track_id] = _TrackState(anchor, self.line.stable_side(anchor), frame_index)
                continue

            side = self.line.stable_side(anchor)
            if state.stable_side is not None and self.line.intersects_finite_segment(state.anchor, anchor):
                state.pending_crossing = True
            if state.stable_side is not None and side is not None and side != state.stable_side:
                if state.pending_crossing:
                    positive_to_negative = state.stable_side is Side.POSITIVE and side is Side.NEGATIVE
                    direction = Direction.IN if positive_to_negative == self.line.positive_to_negative_is_in else Direction.OUT
                    crossing_key = (track_id, direction)
                    last_counted_at = self._recent_crossings.get(crossing_key)
                    if (
                        last_counted_at is None
                        or timestamp_seconds - last_counted_at >= self.same_direction_cooldown_seconds
                    ):
                        events.append(CrossingEvent(track_id, direction, frame_index, timestamp_seconds, state.stable_side, side))
                        if self.same_direction_cooldown_seconds > 0:
                            self._recent_crossings[crossing_key] = timestamp_seconds
                        if direction is Direction.IN:
                            self.in_count += 1
                        else:
                            self.out_count += 1
                state.stable_side = side
                state.pending_crossing = False
            elif state.stable_side is None and side is not None:
                state.stable_side = side
            elif side is not None and side == state.stable_side:
                state.pending_crossing = False

            state.anchor = anchor
            state.last_seen_frame = frame_index

        self._last_frame = frame_index
        self._last_timestamp = timestamp_seconds
        return tuple(events)

    def reset(self) -> None:
        """Clear track and count state for a fresh video/job."""
        self._tracks.clear()
        self._recent_crossings.clear()
        self._last_frame = -1
        self._last_timestamp = -1.0
        self.in_count = 0
        self.out_count = 0


def _validate_point(point: Point, label: str) -> None:
    if len(point) != 2 or not all(isfinite(value) for value in point):
        raise ValueError(f"{label} must contain two finite coordinates")
