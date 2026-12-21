"""Validated request and response schemas for the local API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PointSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class BoundarySchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    a: PointSchema
    b: PointSchema
    entry_direction: Literal["positive_to_negative", "negative_to_positive"]
    buffer_px: float = Field(default=6, ge=0, le=120)
    @model_validator(mode="after")
    def endpoints_must_differ(self) -> "BoundarySchema":
        if self.a == self.b:
            raise ValueError("boundary endpoints must be distinct")
        return self


class CreateJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_id: str = Field(min_length=32, max_length=32, pattern=r"^[a-f0-9]{32}$")
    boundary: BoundarySchema


class UploadResponse(BaseModel):
    video_id: str
    width: int
    height: int
    duration_ms: int
    size_bytes: int
    preview_url: str


class UploadLimitsResponse(BaseModel):
    max_upload_bytes: int
    max_request_bytes: int
    max_duration_seconds: float
    max_width: int
    max_height: int


class JobAcceptedResponse(BaseModel):
    job_id: str
    status: Literal["queued"]


class JobStatusResponse(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "encoding", "completed", "failed"]
    progress: float | None
    stage: str
    error: dict[str, str] | None = None


class EventResponse(BaseModel):
    time_ms: int
    frame_index: int
    track_id: int
    direction: Literal["IN", "OUT"]


class ResultResponse(BaseModel):
    video_url: str
    duration_ms: int
    processing_ms: int
    environment: dict[str, str]
    events: list[EventResponse]
    totals: dict[str, int]
    frame_count: int
    fps: float
    width: int
    height: int
    person_detections: int
    unique_track_ids: list[int]
