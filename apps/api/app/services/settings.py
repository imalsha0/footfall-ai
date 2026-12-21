"""Application configuration for local temporary video jobs."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


def _find_tool(name: str) -> Path | None:
    found = shutil.which(name)
    if found:
        return Path(found)
    if sys.platform == "win32":
        package_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        executable = f"{name}.exe"
        for folder in package_root.glob("Gyan.FFmpeg.Shared*"):
            matches = sorted(folder.glob(f"ffmpeg-*/bin/{executable}"), reverse=True)
            if matches:
                return matches[0]
    return None


@dataclass(frozen=True, slots=True)
class AppSettings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("FOOTFALL_DATA_DIR", Path(tempfile.gettempdir()) / "footfall-ai-api")))
    model_weights: Path = field(default_factory=lambda: Path(os.environ.get("FOOTFALL_MODEL_WEIGHTS", Path(__file__).resolve().parents[4] / "yolo11n.pt")))
    ffmpeg_path: Path | None = field(default_factory=lambda: Path(os.environ["FFMPEG_PATH"]) if os.environ.get("FFMPEG_PATH") else _find_tool("ffmpeg"))
    ffprobe_path: Path | None = field(default_factory=lambda: Path(os.environ["FFPROBE_PATH"]) if os.environ.get("FFPROBE_PATH") else _find_tool("ffprobe"))
    max_upload_bytes: int = field(default_factory=lambda: int(os.environ.get("FOOTFALL_MAX_UPLOAD_BYTES", "50000000")))
    max_request_bytes: int = field(default_factory=lambda: int(os.environ.get("FOOTFALL_MAX_REQUEST_BYTES", str(int(os.environ.get("FOOTFALL_MAX_UPLOAD_BYTES", "50000000")) + 131_072))))
    max_duration_seconds: float = field(default_factory=lambda: float(os.environ.get("FOOTFALL_MAX_DURATION_SECONDS", "180")))
    max_width: int = field(default_factory=lambda: int(os.environ.get("FOOTFALL_MAX_WIDTH", "1280")))
    max_height: int = field(default_factory=lambda: int(os.environ.get("FOOTFALL_MAX_HEIGHT", "720")))
    # Bounds validation work while covering three minutes at up to 60 FPS.
    max_frame_count: int = field(default_factory=lambda: int(os.environ.get("FOOTFALL_MAX_FRAME_COUNT", str(round(float(os.environ.get("FOOTFALL_MAX_DURATION_SECONDS", "180")) * 60)))))
    encoding_timeout_seconds: float = field(default_factory=lambda: float(os.environ.get("FOOTFALL_ENCODING_TIMEOUT_SECONDS", "3600")))
    max_concurrent_jobs: int = 1
    ttl_seconds: int = 3600

    def __post_init__(self) -> None:
        if self.max_upload_bytes < 1 or self.max_request_bytes < self.max_upload_bytes + 1 or self.max_width < 2 or self.max_height < 2:
            raise ValueError("upload and request limits are inconsistent")
        if self.max_duration_seconds <= 0 or self.max_frame_count < 1 or self.encoding_timeout_seconds <= 0 or self.max_concurrent_jobs < 1 or self.ttl_seconds < 1:
            raise ValueError("duration, frame, timeout, concurrency and TTL settings must be positive")
        if self.ffprobe_path is None and self.ffmpeg_path is not None:
            sibling = self.ffmpeg_path.with_name("ffprobe.exe" if self.ffmpeg_path.suffix.lower() == ".exe" else "ffprobe")
            if sibling.is_file():
                object.__setattr__(self, "ffprobe_path", sibling)
