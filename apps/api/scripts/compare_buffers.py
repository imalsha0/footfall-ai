"""Run paired YOLO11n CPU crossing-buffer comparisons on authorized local footage.

The two runs differ only in deadband width. This script reports observed events,
not accuracy; independently verified labels are required for accuracy metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import threading
from pathlib import Path

try:
    import psutil
except ImportError:  # Optional local measurement helper, not an app dependency.
    psutil = None

from app.vision.video_processor import BoundaryConfig, VideoProcessor


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", required=True, help="non-sensitive clip alias")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--a", required=True, nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--b", required=True, nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--entry-direction", choices=("positive_to_negative", "negative_to_positive"), required=True)
    parser.add_argument("--baseline-buffer", type=float, default=12)
    parser.add_argument("--revised-buffer", type=float, default=6)
    parser.add_argument("--order", choices=("baseline_first", "revised_first"), default="baseline_first")
    parser.add_argument("--ffmpeg", type=Path, default=os.environ.get("FFMPEG_PATH"))
    args = parser.parse_args()
    source = args.input.resolve()
    weights = args.weights.resolve()
    output_dir = args.output_dir.resolve()
    if not source.is_file() or not weights.is_file():
        parser.error("input video and model weights must both exist")
    if not args.ffmpeg:
        parser.error("pass --ffmpeg or set FFMPEG_PATH")
    output_dir.mkdir(parents=True, exist_ok=True)
    positive_to_negative_is_in = args.entry_direction == "positive_to_negative"
    outputs = []
    variants = [("baseline", args.baseline_buffer), ("revised", args.revised_buffer)]
    if args.order == "revised_first":
        variants.reverse()
    for name, buffer_px in variants:
        destination = output_dir / f"{args.clip}-{name}.mp4"
        event_file = output_dir / f"{args.clip}-{name}.events.json"
        boundary = BoundaryConfig(
            start=tuple(args.a),
            end=tuple(args.b),
            deadband_fraction_of_height=0,
            positive_to_negative_is_in=positive_to_negative_is_in,
            deadband_px=buffer_px,
        )
        processor = VideoProcessor(weights, ffmpeg=args.ffmpeg)
        peak_rss = [psutil.Process().memory_info().rss] if psutil else [None]
        stop_sampler = threading.Event()
        sampler = None
        if psutil:
            def sample_memory() -> None:
                process = psutil.Process()
                while not stop_sampler.wait(0.25):
                    peak_rss[0] = max(peak_rss[0], process.memory_info().rss)
            sampler = threading.Thread(target=sample_memory, daemon=True)
            sampler.start()
        result = processor.process(source, destination, boundary, event_file)
        stop_sampler.set()
        if sampler:
            sampler.join()
        outputs.append({
            "configuration": name,
            "buffer_px": buffer_px,
            "frame_count": result.frame_count,
            "fps": result.fps,
            "resolution": [result.width, result.height],
            "counts": {"in": result.in_count, "out": result.out_count},
            "events": [
                {"time_ms": round(event.timestamp_seconds * 1000), "frame_index": event.frame_index,
                 "track_id": event.track_id, "direction": event.direction.value.upper()}
                for event in result.events
            ],
            "model_load_seconds": result.model_load_seconds,
            "inference_tracking_seconds": result.inference_tracking_seconds,
            "total_processing_seconds": result.total_seconds,
            "effective_fps": result.effective_fps,
            "peak_process_rss_mb": round(peak_rss[0] / (1024 * 1024), 1) if peak_rss[0] is not None else None,
            "annotated_video": destination.name,
            "events_json": event_file.name,
        })
    report = {
        "clip_alias": args.clip,
        "source_name": source.name,
        "source_sha256": digest(source),
        "model_name": weights.name,
        "model_sha256": digest(weights),
        "tracker": "bytetrack.yaml",
        "device": "cpu",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "boundary": {"a": args.a, "b": args.b, "entry_direction": args.entry_direction},
        "interpretation": "Observed system output only; no ground-truth accuracy claim.",
        "runs": outputs,
    }
    report_path = output_dir / f"{args.clip}-comparison.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report_path)
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
