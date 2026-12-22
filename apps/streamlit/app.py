"""Streamlit Community Cloud entry point for Footfall AI."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[2]
API_ROOT = PROJECT_ROOT / "apps" / "api"
sys.path.insert(0, str(API_ROOT))

from app.services.errors import APIError  # noqa: E402
from app.services.job_manager import JobManager  # noqa: E402
from app.services.settings import AppSettings  # noqa: E402
from app.services.video_validation import VideoValidationError, validate_mp4  # noqa: E402
from app.vision.video_processor import BoundaryConfig, VideoProcessor  # noqa: E402


st.set_page_config(page_title="Footfall AI", page_icon="🚶", layout="wide")


@st.cache_resource
def runtime() -> tuple[AppSettings, JobManager]:
    settings = AppSettings()
    manager = JobManager(
        settings.data_dir,
        lambda: VideoProcessor(
            settings.model_weights,
            ffmpeg=settings.ffmpeg_path,
            timeout_seconds=settings.encoding_timeout_seconds,
        ),
        max_concurrent_jobs=1,
        ttl_seconds=settings.ttl_seconds,
    )
    return settings, manager


settings, manager = runtime()


def counting_line_preview(
    image_path: Path,
    start: tuple[float, float],
    end: tuple[float, float],
) -> Image.Image:
    """Draw the current normalized counting line over the first video frame."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    point_a = (round(start[0] * (width - 1)), round(start[1] * (height - 1)))
    point_b = (round(end[0] * (width - 1)), round(end[1] * (height - 1)))
    stroke = max(4, round(min(width, height) * 0.009))
    radius = max(8, round(min(width, height) * 0.018))

    # A dark outline keeps the yellow boundary visible over both bright and dark frames.
    draw.line((point_a, point_b), fill="#101010", width=stroke + 4)
    draw.line((point_a, point_b), fill="#FFD400", width=stroke)
    for point, color, label in ((point_a, "#00E676", "A"), (point_b, "#FF5252", "B")):
        x, y = point
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=color,
            outline="#101010",
            width=max(2, stroke // 2),
        )
        draw.text((x + radius + 3, y - radius), label, fill="#FFFFFF", stroke_width=2, stroke_fill="#101010")
    return image

st.title("Footfall AI")
st.caption("Upload an MP4, place a counting line, and review tracked IN and OUT crossings.")

with st.sidebar:
    st.subheader("Limits")
    st.write(f"MP4 up to {settings.max_upload_bytes // 1_000_000} MB")
    st.write(f"Duration up to {settings.max_duration_seconds:g} seconds")
    st.write(f"Resolution up to {settings.max_width} × {settings.max_height}")
    st.caption("Uploaded videos and results are temporary and may be removed after inactivity.")

uploaded_file = st.file_uploader("Choose an MP4 video", type=["mp4"])

if uploaded_file is not None:
    st.write(f"Selected: **{uploaded_file.name}** · {uploaded_file.size / 1_000_000:.1f} MB")
    if st.button("Validate video", type="primary", key="validate-video"):
        if uploaded_file.size > settings.max_upload_bytes:
            st.error(f"The video exceeds the {settings.max_upload_bytes / 1_000_000:g} MB limit.")
        elif not uploaded_file.name.lower().endswith(".mp4"):
            st.error("Please choose an MP4 video.")
        elif settings.ffprobe_path is None:
            st.error("FFmpeg and ffprobe are unavailable in this app environment.")
        else:
            video_id = uuid.uuid4().hex
            video_dir = manager.video_root / video_id
            video_dir.mkdir(parents=False, exist_ok=False)
            source_path = video_dir / "source.mp4"
            preview_path = video_dir / "preview.jpg"
            source_path.write_bytes(uploaded_file.getvalue())
            try:
                metadata = validate_mp4(
                    source_path,
                    preview_path,
                    ffprobe=settings.ffprobe_path,
                    max_duration_seconds=settings.max_duration_seconds,
                    max_frame_count=settings.max_frame_count,
                    max_width=settings.max_width,
                    max_height=settings.max_height,
                )
                manager.register_video(
                    video_id,
                    video_dir,
                    source_path,
                    preview_path,
                    metadata.width,
                    metadata.height,
                    metadata.duration_ms,
                    uploaded_file.size,
                )
                st.session_state.video_id = video_id
                st.session_state.job_id = None
                st.success(
                    f"Video ready: {metadata.width} × {metadata.height}, "
                    f"{metadata.duration_ms / 1000:.1f} seconds."
                )
                st.rerun()
            except VideoValidationError as exc:
                source_path.unlink(missing_ok=True)
                preview_path.unlink(missing_ok=True)
                video_dir.rmdir()
                st.error(str(exc))

video_id = st.session_state.get("video_id")
if video_id:
    try:
        video = manager.get_video(video_id)
    except APIError:
        st.session_state.video_id = None
        st.session_state.job_id = None
        st.warning("This upload expired. Please validate the video again.")
        st.stop()

    st.subheader("Counting line")
    preview_col, settings_col = st.columns([1.45, 1])
    with settings_col:
        st.markdown("Adjust the endpoints here and watch the yellow counting line move on the video frame.")
        st.caption("Coordinates are frame fractions: 0 is the left/top edge and 1 is the right/bottom edge.")
        a_col, b_col = st.columns(2)
        with a_col:
            st.markdown("**Endpoint A**")
            ax = st.number_input("A · X", 0.0, 1.0, 0.10, 0.01, key="ax")
            ay = st.number_input("A · Y", 0.0, 1.0, 0.50, 0.01, key="ay")
        with b_col:
            st.markdown("**Endpoint B**")
            bx = st.number_input("B · X", 0.0, 1.0, 0.90, 0.01, key="bx")
            by = st.number_input("B · Y", 0.0, 1.0, 0.50, 0.01, key="by")
        entry_direction = st.selectbox("Direction counted as IN", ["+ side to − side", "− side to + side"])
        buffer_px = st.number_input("Crossing buffer (source pixels)", 0, 120, 6, 1)
        repeat_cooldown = st.number_input(
            "Repeat-count cooldown (same track and direction, seconds)",
            min_value=0.0,
            max_value=30.0,
            value=2.0,
            step=0.5,
            help="A repeated crossing by the same tracker ID in the same direction is ignored during this interval. Opposite-direction crossings still count. Set to 0 to disable.",
        )
        st.caption("Same-direction repeats for one track ID are ignored during this interval. Opposite-direction crossings still count.")
    with preview_col:
        preview = counting_line_preview(video.preview_path, (ax, ay), (bx, by))
        st.image(preview, caption="Yellow line = counting boundary · A and B = endpoints", use_container_width=True)
    with settings_col:
        if st.button("Analyze video", type="primary", key="analyze-video", disabled=bool(st.session_state.get("job_id"))):
            try:
                boundary = BoundaryConfig(
                    start=(ax, ay),
                    end=(bx, by),
                    deadband_px=float(buffer_px),
                    positive_to_negative_is_in=entry_direction == "+ side to − side",
                    same_direction_cooldown_seconds=float(repeat_cooldown),
                )
                job = manager.submit(video_id, boundary)
                st.session_state.job_id = job.job_id
                st.rerun()
            except (APIError, ValueError) as exc:
                st.error(str(exc))

job_id = st.session_state.get("job_id")
if job_id:
    @st.fragment(run_every="1s")
    def show_job(job_id: str) -> None:
        try:
            job = manager.get_job(job_id)
        except APIError:
            st.warning("This analysis expired. Validate the video and start again.")
            return

        if job.status in {"queued", "processing", "encoding"}:
            st.subheader("Analysis in progress")
            st.progress(job.progress or 0.0)
            stage = "Waiting for the processing slot" if job.status == "queued" else (
                "Preparing the annotated video" if job.status == "encoding" else "Detecting and tracking people"
            )
            st.write(stage)
            return

        if job.status == "failed" or job.summary is None:
            st.error("Video processing failed. Check the video and try again.")
            return

        summary = job.summary
        st.subheader("Analysis result")
        in_col, out_col, time_col = st.columns(3)
        in_col.metric("IN", summary.in_count)
        out_col.metric("OUT", summary.out_count)
        time_col.metric("Analysis time", f"{(job.processing_ms or 0) / 1000:.1f} s")
        st.video(Path(summary.annotated_video).read_bytes())
        st.caption(
            f"Model: {Path(summary.weights).name} · ByteTrack · CPU · "
            f"{summary.width} × {summary.height} · {summary.frame_count} frames"
        )
        if summary.events:
            st.markdown("**Timestamped crossings**")
            st.dataframe(
                [
                    {
                        "Time (s)": round(event.timestamp_seconds, 2),
                        "Direction": event.direction.value.upper(),
                        "Track ID": event.track_id,
                        "Frame": event.frame_index,
                    }
                    for event in summary.events
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No completed line crossings were detected in this video.")

    show_job(job_id)
