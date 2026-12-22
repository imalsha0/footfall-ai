# Streamlit deployment

This entry point reuses the existing `VideoValidation`, `JobManager`, YOLO/ByteTrack processor, and counting rules. It provides an upload, normalized line endpoint controls, entry direction, crossing buffer, a same-track/same-direction repeat-count cooldown, progress, annotated playback, totals, and timestamped events.

The repeat-count cooldown suppresses another crossing with the same tracker ID and direction during the selected time interval. Opposite-direction crossings remain countable. Set the cooldown to `0` to disable it. If ByteTrack assigns a different ID to the same person, this setting cannot link those IDs; it is not person re-identification.

## Streamlit Community Cloud

1. Connect the GitHub repository to Streamlit Community Cloud.
2. Choose the repository's `main` branch and `apps/streamlit/app.py` as the entry point.
3. Deploy. Dependencies are in the root `requirements.txt`; FFmpeg packages are in `packages.txt`.

Community Cloud has limited shared resources and may hibernate an unused app. Video uploads and job files are temporary; they are removed by the existing one-hour expiry cleanup or when the service restarts. The hosted app should be treated as a demo, not durable storage.
