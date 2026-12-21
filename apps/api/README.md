# Footfall API

The API accepts MP4 uploads, validates their metadata, runs asynchronous YOLO + ByteTrack processing, and serves the annotated MP4 and crossing events. For setup, API flow and the folder map, see the repository [README](../../README.md) and [architecture notes](../../docs/architecture-and-counting.md).

Run from this directory:

```powershell
python -m uvicorn app.main:app --reload --port 8000
```

The project root supplies `yolo11n.pt`. `FFMPEG_PATH` can point to FFmpeg when it is not on `PATH`; `FFPROBE_PATH` can point to ffprobe. Temporary uploads and results default to the system temp directory.
