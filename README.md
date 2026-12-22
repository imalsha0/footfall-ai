# Footfall AI

Footfall AI counts people crossing a user placed line in an uploaded MP4. It uses a pretrained YOLO person detector and ByteTrack IDs, then shows the annotated video and IN/OUT totals.

## Run locally

Requirements: Python 3.12, Node.js 20.19+ or 22.12+, FFmpeg with `ffprobe` available on `PATH`, and the `yolo11n.pt` model file in the repository root. The model is the only runtime model dependency; no training step is needed.

From the repository root, install the API and web dependencies:

```powershell
cd apps/api
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-cpu.txt
cd ..\..
npm install
```

Run the API and web app in separate terminals:

```powershell
cd apps/api
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --reload --port 8000
```

```powershell
npm run dev
```

Open the URL printed by Vite, usually `http://localhost:5173`. The API uses temporary folders under the system temp directory and removes expired jobs. Set `FOOTFALL_MODEL_WEIGHTS` or `FOOTFALL_DATA_DIR` to use a different model or storage location.

## How one analysis works

1. The browser sends an MP4 to `POST /api/v1/videos`. The API validates the file with `ffprobe` and returns a preview image and video dimensions.
2. The user places endpoints A and B on the preview, chooses the IN direction and sets a small crossing buffer.
3. `POST /api/v1/jobs` starts a background job. The API creates a fresh YOLO model and tracker state for that upload.
4. Each frame is processed with YOLO person class `0` and ByteTrack. The bottom-center of each tracked bounding box is used as the person's ground-contact estimate.
5. The line counter confirms a crossing only after the same track moves from one side of the buffer to the other. It records an event and increments IN or OUT. The Streamlit app can also suppress repeated same-direction crossings for the same tracker ID during a configurable cooldown; opposite-direction crossings remain countable.
6. The API writes an H.264 annotated MP4 and timestamped event data. The browser polls job status, then updates totals as the reviewer seeks through the result.

See [the architecture and counting notes](docs/architecture-and-counting.md) for a guided tour of the folders and the exact crossing rule.

## Verify locally

From the repository root:

```powershell
cd apps/api
.\.venv\Scripts\python.exe -m pytest -q
cd ..\..
node --test apps/web/src/logic.test.mjs apps/web/src/api-core.test.mjs apps/web/src/upload-limits.test.mjs
npm run build
```

## Project layout

```text
apps/
  api/
    app/api/          HTTP routes and upload-size middleware
    app/schemas/      Request and response validation
    app/services/     Settings, upload validation, jobs and API errors
    app/vision/       YOLO/ByteTrack video processing and line counter
    tests/            API, counting and processor tests
  web/
    src/App.tsx       Main upload, line setup and results screen
    src/api.ts        Typed API calls
    src/logic.js      Timeline and coordinate helpers
    src/styles.css    Interface styling
docs/                 Architecture notes and assessment test report template
yolo11n.pt            Pretrained model weights used at runtime
```

## Assessment limits and evidence

The API accepts MP4 uploads up to 50 MB, 180 seconds, and 1280×720 pixels by default. These defaults exceed the assessment's minimum clip size and duration. Limits can be changed with `FOOTFALL_MAX_UPLOAD_BYTES`, `FOOTFALL_MAX_DURATION_SECONDS`, `FOOTFALL_MAX_WIDTH`, and `FOOTFALL_MAX_HEIGHT`.

The test suite uses synthetic tracks to check direction, completed crossings, reversals, gaps, resets and API behavior. A real-footage expected-versus-actual report for at least two clips still needs independently checked event labels; do not present synthetic tests as accuracy results. Use [the test report template](docs/test-report-template.md) to record clip aliases, expected and observed counts, processing time, hardware, and failure cases.

## AI and external code disclosure

ChatGPT assisted with the initial project scaffold, application code, tests and documentation. The candidate should review and be able to explain the current code, especially `apps/api/app/vision/counter.py`, `apps/api/app/vision/video_processor.py`, and `apps/api/app/services/job_manager.py`. The crossing logic confirms line intersections, determines IN/OUT direction and can suppress same-track, same-direction repeats during a configurable cooldown. The pretrained YOLO weights are the external model dependency. No reference-video ground truth or accuracy result is claimed in this repository yet.
