# Architecture and counting rule

This note follows one request through the project. Start here when preparing to explain the implementation.

## Responsibilities by folder

| Location | Responsibility | Interview explanation |
| --- | --- | --- |
| `apps/web/src/App.tsx` | Upload flow, draggable line, direction and buffer controls, job polling, result playback | “The browser lets the evaluator define the line and reviews timestamped results.” |
| `apps/web/src/api.ts` | Typed calls to the API | “This is the boundary between the React screen and HTTP.” |
| `apps/web/src/logic.js` | Pure timeline and coordinate helpers | “These functions have no React or network state.” |
| `apps/api/app/api/routes.py` | Versioned upload, job, status and result routes | “Routes validate requests and delegate the work.” |
| `apps/api/app/schemas/api.py` | Pydantic request and response models | “Invalid coordinates or unsupported request fields are rejected here.” |
| `apps/api/app/services/video_validation.py` | MP4 metadata and upload validation | “The file is checked before inference starts.” |
| `apps/api/app/services/job_manager.py` | Background jobs, bounded concurrency and temporary file lifetime | “Long CPU inference does not hold the upload request open.” |
| `apps/api/app/vision/video_processor.py` | YOLO/ByteTrack frame loop and annotated MP4 output | “It turns each frame into tracked person anchors and passes them to the counter.” |
| `apps/api/app/vision/counter.py` | Per-track crossing state and event generation | “This owns the counting rule, independent from model inference.” |

## Crossing rule

The browser sends two normalized endpoints, A and B. The API converts them to source-frame pixels. The configured buffer creates a deadband around that finite line segment.

For each detected person, YOLO supplies a box and ByteTrack supplies an ID. The processor uses the bottom-center of the box as the ground-contact estimate and sends one anchor per visible track and frame to `LineCounter`.

The counter remembers the last stable side for each track ID:

1. A track must first be observed clearly outside the buffer on one side. Starting inside the buffer does not count.
2. While the anchor is inside the buffer, its previous stable side is retained. Touching or jittering around the line does not create an event.
3. The observed movement must intersect the finite A–B segment. Movement across the infinite extension past either endpoint is ignored.
4. The anchor must later be observed clearly outside the opposite edge. Only then is one crossing event recorded for that track.
5. Returning to the starting side before reaching the opposite stable side clears the pending crossing. This avoids counting an approach that turns back.
6. A gap longer than 12 frames expires that track's state. A later detection with the same ID starts fresh instead of inferring a crossing across the long gap.
7. The configured side direction maps the confirmed change to IN or OUT. The same track can produce another event after it makes a later confirmed crossing in the other direction.

Each event stores the track ID, direction, frame index and video timestamp. The browser calculates the displayed totals from events at or before the current playback time, so seeking backward also moves the totals backward.

## Limits to explain honestly

- ByteTrack IDs are not a guarantee of a person's identity. A missed detection, long occlusion, or ID switch can split or merge a person's path and affect counts.
- The bottom-center of a rectangular box approximates foot position; it is less precise when the feet are hidden or boxes overlap.
- A larger buffer reduces jitter near the line but can miss a person who disappears before reaching the far edge. A smaller buffer confirms sooner but is more sensitive to box motion.
- The finite segment check avoids counting movement far beyond the line endpoints, but the evaluator must place the line across the actual walkway.
- Counts describe confirmed track crossings, not unique people over an entire video. One person entering and later leaving may create one IN and one OUT event.
- CPU processing and H.264 encoding add delay. The API reports progress and final processing time; playback is available after processing completes.

## Useful code-reading order

1. `apps/api/app/vision/counter.py` — state and event rule.
2. `apps/api/app/vision/video_processor.py` — how model results become anchors and video output.
3. `apps/api/app/services/job_manager.py` — asynchronous lifecycle and cleanup.
4. `apps/api/app/api/routes.py` and `apps/api/app/schemas/api.py` — request and result contract.
5. `apps/web/src/App.tsx` — user interaction and event timeline display.

## AI assistance disclosure

ChatGPT assisted with the initial scaffold, code, tests and documentation. The candidate should inspect and understand each file before submission and describe the changes made during review. The app uses pretrained `yolo11n.pt`; no custom model training is part of this project.
