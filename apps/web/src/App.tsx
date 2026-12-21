import { useCallback, useEffect, useRef, useState } from 'react'
import { assetUrl, createJob, getJob, getResult, getUploadLimits, uploadVideo, type BoundaryRequest, type Job, type Result, type Upload, type UploadLimits } from './api'
import { countsAt, createEntryArrow, freshAnalysisSnapshot, mapClientToNormalized, reverseEntryDirection } from './logic.js'
import { uploadDurationError, uploadSizeError } from './upload-limits.js'

type Point = { x: number; y: number }
type ControlName = 'a' | 'b'
const DEFAULT_A: Point = { x: 0.15, y: 0.5 }
const DEFAULT_B: Point = { x: 0.85, y: 0.5 }
const DEFAULT_LIMITS: UploadLimits = { max_upload_bytes: 50_000_000, max_request_bytes: 50_131_072, max_duration_seconds: 180, max_width: 1280, max_height: 720 }

function formatBytes(value: number) { return `${(value / 1_000_000).toFixed(1)} MB` }
function formatDuration(ms: number) { return `${(ms / 1000).toFixed(1)} s` }
function formatLimitDuration(seconds: number) { return seconds >= 60 && Number.isInteger(seconds / 60) ? `${seconds / 60} min` : `${seconds} sec` }
function formatTime(ms: number) { const seconds = Math.floor(ms / 1000); return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}` }

export default function App() {
  const [upload, setUpload] = useState<Upload | null>(null)
  const [limits, setLimits] = useState<UploadLimits>(DEFAULT_LIMITS)
  const [fileName, setFileName] = useState('')
  const [fileSize, setFileSize] = useState(0)
  const [boundary, setBoundary] = useState<BoundaryRequest>({ a: DEFAULT_A, b: DEFAULT_B, entry_direction: 'positive_to_negative', buffer_px: 6 })
  const [job, setJob] = useState<Job | null>(null)
  const [result, setResult] = useState<Result | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [videoTimeMs, setVideoTimeMs] = useState(0)
  const [dragging, setDragging] = useState<ControlName | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const [announcement, setAnnouncement] = useState('')
  const pickerRef = useRef<HTMLInputElement>(null)
  const frameRef = useRef<HTMLDivElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const generation = useRef(0)
  const submitGuard = useRef(false)
  const controllers = useRef(new Set<AbortController>())
  const currentCounts = result ? countsAt(result.events, videoTimeMs) : { in: 0, out: 0 }
  const entryArrow = upload ? createEntryArrow(boundary.a, boundary.b, boundary.entry_direction, upload.width, upload.height) : null

  const controller = () => { const value = new AbortController(); controllers.current.add(value); return value }
  const finishController = (value: AbortController) => controllers.current.delete(value)

  useEffect(() => () => { controllers.current.forEach((request) => request.abort()); controllers.current.clear() }, [])

  useEffect(() => {
    const request = controller()
    getUploadLimits(request.signal).then(setLimits).catch(() => { /* retain documented defaults while offline */ }).finally(() => finishController(request))
    return () => { request.abort(); finishController(request) }
  }, [])

  const resetForNewVideo = useCallback(() => {
    generation.current += 1
    controllers.current.forEach((item) => item.abort())
    controllers.current.clear()
    const fresh = freshAnalysisSnapshot()
    setUpload(fresh.upload); setFileName(fresh.fileName); setFileSize(fresh.fileSize); setJob(fresh.job); setResult(fresh.result); setError(fresh.error); setBusy(fresh.busy); setVideoTimeMs(fresh.videoTimeMs)
    setBoundary({ a: DEFAULT_A, b: DEFAULT_B, entry_direction: 'positive_to_negative', buffer_px: 6 })
    if (videoRef.current) { videoRef.current.pause(); videoRef.current.removeAttribute('src'); videoRef.current.load() }
  }, [])

  const acceptFile = async (file?: File) => {
    if (!file) return
    resetForNewVideo()
    const token = generation.current
    setFileName(file.name); setFileSize(file.size)
    if (!file.name.toLowerCase().endsWith('.mp4') || (file.type && !['video/mp4', 'application/octet-stream'].includes(file.type))) { setError('Choose an MP4 video file.'); return }
    const sizeError = uploadSizeError(file.size, limits.max_upload_bytes)
    if (sizeError) { setError(sizeError); return }
    if (file.size === 0) { setError('This file is empty. Choose another MP4.'); return }
    setBusy(true); setError('')
    const request = controller()
    try {
      const metadata = await uploadVideo(file, request.signal)
      if (generation.current !== token) return
      const durationError = uploadDurationError(metadata.duration_ms, limits.max_duration_seconds * 1000)
      if (durationError || metadata.width > limits.max_width || metadata.height > limits.max_width || (metadata.width > limits.max_height && metadata.height > limits.max_height)) {
        setError(durationError ?? `The video must be no larger than ${limits.max_width}×${limits.max_height}.`); return
      }
      setUpload(metadata); setAnnouncement(`Video ready: ${metadata.width} by ${metadata.height}, ${formatDuration(metadata.duration_ms)}.`)
    } catch (cause) {
      if (generation.current !== token || (cause instanceof DOMException && cause.name === 'AbortError')) return
      setError(cause instanceof Error ? cause.message : 'Video upload failed.')
    } finally { finishController(request); if (generation.current === token) setBusy(false) }
  }

  const onDrop = (event: React.DragEvent) => { event.preventDefault(); setDragOver(false); void acceptFile(event.dataTransfer.files[0]) }
  const setControlPoint = (name: ControlName, point: Point) => {
    setBoundary((current) => ({ ...current, [name]: point }))
  }
  const updatePointer = (event: React.PointerEvent<SVGSVGElement>) => {
    if (!dragging || !upload || !frameRef.current) return
    const point = mapClientToNormalized(event.clientX, event.clientY, frameRef.current.getBoundingClientRect(), upload.width, upload.height)
    if (point) setControlPoint(dragging, point)
  }
  const beginDrag = (name: ControlName, event: React.PointerEvent<SVGElement>) => {
    setDragging(name)
    event.currentTarget.ownerSVGElement?.setPointerCapture(event.pointerId)
  }
  const reverseDirection = () => {
    const direction = reverseEntryDirection(boundary.entry_direction)
    setBoundary((current) => ({ ...current, entry_direction: direction }))
  }
  const pointKeyDown = (name: ControlName, point: Point, event: React.KeyboardEvent<SVGGElement>) => {
    const delta = event.shiftKey ? .05 : .01
    const next = { ...point }
    if (event.key === 'ArrowLeft') next.x -= delta
    else if (event.key === 'ArrowRight') next.x += delta
    else if (event.key === 'ArrowUp') next.y -= delta
    else if (event.key === 'ArrowDown') next.y += delta
    else return
    event.preventDefault()
    setControlPoint(name, { x: Math.max(0, Math.min(1, next.x)), y: Math.max(0, Math.min(1, next.y)) })
  }

  const submit = async () => {
    if (!upload || submitGuard.current || busy || (job && !['completed', 'failed'].includes(job.status))) return
    if (boundary.a.x === boundary.b.x && boundary.a.y === boundary.b.y) { setError('Move endpoint A or B so the counting line has a direction.'); return }
    submitGuard.current = true
    setBusy(true); setError(''); setResult(null); setVideoTimeMs(0)
    const token = generation.current
    const request = controller()
    try {
      const accepted = await createJob(upload.video_id, boundary, request.signal)
      if (generation.current === token) setJob({ job_id: accepted.job_id, status: 'queued', progress: 0, stage: 'queued', error: null })
    } catch (cause) {
      if (generation.current === token) setError(cause instanceof Error ? cause.message : 'Could not start analysis.')
    } finally { submitGuard.current = false; finishController(request); if (generation.current === token) setBusy(false) }
  }

  useEffect(() => {
    if (!job || ['completed', 'failed'].includes(job.status)) return
    let active = true
    let timer = 0
    const effectControllers = new Set<AbortController>()
    const effectController = () => { const value = controller(); effectControllers.add(value); return value }
    const poll = async () => {
      const request = effectController()
      try {
        const latest = await getJob(job.job_id, request.signal)
        if (!active) return
        if (latest.status === 'completed') {
          const resultRequest = effectController()
          try { const completed = await getResult(job.job_id, resultRequest.signal); if (active) { setJob(latest); setResult(completed); setVideoTimeMs(0); setAnnouncement('Analysis complete. Annotated video is ready.') } }
          catch (cause) { if (active) setError(cause instanceof Error ? cause.message : 'Could not retrieve results.') }
          finally { finishController(resultRequest); effectControllers.delete(resultRequest) }
        } else {
          setJob(latest)
          if (latest.status === 'failed') setError(latest.error?.message ?? 'Analysis failed. Try another video.')
          else timer = window.setTimeout(poll, 900)
        }
      } catch (cause) {
        if (active && !(cause instanceof DOMException && cause.name === 'AbortError')) { setError(cause instanceof Error ? cause.message : 'Connection to the processing job was lost.'); timer = window.setTimeout(poll, 2500) }
      } finally { finishController(request); effectControllers.delete(request) }
    }
    timer = window.setTimeout(poll, 350)
    return () => { active = false; window.clearTimeout(timer); effectControllers.forEach((request) => { request.abort(); finishController(request) }); effectControllers.clear() }
  }, [job?.job_id, job?.status])

  const statusLabel = job ? job.status === 'processing' ? 'Processing video' : job.status === 'encoding' ? 'Encoding playback video' : job.status[0].toUpperCase() + job.status.slice(1) : ''

  return <div className="app-shell">
    <header className="topbar"><a className="brand" href="#workspace" aria-label="Footfall home"><span className="brand-mark" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M4 18h16M6 15l4-6 4 4 4-7" /></svg></span><span>footfall</span></a><div className="topbar-meta"><span className="service-dot" /> Local analysis workspace</div></header>
    <main id="workspace" className="workspace">
      <div className="workspace-heading"><div><p className="eyebrow">VIDEO ANALYSIS</p><h1>Footfall analysis</h1><p className="subheading">Upload a clip, set the crossing line, and review the result.</p></div>{upload && <button className="button button-quiet" onClick={resetForNewVideo}>New video</button>}</div>
      {error && <div className="notice notice-error" role="alert"><span aria-hidden="true">!</span><p>{error}</p><button onClick={() => setError('')} aria-label="Dismiss error">×</button></div>}
      <div className="analysis-layout">
        <section className="preview-column" aria-label="Video preview and results">
          <div className="section-label"><h2>{result ? 'Analysis result' : upload ? 'Video preview' : 'Video'}</h2>{upload && <span className="metadata-inline">{upload.width} × {upload.height} <span>·</span> {formatDuration(upload.duration_ms)}</span>}</div>
          {!upload && !result ? <div className={`dropzone ${dragOver ? 'dropzone-active' : ''}`} onDragOver={(event) => { event.preventDefault(); setDragOver(true) }} onDragLeave={() => setDragOver(false)} onDrop={onDrop}>
            <div className="upload-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M12 16V4m0 0L7 9m5-5 5 5M5 14v5h14v-5" /></svg></div><h3>{busy ? 'Validating video…' : 'Drop an MP4 video here'}</h3><p>Footage stays in this local workspace during analysis.</p><button className="button button-primary" onClick={() => pickerRef.current?.click()} disabled={busy}>Choose video</button><input ref={pickerRef} className="visually-hidden" type="file" accept="video/mp4,.mp4" onChange={(event) => { void acceptFile(event.currentTarget.files?.[0]); event.currentTarget.value = '' }} /><div className="file-limits">MP4 · up to {formatBytes(limits.max_upload_bytes)} · {formatLimitDuration(limits.max_duration_seconds)} · {limits.max_width}×{limits.max_height} max</div>
          </div> : result ? <div className="video-result"><video ref={videoRef} className="result-video" src={assetUrl(result.video_url)} controls playsInline preload="metadata" onTimeUpdate={(event) => setVideoTimeMs(event.currentTarget.currentTime * 1000)} onSeeking={(event) => setVideoTimeMs(event.currentTarget.currentTime * 1000)} onSeeked={(event) => setVideoTimeMs(event.currentTarget.currentTime * 1000)} onLoadedMetadata={(event) => setVideoTimeMs(event.currentTarget.currentTime * 1000)} onEnded={(event) => setVideoTimeMs(event.currentTarget.duration * 1000)} aria-label="Annotated footfall analysis video" /><div className="time-summary"><span>At <strong>{formatTime(videoTimeMs)}</strong> / {formatTime(result.duration_ms)}</span><span>Final totals <strong>{result.totals.in} IN</strong> · <strong>{result.totals.out} OUT</strong></span></div></div> : <div className="preview-frame-wrap">
            <div className="preview-frame" ref={frameRef} style={{ aspectRatio: `${upload!.width} / ${upload!.height}` }}>
              <img src={assetUrl(upload!.preview_url)} alt={`First frame of ${fileName}`} />
              <svg className="boundary-overlay" viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-label="Interactive counting line. Drag endpoint A or B to move it." onPointerMove={updatePointer} onPointerUp={() => setDragging(null)}>
                <line x1={boundary.a.x * 1000} y1={boundary.a.y * 1000} x2={boundary.b.x * 1000} y2={boundary.b.y * 1000} className="boundary-line" />
                <line x1={boundary.a.x * 1000} y1={boundary.a.y * 1000} x2={boundary.b.x * 1000} y2={boundary.b.y * 1000} className="boundary-hit-area" onPointerDown={(event) => { const box = frameRef.current?.getBoundingClientRect(); if (!box) return; const p = mapClientToNormalized(event.clientX, event.clientY, box, upload!.width, upload!.height); if (!p) return; beginDrag(Math.hypot(p.x - boundary.a.x, p.y - boundary.a.y) < Math.hypot(p.x - boundary.b.x, p.y - boundary.b.y) ? 'a' : 'b', event) }} />
                {(['a', 'b'] as const).map((name) => { const point = boundary[name]; return <g key={name} className={`line-handle ${dragging === name ? 'line-handle-active' : ''}`} role="slider" aria-label={`Counting line endpoint ${name.toUpperCase()}`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(point.x * 100)} aria-valuetext={`${Math.round(point.x * 100)} percent across, ${Math.round(point.y * 100)} percent down`} tabIndex={0} onPointerDown={(event) => beginDrag(name, event)} onKeyDown={(event) => pointKeyDown(name, point, event)}><circle cx={point.x * 1000} cy={point.y * 1000} r="24" /><text x={point.x * 1000} y={point.y * 1000 + 6}>{name.toUpperCase()}</text></g> })}
                {entryArrow && <g className="direction-arrow" transform={`translate(${(entryArrow.from.x + entryArrow.to.x) * 500} ${(entryArrow.from.y + entryArrow.to.y) * 500}) rotate(${Math.atan2(entryArrow.to.y - entryArrow.from.y, entryArrow.to.x - entryArrow.from.x) * 180 / Math.PI})`}><path d="M-22 0h44m-12-12 12 12-12 12" /></g>}
              </svg>
            </div><p className="preview-caption">Drag A or B to place the line. Keyboard: focus an endpoint and use arrow keys.</p>
          </div>}
          {upload && !result && <div className="uploaded-file"><span className="file-badge" aria-hidden="true">MP4</span><span className="filename" title={fileName}>{fileName}</span><span>{formatBytes(fileSize)}</span></div>}
          {result && <div className="count-row" aria-live="polite"><div className="count-box count-in"><span className="count-symbol" aria-hidden="true">↓</span><span className="count-label">IN <small>at {formatTime(videoTimeMs)}</small></span><strong>{currentCounts.in}</strong></div><div className="count-box count-out"><span className="count-symbol" aria-hidden="true">↑</span><span className="count-label">OUT <small>at {formatTime(videoTimeMs)}</small></span><strong>{currentCounts.out}</strong></div></div>}
          {result && <div className="result-details"><div><span>Analysis time</span><strong>{formatDuration(result.processing_ms)}</strong></div><div><span>Model</span><strong>{result.environment.model}</strong></div><div><span>Tracker</span><strong>ByteTrack</strong></div><div><span>Execution</span><strong>{result.environment.device} · {result.environment.runtime}</strong></div>{result.environment.host && <div><span>Host</span><strong>{result.environment.host}</strong></div>}</div>}
          {result && <p className="timeline-note">Counts follow timestamped crossings and update when you seek backward or forward.</p>}
        </section>
        <aside className="settings-panel" aria-label="Analysis settings">
          <div className="panel-heading"><h2>Counting setup</h2><span className="step-number">01</span></div>
          {!upload && <div className="panel-empty">Upload a video to configure its counting line.</div>}
          {upload && !result && <>
            <p className="panel-intro">Set the ground-contact crossing line over the path.</p>
            <div className="direction-field"><div><span className="field-label">Entry direction</span><span className="field-help">Choose which side counts as entering.</span></div><button className="button button-secondary" onClick={reverseDirection} aria-label="Reverse entry direction"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7h12l-3-3m1 13H5l3 3" /></svg>Reverse</button></div>
            <div className="direction-visual" aria-live="polite"><span className={boundary.entry_direction === 'positive_to_negative' ? 'direction-active' : ''}>+ side</span><svg viewBox="0 0 48 20" aria-hidden="true" style={{ transform: boundary.entry_direction === 'negative_to_positive' ? 'rotate(180deg)' : undefined }}><path d="M2 10h40m-8-7 8 7-8 7" /></svg><span className={boundary.entry_direction === 'negative_to_positive' ? 'direction-active' : ''}>− side</span><strong>IN</strong></div>
            <div className="coordinate-section"><div className="field-label">Line endpoints <span>normalized 0–1</span></div>{(['a', 'b'] as const).map((name) => <div className="coordinate-row" key={name}><span className="point-tag">{name.toUpperCase()}</span><label><span>X</span><input aria-label={`Endpoint ${name.toUpperCase()} X coordinate`} type="number" min="0" max="1" step="0.01" value={boundary[name].x.toFixed(2)} onChange={(event) => setControlPoint(name, { ...boundary[name], x: Math.max(0, Math.min(1, Number(event.target.value))) })} /></label><label><span>Y</span><input aria-label={`Endpoint ${name.toUpperCase()} Y coordinate`} type="number" min="0" max="1" step="0.01" value={boundary[name].y.toFixed(2)} onChange={(event) => setControlPoint(name, { ...boundary[name], y: Math.max(0, Math.min(1, Number(event.target.value))) })} /></label></div>)}</div>
            {boundary.a.x === boundary.b.x && boundary.a.y === boundary.b.y && <p className="field-validation" role="alert">Endpoints must differ to form a line.</p>}
            <div className="coordinate-section"><label className="buffer-label" htmlFor="buffer">Crossing buffer <span>source pixels</span></label><input id="buffer" type="number" min="0" max="120" value={boundary.buffer_px} onChange={(event) => setBoundary((current) => ({ ...current, buffer_px: Math.max(0, Math.min(120, Number(event.target.value))) }))} /></div>
            <div className="rule-note"><span aria-hidden="true">i</span><p>Counts use the tracked box bottom-center and confirm after it reaches the opposite side of the buffer.</p></div>
            {!result && <button className="button button-primary analyze-button" onClick={() => void submit()} disabled={!upload || busy || Boolean(job && !['failed', 'completed'].includes(job.status))}>{busy ? 'Starting analysis…' : job?.status === 'failed' ? 'Try analysis again' : 'Analyze video'}<span aria-hidden="true">→</span></button>}
          </>}
          {job && <div className="job-status" aria-live="polite"><div className="job-status-top"><span className={`status-indicator status-${job.status}`} /><strong>{statusLabel}</strong>{job.progress !== null && job.status !== 'completed' && <span>{Math.round(job.progress * 100)}%</span>}</div><p>{job.status === 'queued' ? 'Waiting for the processing slot.' : job.status === 'processing' ? 'Detecting and tracking people frame by frame.' : job.status === 'encoding' ? 'Preparing the annotated video for playback.' : job.status === 'completed' ? 'Results are ready below.' : 'Processing stopped. You can retry this video.'}</p>{job.progress !== null && job.status !== 'completed' && <progress max="1" value={job.progress} aria-label="Measured video processing progress" />}</div>}
          <div className="limits-note">MP4 · {formatBytes(limits.max_upload_bytes)} maximum<br />{formatLimitDuration(limits.max_duration_seconds)} · {limits.max_width}×{limits.max_height} maximum</div>
        </aside>
      </div>
      <div className="sr-only" aria-live="polite">{announcement}</div>
    </main>
    <footer className="footer"><span>Footfall</span><span>Video files are temporary and processed locally.</span></footer>
  </div>
}
