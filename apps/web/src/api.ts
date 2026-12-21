export type Point = { x: number; y: number }
export type EntryDirection = 'positive_to_negative' | 'negative_to_positive'
export type JobStatus = 'queued' | 'processing' | 'encoding' | 'completed' | 'failed'
export type CrossingEvent = { time_ms: number; frame_index: number; track_id: number; direction: 'IN' | 'OUT' }
export type Upload = { video_id: string; width: number; height: number; duration_ms: number; size_bytes: number; preview_url: string }
export type UploadLimits = { max_upload_bytes: number; max_request_bytes: number; max_duration_seconds: number; max_width: number; max_height: number }
export type Job = { job_id: string; status: JobStatus; progress: number | null; stage: string; error: { code: string; message: string } | null }
export type Result = {
  video_url: string; duration_ms: number; processing_ms: number; environment: Record<string, string> & { device: string; model: string; runtime: string; host?: string }
  events: CrossingEvent[]; totals: { in: number; out: number }; frame_count: number; fps: number
  width: number; height: number; person_detections: number; unique_track_ids: number[]
}
export type BoundaryRequest = {
  a: Point; b: Point; entry_direction: EntryDirection; buffer_px: number
}
import { ApiError, requestJson } from './api-core.js'
export { ApiError }

const API = '/api/v1'

export async function uploadVideo(file: File, signal: AbortSignal): Promise<Upload> {
  const body = new FormData(); body.append('file', file)
  return requestJson<Upload>(`${API}/videos`, { method: 'POST', body, signal })
}

export function getUploadLimits(signal: AbortSignal): Promise<UploadLimits> { return requestJson(`${API}/config`, { signal }) }

export function createJob(videoId: string, boundary: BoundaryRequest, signal: AbortSignal): Promise<{ job_id: string; status: 'queued' }> {
  return requestJson(`${API}/jobs`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ video_id: videoId, boundary }), signal })
}

export function getJob(jobId: string, signal: AbortSignal): Promise<Job> { return requestJson(`${API}/jobs/${jobId}`, { signal }) }
export function getResult(jobId: string, signal: AbortSignal): Promise<Result> { return requestJson(`${API}/jobs/${jobId}/result`, { signal }) }
export function assetUrl(url: string): string { return url.startsWith('/') ? url : `${API}/${url}` }
