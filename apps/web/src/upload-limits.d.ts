export const MAX_UPLOAD_BYTES: 50_000_000
export const MAX_DURATION_MS: 180_000
export function uploadSizeError(sizeBytes: number, maxBytes?: number): string | null
export function uploadDurationError(durationMs: number, maxDurationMs?: number): string | null
