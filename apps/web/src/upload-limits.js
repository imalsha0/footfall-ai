export const MAX_UPLOAD_BYTES = 50_000_000
export const MAX_DURATION_MS = 180_000

export function uploadSizeError(sizeBytes, maxBytes = MAX_UPLOAD_BYTES) {
  const maxMb = maxBytes / 1_000_000
  return sizeBytes > maxBytes
    ? `This file is over the ${Number.isInteger(maxMb) ? maxMb : maxMb.toFixed(1)} MB limit. Choose a smaller video.`
    : null
}

export function uploadDurationError(durationMs, maxDurationMs = MAX_DURATION_MS) {
  const value = maxDurationMs / 1000
  const display = value >= 60 && Number.isInteger(value / 60)
    ? `${value / 60}-minute`
    : `${value}-second`
  return durationMs > maxDurationMs
    ? `The video is over the ${display} duration limit.`
    : null
}
