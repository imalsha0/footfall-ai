import test from 'node:test'
import assert from 'node:assert/strict'
import { MAX_DURATION_MS, MAX_UPLOAD_BYTES, uploadDurationError, uploadSizeError } from './upload-limits.js'

test('frontend upload limit is 50,000,000 bytes inclusive', () => {
  assert.equal(MAX_UPLOAD_BYTES, 50_000_000)
  assert.equal(uploadSizeError(50_000_000), null)
  assert.match(uploadSizeError(50_000_001), /50 MB/)
  assert.match(uploadSizeError(25_000_001, 25_000_000), /25 MB/)
})

test('frontend duration limit is 180 seconds inclusive', () => {
  assert.equal(MAX_DURATION_MS, 180_000)
  assert.equal(uploadDurationError(15_000), null)
  assert.equal(uploadDurationError(180_000), null)
  assert.match(uploadDurationError(180_001), /3-minute/)
  assert.match(uploadDurationError(15_001, 15_000), /15-second/)
})
