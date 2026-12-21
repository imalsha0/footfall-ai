import test from 'node:test'
import assert from 'node:assert/strict'
import { countsAt, createEntryArrow, freshAnalysisSnapshot, mapClientToNormalized, reverseEntryDirection } from './logic.js'

test('timeline is cumulative, deterministic, and supports backward seeking', () => {
  const events = [
    { time_ms: 3000, direction: 'IN' },
    { time_ms: 5000, direction: 'OUT' },
    { time_ms: 7000, direction: 'IN' },
  ]
  assert.deepEqual(countsAt(events, 6000), { in: 1, out: 1 })
  assert.deepEqual(countsAt(events, 2000), { in: 0, out: 0 })
  assert.deepEqual(countsAt(events, 9000), { in: 2, out: 1 })
})

test('direction reversal toggles the configured entry side', () => {
  assert.equal(reverseEntryDirection('positive_to_negative'), 'negative_to_positive')
  assert.equal(reverseEntryDirection('negative_to_positive'), 'positive_to_negative')
})

test('IN arrow follows the ground-normal crossing direction, not the line tangent', () => {
  const a = { x: 0.2, y: 0.5 }
  const b = { x: 0.8, y: 0.5 }
  const arrow = createEntryArrow(a, b, 'negative_to_positive', 1280, 720)
  assert.ok(arrow.to.y > arrow.from.y)
  assert.ok(Math.abs(arrow.to.x - arrow.from.x) < 1e-12)
  const reversed = createEntryArrow(a, b, 'positive_to_negative', 1280, 720)
  assert.ok(reversed.to.y < reversed.from.y)
})

test('coordinate mapping accounts for letterbox bars and rejects outside points', () => {
  const rect = { left: 10, top: 20, width: 400, height: 400 }
  assert.deepEqual(mapClientToNormalized(210, 220, rect, 400, 200), { x: 0.5, y: 0.5 })
  assert.equal(mapClientToNormalized(210, 30, rect, 400, 200), null)
  assert.equal(mapClientToNormalized(500, 220, rect, 400, 200), null)
})

test('coordinate mapping handles resized portrait previews', () => {
  assert.deepEqual(mapClientToNormalized(150, 300, { left: 100, top: 100, width: 100, height: 400 }, 200, 800), { x: 0.5, y: 0.5 })
})

test('fresh upload reset clears previous preview, job, counts, and errors', () => {
  assert.deepEqual(freshAnalysisSnapshot(), { upload: null, job: null, result: null, error: '', videoTimeMs: 0, busy: false, fileName: '', fileSize: 0 })
})
