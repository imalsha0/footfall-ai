import test from 'node:test'
import assert from 'node:assert/strict'
import { ApiError, requestJson } from './api-core.js'

test('API error response preserves stable server message and code', async () => {
  const fetcher = async () => new Response(JSON.stringify({ error: { code: 'VIDEO_TOO_LONG', message: 'Video is over the duration limit.' } }), { status: 422 })
  await assert.rejects(requestJson('/api/v1/videos', {}, fetcher), (error) => error instanceof ApiError && error.code === 'VIDEO_TOO_LONG' && error.status === 422 && error.message.includes('duration'))
})

test('network failure gives an actionable local API message', async () => {
  await assert.rejects(requestJson('/api/v1/jobs', {}, async () => { throw new Error('connection refused') }), /local API is running/)
})

test('unstructured HTTP errors use a safe fallback', async () => {
  await assert.rejects(requestJson('/api/v1/jobs', {}, async () => new Response('not json', { status: 503 })), (error) => error instanceof ApiError && error.code === 'REQUEST_FAILED' && error.status === 503)
})
