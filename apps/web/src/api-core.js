export class ApiError extends Error {
  constructor(message, code = 'NETWORK_ERROR', status) { super(message); this.name = 'ApiError'; this.code = code; this.status = status }
}

export async function requestJson(url, init, fetcher = globalThis.fetch) {
  let response
  try { response = await fetcher(url, init) }
  catch { throw new ApiError('Could not reach Footfall. Check that the local API is running.') }
  if (!response.ok) {
    let message = `Request failed (${response.status}).`
    let code = 'REQUEST_FAILED'
    try { const body = await response.json(); message = body.error?.message ?? message; code = body.error?.code ?? code }
    catch { /* retain safe fallback */ }
    throw new ApiError(message, code, response.status)
  }
  return response.json()
}
