export class ApiError extends Error { readonly code: string; readonly status?: number; constructor(message: string, code?: string, status?: number) }
export function requestJson<T>(url: string, init?: RequestInit, fetcher?: typeof fetch): Promise<T>
