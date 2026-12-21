export function countsAt(events: Array<{ time_ms: number; direction: 'IN' | 'OUT' }>, timeMs: number): { in: number; out: number }
export function mapClientToNormalized(clientX: number, clientY: number, rect: DOMRect | { left: number; top: number; width: number; height: number }, sourceWidth: number, sourceHeight: number): { x: number; y: number } | null
export function reverseEntryDirection(direction: 'positive_to_negative' | 'negative_to_positive'): 'positive_to_negative' | 'negative_to_positive'
export type NormalizedPoint = { x: number; y: number }
export function createEntryArrow(a: NormalizedPoint, b: NormalizedPoint, entryDirection: 'positive_to_negative' | 'negative_to_positive', sourceWidth: number, sourceHeight: number, lengthPx?: number): { from: NormalizedPoint; to: NormalizedPoint } | null
export function freshAnalysisSnapshot(): { upload: null; job: null; result: null; error: string; videoTimeMs: number; busy: boolean; fileName: string; fileSize: number }
