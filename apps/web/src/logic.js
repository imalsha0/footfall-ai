/** Pure timeline and image-coordinate helpers, kept independent from React. */
export function countsAt(events, timeMs) {
  let incoming = 0
  let outgoing = 0
  for (const event of events) {
    if (event.time_ms > timeMs) continue
    if (event.direction === 'IN') incoming += 1
    else if (event.direction === 'OUT') outgoing += 1
  }
  return { in: incoming, out: outgoing }
}

/** Map a client point to source-normalized coordinates for an object-fit:contain frame. */
export function mapClientToNormalized(clientX, clientY, rect, sourceWidth, sourceHeight) {
  if (!(sourceWidth > 0 && sourceHeight > 0 && rect.width > 0 && rect.height > 0)) return null
  const scale = Math.min(rect.width / sourceWidth, rect.height / sourceHeight)
  const renderedWidth = sourceWidth * scale
  const renderedHeight = sourceHeight * scale
  const left = rect.left + (rect.width - renderedWidth) / 2
  const top = rect.top + (rect.height - renderedHeight) / 2
  const x = (clientX - left) / renderedWidth
  const y = (clientY - top) / renderedHeight
  if (x < 0 || x > 1 || y < 0 || y > 1) return null
  return { x, y }
}

export function reverseEntryDirection(direction) {
  return direction === 'positive_to_negative' ? 'negative_to_positive' : 'positive_to_negative'
}

/** Return the IN arrow's endpoints in the same normalized source-frame space. */
export function createEntryArrow(a, b, entryDirection, sourceWidth, sourceHeight, lengthPx = 48) {
  const ax = a.x * (sourceWidth - 1)
  const ay = a.y * (sourceHeight - 1)
  const bx = b.x * (sourceWidth - 1)
  const by = b.y * (sourceHeight - 1)
  const dx = bx - ax
  const dy = by - ay
  const length = Math.hypot(dx, dy)
  if (!(length > 0 && sourceWidth > 1 && sourceHeight > 1)) return null
  const side = entryDirection === 'negative_to_positive' ? 1 : -1
  const nx = -dy / length * side
  const ny = dx / length * side
  const half = lengthPx / 2
  const centerX = (ax + bx) / 2
  const centerY = (ay + by) / 2
  return {
    from: { x: (centerX - nx * half) / (sourceWidth - 1), y: (centerY - ny * half) / (sourceHeight - 1) },
    to: { x: (centerX + nx * half) / (sourceWidth - 1), y: (centerY + ny * half) / (sourceHeight - 1) },
  }
}

export function freshAnalysisSnapshot() {
  return { upload: null, job: null, result: null, error: '', videoTimeMs: 0, busy: false, fileName: '', fileSize: 0 }
}
