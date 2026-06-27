// Fills everything outside the hand with a solid color, so the result photo
// shows just the palm floating on the UI background instead of the surrounding
// clutter. The hand region is the convex hull of the 21 MediaPipe landmarks,
// dilated outward from its centroid so the silhouette edges (palm sides, thumb
// base, wrist) - which sit beyond the landmark points - aren't clipped off.
// Palm creases are interior to the hull, so the drawn heart/head/life lines are
// unaffected.

interface Pt {
  x: number
  y: number
}

// Andrew's monotone chain convex hull. Returns hull points in CCW order.
function convexHull(points: Pt[]): Pt[] {
  const pts = [...points].sort((a, b) => (a.x === b.x ? a.y - b.y : a.x - b.x))
  if (pts.length < 3) return pts
  const cross = (o: Pt, a: Pt, b: Pt) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)

  const lower: Pt[] = []
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0)
      lower.pop()
    lower.push(p)
  }
  const upper: Pt[] = []
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i]
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0)
      upper.pop()
    upper.push(p)
  }
  lower.pop()
  upper.pop()
  return lower.concat(upper)
}

export function maskOutsideHand(
  source: HTMLCanvasElement,
  landmarks: { x: number; y: number }[],
  fillColor = '#09090b', // matches the result screen's bg-zinc-950
  dilate = 1.32
): HTMLCanvasElement {
  const W = source.width
  const H = source.height
  const out = document.createElement('canvas')
  out.width = W
  out.height = H
  const ctx = out.getContext('2d')!

  ctx.fillStyle = fillColor
  ctx.fillRect(0, 0, W, H)

  const pts = landmarks.map((l) => ({ x: l.x * W, y: l.y * H }))
  const hull = convexHull(pts)
  if (hull.length < 3) {
    // not enough to form a polygon - just return the original photo untouched
    ctx.drawImage(source, 0, 0)
    return out
  }

  const cx = hull.reduce((s, p) => s + p.x, 0) / hull.length
  const cy = hull.reduce((s, p) => s + p.y, 0) / hull.length
  const expanded = hull.map((p) => ({ x: cx + (p.x - cx) * dilate, y: cy + (p.y - cy) * dilate }))

  ctx.save()
  ctx.beginPath()
  ctx.moveTo(expanded[0].x, expanded[0].y)
  for (let i = 1; i < expanded.length; i++) ctx.lineTo(expanded[i].x, expanded[i].y)
  ctx.closePath()
  ctx.clip()
  ctx.drawImage(source, 0, 0)
  ctx.restore()

  return out
}
