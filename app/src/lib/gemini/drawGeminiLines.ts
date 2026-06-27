import type { GeminiPalmResult } from './analyzePalmWithGemini'
import { LINE_META } from '../palmistry/fortune'

// Draws the heart/head/life lines' approximate points (normalized [0,1],
// straight from Gemini's response) onto a copy of `background`. These are an
// illustrative sketch, not a precise trace - Gemini has no pixel-level vision
// grounding, so treat the overlay as decorative rather than measurement.
export function drawGeminiLines(background: HTMLCanvasElement, result: GeminiPalmResult): HTMLCanvasElement {
  const out = document.createElement('canvas')
  out.width = background.width
  out.height = background.height
  const ctx = out.getContext('2d')!
  ctx.drawImage(background, 0, 0)

  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'

  for (const meta of LINE_META) {
    const points = result[meta.key].points
    if (!points || points.length < 2) continue

    const path = new Path2D()
    path.moveTo(points[0].x * out.width, points[0].y * out.height)
    for (let i = 1; i < points.length; i++) {
      path.lineTo(points[i].x * out.width, points[i].y * out.height)
    }

    // dark outline first so the colored line stays visible against skin tones
    ctx.strokeStyle = 'rgba(0,0,0,0.6)'
    ctx.lineWidth = 9
    ctx.stroke(path)

    ctx.strokeStyle = meta.color
    ctx.lineWidth = 5
    ctx.stroke(path)
  }

  return out
}
