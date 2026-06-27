import type { LinePoint } from './types'
import { LINE_META } from './fortune'

// Mirrors measurement.py:46,55,64 draw.line(points, fill=color, width=3) - draws
// the 3 classified lines (heart/head/life) onto a copy of `background` in their
// respective colors. `background` may be a higher-resolution crop than the
// UNET_INPUT_SIZE space the line coordinates were computed in (upscaling the
// 256px UNet input itself made the photo look soft/blurry) - `coordScale` maps
// line coordinates into background's pixel space (coordScale = background size
// / UNET_INPUT_SIZE).
export function drawClassifiedLines(
  background: HTMLCanvasElement,
  classifiedLines: (LinePoint[] | null)[],
  coordScale: number
): HTMLCanvasElement {
  const out = document.createElement('canvas')
  out.width = background.width
  out.height = background.height
  const ctx = out.getContext('2d')!
  ctx.drawImage(background, 0, 0)

  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'

  for (let i = 0; i < 3; i++) {
    const line = classifiedLines[i]
    if (!line || line.length === 0) continue

    const path = new Path2D()
    path.moveTo(line[0][1] * coordScale, line[0][0] * coordScale) // [y, x, dy, dx] -> (x, y)
    for (let p = 1; p < line.length; p++) {
      path.lineTo(line[p][1] * coordScale, line[p][0] * coordScale)
    }

    // dark outline first so the colored line stays visible against skin tones
    ctx.strokeStyle = 'rgba(0,0,0,0.6)'
    ctx.lineWidth = coordScale * 3 + 3
    ctx.stroke(path)

    ctx.strokeStyle = LINE_META[i].color
    ctx.lineWidth = coordScale * 3
    ctx.stroke(path)
  }

  return out
}
