import type { NormalizedLandmark } from '@mediapipe/tasks-vision'
import type { QualityState } from '../types'

const SIZE_MIN = 0.32
const SIZE_MAX = 0.92
const CENTER_MAX_DIST = 0.22
const BRIGHTNESS_MIN = 60
const BRIGHTNESS_MAX = 220

export function handBoundingBox(landmarks: NormalizedLandmark[]) {
  let minX = 1
  let minY = 1
  let maxX = 0
  let maxY = 0
  for (const p of landmarks) {
    if (p.x < minX) minX = p.x
    if (p.y < minY) minY = p.y
    if (p.x > maxX) maxX = p.x
    if (p.y > maxY) maxY = p.y
  }
  return { minX, minY, maxX, maxY }
}

// Downsamples the current video frame onto a tiny canvas and averages luma,
// used as a cheap proxy for "is the scene bright enough to see palm lines".
export function sampleBrightness(video: HTMLVideoElement, scratch: HTMLCanvasElement): number {
  const w = 32
  const h = 32
  scratch.width = w
  scratch.height = h
  const ctx = scratch.getContext('2d', { willReadFrequently: true })
  if (!ctx || video.videoWidth === 0) return 0
  ctx.drawImage(video, 0, 0, w, h)
  const { data } = ctx.getImageData(0, 0, w, h)
  let sum = 0
  const pixels = w * h
  for (let i = 0; i < pixels; i++) {
    const r = data[i * 4]
    const g = data[i * 4 + 1]
    const b = data[i * 4 + 2]
    sum += 0.299 * r + 0.587 * g + 0.114 * b
  }
  return sum / pixels
}

export function evaluateQuality(
  landmarks: NormalizedLandmark[][] | null,
  brightness: number
): QualityState {
  const handDetected = !!landmarks && landmarks.length > 0

  let sizeRatio = 0
  let centeredOk = false
  let sizeOk = false

  if (handDetected) {
    const box = handBoundingBox(landmarks![0])
    const dx = box.maxX - box.minX
    const dy = box.maxY - box.minY
    sizeRatio = Math.sqrt(dx * dx + dy * dy)
    sizeOk = sizeRatio >= SIZE_MIN && sizeRatio <= SIZE_MAX

    const centerX = (box.minX + box.maxX) / 2
    const centerY = (box.minY + box.maxY) / 2
    const centerDist = Math.hypot(centerX - 0.5, centerY - 0.5)
    centeredOk = centerDist <= CENTER_MAX_DIST
  }

  const brightnessOk = brightness >= BRIGHTNESS_MIN && brightness <= BRIGHTNESS_MAX

  return {
    handDetected,
    sizeOk,
    centeredOk,
    brightnessOk,
    allOk: handDetected && sizeOk && centeredOk && brightnessOk,
    brightness,
    sizeRatio,
  }
}
