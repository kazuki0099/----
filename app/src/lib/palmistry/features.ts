// Port of code/classification.py:288-299 extract_feature().
import type { LinePoint } from './types'

export function extractFeature(line: LinePoint[], imageHeight: number, imageWidth: number): number[] {
  const ys = line.map((p) => p[0])
  const xs = line.map((p) => p[1])
  const minY = (Math.min(...ys) / imageHeight) * 10
  const minX = (Math.min(...xs) / imageWidth) * 10
  const maxY = (Math.max(...ys) / imageHeight) * 10
  const maxX = (Math.max(...xs) / imageWidth) * 10

  const feature = [minY, minX, maxY, maxX]
  const N = 10
  const step = Math.floor(line.length / N)
  for (let i = 0; i < N; i++) {
    const slice = line.slice(i * step, (i + 1) * step)
    const meanDy = slice.reduce((s, p) => s + p[2], 0) / slice.length
    const meanDx = slice.reduce((s, p) => s + p[3], 0) / slice.length
    feature.push(meanDy, meanDx)
  }
  return feature
}
