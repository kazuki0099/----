// Port of code/classification.py:304-345 get_cluster_centers() (default, pre-trained
// centers; new_centers=True / k-means re-training path is not ported, it is offline
// tooling only) and :240-267 classify_lines(). Centers are sorted by max_y ascending,
// so index 0/1/2 correspond to heart/head/life lines respectively (see code/measurement.py).
import type { LinePoint } from './types'
import { extractFeature } from './features'

export const CLUSTER_CENTERS: number[][] = [
  [
    5.232849, 4.881592, 6.3223267, 6.64093, 0.8113839, 0.655735, 0.82874316, 0.74796075,
    0.7993417, 0.8345605, 0.68143266, 0.90320605, 0.5769709, 0.9721149, 0.53258324, 0.98307294,
    0.4804058, 0.9829783, 0.36796156, 0.99141085, 0.24345541, 0.99082345, 0.30017138, 0.9736235,
  ],
  [
    5.645419, 4.169626, 7.126243, 6.0026045, 0.3532842, 0.928315, 0.4692493, 0.9680717, 0.578683,
    0.9680221, 0.7227269, 0.9454175, 0.7741767, 0.9495983, 0.7802345, 0.89685285, 0.8743354,
    0.8478447, 0.85625464, 0.82669544, 0.88459945, 0.8000444, 0.8956431, 0.74734426,
  ],
  [
    5.755994, 3.8910964, 8.680631, 5.3926454, 0.4247846, 0.93111324, 0.6940754, 0.9203782,
    0.8567455, 0.767301, 0.9177662, 0.6054738, 0.9801044, 0.47111732, 0.9812451, 0.34593108,
    0.97122467, 0.28715244, 0.9036454, 0.26124895, 0.8069528, 0.25324377, 0.59989274, 0.32016128,
  ],
]

function l2(a: number[], b: number[]): number {
  let sum = 0
  for (let i = 0; i < a.length; i++) sum += (a[i] - b[i]) ** 2
  return Math.sqrt(sum)
}

// Deviates from classification.py:255's `for k in range(i-1)`, which only excludes
// already-chosen lines one step back (range(i-1) is empty for i=0 and i=1, so heart's
// pick is never excluded from head's search, and head's pick is never excluded from
// life's search). On real phone photos, where often only one candidate is both long
// and graph-adjacent to several near-duplicate near-identical paths (same start/end
// nodes, slightly different routes), that off-by-one let heart/head/life all resolve
// to visually-identical lines - confirmed via debugClassifiedInfo (matching start/end
// coordinates across all 3). Excluding all previously-chosen indices instead forces
// genuinely distinct candidates.
export function classifyLines(
  lines: LinePoint[][],
  imageHeight: number,
  imageWidth: number
): (LinePoint[] | null)[] {
  const classifiedLines: (LinePoint[] | null)[] = [null, null, null]
  const lineIdx: (number | null)[] = [null, null, null]
  const nearest = [1e9, 1e9, 1e9]

  const featureList = lines.map((line) => extractFeature(line, imageHeight, imageWidth))
  const numLines = lines.length

  for (let i = 0; i < 3; i++) {
    const center = CLUSTER_CENTERS[i]
    for (let j = 0; j < numLines; j++) {
      let chosen = false
      for (let k = 0; k < i; k++) {
        if (lineIdx[k] === j) {
          chosen = true
          break
        }
      }
      if (chosen) continue
      const dist = l2(featureList[j], center)
      if (dist < nearest[i]) {
        nearest[i] = dist
        classifiedLines[i] = lines[j]
        lineIdx[i] = j
      }
    }
  }

  return classifiedLines
}
