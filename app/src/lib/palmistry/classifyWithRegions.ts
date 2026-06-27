// Landmark-constrained line classification - a deviation from (and wrapper
// around) the original classification.py:classify_lines() approach.
//
// The original just picks, for each of heart/head/life, the candidate whose
// 24-dim feature vector is nearest to a pre-trained cluster center. That works
// when the candidate set is small and clean (the dataset it was tuned on), but
// on real phone photos group() emits many noise fragments, and a fragment in
// the fingers or wrist can land closer to a cluster center than the real
// crease - so the wrong line gets picked, or all three resolve to the same place.
//
// Two changes fix that here:
//  1. Region gating: heart/head/life each occupy an anatomically constrained
//     region of the palm, defined relative to the hand landmarks. Candidates
//     outside a line's region (and too short to be a major crease) are excluded
//     before scoring.
//  2. Global assignment: instead of greedily filling heart, then head, then
//     life (where an empty heart region makes heart steal head's best line),
//     we choose the distinct (heart, head, life) candidate triple that
//     minimizes total distance. This keeps each slot's natural line.
//
// If a region ends up empty we fall back to the full candidate set for that
// slot, so we never regress to "no line".
//
// All coordinates are in `prepared` pixel space: line points are [y, x, ...]
// in 0..imageSize, and landmark (x,y) are normalized [0,1] in the SAME image,
// so landmark.x * imageWidth lines up with a line point's x. (No flip handling
// is needed here because both the lines and these landmarks come from the same
// `prepared` canvas - see pipeline.ts.)
import type { LinePoint } from './types'
import { extractFeature } from './features'
import { CLUSTER_CENTERS } from './classify'

interface BBox {
  minX: number
  maxX: number
  minY: number
  maxY: number
  cx: number
  cy: number
}

function bbox(line: LinePoint[]): BBox {
  let minX = Infinity
  let maxX = -Infinity
  let minY = Infinity
  let maxY = -Infinity
  let sx = 0
  let sy = 0
  for (const p of line) {
    const y = p[0]
    const x = p[1]
    if (x < minX) minX = x
    if (x > maxX) maxX = x
    if (y < minY) minY = y
    if (y > maxY) maxY = y
    sx += x
    sy += y
  }
  return { minX, maxX, minY, maxY, cx: sx / line.length, cy: sy / line.length }
}

interface Anchors {
  fingerBaseY: number
  wristY: number
  palmH: number
  midX: number
  thumbOnLeft: boolean
}

// Derives the palm's vertical extent and thumb side from landmarks (in pixel
// space). After rectifyToCanonicalPose() the hand is normalized to fingers-up,
// so wristY > fingerBaseY; if that doesn't hold (rectification produced an
// unexpected pose) we return null and skip region gating entirely.
function computeAnchors(lmPx: { x: number; y: number }[]): Anchors | null {
  const fingerBaseY = (lmPx[5].y + lmPx[9].y + lmPx[13].y + lmPx[17].y) / 4
  const wristY = lmPx[0].y
  const palmH = wristY - fingerBaseY
  if (palmH <= 0) return null
  const midX = lmPx[9].x
  const thumbX = lmPx[2].x
  return { fingerBaseY, wristY, palmH, midX, thumbOnLeft: thumbX < midX }
}

// Region membership per line index (0=heart, 1=head, 2=life). Bands intentionally
// overlap (real lines vary, and the global assignment + cluster centers still
// separate heart vs head within the overlap); the point is only to exclude
// clearly-wrong fragments (in the fingers, in the wrist, or - for life - on the
// non-thumb side).
function inRegion(i: number, bb: BBox, a: Anchors, imageWidth: number, imageHeight: number): boolean {
  const top = a.fingerBaseY
  const h = a.palmH
  const spanX = bb.maxX - bb.minX
  const spanY = bb.maxY - bb.minY
  if (i === 0) {
    // heart: upper horizontal band, below the finger bases; reasonably wide
    return bb.cy >= top - 0.1 * h && bb.cy <= top + 0.5 * h && spanX >= 0.1 * imageWidth
  }
  if (i === 1) {
    // head: middle horizontal band; reasonably wide
    return bb.cy >= top + 0.25 * h && bb.cy <= top + 0.85 * h && spanX >= 0.1 * imageWidth
  }
  // life: thumb side of the middle finger, curving down toward the wrist
  const onThumbSide = a.thumbOnLeft ? bb.cx <= a.midX : bb.cx >= a.midX
  return (
    onThumbSide && bb.cy >= top + 0.1 * h && bb.cy <= a.wristY + 0.05 * h && spanY >= 0.12 * imageHeight
  )
}

function l2(a: number[], b: number[]): number {
  let sum = 0
  for (let i = 0; i < a.length; i++) sum += (a[i] - b[i]) ** 2
  return Math.sqrt(sum)
}

export interface RegionClassifyResult {
  classified: (LinePoint[] | null)[]
  // per-line count of candidates that passed the region gate (before fallback);
  // -1 means region gating was skipped (no valid anchors). For dev diagnostics.
  regionCounts: number[]
  usedRegions: boolean
  // dev diagnostics: pixel-space band anchors, so we can see why a region was empty.
  debugAnchors?: string
}

// Keep the per-slot shortlist small so the global assignment's triple loop stays
// cheap (K^3 iterations); the true best candidate for a slot is always near the
// top of its distance-sorted list anyway.
const SHORTLIST = 12

export function classifyLinesWithRegions(
  lines: LinePoint[][],
  landmarks: { x: number; y: number }[],
  imageHeight: number,
  imageWidth: number
): RegionClassifyResult {
  const lmPx = landmarks.map((l) => ({ x: l.x * imageWidth, y: l.y * imageHeight }))
  const anchors = computeAnchors(lmPx)

  const featureList = lines.map((line) => extractFeature(line, imageHeight, imageWidth))
  const bboxes = lines.map(bbox)

  const regionCounts = [anchors ? 0 : -1, anchors ? 0 : -1, anchors ? 0 : -1]

  // Per-slot distance-sorted shortlist of eligible candidate indices.
  const slots: { j: number; cost: number }[][] = []
  for (let i = 0; i < 3; i++) {
    const center = CLUSTER_CENTERS[i]
    const inRegionList: { j: number; cost: number }[] = []
    for (let j = 0; j < lines.length; j++) {
      if (anchors && !inRegion(i, bboxes[j], anchors, imageWidth, imageHeight)) continue
      inRegionList.push({ j, cost: l2(featureList[j], center) })
    }
    if (anchors) regionCounts[i] = inRegionList.length

    // fall back to the full set if the region excluded everything
    let list = inRegionList
    if (list.length === 0) {
      list = []
      for (let j = 0; j < lines.length; j++) list.push({ j, cost: l2(featureList[j], center) })
    }
    list.sort((a, b) => a.cost - b.cost)
    slots.push(list.slice(0, SHORTLIST))
  }

  // Global assignment: pick distinct (heart, head, life) minimizing total cost.
  let bestCost = Infinity
  const bestPick: (number | null)[] = [null, null, null]
  for (const a of slots[0]) {
    for (const b of slots[1]) {
      if (b.j === a.j) continue
      for (const c of slots[2]) {
        if (c.j === a.j || c.j === b.j) continue
        const total = a.cost + b.cost + c.cost
        if (total < bestCost) {
          bestCost = total
          bestPick[0] = a.j
          bestPick[1] = b.j
          bestPick[2] = c.j
        }
      }
    }
  }

  // Fallback if no distinct triple exists (e.g. fewer than 3 candidates): greedy.
  if (bestCost === Infinity) {
    const used = new Set<number>()
    for (let i = 0; i < 3; i++) {
      for (const cand of slots[i]) {
        if (used.has(cand.j)) continue
        bestPick[i] = cand.j
        used.add(cand.j)
        break
      }
    }
  }

  const classified = bestPick.map((j) => (j != null ? lines[j] : null))

  return {
    classified,
    regionCounts,
    usedRegions: !!anchors,
    debugAnchors: anchors
      ? `指の付け根Y=${anchors.fingerBaseY.toFixed(0)} 手首Y=${anchors.wristY.toFixed(0)} 手のひら高=${anchors.palmH.toFixed(0)} 親指${anchors.thumbOnLeft ? '左' : '右'}`
      : undefined,
  }
}
