import { computeHomography } from './homography'
import { warpPerspective } from './warpPerspective'
import type { NormalizedLandmark } from '@mediapipe/tasks-vision'

// Target landmark positions (normalized [0,1], copied verbatim from
// poc/onnx-export/rectify_via_tasks_api.py's pts_target_normalized, which
// mirrors code/rectification.py:9-13) that the 21 detected hand landmarks are
// warped to match, normalizing the hand's pose/scale to what detection.py's
// UNet was trained on. The "1 - x" baked into each x value matches the
// horizontal flip already applied by prepareUnetInput/prepareDisplayCrop.
const TARGET_POINTS_NORMALIZED: [number, number][] = [
  [1 - 0.48203104734420776, 0.9063420295715332],
  [1 - 0.6043621301651001, 0.8119394183158875],
  [1 - 0.6763232946395874, 0.6790258884429932],
  [1 - 0.7340714335441589, 0.5716733932495117],
  [1 - 0.7896472215652466, 0.5098430514335632],
  [1 - 0.5655680298805237, 0.5117031931877136],
  [1 - 0.5979393720626831, 0.36575648188591003],
  [1 - 0.6135331392288208, 0.2713503837585449],
  [1 - 0.6196483373641968, 0.19251111149787903],
  [1 - 0.4928809702396393, 0.4982593059539795],
  [1 - 0.4899863600730896, 0.3213786780834198],
  [1 - 0.4894656836986542, 0.21283167600631714],
  [1 - 0.48334982991218567, 0.12900274991989136],
  [1 - 0.4258815348148346, 0.5180916786193848],
  [1 - 0.4033462107181549, 0.3581996262073517],
  [1 - 0.3938145041465759, 0.2616880536079407],
  [1 - 0.38608720898628235, 0.1775170862674713],
  [1 - 0.36368662118911743, 0.5642163157463074],
  [1 - 0.33553171157836914, 0.44737303256988525],
  [1 - 0.3209102153778076, 0.3749568462371826],
  [1 - 0.31213682889938354, 0.3026996850967407],
]

// Warps `source` (already crop+flipped) so the detected hand landmarks line
// up with a canonical pose/scale, mirroring code/rectification.py's
// warp_image(). This is what detection.py's UNet expects as input - skipping
// it (the simplified pipeline's prior behavior) leaves the model fed
// arbitrarily-posed hands, which produced short/fragmented/misplaced line
// detections in testing.
export function rectifyToCanonicalPose(
  source: HTMLCanvasElement,
  landmarks: NormalizedLandmark[]
): HTMLCanvasElement {
  const width = source.width
  const height = source.height
  const srcPoints: [number, number][] = landmarks.map((l) => [l.x * width, l.y * height])
  const dstPoints: [number, number][] = TARGET_POINTS_NORMALIZED.map(([x, y]) => [x * width, y * height])
  const homography = computeHomography(srcPoints, dstPoints)
  return warpPerspective(source, homography, width, height)
}
