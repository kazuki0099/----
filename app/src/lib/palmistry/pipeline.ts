import { runUnetRaw, MASK_THRESHOLD, UNET_INPUT_SIZE } from '../onnx/unet'
import { zhangSuenSkeletonize } from './skeletonize'
import { group, dedupeLinesByEndpoints } from './group'
import { classifyLinesWithRegions } from './classifyWithRegions'
import { generateFortune } from './fortune'
import { detectHandLandmarksOnCanvas } from '../mediapipe/staticHandLandmarker'
import { removeBackground } from './removeBackground'
import { computeHandCropBox, prepareDisplayCrop } from './prepareInput'
import { removeSmallComponents } from './maskCleanup'
import { drawClassifiedLines } from './drawLines'
import { maskOutsideHand } from './maskHand'
import { rectifyToCanonicalPose } from './rectify'
import { resizeNearest } from './canvasUtils'
import { maskToDataUrl, probabilityMapToDataUrl } from './debugVisualize'
import type { PalmistryResult } from '../../types'
import type { NormalizedLandmark } from '@mediapipe/tasks-vision'

export type AnalyzePalmResult =
  | { ok: true; result: PalmistryResult; displayImageDataUrl: string }
  | { ok: false; reason: 'no-hand' | 'insufficient-lines' }

export type AnalyzeStage =
  | 'preparing'
  | 'rectifying'
  | 'removing-background'
  | 'detecting-hand'
  | 'running-unet'
  | 'skeletonizing'
  | 'classifying'
  | 'generating-fortune'

const DISPLAY_SIZE = 768

// On-device pipeline: smart-crop on detected hand bbox -> rectification.py-style
// homography warp to a canonical hand pose (pure JS, no OpenCV.js - see rectify.ts)
// -> tools.py remove_background -> detection.py UNet -> small-noise mask cleanup ->
// classification.py skeletonize/group/classify -> measurement.py fortune
// generation. `rawCapture` is the unflipped, full-resolution captured camera
// frame (or an uploaded photo). `liveLandmarks` are the landmarks already
// detected on the live camera feed at capture time (CameraScreen runs this
// continuously for the on-screen guide anyway) - reused here for the
// hand-centered crop instead of re-running detection on the full-resolution
// still frame, which roughly doubled MediaPipe's memory/compute cost per
// analysis and contributed to onnxruntime-web OOM crashes on iOS Safari. Pass
// `null` (e.g. for an uploaded photo, which has no "live" detection) to fall
// back to running detection on `rawCapture` directly - more expensive, but
// only paid once for a one-off upload, not per video frame. `onStage` is
// purely for UI/diagnostic progress reporting.
export async function analyzePalm(
  rawCapture: HTMLCanvasElement,
  liveLandmarks: NormalizedLandmark[] | null,
  onStage?: (stage: AnalyzeStage) => void
): Promise<AnalyzePalmResult> {
  onStage?.('detecting-hand')
  const initialLandmarks = liveLandmarks ?? (await detectHandLandmarksOnCanvas(rawCapture))
  if (!initialLandmarks) return { ok: false, reason: 'no-hand' }
  // Crop centered on the detected hand bbox rather than the frame's center -
  // fixes the case where the hand isn't perfectly centered/full-frame.
  const cropBox = computeHandCropBox(initialLandmarks, rawCapture.width, rawCapture.height)

  onStage?.('preparing')
  const croppedDisplay = prepareDisplayCrop(rawCapture, rawCapture.width, rawCapture.height, DISPLAY_SIZE, cropBox)

  // Re-detect on the cropped+flipped frame (in its own coordinate space) so the
  // homography below maps from this image, not the raw capture.
  const cropLandmarks = await detectHandLandmarksOnCanvas(croppedDisplay)
  if (!cropLandmarks) return { ok: false, reason: 'no-hand' }

  onStage?.('rectifying')
  const rectifiedDisplay = rectifyToCanonicalPose(croppedDisplay, cropLandmarks)
  const prepared = resizeNearest(rectifiedDisplay, UNET_INPUT_SIZE)

  onStage?.('removing-background')
  const cleaned = await removeBackground(prepared)

  // Re-detect once more on the final rectified+downscaled frame, so landmark
  // coordinates used by generateFortune are in the same space as the mask/skeleton.
  const landmarks = await detectHandLandmarksOnCanvas(prepared)
  if (!landmarks) return { ok: false, reason: 'no-hand' }

  onStage?.('running-unet')
  const rawOutput = await runUnetRaw(cleaned)

  onStage?.('skeletonizing')
  // Adaptive thresholding: the model outputs raw logits (no sigmoid), and
  // detection.py's fixed 0.03 threshold drops faint creases entirely - on
  // dim/small-hand captures that leaves too few candidates, forcing a retake.
  // Instead, re-threshold the SAME inference output at progressively lower
  // logit cutoffs until enough distinct candidates survive (no extra UNet
  // inference - only re-skeletonize/group, which is cheap on a sparse mask and
  // only loops when the first pass came up short). Noise from the lower cutoffs
  // is handled downstream by region gating + dedupe + global assignment.
  const MIN_CANDIDATES = 5
  const THRESHOLDS = [MASK_THRESHOLD, -0.3, -0.8, -1.3]
  let rawMask: Uint8Array = new Uint8Array(UNET_INPUT_SIZE * UNET_INPUT_SIZE)
  let mask: Uint8Array = rawMask
  let candidateLines: ReturnType<typeof group> = []
  let usedThreshold = THRESHOLDS[0]
  for (const t of THRESHOLDS) {
    usedThreshold = t
    rawMask = new Uint8Array(UNET_INPUT_SIZE * UNET_INPUT_SIZE)
    for (let i = 0; i < rawMask.length; i++) rawMask[i] = rawOutput[i] > t ? 1 : 0
    // Strip small noise specks before skeletonization - left unfiltered, they
    // get traced into short bogus line candidates unrelated to any real crease.
    mask = removeSmallComponents(rawMask, UNET_INPUT_SIZE, UNET_INPUT_SIZE, 4)
    const skel = zhangSuenSkeletonize(mask, UNET_INPUT_SIZE, UNET_INPUT_SIZE)
    candidateLines = dedupeLinesByEndpoints(group(skel, UNET_INPUT_SIZE, UNET_INPUT_SIZE))
    if (candidateLines.length >= MIN_CANDIDATES) break
  }

  onStage?.('classifying')
  // Quality gate: if even the lowest threshold can't surface enough distinct
  // crease candidates (very dim/blurry/tiny hand), classification would just
  // grab whatever's nearest - e.g. a finger crease mislabeled as the heart
  // line. Better to ask for a clearer retake than draw a confidently-wrong line.
  if (candidateLines.length < MIN_CANDIDATES) return { ok: false, reason: 'insufficient-lines' }
  const landmarkPoints = landmarks.map((l) => ({ x: l.x, y: l.y }))
  const { classified, regionCounts, usedRegions, debugAnchors } = classifyLinesWithRegions(
    candidateLines,
    landmarkPoints,
    UNET_INPUT_SIZE,
    UNET_INPUT_SIZE
  )

  onStage?.('generating-fortune')
  const result = generateFortune(classified, landmarkPoints, UNET_INPUT_SIZE, UNET_INPUT_SIZE)
  if (!result) return { ok: false, reason: 'insufficient-lines' }
  result.debugCandidateCount = candidateLines.length
  result.debugRawMaskDataUrl = maskToDataUrl(rawMask, UNET_INPUT_SIZE, UNET_INPUT_SIZE)
  result.debugCleanedMaskDataUrl = maskToDataUrl(mask, UNET_INPUT_SIZE, UNET_INPUT_SIZE)
  result.debugProbabilityMapDataUrl = probabilityMapToDataUrl(rawOutput, UNET_INPUT_SIZE, UNET_INPUT_SIZE)
  // Lets us see directly whether heart/head/life were assigned genuinely
  // different candidates, or the same one 2-3 times (classify.ts's
  // duplicate-assignment quirk, see classify.ts:32) - by comparing each
  // line's point count and start/end coordinates.
  const labels = ['heart', 'head', 'life']
  result.debugClassifiedInfo =
    `しきい値=${usedThreshold} 候補${candidateLines.length}本 / 領域絞り込み: ${usedRegions ? `候補数 ${regionCounts.join('/')}` : '無効(姿勢検出失敗)'}\n` +
    (debugAnchors ? `${debugAnchors}\n` : '') +
    classified
      .map((l, i) => {
        if (!l) return `${labels[i]}: null`
        const start = `${l[0][1]},${l[0][0]}`
        const end = `${l[l.length - 1][1]},${l[l.length - 1][0]}`
        return `${labels[i]}: ${l.length}pt (${start})->(${end})`
      })
      .join(' / ')

  // The displayed photo is the rectified (warped-to-canonical-pose) image, since
  // that's the coordinate space the classified line points live in. Fill the
  // surrounding background so just the palm shows, then draw the lines on top.
  const masked = maskOutsideHand(rectifiedDisplay, landmarkPoints)
  const annotated = drawClassifiedLines(masked, classified, DISPLAY_SIZE / UNET_INPUT_SIZE)
  return { ok: true, result, displayImageDataUrl: annotated.toDataURL('image/jpeg', 0.92) }
}
