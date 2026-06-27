import { FilesetResolver, HandLandmarker, type NormalizedLandmark } from '@mediapipe/tasks-vision'

const WASM_BASE = '/mediapipe/wasm'
const MODEL_PATH = '/mediapipe/models/hand_landmarker.task'

let landmarkerPromise: Promise<HandLandmarker> | null = null

async function loadLandmarker(): Promise<HandLandmarker> {
  const vision = await FilesetResolver.forVisionTasks(WASM_BASE)
  const baseOptions = {
    runningMode: 'IMAGE' as const,
    numHands: 1,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
  }
  try {
    return await HandLandmarker.createFromOptions(vision, {
      ...baseOptions,
      baseOptions: { modelAssetPath: MODEL_PATH, delegate: 'GPU' },
    })
  } catch {
    return await HandLandmarker.createFromOptions(vision, {
      ...baseOptions,
      baseOptions: { modelAssetPath: MODEL_PATH, delegate: 'CPU' },
    })
  }
}

function getLandmarker(): Promise<HandLandmarker> {
  if (!landmarkerPromise) landmarkerPromise = loadLandmarker()
  return landmarkerPromise
}

// One-off hand-landmark detection on a still canvas (IMAGE running mode), used by
// the palm analysis pipeline (separate from the live VIDEO-mode landmarker used for
// the on-screen camera guide in useHandLandmarker.ts).
export async function detectHandLandmarksOnCanvas(
  canvas: HTMLCanvasElement
): Promise<NormalizedLandmark[] | null> {
  const landmarker = await getLandmarker()
  const result = landmarker.detect(canvas)
  return result.landmarks[0] ?? null
}
