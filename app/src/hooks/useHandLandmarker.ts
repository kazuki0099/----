import { useEffect, useRef, useState } from 'react'
import { FilesetResolver, HandLandmarker, type NormalizedLandmark } from '@mediapipe/tasks-vision'

export interface HandDetection {
  landmarks: NormalizedLandmark[][]
}

interface UseHandLandmarkerResult {
  ready: boolean
  error: string | null
  detect: (video: HTMLVideoElement, timestampMs: number) => HandDetection | null
}

// Self-hosted assets (see public/mediapipe/) so the app does not depend on any
// external CDN at runtime, consistent with the project's "no external API" constraint.
const WASM_BASE = '/mediapipe/wasm'
const MODEL_PATH = '/mediapipe/models/hand_landmarker.task'

export function useHandLandmarker(): UseHandLandmarkerResult {
  const landmarkerRef = useRef<HandLandmarker | null>(null)
  const [ready, setReady] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false

    async function init() {
      try {
        const vision = await FilesetResolver.forVisionTasks(WASM_BASE)
        const baseOptions = {
          runningMode: 'VIDEO' as const,
          numHands: 1,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        }
        let landmarker: HandLandmarker
        try {
          landmarker = await HandLandmarker.createFromOptions(vision, {
            ...baseOptions,
            baseOptions: { modelAssetPath: MODEL_PATH, delegate: 'GPU' },
          })
        } catch {
          // GPU delegate is not available on every browser (e.g. older Safari) - fall back to CPU.
          landmarker = await HandLandmarker.createFromOptions(vision, {
            ...baseOptions,
            baseOptions: { modelAssetPath: MODEL_PATH, delegate: 'CPU' },
          })
        }
        if (cancelled) {
          landmarker.close()
          return
        }
        landmarkerRef.current = landmarker
        setReady(true)
      } catch (e) {
        if (!cancelled) setError(String(e))
      }
    }

    init()

    return () => {
      cancelled = true
      landmarkerRef.current?.close()
      landmarkerRef.current = null
    }
  }, [])

  function detect(video: HTMLVideoElement, timestampMs: number): HandDetection | null {
    const landmarker = landmarkerRef.current
    if (!landmarker || video.readyState < 2) return null
    const result = landmarker.detectForVideo(video, timestampMs)
    return { landmarks: result.landmarks }
  }

  return { ready, error, detect }
}
