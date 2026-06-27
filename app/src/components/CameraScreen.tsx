import { useEffect, useRef, useState } from 'react'
import { useHandLandmarker } from '../hooks/useHandLandmarker'
import { evaluateQuality, sampleBrightness } from '../lib/quality'
import { HAND_CONNECTIONS } from '../lib/handConnections'
import type { NormalizedLandmark } from '@mediapipe/tasks-vision'
import type { QualityState } from '../types'

interface CameraScreenProps {
  onCapture: (imageDataUrl: string) => void
  onCancel: () => void
}

const HOLD_MS = 1200
const STATE_UPDATE_INTERVAL_MS = 100

const INITIAL_QUALITY: QualityState = {
  handDetected: false,
  sizeOk: false,
  centeredOk: false,
  brightnessOk: false,
  allOk: false,
  brightness: 0,
  sizeRatio: 0,
}

export function CameraScreen({ onCapture, onCancel }: CameraScreenProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const overlayRef = useRef<HTMLCanvasElement>(null)
  const scratchRef = useRef<HTMLCanvasElement>(document.createElement('canvas'))
  const captureCanvasRef = useRef<HTMLCanvasElement>(document.createElement('canvas'))

  const { ready, error: modelError, detect } = useHandLandmarker()
  const [cameraError, setCameraError] = useState<string | null>(null)
  const [quality, setQuality] = useState<QualityState>(INITIAL_QUALITY)
  const [holdProgress, setHoldProgress] = useState(0)

  const okSinceRef = useRef<number | null>(null)
  const lastStateUpdateRef = useRef(0)
  const capturedRef = useRef(false)
  const rafRef = useRef<number>(0)

  useEffect(() => {
    let stream: MediaStream | null = null
    let cancelled = false

    async function startCamera() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 1280 } },
          audio: false,
        })
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop())
          return
        }
        if (videoRef.current) {
          videoRef.current.srcObject = stream
          await videoRef.current.play()
        }
      } catch (e) {
        // StrictMode (dev only) mounts this effect twice in quick succession, which can abort
        // the first play() call as the second mount takes over - that abort is not a real error.
        if (cancelled || (e instanceof DOMException && e.name === 'AbortError')) return
        setCameraError(
          'カメラを起動できませんでした。ブラウザのカメラ権限を許可してください。(' + String(e) + ')'
        )
      }
    }

    startCamera()

    return () => {
      cancelled = true
      stream?.getTracks().forEach((t) => t.stop())
    }
  }, [])

  useEffect(() => {
    if (!ready) return

    function drawOverlay(landmarks: NormalizedLandmark[][] | null, ok: boolean) {
      const canvas = overlayRef.current
      const video = videoRef.current
      if (!canvas || !video) return
      canvas.width = video.videoWidth
      canvas.height = video.videoHeight
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.clearRect(0, 0, canvas.width, canvas.height)

      // Guide frame: where the palm should be placed.
      ctx.save()
      ctx.strokeStyle = ok ? 'rgba(34,197,94,0.9)' : 'rgba(255,255,255,0.5)'
      ctx.lineWidth = 4
      ctx.setLineDash(ok ? [] : [12, 10])
      const gw = canvas.width * 0.6
      const gh = canvas.height * 0.6
      ctx.strokeRect((canvas.width - gw) / 2, (canvas.height - gh) / 2, gw, gh)
      ctx.restore()

      if (landmarks && landmarks.length > 0) {
        const pts = landmarks[0]
        ctx.save()
        ctx.strokeStyle = ok ? '#22c55e' : '#facc15'
        ctx.lineWidth = 3
        for (const [a, b] of HAND_CONNECTIONS) {
          ctx.beginPath()
          ctx.moveTo(pts[a].x * canvas.width, pts[a].y * canvas.height)
          ctx.lineTo(pts[b].x * canvas.width, pts[b].y * canvas.height)
          ctx.stroke()
        }
        ctx.fillStyle = ok ? '#22c55e' : '#facc15'
        for (const p of pts) {
          ctx.beginPath()
          ctx.arc(p.x * canvas.width, p.y * canvas.height, 4, 0, Math.PI * 2)
          ctx.fill()
        }
        ctx.restore()
      }
    }

    function loop() {
      const video = videoRef.current
      if (video && video.readyState >= 2 && !capturedRef.current) {
        const detection = detect(video, performance.now())
        const brightness = sampleBrightness(video, scratchRef.current)
        const q = evaluateQuality(detection?.landmarks ?? null, brightness)

        drawOverlay(detection?.landmarks ?? null, q.allOk)

        const now = performance.now()
        if (now - lastStateUpdateRef.current > STATE_UPDATE_INTERVAL_MS) {
          lastStateUpdateRef.current = now
          setQuality(q)
        }

        if (q.allOk) {
          if (okSinceRef.current === null) okSinceRef.current = now
          const elapsed = now - okSinceRef.current
          setHoldProgress(Math.min(1, elapsed / HOLD_MS))
          if (elapsed >= HOLD_MS) {
            capturedRef.current = true
            capture()
          }
        } else {
          okSinceRef.current = null
          setHoldProgress(0)
        }
      }
      rafRef.current = requestAnimationFrame(loop)
    }

    rafRef.current = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(rafRef.current)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready])

  function capture() {
    const video = videoRef.current
    const canvas = captureCanvasRef.current
    if (!video) return
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.drawImage(video, 0, 0)
    onCapture(canvas.toDataURL('image/jpeg', 0.92))
  }

  function manualCapture() {
    capturedRef.current = true
    capture()
  }

  const checklist = [
    { label: '手を検出', ok: quality.handDetected },
    { label: '手の大きさ', ok: quality.sizeOk },
    { label: '中央に配置', ok: quality.centeredOk },
    { label: '明るさ', ok: quality.brightnessOk },
  ]

  return (
    <div className="relative flex h-full flex-col bg-black text-white">
      <div className="relative flex-1 overflow-hidden">
        <video
          ref={videoRef}
          playsInline
          muted
          className="absolute inset-0 h-full w-full object-cover"
        />
        <canvas ref={overlayRef} className="absolute inset-0 h-full w-full object-cover" />

        {(cameraError || modelError) && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/80 p-6 text-center text-sm text-red-300">
            {cameraError ?? modelError}
          </div>
        )}

        {!ready && !modelError && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/60 text-sm text-white/70">
            検出モデルを読み込み中...
          </div>
        )}

        {holdProgress > 0 && (
          <div className="absolute top-4 left-1/2 -translate-x-1/2 rounded-full bg-black/60 px-4 py-1 text-xs font-medium text-emerald-300">
            自動撮影まで {Math.ceil((1 - holdProgress) * (HOLD_MS / 1000))} 秒
          </div>
        )}
      </div>

      <div className="flex flex-col gap-3 bg-zinc-900 p-4">
        <ul className="grid grid-cols-2 gap-2 text-sm">
          {checklist.map((item) => (
            <li
              key={item.label}
              className={
                'flex items-center gap-2 rounded-lg px-3 py-2 ring-1 ' +
                (item.ok ? 'bg-emerald-500/10 text-emerald-300 ring-emerald-500/30' : 'bg-white/5 text-white/50 ring-white/10')
              }
            >
              <span>{item.ok ? '●' : '○'}</span>
              {item.label}
            </li>
          ))}
        </ul>

        <div className="flex gap-3">
          <button
            type="button"
            onClick={onCancel}
            className="flex-1 rounded-full bg-white/10 px-4 py-3 text-sm font-medium text-white/80"
          >
            戻る
          </button>
          <button
            type="button"
            onClick={manualCapture}
            disabled={!quality.allOk}
            className="flex-[2] rounded-full bg-fuchsia-500 px-4 py-3 text-sm font-semibold text-white shadow-lg shadow-fuchsia-500/30 disabled:bg-white/10 disabled:text-white/30 disabled:shadow-none"
          >
            この内容で撮影する
          </button>
        </div>
      </div>
    </div>
  )
}
