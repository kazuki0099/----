import { lazy, Suspense, useState } from 'react'
import { GuideScreen } from './components/GuideScreen'
import { CameraScreen } from './components/CameraScreen'
import { CropScreen } from './components/CropScreen'
import { AnalyzingScreen } from './components/AnalyzingScreen'
import { ResultScreen } from './components/ResultScreen'
import { AnalysisErrorScreen } from './components/AnalysisErrorScreen'

// Dev-only ONNX benchmark tool. Lazy-loaded so its onnxruntime-web import (and
// the ~13MB wasm) is split into a separate chunk fetched only when opened,
// instead of bloating the main bundle the phone downloads on every visit.
const BenchmarkScreen = lazy(() =>
  import('./components/BenchmarkScreen').then((m) => ({ default: m.BenchmarkScreen }))
)
import { analyzePalmServer, type ServerStage } from './lib/ollama/serverPipeline'
import { detectHandLandmarksOnCanvas } from './lib/mediapipe/staticHandLandmarker'
import { computeHandCropBox } from './lib/palmistry/prepareInput'
import type { AnalysisErrorReason, AppStep, PalmistryResult } from './types'

const STAGE_LABELS: Record<ServerStage, string> = {
  analyzing: 'AIが手相を解析中...',
}

interface CropRect {
  sx: number
  sy: number
  size: number
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => resolve(img)
    img.onerror = reject
    img.src = src
  })
}

function App() {
  const [step, setStep] = useState<AppStep>('guide')
  // the full captured/uploaded image, before manual cropping
  const [sourceDataUrl, setSourceDataUrl] = useState<string | null>(null)
  // MediaPipe-suggested crop (hand bbox) used as the crop frame's initial position
  const [suggestedCrop, setSuggestedCrop] = useState<CropRect | undefined>(undefined)
  // the image shown on the analyzing/result screens (cropped + annotated)
  const [imageDataUrl, setImageDataUrl] = useState<string | null>(null)
  const [result, setResult] = useState<PalmistryResult | null>(null)
  const [errorReason, setErrorReason] = useState<AnalysisErrorReason>('no-hand')
  const [errorDetail, setErrorDetail] = useState<string | null>(null)
  const [analyzeStage, setAnalyzeStage] = useState<ServerStage | undefined>(undefined)

  // Runs MediaPipe on the full image once to auto-place the crop frame on the
  // detected hand, then opens the crop step. The user usually just confirms; if
  // detection fails (suggestedCrop stays undefined) the frame defaults to center
  // and they crop manually. (After cropping we re-detect on the cropped region,
  // which is more accurate than the full frame.)
  async function openCrop(dataUrl: string) {
    setSourceDataUrl(dataUrl)
    setSuggestedCrop(undefined)
    setStep('crop')
    const img = await loadImage(dataUrl)
    const canvas = document.createElement('canvas')
    canvas.width = img.naturalWidth
    canvas.height = img.naturalHeight
    canvas.getContext('2d')!.drawImage(img, 0, 0)
    const landmarks = await detectHandLandmarksOnCanvas(canvas).catch(() => null)
    if (landmarks) {
      const box = computeHandCropBox(
        landmarks.map((l) => ({ x: l.x, y: l.y })),
        canvas.width,
        canvas.height
      )
      setSuggestedCrop({ sx: box.sx, sy: box.sy, size: box.side })
    }
  }

  function handleCapture(dataUrl: string) {
    openCrop(dataUrl)
  }

  async function handleUpload(file: File) {
    const bitmap = await createImageBitmap(file).catch(() => null)
    if (!bitmap) {
      setErrorReason('exception')
      setErrorDetail('画像を読み込めませんでした')
      setStep('error')
      return
    }
    const canvas = document.createElement('canvas')
    canvas.width = bitmap.width
    canvas.height = bitmap.height
    canvas.getContext('2d')!.drawImage(bitmap, 0, 0)
    openCrop(canvas.toDataURL('image/jpeg', 0.92))
  }

  async function handleCropConfirm(crop: { sx: number; sy: number; size: number }) {
    if (!sourceDataUrl) return
    const img = await loadImage(sourceDataUrl)
    const canvas = document.createElement('canvas')
    canvas.width = crop.size
    canvas.height = crop.size
    canvas
      .getContext('2d')!
      .drawImage(img, crop.sx, crop.sy, crop.size, crop.size, 0, 0, crop.size, crop.size)

    setImageDataUrl(canvas.toDataURL('image/jpeg', 0.92))
    setStep('analyzing')
    analyzePalmServer(canvas, setAnalyzeStage)
      .then((res) => {
        if (res.ok) {
          setImageDataUrl(res.displayImageDataUrl)
          setResult(res.result)
          setStep('result')
        } else {
          setErrorReason(res.reason)
          setErrorDetail(res.detail ?? null)
          setStep('error')
        }
      })
      .catch((e) => {
        setErrorReason('exception')
        setErrorDetail(String(e))
        setStep('error')
      })
  }

  function reset() {
    setImageDataUrl(null)
    setResult(null)
    setErrorDetail(null)
    setStep('camera')
  }

  return (
    <div className="mx-auto h-svh max-w-md bg-zinc-950 shadow-2xl">
      {step === 'guide' && (
        <GuideScreen
          onStart={() => setStep('camera')}
          onUpload={handleUpload}
          onBenchmark={() => setStep('benchmark')}
        />
      )}
      {step === 'benchmark' && (
        <Suspense fallback={<div className="p-6 text-sm text-white/60">読み込み中...</div>}>
          <BenchmarkScreen onBack={() => setStep('guide')} />
        </Suspense>
      )}
      {step === 'camera' && (
        <CameraScreen onCapture={handleCapture} onCancel={() => setStep('guide')} />
      )}
      {step === 'crop' && sourceDataUrl && (
        <CropScreen
          imageDataUrl={sourceDataUrl}
          suggestedCrop={suggestedCrop}
          onConfirm={handleCropConfirm}
          onCancel={() => setStep('camera')}
        />
      )}
      {step === 'analyzing' && imageDataUrl && (
        <AnalyzingScreen
          imageDataUrl={imageDataUrl}
          statusText={analyzeStage ? STAGE_LABELS[analyzeStage] : undefined}
        />
      )}
      {step === 'error' && (
        <AnalysisErrorScreen reason={errorReason} detail={errorDetail} onRetry={reset} />
      )}
      {step === 'result' && imageDataUrl && result && (
        <ResultScreen imageDataUrl={imageDataUrl} result={result} onRetry={reset} />
      )}
    </div>
  )
}

export default App
