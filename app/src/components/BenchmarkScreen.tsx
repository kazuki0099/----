import { useRef, useState } from 'react'
import * as ort from 'onnxruntime-web/wasm'

ort.env.wasm.numThreads = 1

const RESIZE = 256
const THRESHOLD = 0.03 // matches code/detection.py post-processing threshold

interface Metrics {
  modelFetchMs: number
  modelLoadMs: number
  preprocessMs: number
  inferenceMs: number
  postprocessMs: number
  totalMs: number
  modelBytes: number
  memoryBeforeMb: number | null
  memoryAfterMb: number | null
}

interface DeviceInfo {
  userAgent: string
  platform: string
  hardwareConcurrency: number
  deviceMemoryGb: number | null
  crossOriginIsolated: boolean
}

function readHeapMb(): number | null {
  const perf = performance as unknown as { memory?: { usedJSHeapSize: number } }
  if (perf.memory) return perf.memory.usedJSHeapSize / 1024 / 1024
  return null
}

function getDeviceInfo(): DeviceInfo {
  const nav = navigator as Navigator & { deviceMemory?: number }
  return {
    userAgent: navigator.userAgent,
    platform: navigator.platform,
    hardwareConcurrency: navigator.hardwareConcurrency,
    deviceMemoryGb: nav.deviceMemory ?? null,
    crossOriginIsolated: window.crossOriginIsolated,
  }
}

function imageToCHWFloat32(img: HTMLImageElement): Float32Array {
  const canvas = document.createElement('canvas')
  canvas.width = RESIZE
  canvas.height = RESIZE
  const ctx = canvas.getContext('2d')!
  ctx.imageSmoothingEnabled = false // mirror Image.NEAREST resampling used in tools.py/detection.py
  ctx.drawImage(img, 0, 0, RESIZE, RESIZE)
  const { data } = ctx.getImageData(0, 0, RESIZE, RESIZE) // RGBA, HWC

  const chw = new Float32Array(3 * RESIZE * RESIZE)
  const plane = RESIZE * RESIZE
  for (let i = 0; i < plane; i++) {
    chw[i] = data[i * 4] / 255
    chw[plane + i] = data[i * 4 + 1] / 255
    chw[2 * plane + i] = data[i * 4 + 2] / 255
  }
  return chw
}

function maskToRGBA(mask: Float32Array): ImageData {
  const rgba = new Uint8ClampedArray(RESIZE * RESIZE * 4)
  for (let i = 0; i < RESIZE * RESIZE; i++) {
    const on = mask[i] > THRESHOLD
    rgba[i * 4] = on ? 255 : 0
    rgba[i * 4 + 1] = on ? 255 : 0
    rgba[i * 4 + 2] = on ? 255 : 0
    rgba[i * 4 + 3] = 255
  }
  return new ImageData(rgba, RESIZE, RESIZE)
}

interface BenchmarkScreenProps {
  onBack: () => void
}

export function BenchmarkScreen({ onBack }: BenchmarkScreenProps) {
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [runCount, setRunCount] = useState(0)
  const [status, setStatus] = useState('idle')
  const [error, setError] = useState<string | null>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const deviceInfo = useRef(getDeviceInfo()).current

  async function run() {
    setError(null)
    setStatus('fetching model...')
    try {
      const t0 = performance.now()
      const memBefore = readHeapMb()

      const modelResp = await fetch('/model/model.onnx')
      const modelBuf = await modelResp.arrayBuffer()
      const t1 = performance.now()

      setStatus('loading session (onnxruntime-web, wasm backend)...')
      const session = await ort.InferenceSession.create(modelBuf, {
        executionProviders: ['wasm'],
      })
      const t2 = performance.now()

      setStatus('preprocessing image...')
      const img = new Image()
      img.src = '/model/hand1.jpg'
      await new Promise((resolve, reject) => {
        img.onload = resolve
        img.onerror = reject
      })
      const chw = imageToCHWFloat32(img)
      const inputTensor = new ort.Tensor('float32', chw, [1, 3, RESIZE, RESIZE])
      const t3 = performance.now()

      setStatus('running inference...')
      const feeds: Record<string, ort.Tensor> = {}
      feeds[session.inputNames[0]] = inputTensor
      const results = await session.run(feeds)
      const t4 = performance.now()

      setStatus('postprocessing + rendering...')
      const output = results[session.outputNames[0]]
      const maskData = output.data as Float32Array
      const rgba = maskToRGBA(maskData)
      const canvas = canvasRef.current!
      canvas.width = RESIZE
      canvas.height = RESIZE
      canvas.getContext('2d')!.putImageData(rgba, 0, 0)
      const t5 = performance.now()
      const memAfter = readHeapMb()

      setMetrics({
        modelFetchMs: t1 - t0,
        modelLoadMs: t2 - t1,
        preprocessMs: t3 - t2,
        inferenceMs: t4 - t3,
        postprocessMs: t5 - t4,
        totalMs: t5 - t0,
        modelBytes: modelBuf.byteLength,
        memoryBeforeMb: memBefore,
        memoryAfterMb: memAfter,
      })
      setRunCount((c) => c + 1)
      setStatus('done')
    } catch (e) {
      setError(String(e))
      setStatus('error')
    }
  }

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto bg-zinc-950 p-5 text-white">
      <button type="button" onClick={onBack} className="self-start text-sm text-white/50">
        ← 戻る
      </button>
      <h1 className="text-xl font-semibold">ONNX推論ベンチマーク</h1>
      <p className="text-xs text-white/50">
        固定入力 <code>/model/hand1.jpg</code> を256x256にリサイズし、UNet ONNXモデル(onnxruntime-web,
        wasm backend)で推論します。実機計測用です。
      </p>

      <button
        type="button"
        onClick={run}
        className="rounded-full bg-fuchsia-500 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-fuchsia-500/30"
      >
        推論を実行 ({runCount}回目)
      </button>
      <p className="text-sm text-white/70">status: {status}</p>
      {error && <pre className="whitespace-pre-wrap text-xs text-red-300">{error}</pre>}

      <canvas
        ref={canvasRef}
        className="w-32 self-center rounded-lg ring-1 ring-white/10"
        style={{ imageRendering: 'pixelated' }}
      />

      {metrics && (
        <table className="w-full text-xs">
          <tbody>
            {Object.entries(metrics).map(([k, v]) => (
              <tr key={k} className="border-b border-white/10">
                <td className="py-1 pr-2 text-white/50">{k}</td>
                <td className="py-1 text-right font-mono">
                  {v === null ? 'n/a' : typeof v === 'number' ? v.toFixed(2) : String(v)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <h2 className="mt-2 text-sm font-semibold text-white/70">デバイス情報</h2>
      <table className="w-full text-xs">
        <tbody>
          {Object.entries(deviceInfo).map(([k, v]) => (
            <tr key={k} className="border-b border-white/10">
              <td className="py-1 pr-2 align-top text-white/50">{k}</td>
              <td className="py-1 text-right font-mono break-all">{String(v)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
