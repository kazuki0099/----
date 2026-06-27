import { useRef, useState } from 'react'
import * as ort from 'onnxruntime-web'
import './App.css'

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

// performance.memory is Chrome-only (non-standard); Safari has no equivalent API.
function readHeapMb(): number | null {
  const perf = performance as unknown as { memory?: { usedJSHeapSize: number } }
  if (perf.memory) return perf.memory.usedJSHeapSize / 1024 / 1024
  return null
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
    chw[i] = data[i * 4] / 255 // R
    chw[plane + i] = data[i * 4 + 1] / 255 // G
    chw[2 * plane + i] = data[i * 4 + 2] / 255 // B
  }
  return chw
}

function maskToRGBA(mask: Float32Array): ImageData {
  // The exported ONNX model outputs a single-channel logit map (1,1,256,256) per
  // code/model.py (n_classes=1). For on-screen display we render it as an RGBA
  // canvas image (4 channels = R,G,B,A), not because the model itself is 4-channel.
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

function App() {
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [status, setStatus] = useState('idle')
  const [error, setError] = useState<string | null>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  async function runPoC() {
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
      setStatus('done')
    } catch (e) {
      setError(String(e))
      setStatus('error')
    }
  }

  return (
    <div style={{ padding: 24, fontFamily: 'sans-serif' }}>
      <h1>PoC-2/3: onnxruntime-web UNet inference</h1>
      <p>
        Fixed input: <code>/model/hand1.jpg</code> (from yeonsumia/palmistry{' '}
        <code>code/input/hand1.jpg</code>), resized to 256x256, fed to{' '}
        <code>model.onnx</code> exported in PoC-1.
      </p>
      <button onClick={runPoC}>Run PoC</button>
      <p>status: {status}</p>
      {error && <pre style={{ color: 'red' }}>{error}</pre>}
      <canvas ref={canvasRef} style={{ border: '1px solid #ccc', width: 256, height: 256 }} />
      {metrics && (
        <table style={{ marginTop: 16, borderCollapse: 'collapse' }}>
          <tbody>
            {Object.entries(metrics).map(([k, v]) => (
              <tr key={k}>
                <td style={{ border: '1px solid #ccc', padding: 4 }}>{k}</td>
                <td style={{ border: '1px solid #ccc', padding: 4 }}>
                  {v === null ? 'n/a (not exposed by this browser)' : typeof v === 'number' ? v.toFixed(2) : String(v)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  )
}

export default App
