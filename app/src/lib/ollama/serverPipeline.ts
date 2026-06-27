// All-server analysis client. Sends the cropped palm photo to /api/analyze
// (Vite middleware → Python CV server for the faithful original line-detection
// pipeline + Ollama VLM for interpretation), and gets back the annotated image
// (colored heart/head/life lines drawn server-side) plus each line's length and
// interpretation. The client no longer runs any CV/ONNX/MediaPipe itself.
import { LINE_META } from '../palmistry/fortune'
import type { PalmistryResult } from '../../types'

export type ServerAnalyzeResult =
  | { ok: true; result: PalmistryResult; displayImageDataUrl: string }
  | { ok: false; reason: 'request-failed'; detail?: string }

export type ServerStage = 'analyzing'

const DISCLAIMER =
  '本結果はAIによる手相の画像解析を基にした簡易診断です。エンターテインメント目的であり、医学的・科学的な根拠はありません。'

type Len = 'long' | 'short'
interface ServerLines {
  heart: { length: Len; interpretation: string }
  head: { length: Len; interpretation: string }
  life: { length: Len; interpretation: string }
}

// Send a high-res, lightly-compressed JPEG: the server's rectification/homography
// warp and the high-res annotated display image both benefit from resolution
// (the UNet detection step still downsamples to 256 internally).
function canvasToBase64Jpeg(canvas: HTMLCanvasElement, maxDim = 1024): string {
  let c = canvas
  const m = Math.max(canvas.width, canvas.height)
  if (m > maxDim) {
    const scale = maxDim / m
    const tmp = document.createElement('canvas')
    tmp.width = Math.round(canvas.width * scale)
    tmp.height = Math.round(canvas.height * scale)
    tmp.getContext('2d')!.drawImage(canvas, 0, 0, tmp.width, tmp.height)
    c = tmp
  }
  const url = c.toDataURL('image/jpeg', 0.95)
  return url.slice(url.indexOf(',') + 1)
}

export async function analyzePalmServer(
  rawCapture: HTMLCanvasElement,
  onStage?: (stage: ServerStage) => void
): Promise<ServerAnalyzeResult> {
  onStage?.('analyzing')
  const image = canvasToBase64Jpeg(rawCapture)

  let resp: Response
  try {
    resp = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image }),
    })
  } catch (e) {
    return { ok: false, reason: 'request-failed', detail: String(e) }
  }

  let payload: { image_b64?: string | null; lines?: ServerLines; error?: string }
  try {
    payload = await resp.json()
  } catch (e) {
    return { ok: false, reason: 'request-failed', detail: `invalid server response: ${String(e)}` }
  }
  if (!resp.ok || payload.error || !payload.lines) {
    return { ok: false, reason: 'request-failed', detail: payload.error ?? `HTTP ${resp.status}` }
  }

  const lines = payload.lines
  const result: PalmistryResult = {
    capturedAt: new Date().toISOString(),
    lines: LINE_META.map((meta) => ({
      key: meta.key,
      label: meta.label,
      color: meta.color,
      length: lines[meta.key].length,
      description: meta.description,
      interpretation: lines[meta.key].interpretation,
    })),
    disclaimer: DISCLAIMER,
  }

  // Prefer the server's annotated image (colored lines); fall back to the raw crop.
  const displayImageDataUrl = payload.image_b64
    ? `data:image/png;base64,${payload.image_b64}`
    : rawCapture.toDataURL('image/jpeg', 0.92)

  return { ok: true, result, displayImageDataUrl }
}
