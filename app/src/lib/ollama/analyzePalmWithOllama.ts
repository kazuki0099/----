// Frontend client for the local-Ollama judgment step. Posts the palm photo to
// the dev server's /api/analyze middleware (see vite-ollama-plugin.ts), which
// asks a local Ollama VLM to judge each line's length and write its
// interpretation. This is the robust primary result (always produced); the CV
// line overlay is added separately as best-effort (see serverPipeline.ts).
export interface OllamaLineVerdict {
  length: 'long' | 'short'
  interpretation: string
}

export interface OllamaPalmResult {
  heart: OllamaLineVerdict
  head: OllamaLineVerdict
  life: OllamaLineVerdict
}

export type JudgmentResult =
  | { ok: true; result: OllamaPalmResult }
  | { ok: false; reason: 'request-failed'; detail?: string }

// Downscale before sending: a 512px-max JPEG is plenty for the VLM to read the
// palm and keeps the base64 payload / inference time down.
function canvasToBase64Jpeg(canvas: HTMLCanvasElement, maxDim = 512): string {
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
  const url = c.toDataURL('image/jpeg', 0.9)
  return url.slice(url.indexOf(',') + 1)
}

export async function getJudgment(canvas: HTMLCanvasElement): Promise<JudgmentResult> {
  const image = canvasToBase64Jpeg(canvas)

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

  let payload: { content?: string; error?: string }
  try {
    payload = await resp.json()
  } catch (e) {
    return { ok: false, reason: 'request-failed', detail: `invalid server response: ${String(e)}` }
  }

  if (!resp.ok || payload.error) {
    return { ok: false, reason: 'request-failed', detail: payload.error ?? `HTTP ${resp.status}` }
  }
  if (!payload.content) {
    return { ok: false, reason: 'request-failed', detail: 'empty response' }
  }

  try {
    const parsed = JSON.parse(payload.content) as OllamaPalmResult
    return { ok: true, result: parsed }
  } catch (e) {
    return { ok: false, reason: 'request-failed', detail: `invalid JSON from model: ${String(e)}` }
  }
}
