// Sends the captured palm photo straight to the Gemini API and asks it to
// judge the heart/head/life lines directly, replacing the on-device
// UNet+skeletonize+classify pipeline (which proved too inaccurate without
// rectification - see lib/palmistry/pipeline.ts). The API key is read from
// Vite's client-exposed env (VITE_GEMINI_API_KEY) - this is fine for local
// device testing only; it must NOT be used in a publicly deployed build,
// since anything under import.meta.env.VITE_* is bundled into the shipped
// JS and visible to anyone.
const MODEL = 'gemini-2.5-flash'
const API_URL = `https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:generateContent`

export interface GeminiPoint {
  x: number
  y: number
}

export interface GeminiLineVerdict {
  length: 'long' | 'short'
  interpretation: string
  // Approximate path of the line, as normalized [0,1] coordinates relative to
  // the image (0,0 = top-left, 1,1 = bottom-right). Gemini doesn't have
  // pixel-level vision grounding, so these are rough sketch points, not a
  // precise trace - good enough for an illustrative overlay, not for measurement.
  points: GeminiPoint[]
}

export interface GeminiPalmResult {
  heart: GeminiLineVerdict
  head: GeminiLineVerdict
  life: GeminiLineVerdict
}

const pointSchema = {
  type: 'object',
  properties: {
    x: { type: 'number' },
    y: { type: 'number' },
  },
  required: ['x', 'y'],
}

const lineSchema = {
  type: 'object',
  properties: {
    length: { type: 'string', enum: ['long', 'short'] },
    interpretation: { type: 'string' },
    points: { type: 'array', items: pointSchema },
  },
  required: ['length', 'interpretation', 'points'],
}

const RESPONSE_SCHEMA = {
  type: 'object',
  properties: {
    heart: lineSchema,
    head: lineSchema,
    life: lineSchema,
  },
  required: ['heart', 'head', 'life'],
}

const PROMPT = `あなたは手相占い師です。渡された手のひらの写真を見て、感情線(heart line)・知能線(head line)・生命線(life line)の3本それぞれについて、
- 線が長いか短いか(一般的な手相の基準で判断してください)
- その長さに基づく、エンターテインメント目的の前向きな性格・運勢の解釈文(日本語、2〜3文程度)
- その線が画像上でだいたいどこを通っているかを示す、5〜10点程度の座標列(points)。各点はx,yともに0.0〜1.0の正規化座標で、(0,0)が画像の左上、(1,1)が画像の右下です。点は線の始点から終点に向かって順番に並べてください。あなたは正確な画素座標を見ているわけではないので、おおよその位置・形でかまいません。
を出力してください。医学的・科学的な主張は避け、楽しい読み物として書いてください。指定したJSON形式のみで出力してください。`

function canvasToBase64Jpeg(canvas: HTMLCanvasElement): string {
  const dataUrl = canvas.toDataURL('image/jpeg', 0.9)
  return dataUrl.slice(dataUrl.indexOf(',') + 1)
}

export type AnalyzeWithGeminiResult =
  | { ok: true; result: GeminiPalmResult }
  | { ok: false; reason: 'no-api-key' | 'request-failed'; detail?: string }

export async function analyzePalmWithGemini(canvas: HTMLCanvasElement): Promise<AnalyzeWithGeminiResult> {
  const apiKey = import.meta.env.VITE_GEMINI_API_KEY as string | undefined
  if (!apiKey) return { ok: false, reason: 'no-api-key' }

  const imageBase64 = canvasToBase64Jpeg(canvas)

  const body = {
    contents: [
      {
        parts: [{ inlineData: { mimeType: 'image/jpeg', data: imageBase64 } }, { text: PROMPT }],
      },
    ],
    generationConfig: {
      responseMimeType: 'application/json',
      responseSchema: RESPONSE_SCHEMA,
    },
  }

  let response: Response
  try {
    response = await fetch(`${API_URL}?key=${apiKey}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
  } catch (e) {
    return { ok: false, reason: 'request-failed', detail: String(e) }
  }

  if (!response.ok) {
    return { ok: false, reason: 'request-failed', detail: `${response.status} ${await response.text()}` }
  }

  const json = await response.json()
  const text = json.candidates?.[0]?.content?.parts?.[0]?.text
  if (!text) return { ok: false, reason: 'request-failed', detail: 'empty response' }

  try {
    const parsed = JSON.parse(text) as GeminiPalmResult
    return { ok: true, result: parsed }
  } catch (e) {
    return { ok: false, reason: 'request-failed', detail: `invalid JSON: ${String(e)}` }
  }
}
