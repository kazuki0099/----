import type { Plugin } from 'vite'

// Dev-server middleware that orchestrates the all-server palm analysis for the
// phone (which loads the app over self-signed HTTPS and therefore can't reach
// the HTTP backends directly - mixed-content block). This server-side hop calls:
//   1. the Python CV server (server/main.py) - faithful original UNet pipeline:
//      rectification → UNet → skeletonize/classify → colored line drawing +
//      long/short verdict. Returns the annotated image + lengths.
//   2. a local Ollama VLM - writes the positive interpretation text.
// and returns the merged result. See docs/server-llm-design.md.
const OLLAMA_URL = process.env.OLLAMA_URL || 'http://localhost:11434'
const OLLAMA_MODEL = process.env.OLLAMA_MODEL || 'qwen2.5vl:3b'
const PALM_CV_URL = process.env.PALM_CV_URL || 'http://localhost:8000'

const CV_TIMEOUT_MS = 30_000
const OLLAMA_TIMEOUT_MS = 90_000 // generous: covers a cold model load on first call

async function fetchWithTimeout(url: string, init: RequestInit, timeoutMs: number): Promise<Response> {
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), timeoutMs)
  try {
    return await fetch(url, { ...init, signal: ctrl.signal })
  } catch (e) {
    if (ctrl.signal.aborted) throw new Error(`timeout after ${timeoutMs / 1000}s: ${url}`)
    throw e
  } finally {
    clearTimeout(timer)
  }
}

type Len = 'long' | 'short'
type Lengths = { heart: Len; head: Len; life: Len }
type Verdict = { length: Len; interpretation: string }

const jp = (l: Len) => (l === 'long' ? '長い' : '短い')

const POSITIVE_RULES = `解釈文のルール（最重要・必ず守る）:
- 必ず100%ポジティブに書く。短所・弱点・不安をあおる語（例:「自信がない」「欠けている」「独断的」「失う」「難しい」）は一切使わない。
- どんな線も「その人の魅力・強み・才能」として褒める方向だけで描写する。
- 医学的・科学的な主張は書かない。`

// Used when the CV server already decided the lengths (interpretation only).
// Text-only (no image): the interpretation is a function of the length, so we
// skip sending the photo - a text-only generation is far faster than a vision
// pass on the 3B VLM (the dominant latency), and the result is equivalent.
// Shortened to 1-2 sentences (+ num_predict cap in callOllama) for speed, with
// few-shot examples and an explicit banned-word list to keep the small model
// from slipping into negative phrasing.
function interpretPrompt(lengths: Lengths): string {
  return `あなたは明るくポジティブなプロの手相占い師です。各線の長短に基づいて、占いの解釈文を書いてください。

判定済みの長短（変更しないこと）:
- 感情線(heart): ${jp(lengths.heart)}
- 知能線(head): ${jp(lengths.head)}
- 生命線(life): ${jp(lengths.life)}

ルール（厳守）:
- 各 interpretation は日本語で1〜2文、各40字程度。簡潔に。
- 100%ポジティブのみ。次の語は絶対に使わない: 「自信がない」「欠けている」「独断的」「失う」「難しい」「しかし」「注意」「弱い」「不安」「心配」「ただし」。
- 短い線も長所・才能として褒める。医学的・科学的な主張はしない。
- 良い例:「感情豊かで、人の気持ちに寄り添える温かさがあります。」
- 良い例:「直感が冴えていて、ここぞという場面で力を発揮できます。」

次の形式の JSON のみを出力（前後に説明文を付けない）:
{"heart":{"interpretation":"..."},"head":{"interpretation":"..."},"life":{"interpretation":"..."}}`
}

// Used when the CV server couldn't judge (fallback): VLM judges length too.
const JUDGE_PROMPT = `あなたは明るくポジティブなプロの手相占い師です。渡された手のひらの写真を観察し、感情線(heart)・知能線(head)・生命線(life)の3本について、length（"long" か "short"）と解釈文(interpretation, 日本語2〜3文)を判定してください。
${POSITIVE_RULES}

次の形式の JSON のみを出力（前後に説明文を付けない）:
{"heart":{"length":"long","interpretation":"..."},"head":{"length":"short","interpretation":"..."},"life":{"length":"long","interpretation":"..."}}`

async function readBody(req: import('http').IncomingMessage): Promise<string> {
  const chunks: Buffer[] = []
  for await (const chunk of req) chunks.push(chunk as Buffer)
  return Buffer.concat(chunks).toString('utf8')
}

// `image` optional: omit it for a fast text-only generation (interpretation),
// include it when the model must actually look at the palm (length judgment).
async function callOllama(prompt: string, image?: string): Promise<Record<string, unknown>> {
  const message: Record<string, unknown> = { role: 'user', content: prompt }
  if (image) message.images = [image]
  const resp = await fetchWithTimeout(
    `${OLLAMA_URL}/api/chat`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: OLLAMA_MODEL,
        stream: false,
        format: 'json',
        keep_alive: '30m',
        options: { num_predict: 220, temperature: 0.6 }, // cap length for speed
        messages: [message],
      }),
    },
    OLLAMA_TIMEOUT_MS
  )
  if (!resp.ok) throw new Error(`ollama ${resp.status}: ${await resp.text()}`)
  const data = (await resp.json()) as { message?: { content?: string } }
  return JSON.parse(data.message?.content ?? '{}')
}

// Negative/cautionary words the interpretation must never contain. Measured at
// ~8% of lines with the prompt alone (the 3B model slips, esp. on "life short"),
// so we regenerate once when any appear.
const BANNED = [
  '自信がない', '欠けて', '独断', '失う', '難しい', 'しかし', '注意', '弱い',
  '不安', '心配', 'ただし', '苦手', 'できない', 'ありません', '寿命', '短命',
]

interface InterpMap {
  heart?: { interpretation?: string }
  head?: { interpretation?: string }
  life?: { interpretation?: string }
}

function hasBanned(interp: InterpMap): boolean {
  return (['heart', 'head', 'life'] as const).some((k) => {
    const t = interp[k]?.interpretation ?? ''
    return BANNED.some((b) => t.includes(b))
  })
}

// Get interpretations, regenerating once if the first result contains banned
// (negative/cautionary) wording. Keeps the cleaner of the two.
async function getInterpretationsGuarded(prompt: string): Promise<InterpMap> {
  const first = (await callOllama(prompt)) as InterpMap
  if (!hasBanned(first)) return first
  const second = (await callOllama(prompt)) as InterpMap
  console.log('[analyze] interpretation regenerated (banned word in first)')
  return hasBanned(second) ? first : second
}

// Fire-and-forget warmup so the first real request doesn't pay the model's
// cold VRAM-load cost (observed ~13-46s otherwise).
function warmupOllama() {
  fetchWithTimeout(
    `${OLLAMA_URL}/api/chat`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: OLLAMA_MODEL,
        stream: false,
        keep_alive: '30m',
        messages: [{ role: 'user', content: 'hi' }],
      }),
    },
    OLLAMA_TIMEOUT_MS
  )
    .then(() => console.log(`[analyze] Ollama warmed up (${OLLAMA_MODEL})`))
    .catch((e) => console.log(`[analyze] Ollama warmup skipped: ${String(e)}`))
}

interface CvResult {
  ok: boolean
  stage: string
  image_b64?: string
  lengths?: Lengths
}

export function ollamaProxy(): Plugin {
  return {
    name: 'palm-analyze-proxy',
    configureServer(server) {
      warmupOllama()
      server.middlewares.use('/api/analyze', async (req, res) => {
        if (req.method !== 'POST') {
          res.statusCode = 405
          res.end(JSON.stringify({ error: 'method not allowed' }))
          return
        }
        res.setHeader('Content-Type', 'application/json')
        const t0 = Date.now()
        try {
          const { image } = JSON.parse(await readBody(req)) as { image?: string }
          if (!image) {
            res.statusCode = 400
            res.end(JSON.stringify({ error: 'missing image' }))
            return
          }

          // 1) CV server: lines + lengths + annotated image (best-effort).
          let cv: CvResult = { ok: false, stage: 'cv-unreachable' }
          try {
            const cvResp = await fetchWithTimeout(
              `${PALM_CV_URL}/cv`,
              {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image }),
              },
              CV_TIMEOUT_MS
            )
            if (cvResp.ok) cv = (await cvResp.json()) as CvResult
            else cv = { ok: false, stage: `cv-${cvResp.status}` }
          } catch (e) {
            cv = { ok: false, stage: 'cv-unreachable' }
            console.log(`[analyze] CV server error: ${String(e)}`)
          }
          console.log(`[analyze] CV stage=${cv.stage} ok=${cv.ok} (${((Date.now() - t0) / 1000).toFixed(1)}s)`)

          // 2) VLM: interpretation (lengths known -> fast text-only) or full
          //    judgment with the image (fallback when CV couldn't decide).
          let lengths: Lengths
          let lines: Record<'heart' | 'head' | 'life', Verdict>
          if (cv.ok && cv.lengths) {
            lengths = cv.lengths
            const interp = await getInterpretationsGuarded(interpretPrompt(lengths))
            lines = {
              heart: { length: lengths.heart, interpretation: interp.heart?.interpretation ?? '' },
              head: { length: lengths.head, interpretation: interp.head?.interpretation ?? '' },
              life: { length: lengths.life, interpretation: interp.life?.interpretation ?? '' },
            }
          } else {
            const j = (await callOllama(JUDGE_PROMPT, image)) as Record<
              'heart' | 'head' | 'life',
              Partial<Verdict>
            >
            lines = {
              heart: { length: j.heart?.length ?? 'long', interpretation: j.heart?.interpretation ?? '' },
              head: { length: j.head?.length ?? 'short', interpretation: j.head?.interpretation ?? '' },
              life: { length: j.life?.length ?? 'long', interpretation: j.life?.interpretation ?? '' },
            }
          }

          console.log(`[analyze] done in ${((Date.now() - t0) / 1000).toFixed(1)}s`)
          res.end(JSON.stringify({ image_b64: cv.image_b64 ?? null, lines }))
        } catch (e) {
          console.log(`[analyze] error after ${((Date.now() - t0) / 1000).toFixed(1)}s: ${String(e)}`)
          res.statusCode = 500
          res.end(JSON.stringify({ error: String(e) }))
        }
      })
    },
  }
}
