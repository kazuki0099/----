// Port of code/measurement.py's measure(): thresholds derived from hand landmarks,
// long/short verdict per line, and content generation. Text is translated to
// Japanese; the threshold formulas and tip-point logic are unchanged from the original.
import type { LinePoint } from './types'
import type { PalmistryResult } from '../../types'

export interface HandLandmarkPoint {
  x: number
  y: number
}

export const LINE_META = [
  {
    key: 'heart' as const,
    label: '感情線',
    color: '#f43f5e',
    description: '人差し指の下から手の側面まで伸びる線。感情表現や恋愛・人間関係の深さを表す。',
    long: '線が長く、深い結びつきを大切にするタイプ。一人のパートナーと長く向き合う関係を好む傾向があります。',
    short: '線が短く、多くの人と出会い、幅広い人間関係を築くタイプです。',
  },
  {
    key: 'head' as const,
    label: '知能線',
    color: '#22c55e',
    description: '親指と人差し指の間から手の中央へ伸びる線。考え方の傾向や集中力を表す。',
    long: '線が長く、幅広いテーマに興味を持ち探求するタイプです。',
    short: '線が短く、一つのことに深く集中するタイプ。物事を着実に掘り下げて考える力に長けています。',
  },
  {
    key: 'life' as const,
    label: '生命線',
    color: '#3b82f6',
    description: '親指の付け根を囲むように伸びる線。生命力や行動範囲、協調性を表す。',
    long: '線が長く、周囲と協力しながら物事を進めるタイプ。チームでの活動に向いています。',
    short: '線が短く、自立心が強く、自分のペースで物事を進めるタイプです。',
  },
]

const DISCLAIMER =
  '本結果はAIによる手相線の検出結果を基にした簡易診断です。エンターテインメント目的であり、医学的・科学的な根拠はありません。'

// Mirrors measurement.py:39-64 (heart=lines[0]/head=lines[1]/life=lines[2], tip point
// selection, and long/short comparisons).
export function generateFortune(
  classifiedLines: (LinePoint[] | null)[],
  landmarks: HandLandmarkPoint[],
  imageWidth: number,
  imageHeight: number
): PalmistryResult | null {
  if (classifiedLines.some((l) => l === null) || classifiedLines.length < 3) return null

  const zero = landmarks[0].y
  const one = landmarks[1].y
  const five = landmarks[5].x
  const nine = landmarks[9].x
  const thirteen = landmarks[13].x

  const heartThresX = imageWidth * (1 - (nine + ((five - nine) * 2) / 5))
  const headThresX = imageWidth * (1 - (thirteen + (nine - thirteen) / 3))
  const lifeThresY = imageHeight * (one + (zero - one) / 3)

  const heartLine = classifiedLines[0] as LinePoint[]
  const headLine = classifiedLines[1] as LinePoint[]
  const lifeLine = classifiedLines[2] as LinePoint[]

  // points are stored [y, x, dy, dx]; tip uses (x, y) order like measurement.py's
  // `tuple(reversed(l[:2]))`.
  const heartTipX = heartLine[0][1]
  const headTipX = headLine[headLine.length - 1][1]
  const lifeTipY = lifeLine[lifeLine.length - 1][0]

  const heartLong = heartTipX < heartThresX
  const headLong = headTipX > headThresX
  const lifeLong = lifeTipY > lifeThresY

  const verdicts = [heartLong, headLong, lifeLong]

  return {
    capturedAt: new Date().toISOString(),
    lines: LINE_META.map((meta, i) => ({
      key: meta.key,
      label: meta.label,
      color: meta.color,
      length: verdicts[i] ? 'long' : 'short',
      description: meta.description,
      interpretation: verdicts[i] ? meta.long : meta.short,
    })),
    disclaimer: DISCLAIMER,
  }
}
