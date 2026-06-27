import type { PalmistryResult } from '../types'

// Fixed mock result. Mirrors the structure of the original yeonsumia/palmistry
// product (code/measurement.py): 3 lines (heart/head/life), each with a
// long/short verdict, a description, and an interpretation. AI inference is
// out of scope for this MVP - this object is always returned regardless of
// the captured photo.
export const MOCK_PALMISTRY_RESULT: PalmistryResult = {
  capturedAt: '',
  lines: [
    {
      key: 'heart',
      label: '感情線',
      color: '#f43f5e',
      length: 'long',
      description: '人差し指の下から手の側面まで伸びる線。感情表現や恋愛・人間関係の深さを表す。',
      interpretation: '線が長く、深い結びつきを大切にするタイプ。一人のパートナーと長く向き合う関係を好む傾向があります。',
    },
    {
      key: 'head',
      label: '知能線',
      color: '#22c55e',
      length: 'short',
      description: '親指と人差し指の間から手の中央へ伸びる線。考え方の傾向や集中力を表す。',
      interpretation: '線が短く、一つのことに深く集中するタイプ。物事を着実に掘り下げて考える力に長けています。',
    },
    {
      key: 'life',
      label: '生命線',
      color: '#3b82f6',
      length: 'long',
      description: '親指の付け根を囲むように伸びる線。生命力や行動範囲、協調性を表す。',
      interpretation: '線が長く、周囲と協力しながら物事を進めるタイプ。チームでの活動に向いています。',
    },
  ],
  disclaimer:
    '本結果はエンターテインメント目的のモック表示です。実際の手相診断AIはまだ接続されていません。',
}

export function getMockPalmistryResult(): PalmistryResult {
  return { ...MOCK_PALMISTRY_RESULT, capturedAt: new Date().toISOString() }
}

// Simulates the AI inference latency observed in docs/poc-results.md (~2s for a
// single UNet pass on desktop) so the analyzing screen feels representative.
export function mockAnalyze(): Promise<PalmistryResult> {
  return new Promise((resolve) => {
    setTimeout(() => resolve(getMockPalmistryResult()), 2000)
  })
}
