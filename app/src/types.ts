export type AppStep = 'guide' | 'camera' | 'crop' | 'analyzing' | 'result' | 'benchmark' | 'error'

export type AnalysisErrorReason = 'no-hand' | 'insufficient-lines' | 'no-api-key' | 'request-failed' | 'exception'

export interface PalmLineResult {
  key: 'heart' | 'head' | 'life'
  label: string
  color: string
  length: 'long' | 'short'
  description: string
  interpretation: string
}

export interface PalmistryResult {
  capturedAt: string
  lines: PalmLineResult[]
  disclaimer: string
  // Dev-only diagnostic, shown small on the result screen: how many distinct
  // skeleton line candidates group() found before classification. If this is
  // 1 (or otherwise less than 3), classify.ts's duplicate-assignment quirk
  // (see classify.ts:32) makes some/all of heart/head/life identical, which
  // looks like "missing" lines when drawn (the last color drawn wins).
  debugCandidateCount?: number
  // Dev-only diagnostic: the raw UNet output mask (before noise cleanup) and
  // the cleaned mask actually fed into skeletonize/group, as black/white data
  // URLs - lets us see whether heart/head line pixels are present in the
  // model's output at all, vs. getting filtered out downstream.
  debugRawMaskDataUrl?: string
  debugCleanedMaskDataUrl?: string
  debugProbabilityMapDataUrl?: string
  debugClassifiedInfo?: string
}

export interface QualityChecks {
  handDetected: boolean
  sizeOk: boolean
  centeredOk: boolean
  brightnessOk: boolean
}

export interface QualityState extends QualityChecks {
  allOk: boolean
  brightness: number
  sizeRatio: number
}
