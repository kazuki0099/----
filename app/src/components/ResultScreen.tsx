import type { PalmistryResult } from '../types'

interface ResultScreenProps {
  imageDataUrl: string
  result: PalmistryResult
  onRetry: () => void
}

export function ResultScreen({ imageDataUrl, result, onRetry }: ResultScreenProps) {
  return (
    <div className="flex h-full flex-col overflow-y-auto bg-zinc-950 text-white">
      <div className="relative shrink-0 bg-black">
        <img src={imageDataUrl} alt="captured palm" className="h-80 w-full object-contain" />
        <div className="absolute inset-x-0 bottom-0 h-20 bg-gradient-to-t from-zinc-950 to-transparent" />
        <h1 className="absolute bottom-4 left-5 text-2xl font-semibold">診断結果</h1>
      </div>

      <div className="flex flex-col gap-4 px-5 py-6">
        {result.lines.map((line) => (
          <div key={line.key} className="rounded-2xl bg-white/5 p-4 ring-1 ring-white/10">
            <div className="flex items-center gap-2">
              <span className="h-3 w-3 rounded-full" style={{ backgroundColor: line.color }} />
              <h2 className="font-semibold">{line.label}</h2>
              <span className="ml-auto rounded-full bg-white/10 px-2 py-0.5 text-xs text-white/60">
                {line.length === 'long' ? '長い' : '短い'}
              </span>
            </div>
            <p className="mt-2 text-sm text-white/50">{line.description}</p>
            <p className="mt-2 text-sm text-white/90">{line.interpretation}</p>
          </div>
        ))}

        <p className="mt-2 text-xs leading-relaxed text-white/40">{result.disclaimer}</p>

        {result.debugCandidateCount !== undefined && (
          <div className="rounded-xl bg-white/5 p-3 ring-1 ring-white/10">
            <p className="text-xs text-white/40">(開発用) 検出された候補線: {result.debugCandidateCount}本</p>
            <div className="mt-2 flex gap-2">
              {result.debugProbabilityMapDataUrl && (
                <div>
                  <p className="text-[10px] text-white/30">確信度(明るい=線らしい)</p>
                  <img src={result.debugProbabilityMapDataUrl} className="h-32 w-32 bg-black object-contain" />
                </div>
              )}
              {result.debugRawMaskDataUrl && (
                <div>
                  <p className="text-[10px] text-white/30">UNet出力(生)</p>
                  <img src={result.debugRawMaskDataUrl} className="h-32 w-32 bg-black object-contain" />
                </div>
              )}
              {result.debugCleanedMaskDataUrl && (
                <div>
                  <p className="text-[10px] text-white/30">ノイズ除去後</p>
                  <img src={result.debugCleanedMaskDataUrl} className="h-32 w-32 bg-black object-contain" />
                </div>
              )}
            </div>
            {result.debugClassifiedInfo && (
              <p className="mt-2 text-[10px] break-all whitespace-pre-wrap text-white/30">{result.debugClassifiedInfo}</p>
            )}
          </div>
        )}

        <button
          type="button"
          onClick={onRetry}
          className="mt-4 rounded-full bg-fuchsia-500 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-fuchsia-500/30"
        >
          もう一度撮影する
        </button>
      </div>
    </div>
  )
}
