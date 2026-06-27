interface AnalyzingScreenProps {
  imageDataUrl: string
  // human-readable status for the current stage (caller maps its own stage enum)
  statusText?: string
}

export function AnalyzingScreen({ imageDataUrl, statusText }: AnalyzingScreenProps) {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-8 bg-black px-6 text-center text-white">
      <div className="relative h-56 w-56 overflow-hidden rounded-3xl ring-1 ring-white/10">
        <img src={imageDataUrl} alt="captured palm" className="h-full w-full object-cover" />
        <div className="absolute inset-0 animate-pulse bg-fuchsia-500/20" />
      </div>
      <div>
        <p className="text-lg font-semibold">手相を解析中...</p>
        <p className="mt-1 text-sm text-white/50">
          {statusText ?? '線の形と長さを読み取っています'}
        </p>
      </div>
      <div className="h-1 w-48 overflow-hidden rounded-full bg-white/10">
        <div className="h-full w-1/3 animate-[loading_1.2s_ease-in-out_infinite] rounded-full bg-fuchsia-500" />
      </div>
      <style>{`
        @keyframes loading {
          0% { transform: translateX(-100%); }
          100% { transform: translateX(300%); }
        }
      `}</style>
    </div>
  )
}
