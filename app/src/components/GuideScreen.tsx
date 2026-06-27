import { useRef } from 'react'

interface GuideScreenProps {
  onStart: () => void
  onUpload: (file: File) => void
  onBenchmark: () => void
}

const TIPS = [
  { title: '手のひらを開く', body: '利き手の手のひらを大きく開き、指を軽く広げてください。' },
  { title: '明るい場所で', body: '自然光や室内照明の下で、手全体に光が当たるようにしてください。' },
  { title: '枠に合わせる', body: '画面に表示される枠の中に手のひら全体が収まるようにしてください。' },
]

export function GuideScreen({ onStart, onUpload, onBenchmark }: GuideScreenProps) {
  const fileInputRef = useRef<HTMLInputElement>(null)

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (file) onUpload(file)
  }

  return (
    <div className="flex h-full flex-col items-center justify-center gap-8 px-6 py-10 text-center text-white">
      <div>
        <h1 className="text-3xl font-semibold tracking-tight">手相診断の準備</h1>
        <p className="mt-2 text-sm text-white/60">
          きれいに手相を読み取るために、撮影前に次の3点を確認してください。
        </p>
      </div>

      <ol className="flex w-full max-w-sm flex-col gap-4">
        {TIPS.map((tip, i) => (
          <li
            key={tip.title}
            className="flex items-start gap-4 rounded-2xl bg-white/5 p-4 text-left ring-1 ring-white/10"
          >
            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-fuchsia-500/20 text-sm font-semibold text-fuchsia-300">
              {i + 1}
            </span>
            <div>
              <p className="font-medium text-white">{tip.title}</p>
              <p className="mt-0.5 text-sm text-white/60">{tip.body}</p>
            </div>
          </li>
        ))}
      </ol>

      <button
        type="button"
        onClick={onStart}
        className="w-full max-w-sm rounded-full bg-fuchsia-500 px-6 py-3 text-base font-semibold text-white shadow-lg shadow-fuchsia-500/30 transition active:scale-95"
      >
        カメラを起動する
      </button>
      <button
        type="button"
        onClick={() => fileInputRef.current?.click()}
        className="w-full max-w-sm rounded-full bg-white/10 px-6 py-3 text-base font-semibold text-white transition active:scale-95"
      >
        アルバムから選択する
      </button>
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={handleFileChange}
      />
      <p className="max-w-sm text-xs text-white/40">
        撮影した画像は手相診断のため、解析サーバーに送信されます。
      </p>
      <button type="button" onClick={onBenchmark} className="text-xs text-white/30 underline">
        ONNX推論ベンチマーク(開発者用)
      </button>
    </div>
  )
}
