import type { AnalysisErrorReason } from '../types'

interface AnalysisErrorScreenProps {
  reason: AnalysisErrorReason
  detail: string | null
  onRetry: () => void
}

const MESSAGES: Record<AnalysisErrorReason, { title: string; body: string }> = {
  'no-hand': {
    title: '手を検出できませんでした',
    body: '撮影した画像から手のひらを認識できませんでした。明るい場所で、手のひら全体が枠に収まるように撮影し直してください。',
  },
  'insufficient-lines': {
    title: '手相の線を十分に検出できませんでした',
    body: '感情線・知能線・生命線の3本を検出できませんでした。手のひらをまっすぐ開き、線がはっきり見えるように撮影し直してください。',
  },
  'no-api-key': {
    title: 'Gemini APIキーが設定されていません',
    body: 'app/.env の VITE_GEMINI_API_KEY にAPIキーを設定し、開発サーバーを再起動してください。',
  },
  'request-failed': {
    title: '解析サーバーへのリクエストに失敗しました',
    body: '解析サーバー(Ollama)が起動しているか、モデルが取得済みかをご確認ください。下記の詳細も参考にしてください。',
  },
  exception: {
    title: '解析中にエラーが発生しました',
    body: 'もう一度撮影し直してください。繰り返し発生する場合は下記の詳細を開発者にお知らせください。',
  },
}

export function AnalysisErrorScreen({ reason, detail, onRetry }: AnalysisErrorScreenProps) {
  const { title, body } = MESSAGES[reason]
  return (
    <div className="flex h-full flex-col items-center justify-center gap-6 px-6 text-center text-white">
      <h1 className="text-xl font-semibold">{title}</h1>
      <p className="text-sm text-white/60">{body}</p>
      {detail && (
        <pre className="max-h-40 w-full overflow-auto rounded-lg bg-black/40 p-3 text-left text-xs whitespace-pre-wrap text-red-300">
          {detail}
        </pre>
      )}
      <button
        type="button"
        onClick={onRetry}
        className="rounded-full bg-fuchsia-500 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-fuchsia-500/30"
      >
        もう一度撮影する
      </button>
    </div>
  )
}
