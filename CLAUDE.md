# CLAUDE.md — 手相占いアプリ開発ガイド

このリポジトリでClaude（および他のAIアシスタント）が作業するための前提情報。
**まずこのファイルと `docs/` を読むこと。** 推測でコードを書かず、根拠を確認する。

---

## 1. これは何か

スマホのブラウザで手のひらを撮影 → 手相（感情線・知能線・生命線）を検出して
色付きの線を重ね、長短判定と前向きな解釈文を表示するエンタメアプリ。
ベースは研究用OSS `yeonsumia/palmistry`（UNetで手相線を検出）。

## 2. 現在のアーキテクチャ（全サーバー構成）

```
[スマホ Safari (HTTPS, 自己署名)]
      │ 画像をPOST /api/analyze
      ▼
[Vite dev server  app/  :5173 (HTTPS)]
      │  app/vite-ollama-plugin.ts のミドルウェアが中継
      ├─► [Python FastAPI  server/  :8000]  本家パイプライン忠実実行
      │      整列(homography)→背景除去→UNet(256px)→骨格化→group→領域制約分類
      │      → 色付き線を描いた768px画像 ＋ 長短(long/short)
      └─► [Ollama VLM  :11434  qwen2.5vl:3b]  → 前向きな日本語の解釈文
      ▼ マージして返却
[スマホ] 注釈画像＋長短＋解釈文を表示
```

- **役割分担**: 線検出・描画＝Python本家CV（正確）／ 解釈文＝VLM（自然）。
- クライアントはほぼ「画像を送って結果を表示」するだけ。ONNX/MediaPipeはもう端末で動かさない。
- 通信経路の要点: スマホはHTTPS必須（カメラ）＝HTTPのバックエンドを直接叩けない（mixed content）。
  だからVite中継がサーバー間でPython/Ollamaを呼ぶ。**この中継を経由する構成は崩さない。**

## 3. 起動手順（Windows / PC再起動後に必要）

3つのサーバーが必要。最初の1回だけ仮想環境を構築する。

### セットアップ（初回のみ）
```bash
cd poc/onnx-export
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

### 起動（毎回）
別々のターミナルで以下を実行：
```bash
# 1. Ollama（未起動なら）: "ollama app.exe" を起動
# モデル確認: ollama list
# 未インストール: ollama pull qwen2.5vl:3b

# 2. Python CVサーバー（ターミナル A）
cd server
../poc/onnx-export/.venv/Scripts/python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000

# 3. フロント (ターミナル B、HTTPS/LAN公開)
cd app
npm run dev -- --host
```

**アクセス**: スマホで `https://<PC の LAN IP>:5173`（例 `https://192.168.0.195:5173`）

**ビルド**: `cd app && npm run build`（型チェック込み、毎変更後に実行）

### 環境変数（オプション・デフォルトで動作）
サーバー側（`app/vite-ollama-plugin.ts`）が読む環境変数。上書き時のみ指定（`VITE_` 接頭辞なし）：
- `OLLAMA_MODEL` （既定 `qwen2.5vl:3b` — 8GB GPU向け）
- `OLLAMA_URL` （既定 `http://localhost:11434`）
- `PALM_CV_URL` （既定 `http://localhost:8000`）

## 4. ディレクトリ / 重要ファイル

```
app/                          React + Vite + TS + Tailwind v4 のフロント
  vite-ollama-plugin.ts       ★ /api/analyze 中継（Python CV + Ollama をオーケストレーション）
  vite.config.ts              basicSsl(HTTPS) + ollamaProxy プラグイン
  src/App.tsx                 画面状態機械: guide→camera→crop→analyzing→result/error
  src/components/             各画面（Guide/Camera/Crop/Analyzing/Result/Error/Benchmark）
  src/lib/ollama/serverPipeline.ts  ★ 現行クライアント入口（/api/analyze を呼ぶだけ）
  src/lib/palmistry/fortune.ts      LINE_META（線のラベル/色/説明）— ★まだ使用中
server/                       Python FastAPI（本家パイプライン）
  main.py                     ★ /cv エンドポイント。整列/UNet/分類/測定/描画
  palm/                       本家コードのコピー + 追加分
    classification.py model.py detection.py tools.py   本家由来（ほぼ無改変）
    classify_regions.py       ★ 領域制約+最適割当の分類（精度改善版）
    checkpoint_aug_epoch70.pth UNet重み
  hand_landmarker.task        MediaPipe Tasks の手ランドマークモデル
  requirements.txt            Python 依存ライブラリ（起動時は poc/onnx-export/.venv で管理）
poc/onnx-export/              実験・開発用。起動は ★セットアップ参照
  .venv/                      Python 仮想環境（初回構築後は .gitignore で除外）
  requirements.txt            venv 構築用依存ライブラリリスト
docs/                         設計・トラブルシューティング資料（server-llm-design.md / troubleshooting-report.md が要点）
```

### 休眠コード（現行フローでは未使用・消さないが触る前に確認）
`app/src/lib/palmistry/`（fortune.ts 以外: pipeline/classify/group/skeletonize/rectify/
homography/warpPerspective/maskHand 等）と `app/src/lib/onnx/`, `app/src/lib/gemini/`,
`app/src/lib/ollama/analyzePalmWithOllama.ts` は、端末側CVや旧経路の名残で**現在の経路では呼ばれない**。
精度ロジックの参照実装として価値があるため残してある（classify_regions.py はこの JS 版の移植）。

## 5. 規約・ハマりどころ（重要）

- **本家への忠実移植**: `server/palm/` の本家コードは安易に「整理」しない。アルゴリズムを変える時は
  意図的に・コメントで明示する（例: `classify_regions.py` は本家 classify_lines の置換、フォールバックあり）。
- **Windows非ASCIIパス**: プロジェクトパスに日本語が含まれる。MediaPipeのネイティブloaderは
  非ASCIIパスのファイルを開けない → モデルは**バイト列(`model_asset_buffer`)で渡す**（main.py参照）。
- **iOS Safari**: カメラはHTTPS必須。メモリ上限が厳しい（過去にonnxruntime-webでOOM）。
  今は端末で重い処理をしないので回避済み。重い処理を端末に戻さないこと。
- **UNetは256px固定**: 検出解像度はモデル設計上の上限（本家と同じ）。表示は768pxに拡大して描画。
- **座標系の二重フリップ**: 入力をflip→整列→検出するため、線は「flip済み整列空間(256)」にある。
  測定用ランドマークは flip し直して検出し `1-x` で閾値を合わせる（本家踏襲）。領域制約用の
  ランドマークは **warped_mini をそのまま**（flipし直さない）検出して線と同じ空間に合わせる。
- **堅牢性**: 領域制約分類で3本そろわなければ本家方式へ自動フォールバック（線が消えないように）。
  サーバーログ `[cv] candidates=.. classified=.. fallback=..` で診断できる。
- **外部送信**: 画像は解析サーバーに送られる（端末内完結ではない）。Guide画面の文言と整合させる。

## 6. やってはいけない / 注意

- Vite中継を外してスマホから直接 Ollama/Python を叩く（mixed contentで失敗）。
- `server/palm/` の本家ロジックを無断でリファクタ／最適化する。
- 端末側に重いCV（ONNX/MediaPipe）を戻す（iOSメモリ問題の再発）。
- 破壊的git操作や、確認なしの外部公開。公開はローカル前提を解く別作業（docs/server-llm-design.md §2.3）。

## 7. 次の候補（未着手）

- 起動ワンコマンド化（Python+Vite+Ollamaウォームアップ）。
- さらなる精度: 検出前処理（INTER_AREA縮小・しきい値）、より大きいVLM(7b)。
- 公開対応: ローカルOllama/Python → マネージドGPUへ差し替え可能化。
