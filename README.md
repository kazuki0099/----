# 手相占いアプリ（Palmistry App）

スマートフォンのカメラで手のひらを撮影し、AI が手相（感情線・知能線・生命線）を自動検出・分析するエンタメ Web アプリケーション。

## 🎯 特徴

- **リアルタイム検出** — UNet ベースの深層学習モデルで手相線を高精度に検出
- **自然な解釈文** — Vision Language Model（Ollama）が前向きな日本語の解釈を生成
- **サーバーサイド処理** — iOS/Android の端末リソースに頼らず、PC のサーバーで計算
- **HTTPS 対応** — スマートフォンのカメラアクセスに必須なセキュアな接続

## 🏗️ アーキテクチャ

```
スマートフォン (Safari, HTTPS)
    ↓ 画像をPOST
Vite Dev Server (HTTPS, :5173)
    ├→ Python FastAPI (CV処理, :8000)
    │   - 手の整列
    │   - 背景除去
    │   - UNet で線検出 (256px)
    │   - 骨格化・領域制約分類
    └→ Ollama VLM (解釈生成, :11434)
        - qwen2.5vl:3b
        - 日本語解釈文
```

## 🚀 クイックスタート

### 前提環境

- Windows PC
- Python 3.x
- Node.js (npm)
- [Ollama](https://ollama.ai) インストール済み

### セットアップ（初回のみ）

```bash
# Python 仮想環境構築
cd poc/onnx-export
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

### 起動（毎回、3つのターミナルで）

```bash
# ターミナル 1: Ollama が起動済みか確認
ollama list
# 未インストールなら
ollama pull qwen2.5vl:3b

# ターミナル 2: Python CV サーバー
cd server
../poc/onnx-export/.venv/Scripts/python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000

# ターミナル 3: フロントエンド (HTTPS/LAN 公開)
cd app
npm install  # 初回のみ
npm run dev -- --host
```

### アクセス

スマートフォンで以下にアクセス（`<IP>` は PC の LAN IP、例: `192.168.0.195`）:

```
https://<IP>:5173
```

> ⚠️ 自己署名証明書を使用しているため、ブラウザに警告が出ます。無視して進めてください。

## 📦 プロジェクト構成

```
app/                          フロントエンド (React + Vite + TypeScript)
  src/
    components/               各画面コンポーネント
    lib/
      ollama/serverPipeline.ts  サーバー API クライアント
      palmistry/fortune.ts      線の色・ラベル定義
  vite-ollama-plugin.ts       Vite プラグイン（Python/Ollama 中継）
  vite.config.ts              HTTPS + プラグイン設定

server/                       バックエンド (Python FastAPI)
  main.py                     /cv エンドポイント
  palm/
    classification.py         本家パイプライン由来
    classify_regions.py       領域制約+最適割当分類（改善版）
    checkpoint_aug_epoch70.pth UNet 重み

docs/                         設計・トラブルシューティング資料
  server-llm-design.md        アーキテクチャ詳細
  troubleshooting-report.md   既知の問題・対処法

CLAUDE.md                     開発ガイド（詳細仕様、注意事項）
```

## 🛠️ 開発

### コマンド

```bash
# ビルド＆型チェック（変更後は常に実行）
cd app && npm run build

# 開発サーバー起動
cd app && npm run dev -- --host

# ローカルテスト用ビルド
cd app && npm run preview
```

### 環境変数（オプション）

デフォルト値で動作しますが、上書き可能：

```bash
# .env または環境変数で設定
OLLAMA_MODEL=qwen2.5vl:3b       # デフォルト
OLLAMA_URL=http://localhost:11434
PALM_CV_URL=http://localhost:8000
```

## ⚙️ ベース技術

- **CNN モデル** — [yeonsumia/palmistry](https://github.com/yeonsumia/palmistry) の UNet（256px 検出解像度）
- **フロント** — React 18 + TypeScript + Tailwind CSS v4
- **バック** — Python FastAPI + OpenCV + scikit-image + MediaPipe
- **VLM** — Ollama + qwen2.5vl:3b（日本語対応）

## 📝 ライセンス

本家 palmistry（UNet 重み）は MIT ライセンス。このプロジェクトの追加実装も同様。

## 🔗 参考資料

詳細な実装仕様・注意事項は [CLAUDE.md](CLAUDE.md) および [docs/](docs/) を参照してください。
