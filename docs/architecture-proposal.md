# Browser移植アーキテクチャ提案 (AC-042)

前提制約: Browser Only / No Backend / No External API / No Image Upload / No Cloud Inference / Vercel Hosting / React + Vite + TypeScript。

[report.md](report.md)の結論（UNet/MediaPipe/OpenCV依存部分はいずれも個別移植可能）に基づき、3案を比較する。

---

## 案A: 完全移植案（原実装の5段階パイプラインを忠実にWeb化）

### 構成
```
カメラ入力 (getUserMedia, Canvas)
  → [Stage0] 背景除去: OpenCV.js (cvtColor/inRange/bitwise_and/split/threshold)
  → [Stage1] 整列: MediaPipe Hand Landmarker (Web/WASM) + OpenCV.js (findHomography/warpPerspective)
  → [Stage1b] 256x256リサイズ
  → [Stage2] 線検出: ONNX化UNet on onnxruntime-web (wasm backend)
  → [Stage3] 線分類: 自前JS実装(skeletonize相当の細線化 + グラフ探索 + 固定クラスタ中心への最近傍分類)
  → [Stage4] 測定・解釈: MediaPipeランドマークから閾値判定（原実装ロジックを1:1移植）
  → [Stage5] 結果表示: Canvas/React UIで合成描画
```
全モデル/ライブラリはIndexedDB(Cache API)に永続キャッシュ。

### 評価
- **精度**: 原実装と同等（ロジックを忠実に移植するため、量子化を避ければ精度劣化は理論上ほぼ無し）
- **工数**: 大（skeletonizeとグラフ探索の自前JS実装、各段の数値一致検証が必要）
- **リスク**: R-01, R-03, R-04, R-05, R-06（risk-analysis.md）が全て該当
- **Browser Only適合**: 完全適合（外部送信処理が一切無い）

---

## 案B: 一部機能削減案（精度に影響しない処理を簡略化）

案Aから以下を削減・簡略化する。

| 削減対象 | 削減理由 | 影響 |
|---|---|---|
| HEIC入力対応 | カメラキャプチャ前提であれば不要（risk-analysis.md R-10） | 影響なし（むしろUXがシンプルになる） |
| 背景除去(Stage0)の精緻なHSVマスク処理 | 整列後にも背景除去をかける二重処理（原実装でも warped画像に対して再度remove_backgroundしている）。整列後の1回のみに統合可能 | 軽微（背景除去の正確性は同等のまま処理を1回に削減、速度向上） |
| `whitening.ipynb`相当の追加前処理 | 元々メインパイプラインでは未使用 | 影響なし |
| 量子化(int8)によるモデル軽量化 | R-03のリスクと引き換えにダウンロード時間/推論速度を改善 | 精度はトレードオフ、検証データでの事前確認が必須 |

### 評価
- **精度**: 量子化を採用する場合は要検証（劣化の可能性あり）、量子化を採用しない場合は案Aとほぼ同等
- **工数**: 中（案Aより背景除去の重複処理削減・HEIC対応除外で実装範囲が縮小）
- **リスク**: R-01, R-03, R-05が中心。R-04は依然対応必須
- **Browser Only適合**: 完全適合

---

## 案C: OpenCVベース簡易MVP案（UNetを使わず古典CVのみで近似）

UNetによる線検出を、OpenCV.jsのエッジ検出・コントラスト強調（CLAHE等）+ 細線化で近似する案。MediaPipeによる整列・測定はそのまま使用。

### 構成
```
カメラ入力 → OpenCV.js整列(findHomography/warpPerspective, MediaPipe landmarks使用)
  → OpenCV.jsエッジ抽出(adaptiveThreshold/Canny等の古典手法で掌線らしき線を抽出)
  → 細線化・グラフ分類(案Aと同じ自前JS実装を再利用)
  → MediaPipeランドマークで測定・解釈
```

### 評価
- **精度**: 低〜中。UNetは学習済みデータにより掌線特有の濃淡パターンを学習しているため、古典CVのエッジ検出では誤検出（シワ・傷・照明ムラの誤抽出）が増える可能性が高い。原著者がUNetを採用している事実自体が、古典CVのみでは不十分だったことを示唆する（README.mdに従来手法との比較記載は無いが、わざわざ独自ContextFusion付きUNetを学習している設計判断から推測される）
- **工数**: 小（ONNX変換・onnxruntime-web統合が不要になるため、モデルサイズ・推論速度の課題も解消）
- **リスク**: 精度リスクが最大の懸念。R-01(推論速度)・R-03(量子化)は解消されるが、新たに「占いとして成立する精度が出ない」リスクが生じる
- **Browser Only適合**: 完全適合（むしろ最も軽量）

---

## 比較表 (AC-051, AC-052)

| 観点 | A. 完全移植 | B. 一部機能削減 | C. OpenCVベース簡易MVP |
|---|---|---|---|
| 精度 | 原実装相当（高） | 原実装相当〜やや劣化（量子化次第） | 低〜中（未検証、劣化の可能性が高い） |
| 工数 | 大 | 中 | 小 |
| モデルサイズ/DL時間 | 約70-80MB（report.md §9） | 約45-60MB（量子化採用時） | 数MB（UNet不要） |
| 推論速度 | 1.5-4秒/枚（見積り） | 1-2秒/枚（量子化採用時の見積り） | 数百ms以下（古典CVのみ） |
| 主要リスク | R-01,03,04,05,06 | R-01,03,05 | 精度未検証リスク（新規） |
| Browser Only適合 | ◎ | ◎ | ◎ |

## 推奨

**案B（一部機能削減案）を推奨する。** 案Aの精度を保ちつつ、原実装内の冗長処理（二重背景除去・HEIC対応）を削減して工数とロード時間を抑制できる。量子化の採用判断はPoC段階で精度検証してから決定する（量子化なしfloat32を初期実装のデフォルトとし、性能要件次第でfloat16量子化を追加検討）。
案C はモデルサイズ・速度面で魅力的だが、占いコンテンツとしての「掌線検出精度」が製品価値の核であるため、未検証の精度リスクを背負うのは本末転倒になりうる。案Cは「案Bの実装が技術的に破綻した場合のフォールバック」として位置付ける。

## データフロー（推奨案B）

```
[Camera/getUserMedia] → ImageData
  → MediaPipe Hand Landmarker(Web) → 21 landmarks
  → OpenCV.js: findHomography + warpPerspective → 256x256正規化画像
  → OpenCV.js: 背景除去(HSV mask, 1回のみ)
  → onnxruntime-web: UNet(ONNX, float32) → 256x256 logits
  → JS: 閾値0.03で二値化
  → JS: 細線化(Zhang-Suen自前実装) → グラフ探索 → 固定3クラスタ中心への最近傍分類
  → MediaPipe landmarksから長短閾値判定 → 解釈テキスト生成
  → React UIで結果表示（Canvas描画 + テキスト）
```

## モデルロード/キャッシュ戦略 (G-009)

- 初回アクセス時: `onnxruntime-web`のwasmバイナリ、UNet ONNXファイル、MediaPipe `hand_landmarker.task`、OpenCV.js wasmをfetchし、Cache API（Service Worker経由）またはIndexedDBにバイナリとして保存。
- 2回目以降: キャッシュからロードしネットワークアクセスを回避（Vercelホスティングでも初回以降は完全オフライン動作が可能）。
- バージョニング: モデル/ライブラリ更新時はキャッシュキーにバージョン番号を含め、古いキャッシュを破棄する仕組みを設ける。
