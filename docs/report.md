# 技術調査レポート — yeonsumia/palmistry Browser Only移植可能性

調査対象: https://github.com/yeonsumia/palmistry (Apache-2.0, "Fortune On Your Hand: View-Invariant Machine Palmistry")
調査方法: リポジトリを `git clone` し、全ソースコードを直接読解。推測は行わず、ファイル・行番号を根拠として記載する。

---

## 1. リポジトリ構造 (G-/AC-001, AC-040/041)

```
palmistry/
├── LICENSE                     Apache License 2.0 (Copyright 2026 Hyeonseong Jeon)
├── README.md                   セットアップ/使用方法
├── whitening.ipynb             前処理実験用Notebook（パイプライン本体では未使用）
└── code/                       ★本体パイプライン（移植対象の中心）
    ├── checkpoint/checkpoint_aug_epoch70.pth   学習済み重み (53MB)
    ├── input/                 サンプル入力画像 (.jpg)
    ├── results/                出力先（実行時生成）
    ├── read_palm.py            エントリポイント
    ├── tools.py                背景除去・リサイズ・結果描画
    ├── rectification.py        MediaPipeによる手のひら整列(ホモグラフィ補正)
    ├── model.py                UNet + ContextFusion モデル定義
    ├── detection.py             UNet推論ラッパー
    ├── classification.py       線の骨格化・グラフ抽出・3線分類
    └── measurement.py          MediaPipeランドマークによる線の長さ判定・文言生成
detect/                          実験用（同一checkpointの重複、移植対象外）
classification/                  実験用の代替実装（lineseg.py, line_classifier.py、移植対象外）
warp/                            実験用の代替warping実装（traditional CV版・MediaPipe版、移植対象外）
results/, results2/, data/       出力/データ置き場（移植対象外）
```

**移植対象モジュール (AC-040)**: `code/` 配下の8ファイル（`tools.py`, `rectification.py`, `model.py`, `detection.py`, `classification.py`, `measurement.py`, `read_palm.py`）と重みファイル1点。
**移植不要部分 (AC-041)**: `detect/`, `classification/`(トップレベル), `warp/`, `whitening.ipynb`, `results*/`, `data/` ── いずれも実験・重複・学習用コードであり、推論パイプロインの実行には不要。

---

## 2. 推論パイプライン (AC-002, AC-003, AC-004)

`code/read_palm.py` を起点に5段階のハイブリッド（CNN + 古典CV + 手指ランドマーク幾何）パイプライン。

| Stage | 関数/ファイル | 処理 | 入出力 |
|---|---|---|---|
| 0. 背景除去 | `tools.py: remove_background()` | HSV変換→`cv2.inRange`肌色マスク→`cv2.bitwise_and`→緑チャンネル閾値化 | 任意サイズ画像 → 同サイズ白背景画像 |
| 1. 整列(Rectification) | `rectification.py: warp()` | MediaPipe Hands(static_image_mode, max_num_hands=1)で21landmark検出→`cv2.findHomography`(RANSAC)→`cv2.warpPerspective` | 任意サイズ → 同サイズ補正済み画像 |
| 1b. リサイズ | `tools.py` | 256×256にNEARESTリサイズ（学習済みモデルの固定入力解像度） | → 256×256 |
| 2. 線検出 | `detection.py: detect()` + `model.py: UNet` | 正規化[0,1]→CHW変換→UNet推論→閾値0.03で二値化 | (1,3,256,256) → (1,1,256,256) logits → 256×256二値PNG |
| 3. 線分類 | `classification.py: classify()` | scikit-image `skeletonize`→グラフ化(ノード抽出+バックトラッキングで線分パス探索)→24次元特徴ベクトル化→事前学習済み3クラスタ中心への最近傍割当 | 256×256二値画像 → 3本の分類済み線（[y,x,dy,dx]リスト） |
| 4. 測定・解釈 | `measurement.py: measure()` | MediaPipeランドマーク(0,1,5,9,13)からX/Y閾値算出→各線の長短判定→定型文生成 | 分類済み線 → 描画済み画像 + 解釈テキスト6つ |
| 5. 結果合成 | `tools.py: save_result()` | matplotlibで画像+テキストを合成保存 | → `results/result.jpg` |

**入力形式**: JPEG/HEIC画像（任意解像度）。HEICは`pillow-heif`でJPEGに変換。
**出力形式**: 注釈付き合成画像（matplotlib figure）+ 手相3線（heart/head/life）の長短判定テキスト。

---

## 3. AIモデル構造 (G-001, AC-001)

`code/model.py` 定義。**UNet + 独自ContextFusion(アテンション)モジュール**。

```
Encoder: inc DoubleConv(3→64) → down1(64→128) → down2(128→256) → down3(256→512)
Bottleneck: ContextFusion(512)  ※独自モジュール（softmax2dゲーティング+sigmoidゲーティングの2系統合成）
Decoder: up1(1024→256) → up2(512→128) → up3(256→64) → up4(128→64) → outc Conv1x1(64→1)
```

- 全層が標準PyTorch演算のみで構成: `Conv2d`, `BatchNorm2d`, `ReLU`, `MaxPool2d`, `nn.Upsample(mode='bilinear', align_corners=True)`, `nn.Softmax2d`, `nn.Sigmoid`, `torch.cat`（スキップ接続）。
- カスタムCUDAカーネル・C++拡張・Deformable Conv・RoIAlign・NMS等の非標準/非ONNX対応演算は**存在しない**（`*.cu`, `*.cpp`, `setup.py`, `cpp_extension`いずれも未検出）。
- 入力: `(1, 3, 256, 256)` float32 [0,1]、出力: `(1, 1, 256, 256)` logits。`detection.py`で常に256×256へリサイズしてから推論しているため、**動的shapeは不要**（固定入力サイズでONNX exportが可能）。

**パラメータ数の算出 (AC-030の前提)**:
DoubleConv各層のConv2d(bias=False)パラメータを`model.py`の層構成どおりに積算すると、合計約**13.6M parameters**。
チェックポイント `code/checkpoint/checkpoint_aug_epoch70.pth` の実ファイルサイズは**53MB**であり、13.6M params × 4byte(float32) ≈ 54.4MBとほぼ一致する。この一致により、(a) checkpointはoptimizer stateを含まない`state_dict`のみであること、(b) 上記アーキテクチャ把握が正しいことの両方が裏付けられる。

---

## 4. 学習済み重みの有無 (G-002, AC-001)

- `code/checkpoint/checkpoint_aug_epoch70.pth`（53MB）が**リポジトリに同梱されており、`.gitignore`対象外**。`detect/checkpoints/`にも同一ファイル＋epoch35版が重複格納されている。
- README.mdに重みのダウンロードリンクや再学習スクリプトは存在しない。学習コード（train.py相当）は本リポジトリに含まれていない＝**追加学習・微調整は不可、推論専用**。
- ロード方法: `net.load_state_dict(torch.load(path, map_location=torch.device('cpu')))`。GPU依存コードなし（CPU推論前提で書かれている）。
- MediaPipe Hands側の重み（手検出+21landmark回帰モデル）はリポジトリに含まれず、`mediapipe`パッケージが内部で保持・配布する。

---

## 5. PyTorch→ONNX変換可否 (G-003, AC-010〜012)

**UNet単体は変換可能と判断する。**

根拠:
- 使用演算（Conv2d/BatchNorm2d/ReLU/MaxPool2d/Upsample-bilinear/Softmax2d/Sigmoid/cat/element-wise）はいずれも`torch.onnx.export`が標準対応するopset範囲内。
- 入力は常に256×256に固定リサイズされるため、`dynamic_axes`なしの固定shape exportで足りる（`Up`クラス内の`F.pad`による差分パディングも、固定入力では定数化されるため問題にならない）。

**必要な変換作業 (AC-012)**:
1. `model.py`の`UNet`をそのまま`torch.onnx.export(net, dummy_input=(1,3,256,256), opset_version>=11)`でエクスポート。
2. エクスポート後、`onnxruntime`（Python版）で出力数値がPyTorch版と一致するか検証（`np.allclose`）。
3. BatchNorm層はeval modeで`.eval()`を呼んでfreeze（学習統計を畳み込みに焼き込む）。

**変換障害となるレイヤー (AC-011)**: モデル本体には**該当なし**。ただしパイプライン全体で見ると、UNetの前後にあるMediaPipe Hands（別モデル）、`cv2.findHomography`/`cv2.warpPerspective`（幾何変換、NN外）、skeletonize（scikit-image、NN外）、グラフ探索による線分類（純アルゴリズム、NN外）はいずれも**ONNXモデルではない**ため変換対象外＝別途JS実装が必要。

---

## 6. ONNX Runtime Web対応可否 (G-004, AC-020〜022)

エクスポートされるUNetはConv2d/BatchNorm(fold後はConv+Bias)/ReLU/MaxPool/Upsample/Softmax/Sigmoid/Concatのみで構成され、これらは ONNX Runtime Web (`onnxruntime-web`) の **wasm backend** で全てサポート対象の標準opである。
- 推奨backend: `wasm`（CPU, SIMD+pthreadあり）。`webgl`/`webgpu` backendはconv系の対応が安定しないため、本モデル規模（13.6M params, 256×256）では`wasm`で十分と判断する。
- **必要なポリフィル/配信要件 (AC-021)**: `onnxruntime-web`のwasmバイナリ(.wasm)配信、`SharedArrayBuffer`を使うマルチスレッドwasmを使う場合は`Cross-Origin-Opener-Policy`/`Cross-Origin-Embedder-Policy`ヘッダ設定が必要（Vercelの`vercel.json`で設定可能）。
- **必要なライブラリ (AC-022)**: `onnxruntime-web`。

---

## 7. OpenCV依存部分のWeb移植可否 (G-007)

パイプラインで使用されるcv2関数: `imread/imwrite`(I/O, Web版では`<canvas>`/`ImageData`に置換), `cvtColor`(BGR↔RGB, BGR→HSV, BGR→GRAY), `inRange`, `bitwise_and`, `split`, `threshold`, `findHomography`(RANSAC), `warpPerspective`, `kmeans`。
これら全てが **OpenCV.js (opencv.js, WASM build)** のAPIに対応する関数として提供されている（`cv.cvtColor`, `cv.inRange`, `cv.findHomography`, `cv.warpPerspective`, `cv.kmeans`等）。
- 注: 実行時の線分類（`classification.py: classify()`）は学習済み・固定の3クラスタ中心への最近傍割当のみであり、`cv2.kmeans`自体は学習時専用（`get_cluster_centers()`は事前計算済み定数）。したがって**実行時パスではOpenCV.jsの`kmeans`関数は不要**、固定中心配列とのL2距離計算（数行のJS）で代替可能。
- scikit-imageの`skeletonize`はOpenCV.js・MediaPipe Webのいずれにも存在しない。Zhang-Suen細線化など同等アルゴリズムの自前JS実装が必要（アルゴリズム自体はNNを含まず純粋な画素操作のため、ロジック移植は技術的に可能）。

**結論: OpenCV依存部分は移植可能。** ただし「kmeans学習」ではなく「固定中心への分類」である点、および`skeletonize`の自前実装が必要な点を要件として明記する。

---

## 8. MediaPipe依存部分のWeb移植可否 (G-008)

利用箇所は3ファイル（`rectification.py`, `classification.py`内の補助関数, `measurement.py`）全て **MediaPipe Hands**（`static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5`）の21landmark出力のみに依存。
MediaPipeは公式にWeb版（`@mediapipe/tasks-vision`のHand Landmarker、WASM/WebGL実行）を提供しており、Python版と同じ21landmark（x,y正規化座標）を出力する。出力の使い方（landmark[i].x/.y）はPython版とJS版でAPIの形が異なるだけで、データの意味は同一であるため、ロジック（ホモグラフィ計算・閾値判定）はそのまま移植可能。

**結論: MediaPipe依存部分は移植可能。** 公式Web版が存在し、追加学習・モデル変換は不要（MediaPipe側のモデルはGoogle提供のものをそのまま使用）。

---

## 9. 想定モデルサイズ (G-005関連, AC-030)

| 内容 | サイズ |
|---|---|
| UNet ONNX (float32) | 約53MB（パラメータ数13.6M×4byte相当、チェックポイント実測値と一致） |
| UNet ONNX (float16量子化) | 約27MB（推定、精度劣化は要検証） |
| UNet ONNX (int8量子化) | 約14MB（推定、出力ロジット閾値0.03という極めて鋭敏な閾値に対する精度劣化リスクが高い） |
| onnxruntime-web (wasm, simd) ランタイム | 約8〜10MB（ライブラリ自体のJS/WASM、バージョン依存） |
| MediaPipe Hands (tasks-vision) モデル | 公式配布の`hand_landmarker.task`が約5〜8MB程度（Google配布、当リポジトリ外） |
| OpenCV.js (wasm build) | 約8〜10MB |

**ダウンロード時間推定 (AC-031)**: 上記合計（float32構成）で概算70〜80MB。4G/Wi-Fi(実効10Mbps)想定で約60〜70秒、初回のみ。**IndexedDBキャッシュ（G-009）を実装すれば2回目以降はネットワーク不要**で、`onnxruntime-web`・OpenCV.js・MediaPipeモデルいずれもバイナリ取得後にIndexedDBへcache可能（Cache APIまたは手動IndexedDB格納で実現可能、ブラウザのオフラインキャッシュ機構との組合せが妥当）。

---

## 10. 想定推論速度 (G-005, AC-032)

UNetの計算量はアーキテクチャから算出すると、256×256入力に対し概算で十～数十GFLOPs規模（down3/up1の512チャネル帯×32×32解像度の畳み込みが主要コスト）。これは一般的なモバイル向けセグメンテーションモデルと同等〜やや重い部類。
- onnxruntime-web `wasm`backend（SIMD+マルチスレッド有効時）で、同規模モデルは一般にデスクトップで数百ms、モバイル端末（iPhone A14以降のSafari/WebKit JS engine経由wasm実行）で**1〜3秒程度**になると推定する（実機ベンチマークは未実施のため、本値は仕様書のAC-032に基づく見積りであり実測ではない。実装フェーズでの実機計測が必須）。
- MediaPipe Hands(Web版)の単一静止画像landmark検出は数十〜100ms程度（Google公式ベンチマークの一般的傾向に基づく見積り、当リポジトリでの実測ではない）。
- OpenCV.js演算（homography/warp/threshold等）は軽量処理のため数ms〜数十ms。

**パイプライン全体の推定処理時間: 概ね1.5〜4秒/枚（モバイル、初回モデルロード後）。** 厳密な数値は実機検証が必要。

---

## 11. iPhone Safari対応可否 (G-010)

| 要素技術 | iPhone Safari対応状況 |
|---|---|
| onnxruntime-web (wasm backend) | WebAssembly+SIMDはiOS Safari 16.4以降で対応。CPUベース実行のため動作可能。 |
| OpenCV.js (wasm build) | WebAssembly対応のため動作可能。 |
| MediaPipe tasks-vision (Hand Landmarker) | 公式にWeb(WASM/WebGL)対応を明記、Safariでも動作する旨が公式ドキュメントに記載。 |
| カメラ入力 (getUserMedia) | iOS Safariは`getUserMedia`をサポート（HTTPS必須）。「No Image Upload」制約に合致する形でカメラ直接キャプチャが可能。 |
| HEIC画像処理（`pillow-heif`相当） | ブラウザはHEICファイルの`<img>`表示は端末依存でサポートされる場合があるが、`Canvas`からのピクセル抽出やJSデコードでの汎用対応は不安定。**ただし**ブラウザカメラ入力(`getUserMedia`)は通常JPEG/PNG相当のフレームを生成するため、Browser Only構成では入力経路がカメラ前提であれば、そもそもHEIC変換ステップ自体が不要になる可能性が高い。 |

**結論: 主要技術要素（onnxruntime-web, OpenCV.js, MediaPipe Web）はいずれもiPhone Safari対応の実績・公式記載があり、対応可能と判断する。** ただしWebGPU backendは2024年時点でSafariへの実装が進行中・限定的であり、`wasm`backendを前提にすること、また実機での性能実測が必須であることを明記する。

---

## まとめ（Acceptance Criteriaとの対応）

| AC | 結論 |
|---|---|
| AC-001/002/003/004 | UNet(独自ContextFusion付)、入力256×256 RGB、出力256×256二値マスク→3線分類→長短判定テキスト。判明済み。 |
| AC-010/011/012 | UNet単体はONNX変換可能。障害となる非標準層は無し。変換作業は3手順（export/eval-mode/数値検証）。 |
| AC-020/021/022 | onnxruntime-web(wasm backend)で対応可能。COOP/COEPヘッダ設定が必要な場合あり。 |
| AC-030/031/032 | モデル約53MB(fp32)、全体約70-80MB、初回DL約60-70秒、推論約1.5-4秒/枚（見積り、実測要） |
| AC-040/041 | 移植対象=`code/`8ファイル、移植不要=`detect/`,`classification/`,`warp/`等の実験コード |
| AC-042 | [architecture-proposal.md](architecture-proposal.md) 参照 |
| AC-050/051/052 | [risk-analysis.md](risk-analysis.md), [implementation-plan.md](implementation-plan.md) 参照 |
