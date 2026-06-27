# 実装計画 (AC-051)

[architecture-proposal.md](architecture-proposal.md) で推奨した **案B（一部機能削減案）** を前提とした段階的計画。各フェーズはGo/No-Goチェックポイントを持ち、リスクが顕在化した場合は案C（OpenCVベース簡易MVP）へのフォールバックを検討する。

本ドキュメント作成時点ではコード変更は行っていない（調査のみ）。以下は今後の実装フェーズの計画である。

---

## Phase 0: PoC — モデル変換・実機検証（Go/No-Go判定の根拠固め）

目的: report.mdで「見積り」とした推論速度・モデルサイズを実測値に置き換え、R-01/R-03(risk-analysis.md)を解消する。

- [ ] `code/model.py`のUNetを`code/checkpoint/checkpoint_aug_epoch70.pth`の重みでロードし、`torch.onnx.export`でONNX化（固定入力256x256, opset>=11）
- [ ] Python版`onnxruntime`で変換後モデルの出力をPyTorch版と数値比較（`np.allclose`）し精度劣化が無いことを確認
- [ ] `onnxruntime-web`(wasm backend)に変換済みONNXを読み込ませ、iPhone Safari実機（複数世代）で推論時間を計測
- [ ] float16量子化版を作成し、float32版との出力差・推論時間を比較
- [ ] MediaPipe `Hand Landmarker`(Web版)をSafariで動作確認し、Python版`mediapipe.solutions.hands`との landmark座標の一致を確認

**工数見積: 3-5人日。**
**Go/No-Go基準**: 実機推論時間が許容範囲（目標値は製品要件として別途定義が必要、現時点では3秒/枚以内を仮目標とする）に収まるか、量子化なしでサイズが許容できるか。

---

## Phase 1: 基盤構築

- [ ] React + Vite + TypeScriptプロジェクト初期化、Vercel設定（COOP/COEPヘッダ設定、risk-analysis.md R-09対応）
- [ ] `onnxruntime-web`, OpenCV.js(wasm), `@mediapipe/tasks-vision`の導入・バンドル構成（wasmファイルの静的配信設定）
- [ ] IndexedDB/Cache APIによるモデル・ライブラリキャッシュ機構の実装（architecture-proposal.md「モデルロード/キャッシュ戦略」）

**工数見積: 4-6人日。**

---

## Phase 2: パイプライン移植（案Bのデータフロー準拠）

- [ ] カメラキャプチャUI（`getUserMedia`）実装
- [ ] MediaPipe Hand Landmarker統合（整列・測定で共用）
- [ ] OpenCV.jsによる`findHomography`/`warpPerspective`/背景除去の実装（`rectification.py`/`tools.py`の1:1移植）
- [ ] onnxruntime-webによるUNet推論統合
- [ ] 細線化（Zhang-Suen等）の自前JS実装（risk-analysis.md R-05）
- [ ] グラフ探索による線分グルーピングの移植（`classification.py:103-254`相当、risk-analysis.md R-06）
- [ ] 固定3クラスタ中心への最近傍分類ロジック移植
- [ ] 測定・解釈ロジック（`measurement.py`相当）の移植
- [ ] 結果表示UI（Canvas描画 + 解釈テキスト）

各移植項目について、Pythonオリジナル実装と同一テスト画像での出力比較テストを必須とする（risk-analysis.md R-06対応）。

**工数見積: 12-18人日。**

---

## Phase 3: 異常系・UX対応

- [ ] 手検出失敗時のリトライUI実装（risk-analysis.md R-04、原実装には存在しない新規対応が必須）
- [ ] 初回ロード時のダウンロード進捗UI（risk-analysis.md R-07）
- [ ] 低スペック端末/非対応ブラウザでのフォールバック表示

**工数見積: 3-5人日。**

---

## Phase 4: 検証・チューニング

- [ ] 複数のiPhone Safariバージョンでの実機テスト（iOS実機が無い場合はBrowserStack等の利用を検討）
- [ ] サンプル画像（`code/input/`の4枚を含む）でオリジナルPython実装とブラウザ実装の出力一致確認
- [ ] パフォーマンスチューニング（必要に応じ量子化採用、wasmスレッド数調整）

**工数見積: 4-6人日。**

---

## 総工数見積 (AC-051)

| Phase | 内容 | 工数 |
|---|---|---|
| 0 | PoC・実機検証 | 3-5人日 |
| 1 | 基盤構築 | 4-6人日 |
| 2 | パイプライン移植 | 12-18人日 |
| 3 | 異常系・UX | 3-5人日 |
| 4 | 検証・チューニング | 4-6人日 |
| **合計** | | **26-40人日（約1.3〜2か月、1名想定）** |

Phase 0の結果次第で、Phase 2以降の工数（特に量子化検討の有無）が変動する。Phase 0完了時点で再度Go/No-Go判定を行うことを推奨する。

## 主要リスク（再掲、AC-052）

[risk-analysis.md](risk-analysis.md)のR-01（実機推論速度）、R-03（量子化と精度のトレードオフ）、R-04（検出失敗UX）、R-05（skeletonize自前実装）が工数・品質に最も影響する。Phase 0でこれらの実測・検証を最優先する。
