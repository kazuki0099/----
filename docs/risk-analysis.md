# リスク分析 — Browser Only移植

[report.md](report.md) の調査結果に基づく。推測ではなく、コード・依存関係から導かれるリスクのみを記載する。

## リスク一覧

| ID | リスク内容 | 根拠 | 影響度 | 発生可能性 | 対応策 |
|---|---|---|---|---|---|
| R-01 | UNet推論時間がモバイル実機で許容範囲を超える | `model.py`の512ch×32×32帯の畳み込みコストが大きく、wasm backendはネイティブGPU実行より遅い | 高 | 中 | float16/int8量子化、入力解像度を256未満に縮小する代替モデルの検討、実機ベンチマークを実装初期に実施 |
| R-02 | `nn.Softmax2d`等のexport結果がonnxruntime-webで数値的に不安定 | `model.py:80`でContextFusionが`Softmax2d`+複数ゲーティングを使用 | 中 | 低 | ONNX export後にPython版onnxruntimeとブラウザ版onnxruntime-webの出力差分を比較検証 |
| R-03 | 閾値0.03という極めて鋭敏な後処理閾値が量子化により精度劣化 | `detection.py`で`x > 0.03`の二値化、閾値が0付近に近く量子化誤差の影響を受けやすい | 高 | 中 | 量子化は行わずfloat32 ONNXを採用するか、量子化後に閾値再調整・検証データで精度確認 |
| R-04 | MediaPipe Hand検出失敗時のフォールバックが原実装に無い | `rectification.py`は`multi_hand_landmarks is None`時にエラー終了する設計（フォールバック無し） | 中 | 高（スマホ撮影は照明・角度のばらつきが大きい） | UI側で再撮影を促すガイダンスを実装、検出失敗時のリトライUXを新規設計（原実装には存在しないため追加実装が必要） |
| R-05 | `skeletonize`(scikit-image)に対応する標準JSライブラリが存在しない | `classification.py`が骨格化処理に依存、OpenCV.js/MediaPipeいずれにも同等関数なし | 中 | 高（自前実装必須） | Zhang-Suen細線化アルゴリズムを自前JS実装。アルゴリズムはNN非依存のため移植難度自体は低いが、検証コストがかかる |
| R-06 | グラフ探索による線分グルーピング(`classification.py:103-254`)の移植時にロジック差分が発生 | バックトラッキングによるパス探索という複雑な手続き型コード | 中 | 中 | Pythonコードを1:1で忠実にJS化し、同一入力に対する出力一致をユニットテストで保証 |
| R-07 | モデル/ライブラリ合計約70-80MBの初回ダウンロードによる離脱 | report.md §9（onnxruntime-web+OpenCV.js+MediaPipeモデル合算） | 中 | 中 | IndexedDB/Cache APIによる永続キャッシュ実装、初回ロード時のプログレスUI、量子化によるサイズ削減（R-03とのトレードオフに注意） |
| R-08 | WebGPU backend未成熟によりiOS Safariでの高速化余地が限定的 | report.md §11、WebGPUのSafari実装は調査時点で限定的 | 低 | 高 | `wasm`backend(SIMD)を正式採用方針とし、WebGPUは将来の性能改善オプションとして扱う |
| R-09 | COOP/COEPヘッダ未設定時にマルチスレッドwasmが無効化され速度低下 | onnxruntime-webのマルチスレッドwasmは`SharedArrayBuffer`が必要 | 低 | 中 | Vercelの`vercel.json`でヘッダ設定、設定漏れがないことをE2Eで確認 |
| R-10 | HEIC画像入力（原実装が前提とする`pillow-heif`相当）のブラウザ対応が不安定 | README.mdはHEIC入力を前提とするが、ブラウザでの汎用HEICデコードは不安定 | 低 | 低（カメラキャプチャ前提ならJPEG/PNGになり実質回避可能） | 入力経路を`getUserMedia`によるカメラキャプチャに限定し、HEICファイルアップロード自体をスコープ外にする（「No Image Upload」制約と整合） |
| R-11 | 学習済み重みの追加学習・改善が不可 | リポジトリに学習コードが含まれず、推論専用 | 低 | 確定 | 精度改善が必要になった場合は別途学習環境（Python/PyTorch）を用意して再学習し、ONNXを再エクスポートする運用を前提とする |
| R-12 | 個人の手のひら画像という機微情報をBrowser Only前提でも一時的に扱う | 元々の制約（No Image Upload/No Cloud Inference）はこのリスクへの対応そのもの | 低（対策済み） | — | 全処理をクライアント側に閉じる方針を技術設計でも徹底（外部送信処理を一切実装しない） |

## リスクサマリ（AC-052）

最重要リスクは **R-01（実機推論速度）, R-03（量子化と閾値感度の競合）, R-04（検出失敗時UX）, R-05（skeletonize自前実装）** の4点。いずれも「移植不可能」という結論には至らないが、実装初期にPoCで実機検証すべき項目である。

## Go/No-Go判断 (AC-050)

**Go。** UNet/MediaPipe/OpenCV依存部分はいずれも個別に移植可能と判断する（[report.md](report.md) §5-8）。「困難」と判断される決定的ブロッカー（非対応カスタムCUDA op、GPU専用処理、クラウド推論必須の外部API依存等）は検出されなかった。ただし上記R-01/R-03/R-04/R-05は工数・精度に直接影響するため、[architecture-proposal.md](architecture-proposal.md)で3案を比較し、[implementation-plan.md](implementation-plan.md)でPoC優先の段階的計画とする。
