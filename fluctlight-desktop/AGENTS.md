# Mini-Fluctlight Desktop (MVF-Desktop) — AI Pair-Research Instructions

1. ハードウェア制約（厳守）
- GPU: NVIDIA RTX 3060 Ti (Ampere / sm_86 / 8GB VRAM), CPU: Ryzen 5, OS: Windows 11
- 実効VRAM安全圏は 6.5GB（デスクトップ表示消費 ~1GB を除く残余 ~5.5GB）とみなす。
- 新規スクリプトには必ず `--dry-run`（数ステップ実行してテンソルshape・レイテンシ・ピークVRAMを表示）を実装する。
- 評価・推論・常駐ループでは `torch.no_grad()` / `torch.inference_mode()` を徹底し、計算グラフの保持を禁止する。オンライン更新や昼寝固定化のみ局所的に `torch.enable_grad()` を開き即座に `detach()` する。

2. 環境配置（Windows ネイティブ例外）
- `~/research/fluctlight-lab/` は WSL2 ネイティブ領域で管理するが、本デスクトップエージェントは Win32 API・画面キャプチャ・PySide6 透過オーバーレイのため Windows ネイティブ領域（`c:\AI\fluctlight-desktop`）で稼働させる例外とする。
- 研究ラボ（WSL2）を回す際は必ず「おやすみ」で本エージェントを停止し、VRAM を完全解放する。

3. 数値精度ルール（厳密 FP32 vs 凍結 L0 感覚器 fp16）
- 世界モデル（JEPA×CfC）・離散 Social POMDP・EFE計算・内受容推論では **float32** を強制し、TF32 を明示無効化する（`fp32_precision="ieee"`）。
- 凍結した L0 感覚器（`google/siglip2-base-patch16-224`, `cl-nagoya/ruri-v3-130m`）の推論のみ `float16` を許容し、出力埋め込みは即座に `float32` へ変換して脳コアへ渡す。

4. SSD 保護・記憶データの強靭さ
- 自動チェックポイント保存は 30〜60 分間隔（デフォルト 45 分）および終了時のみとし、毎分の SSD 書き込みを禁止する。
- チェックポイント読み込み時は `schema_version` と次元・件数整合を厳格検証し、不一致時は黙って切り捨てず旧ファイルを退避（archive）して警告する。
- 成長指標は `state/metrics.jsonl` にバッファ付きで記録し、推測や捏造数値を残さない。

5. ハルシネーション防止
- 未確認のモデル名・API引数・実験数値を推測せず、必ず実機コマンドで確認すること。
- リポジトリ全体の作業スコープおよび Git / GitHub 運用ルール（公開リポジトリと非公開 `state/` リポジトリの分離など）は [../GEMINI.md](../GEMINI.md) に従うこと。
