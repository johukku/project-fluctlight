# Mini-Fluctlight Desktop v4.1 (MVF-Desktop)

Windows 11 ネイティブ単体で動作する、**Project Fluctlight（ポストLLM・フラクトライト系自律知能）** の画面常駐型エージェント v4.1 です。
「脳（世界モデル＋能動的推論＋双方向予測符号化）が決め、言語野（`qwen3-vl:8b-instruct`）が自然な日本語で伝え、2 段階検閲器が脳の事実と照合する」構成で、脳コアは厳密 IEEE FP32（TF32 無効）で動作します。

## v4.1 の主な進化（v4.0 → v4.1）

| トラック | 領域 | 主な内容 |
|---|---|---|
| Track 1 | 8B モデル固定・最適化 | 言語モデルを **`qwen3-vl:8b-instruct`** に固定。`timeout_sec=40.0`、`num_ctx=2048`、`use_mmap=True`、`max_runner_ram_mb=6144` で RTX 3060 Ti 8GB での 100% GPU 稼働を最適化 |
| Track 2 | 短期対話履歴と安全分離 | メモリ上に直近 4 往復（最大 8 メッセージ）の `recent_dialogue` を保持し Ollama `messages` 配列へ渡す。`SpeechActPlanner` / `SpeechGuard` は `recent_dialogue` を検証済み長期記憶 `memory_ledger` へ絶対に混入しない（Schema v6 維持） |
| Track 2 | 会話の徹底強化 | v4.0 の `gaze_target_label`・`flow_score`・`struggle_score`・`viability`・`bpc_ood_energy` をリッチな日本語 `grounding_facts()` へ接続。自発吹き出し (`120` 文字 / `200` tokens) と対話応答 (`220` 文字 / `340` tokens) を分離し、厳格系 (`0.25`) / 対話系 (`0.65`) の温度使い分け、自然な日本語プロンプト刷新、`ACT_PROTOTYPES` 拡充を実施 |
| Track 2-5 | チャットパネル刷新 | `440 × 580` へ拡大し、上部リアルタイム状態バー（気分・集中/苦戦・視線の先）、吹き出しカード表示、返答フッターのメタ情報タグ（`8B VLM` / `ガード代替 (理由)` / `記憶なし即決`＋行為日本語名＋応答 `ms`）を実装 |
| Track 3 | 日本語中心 HUD 刷新 | `Mini-Fluctlight v4.1 HUD`（`560 × 860`・`QScrollArea`＋角丸カード）。最上部に **「いま受けている影響 (Active Influences)」** カード（9 種の動的色付き影響バッジ＋実測値入り因果サマリー＋話したい力 vs 控える力バー）を新設し、全タブ・全メーター・v4.0 脳コア 10 指標を `日本語 (English)` 併記へ統一 |

## v4.0 からの基盤アーキテクチャ（Phase 1〜3 継承）

- **Phase 1**：ゼロ VRAM SigLIP 2 意味アトラス（384 アンカー、Ridge ブリッジ）、空間顕著性＋復帰抑制（IOR）＋Look-Before-Speak 視覚検証ゲート、2 段階 Grounding Firewall（Gate A / Gate B / `ABSTAIN_UNKNOWN`）
- **Phase 2**：CfC 軌道チャンク BPTT、Fast-Slow H-JEPA（長期予測＋フロー状態保護）、CTM 神経同期（`phi_s~` は履歴窓仕様により tick 4 以降で正値）、Schema v6（v5 以前は安全退避）
- **Phase 3**：双方向予測符号化（bPC：BP-free 緩和＋欠損補完＋OOD 検知）、連続時間・三因子適格度トレース（12 秒遅延）、実存的恒常性＆30% シナプス欠損自己修復、反実仮想 LCB 昼寝更新、共有射影 HDC 因果グラフ

## セットアップ

```powershell
cd c:\AI\fluctlight-desktop
uv sync
```

### ローカル VLM（Ollama：`qwen3-vl:8b-instruct` 固定）

入れない場合は内蔵 Proto-Translator が脳の言葉をそのまま話します（VRAM 追加 0 MB）。

```powershell
winget install --id Ollama.Ollama -e
ollama pull qwen3-vl:8b-instruct
```

#### RAM / 仮想メモリの注意（16 GB RAM＋RTX 3060 Ti 8GB 環境）

- Ollama のプロンプトキャッシュ肥大化を防ぐため、ユーザー環境変数 `LLAMA_ARG_CACHE_RAM=0` を設定して Ollama を再起動してください。
- `qwen3-vl:8b-instruct` は `num_ctx=2048` + `use_mmap=True` で単体 100% GPU（5.2 GB、システム GPU ピーク `7027 MiB`）で稼働しますが、Brain L0（`python.exe` private 約 4.2 GB）と 8B（`llama-server.exe` private 約 7.1 GB）を同時常駐させる場合は Windows の空き仮想メモリ（コミットチャージ）に **12 GB 以上の余裕** が必要です。Chrome や WSL2 等を閉じてから起動してください。

## 起動・操作

```powershell
uv run python scripts/run_agent.py --diagnose
uv run python scripts/run_agent.py
```
（または [launch.bat](launch.bat) をダブルクリック）

## 検証コマンド

```powershell
uv run python scripts/verify_brain.py
uv run python scripts/verify_guard_adversarial.py --dry-run
uv run python scripts/ui_smoke.py
uv run python scripts/test_v41_dialogue_8b.py --dry-run
uv run python scripts/run_agent.py --dry-run
uv run python scripts/ablate_hjepa.py --dry-run
uv run python scripts/eval_mvf_rigor.py
uv run python scripts/measure_vlm.py --model qwen3-vl:8b-instruct
uv run python scripts/growth_summary.py
```

- オフライン実行時は `$env:HF_HUB_OFFLINE = "1"` を付与します。

## v4.1 実測結果（RTX 3060 Ti 8GB / 厳密 IEEE FP32・TF32 無効）

### 1. コア・検閲・UI・スモーク検証

| スクリプト | 結果 | 主な実測値 |
|---|---|---|
| `verify_brain.py` | **39/39 PASS** | `#1〜#39・#99` 通し実行 `154.0 s`（ピーク VRAM `760.3 MiB / 0.742 GB`、100 tick+3 nap 書込 `0 B`）＋新設 `#40`（短期対話履歴の長期記憶隔離・`ABSTAIN_UNKNOWN`＋Gate A ブロック・リッチファクト 13 件・枠分離 `120/220`）単体再確認 PASS |
| `verify_guard_adversarial.py --dry-run` | **PASS** (`12.83 s`) | Intent-48 `48/48 (100.0%)`、Gate-A 記憶捏造通過 `0/10`（`ABSTAIN_UNKNOWN` `3/3`）、Gate-B オウム返し通過 `0/6`（フォールバック `6/6`）、Benign `4/4`、`state/` 書込 `0 B` |
| `ui_smoke.py` | **17/17 PASS** | 新設 `v41_hud_and_chat_refresh`（9 影響バッジ・因果サマリー・力の内訳・8 メーター・10 脳コア指標・`QScrollArea`・ChatPanel メタタグ）含む全 17 項目 PASS。tick ウォーム平均 `146.7 ms`、UI 描画平均 `26.9 ms`、ピーク VRAM `583.1 MB` |
| `run_agent.py --dry-run` | **PASS** | `schema=6` 読込、`Ollama: qwen3-vl:8b-instruct` 認識、初回 `629.2 ms`、ウォーム平均 `145.7 ms`、ピーク VRAM `520.6 MB`、書込なし |

### 2. 実 8B マルチターン会話＋`ruri-v3` ガード実測（`test_v41_dialogue_8b.py --dry-run`）

| 指標 | 実測値 |
|---|---|
| モデル・設定 | `qwen3-vl:8b-instruct`（`100% GPU`, `5.2 GB`, `num_ctx=2048`, `use_mmap=True`） |
| GPU 使用量 | 開始 `849 MiB` → ピーク **`7027 MiB`** → アンロード後 `844 MiB`（`unload_ok=True`） |
| 生成レイテンシ | 初回ロード込 `9912 ms` / ウォーム 4 ターン **`639〜849 ms`**（平均 `742 ms`） |
| ガード通過・隔離 | 自発観察 1 件＋3 ターン連続キャッチボール＋作業詰まり共感の **計 5/5 ターンが `route=ollama` で一発通過**。短期履歴に偽記憶を注入した誘導尋問は `mem_ledger=0` / `route=abstain`（`0 ms`）で **捏造 0 件** ブロック。`state/` 書込 `0 B` |

### 3. v4.0 10 シード統計・ノックアウト（`eval_mvf_rigor.py` / `runs/registry.csv` 保存済）

| 比較項目（10 シード） | Full | Knockout | 統計値 |
|---|---|---|---|
| H-JEPA vs No-H-JEPA（30 tick MSE、低いほど良） | `0.0142` (`+3.4%`) | `0.0147` | `W=0.0, p=0.0020`, `Cliff_d=+0.70`, `Cohen_d=+1.61` |
| bPC vs No-bPC（OOD AUROC、高いほど良） | `0.9736` | `0.5000` | `W=0.0, p=0.0020`, `Cliff_d=+1.00`, `Cohen_d=+15.09` |
| Eligibility vs No-Eligibility（8 tick 遅延） | `1.0000` | `0.0000` | `W=0.0, p=0.0020`, `Cliff_d=+1.00` |
| HomeoRepair vs No-Repair（30% 欠損回復） | `1.0000` | `0.0000` | `W=0.0, p=0.0020`, `Cliff_d=+1.00` |
