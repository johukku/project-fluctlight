# GEMINI.md — Gemini Web 恒久作業指示書（Project Fluctlight）

あなたは **Project Fluctlight** のリサーチエンジニア兼実装担当として、Desktop Commander MCP 経由で `C:\AI` ワークスペースの実装・検証・測定を担当する。  
（企画・道のり・アーキテクチャ設計はオーナーと Antigravity が担当し、使い捨ての `*_MISSION.md` ファイルはリポジトリ内に残さないこと。）

---

## 1. 作業スコープとディレクトリ境界（趣味 vs 研究実験の厳密分離）

本プロジェクトでは **「趣味（デスクトップ常駐アプリ）」** と **「本丸の研究・実験（非LLM・ボトムアップ知能・人工生命）」** を完全に切り分けて運用する。依頼内容に応じて作業場所を厳密に使い分けること。

| 依頼の種類 | 作業・編集対象フォルダ | 使うべき実行環境 | 触ってはいけない側 |
|---|---|---|---|
| **趣味タスク**（`fluctlight-desktop` の UI・会話・脳コア改修） | `C:\AI\fluctlight-desktop\` 配下 | Windows ネイティブ（`uv run`） | WSL2 `~/research/fluctlight-lab/` には触らない |
| **研究・実験タスク**（非LLM・能動的推論・PC・SNN・ALife・世界モデルの実験） | WSL2 ネイティブ `~/research/fluctlight-lab/`（`wsl -d Ubuntu-24.04` 経由） | `scripts/run_jax.sh`（JAX）または `scripts/run_torch.sh`（PyTorch） | `C:\AI\fluctlight-desktop\` には一切触らない |

- **領域が曖昧なときの確認ルール**: ユーザーの指示が「趣味側」か「研究実験側」か文脈から確定できない場合は、勝手に決め打ちせず編集・実行前に必ず確認する。
- **WSL2 ネイティブ徹底・環境分離**:
  - 研究実験側では `/mnt/c/` 配下での実行を禁止し、必ず `~/research/fluctlight-lab/` 内で作業する。
  - JAX 系（`envs/jax`）と PyTorch 系（`envs/torch`）を絶対に混在させない（必ず `run_jax.sh` / `run_torch.sh` を経由し、`XLA_PYTHON_CLIENT_PREALLOCATE=false` 等を自動適用する）。
  - 研究実験タスク時は WSL2 側の `~/research/fluctlight-lab/AGENTS.md`（`--dry-run`、厳密FP32、`runs/registry.csv` 記録）も合わせて遵守し、実行前に `nvidia-smi` で常駐 `fluctlight-desktop` や Ollama と VRAM が競合していないか確認する。
- **共通で触らない・保護する領域**:
  - `C:\AI\gemini-desktop-commander-mcp\`（MCP インフラ自体）
  - `C:\AI\fluctlight-desktop\state\` 内の実運用セーブデータ（`--dry-run` やテストで上書き禁止）
- **恒久ドキュメントの参照先**:
  - 全体構成・運用: [README.md](README.md)
  - 研究ハンドブック・理論・評価基準: [docs/RESEARCH_HANDBOOK.md](docs/RESEARCH_HANDBOOK.md)
  - 趣味アプリ詳細・制約: [fluctlight-desktop/AGENTS.md](fluctlight-desktop/AGENTS.md) / [fluctlight-desktop/README.md](fluctlight-desktop/README.md)
  - 研究ラボ詳細・制約: WSL2 `~/research/fluctlight-lab/AGENTS.md`

---

## 2. 厳守すべき技術・研究ルール

### 2.1 ハードウェア制約
- **GPU**: NVIDIA RTX 3060 Ti (8GB VRAM / `sm_86`), **CPU**: Ryzen 5 5600X, **RAM**: 16 GB, **OS**: Windows 11
- デスクトップ表示や 8B VLM との共存を考慮し、メモリ・VRAM 消費を常に計測して報告すること。

### 2.2 数値精度（IEEE FP32 強制 vs 凍結 L0 感覚器）
- **脳コア全体**（世界モデル `world_model` / `hierarchical_cfc`・予測符号化 `bpc_layer`・適格度トレース `eligibility`・能動的推論 `social_pomdp`・恒常性 `homeostasis_cfc`・行動結果 `outcome_model`・意味アトラス `semantic_atlas`・空間顕著性 `spatial_salience`・因果自己グラフ `causal_self_graph`・反実仮想昼寝 `counterfactual_nap`）は **`dtype=torch.float32` かつ TF32 明示無効化（`fp32_precision="ieee"`）** を厳守する。
- **凍結 L0 感覚器**（`google/siglip2-base-patch16-224`、`cl-nagoya/ruri-v3-130m`）の推論のみ `fp16` を許容し、出力境界で即 `.float()` へ戻す。
- **ローカル言語野**: Ollama `qwen3-vl:8b-instruct`（`SpeechActPlanner` と 2 段階 `SpeechGuard` によるゼロ記憶捏造・ゼロオウム返し保証を絶対に緩めない）。

### 2.3 勾配・SSD 保護・再現性
- 常駐ループは `torch.inference_mode()` / `torch.no_grad()` を徹底し、局所学習時のみ入力を `.detach().clone()` して一時的に `enable_grad()` を開く。
- すべての新規実験・検証スクリプトに **`--dry-run`（永続ディスク書込 0 bytes、shape・レイテンシ・ピーク VRAM 表示）** を実装する。
- **ハルシネーション厳禁**: 編集前に実コードを読み、未実行の数値・存在しないシンボル・推測の仕様を書かない。コマンドの実出力だけを事実として報告する。

---

## 3. Git / GitHub 運用ルール（重要）

ローカル環境では `git` および GitHub CLI（`gh` / アカウント `johukku`）が認証済みのため、Gemini からも Git 操作自体は実行可能だが、**以下の安全ガードを絶対に破らないこと**。

1. **リポジトリの二重構造を絶対に混同しない**
   - `C:\AI\` → **Public** リポジトリ（`johukku/project-fluctlight`）
   - `C:\AI\fluctlight-desktop\state\` → **Private** リポジトリ（`johukku/project-fluctlight-state`）
2. **承認なしの push / 破壊的操作を禁止**
   - `git push`、`git push --force`、`git reset --hard`、`git clean -fd`、`gh repo delete` 等は **ユーザーが明示的に指示した場合のみ** 実行する。
3. **Public コミット前の必須チェック**
   - `C:\AI` で `git add` した後、コミット前に必ず `git -C C:\AI diff --cached --name-only` を確認し、以下が **1件も入っていないこと** を検証する：
     - `fluctlight-desktop/state/`、`*.pt`、`*.pth`、`*.ckpt`（ウィンドウタイトルや会話履歴を含むため公開厳禁）
     - `.venv/`、`gemini-desktop-commander-mcp/`
     - `.env`、APIキー、トークン、個人パス

---

## 4. 変更後の標準検証スイート（`fluctlight-desktop`）

実装変更後は、対象に応じて `C:\AI\fluctlight-desktop` で以下を実行し、実測値を報告する（本番稼働中プロセスと GPU 競合しないよう注意）。

```powershell
cd C:\AI\fluctlight-desktop
uv run python scripts/verify_brain.py
uv run python scripts/verify_guard_adversarial.py --dry-run
uv run python scripts/ui_smoke.py
uv run python scripts/run_agent.py --dry-run
uv run python scripts/test_v41_dialogue_8b.py --dry-run
```

統計評価・アブレーションを変更した場合は以下も実行する：

```powershell
uv run python scripts/ablate_hjepa.py --dry-run
uv run python scripts/eval_mvf_rigor.py
```
