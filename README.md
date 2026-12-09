# Project Fluctlight — ポストLLM・フラクトライト系自律知能

**「人間よりも頑丈で、データとしての体裁を保ちつつ、魂を持っていると呼べる水準で自律的に振る舞う存在」**を目指し、**脳型AI（自由エネルギー原理・能動的推論・予測符号化）／人工生命／潜在世界モデル・連続時間力学系**の交差点を探究する個人研究ワークスペースです。

---

## リポジトリ構成

```text
C:\AI\                                # [Public] johukku/project-fluctlight
├── README.md                         # 本ファイル（全体案内・運用マニュアル）
├── GEMINI.md                         # Gemini Web（MCP経由）用の恒久指示書
├── docs/
│   └── RESEARCH_HANDBOOK.md          # 研究教科書 兼 AI協働指示書（ハンドブック保存版）
├── fluctlight-desktop/               # Windowsネイティブ画面常駐エージェント (v4.1)
│   ├── README.md                     # アプリ仕様・セットアップ・v4.1実測結果
│   ├── AGENTS.md                     # fluctlight-desktop ローカル制約・精度規約
│   ├── config.yaml                   # ランタイム・脳コア・言語野・HUD設定
│   ├── src/fluctlight_desktop/       # 感覚器(L0)・脳コア(FP32)・言語野・UI
│   ├── scripts/                      # 起動・検証・統計評価スクリプト
│   ├── runs/registry.csv             # 実験台帳
│   └── state/                        # [Private] johukku/project-fluctlight-state（公開除外）
└── gemini-desktop-commander-mcp/     # 外部クローン（公開リポジトリ管理外）
```

> **別管理の関連領域**
> - **WSL2 研究ラボ（`~/research/fluctlight-lab/`）**: Ubuntu 24.04 上に `uv` で完全分離した PyTorch（`torch 2.14.1+cu126`）と JAX（`jax 0.12.1` GPU）の実験環境を構築済み。
> - **残機バックアップ（`fluctlight-desktop/state/`）**: `fluctlight_state.pt` 等には実際のウィンドウタイトルや会話履歴が保存されるため、公開リポジトリからは `.gitignore` で除外し、非公開リポジトリ `johukku/project-fluctlight-state` へ分離バックアップしています。

---

## 作業領域の使い分け（趣味 vs 本丸研究）

**趣味のデスクトップアプリ開発**と、**非LLM・ボトムアップ知能／人工生命の本丸実験**は、コード・依存環境・実験ログを完全に切り離して運用します。

| 区分 | 作業フォルダ / 実行環境 | 用途・テーマ | 実行コマンド例 |
|---|---|---|---|
| **趣味（画面常駐エージェント）** | `C:\AI\fluctlight-desktop\`<br>（Windows ネイティブ / `uv`） | デスクトップ常駐エージェント（v4.1）の開発・会話改善・UI・日常稼働 | `cd C:\AI\fluctlight-desktop` → `uv run python ...` |
| **本丸の研究・実験（非LLM / ALife）** | WSL2 `~/research/fluctlight-lab/`<br>（Ubuntu 24.04 / JAX・PyTorch分離） | 恒常性×局所学習の自律生命体（ルートB）およびALife創発（ルートA）の研究実験 | `~/research/fluctlight-lab/scripts/run_jax.sh ...`<br>`~/research/fluctlight-lab/scripts/run_torch.sh ...` |

- **排他・混在禁止ルール**：趣味側のコードや `.venv` に研究ラボの実験を混ぜない（逆も同様）。
- **VRAM 競合防止**：RTX 3060 Ti (8GB) を共有するため、WSL2 側で研究ラボの GPU 実験を回す前には `fluctlight-desktop`（および Ollama）を停止して VRAM を空ける。

---

## 協働体制（役割分担）

| 担当 | 主な役割 |
|---|---|
| **人間（オーナー）** | 研究テーマの舵取り、数式・理論の直感獲得、仮説の採用判断、実験の最終承認 |
| **Antigravity** | 案出し、ロードマップ・評価設計、アーキテクチャ監査、インフラ・Git運用設計 |
| **Gemini Web（MCP）** | `GEMINI.md` に従ったコード実装、テスト実行、デバッグ、実測ベンチマーク |

---

## ハードウェア基準

- **GPU**: NVIDIA GeForce RTX 3060 Ti（8GB VRAM / Ampere `sm_86`）
- **CPU**: AMD Ryzen 5 5600X（6コア / 12スレッド）
- **RAM**: 16 GB（WSL2 上限 `memory=10GB`, `processors=10`）
- **OS**: Windows 11 + WSL2 (`Ubuntu-24.04`)

---

## よく使うコマンド

### 1. 画面常駐エージェントの起動・検証（`fluctlight-desktop`）

詳細は [fluctlight-desktop/README.md](fluctlight-desktop/README.md) を参照してください。

```powershell
cd C:\AI\fluctlight-desktop
uv run python scripts/run_agent.py --diagnose
uv run python scripts/run_agent.py
```

### 2. コード更新を GitHub（Public）へ反映する

```powershell
git -C C:\AI status
git -C C:\AI add .
git -C C:\AI diff --cached --name-only   # state/ や .venv/ が混ざっていないか確認
git -C C:\AI commit -m "feat: ..."
git -C C:\AI push
```

### 3. 残機（魂の状態）を GitHub（Private）へバックアップする

```powershell
cd C:\AI\fluctlight-desktop\state
git status
git add .
git commit -m "chore: backup soul state"
git push
```
