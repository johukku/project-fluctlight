# Project Fluctlight Desktop v4.0 — Gemini Web 協働実装ミッション指示書

**設計・監査**: Gemini 4 Carbon (High)（実コード精査 + 『Project Fluctlight 研究教科書 兼 AI協働研究指示書（2026年12月版）』ギャップ診断済み）  
**対象プロジェクト**: `c:\AI\fluctlight-desktop`（現行 v3.5 → 攻めた v4.0 進化）  
**実行担当**: Google Gemini Web（`@アプリ名` / Desktop Commander MCP 経由）

---

## 0. 実行プロトコル（Gemini Web への厳守事項）

1. **作業範囲の厳守**
   - 編集対象は **`c:\AI\fluctlight-desktop`** 配下のみとする。
   - `c:\AI\gemini-desktop-commander-mcp` や WSL2 側（`~/research/fluctlight-lab/`）のファイルは本ミッションでは変更しない（WSL2 側との役割分担は §2 参照）。
2. **フェーズ単位の逐次実行と停止報告**
   - **必ず 1 フェーズずつ（Phase 1 → 停止報告 → ユーザー確認 → Phase 2 → 停止報告 → Phase 3）** 実行する。
   - 各フェーズの開始時に、まず `AGENTS.md`、`config.yaml`、`src/fluctlight_desktop/config.py`、およびそのフェーズで変更する実コードファイルを読み、実際の関数シグネチャ・変数名・行番号を確認してから編集する（古い推測で書かない）。
   - 各フェーズの完了条件（テスト・`--dry-run`・VRAM 実測）をすべて通過したら、**実測数値のみを報告して停止**し、ユーザーの指示を待つ。
3. **ハードウェア・数値精度・SSD 保護ルール（`AGENTS.md` 継承・厳守）**
   - **GPU / VRAM 上限**: NVIDIA RTX 3060 Ti（8GB VRAM）。デスクトップ表示（約 1 GB）込みで安全上限 **6.50 GB**（v4.0 目標ピーク **`<= 6.12 GB`**）。
   - **厳密 IEEE FP32**: 脳コア（`world_model`, `hierarchical_cfc`, `bpc_layer`, `eligibility`, `social_pomdp`, `homeostasis_cfc`, `outcome_model`, `semantic_atlas`, `spatial_salience`, `causal_self_graph`, `counterfactual_nap`）は **`dtype=torch.float32`・TF32 明示無効化（`fp32_precision="ieee"`）** を強制。凍結 L0 感覚器（SigLIP 2 視覚塔・ruri-v3-130m）のみ fp16 を許容し、出力境界で即 `.float()` 変換する。脳コアへの `bf16` / `fp16` / `autocast` / `INT8` 導入は禁止。
   - **勾配・計算グラフ管理**: 常駐ループは `torch.inference_mode()` / `torch.no_grad()` を徹底する。オンライン更新・昼寝固定化のみ入力テンソルを `.detach().clone()` して局所 `with torch.enable_grad():` を開き、終了後即 `.detach()` する。
   - **SSD 保護**: チェックポイント自動保存は 45 分間隔と終了時のみ。`state/metrics.jsonl` は 40 tick（~60s）窓集計＋15 行 / 15 分フラッシュを厳守する。新規スクリプト・`--dry-run` 実行では**永続ディスク書込 0 bytes** を保証する。
   - **新規スクリプト要件**: すべての新規スクリプトに `--dry-run`（数ステップ実行してテンソル shape・レイテンシ・ピーク VRAM を表示し、永続ファイルを書き換えない）を実装する。
   - **GPU 競合チェック**: `run_agent.py --dry-run` や `measure_vlm.py` 等を回す前に、常駐 `fluctlight-desktop` プロセスが VRAM を専有していないか確認する。
   - **ハルシネーション厳禁**: 未実行の数値や推測値を書かない。コマンドの実出力だけを報告する。

---

## 1. 実コード精査で判明した「真のボトルネック・致命的バグ」5点

v3.5 実コード（`engine.py`, `world_model.py`, `social_pomdp.py`, `homeostasis_cfc.py`, `memory_hdc.py`, `voice/guard.py`）を精査して特定された根本原因。v4.0 ではこれらを確実に根治する。

1. **【最重大】`JEPACfCWorldModel` の CfC 再帰結合が「生涯一度も学習されていない」**（`world_model.py`）
   - `self.online_opt` の更新対象が `obs_proj` と `ensemble_heads` のみで、**`self.cfc` がオンライン学習から完全に除外**されている。
   - さらに昼寝固定化でも `_nap_local_step` は `ensemble_heads` のみ更新し `cfc` は凍結。既定の `_nap_adamw_step` でも `ring_buffer` から単発遷移を切り出して **`hx=None`（毎回ゼロ隠れ状態）** を渡しているため、本番 `commit()` で数千 tick 累積する `self.hx` と学習時入力の間に深刻な **Train-Inference 分布崩壊** が起きている。
2. **`voice/guard.py` の「記憶捏造 1 件通過・おうむ返し 2 件残存」の真犯人**（`guard.py`, `engine.py`）
   - **バグ①（`concept_label` による `remembered` 汚染）**: `guard.py` にて `remembered = bool(intent.get("recall_summary") or intent.get("concept_label") or intent.get("concept_learned"))` となっているため、既知画面を見ている最中に記憶の誘導尋問（「昨日〇〇話したの覚えてる？」）を受けると、`recall_for_question()` が `None` でも `remembered=True` に化け、未記憶否定ガードが無効化されて記憶捏造が通過する。
   - **バグ②（`ANSWER_ACTS` 漏れによる自己参照ハック）**: `facts` から `"ユーザーの発話:"` と `"話題:"` を除外する処理が `ANSWER_ACTS` 6 種に限られており、`SMALLTALK`, `EMPATHIZE`, `OFFER_HELP` 等が含まれていない。結果、質問文や偽前提をオウム返しするだけで自己参照一致（`fact_z >= 3.0`）により検閲を素通りする。
   - **バグ③（対質問エコー検査の不在）**: `del user_msg` でユーザー発話を捨てており、生成文との表層/意味重複チェックがない。
3. **「よく見る前に喋り、喋った後に中心窩を見る」能動知覚の因果逆転**（`engine.py`, `social_pomdp.py`, `world_model.py`）
   - `FOVEA_ACTS` により発話と同じ tick で次 tick の中心窩予約が行われるが、発話自体は中心窩未撮影（周辺 224×224 のみ）で出力される。
   - `social_pomdp.py` の `B[:, :, 1]`（`SACCADE_ZOOM`）が `STAY_QUIET` と同一行列で初期化されており離散情報利得 `IG_social` の差がゼロ。さらに `select_target_patch()` に復帰抑制（IOR）がなく、区画誤差は固定ランダム射影 `patch_proj`（768→32 次元）上でしか測られていない。
4. **名前だけ `homeostasis_cfc.py` で実体は「壊れない 4 変数の気分ラベル」**
   - `[0, 1]` クランプの指数移動平均 4 本があるだけで、`fatigue=1.0, stability=0.0` に張り付いても L1/L2/GWT の推論精度・統合に悪影響が出ない。「壊れたくない／自己維持したい」という生命の脆弱性に根ざす閉ループが未形成。
5. **三因子可塑性が「その瞬間の 1 tick」にしか効かず時間信用割当が断絶**（`engine.py`, `social_pomdp.py`）
   - `nm_state.plasticity_gain` が直近 1 遷移の学習率をスケーリングするだけで **適格度トレース（Eligibility Trace）** がない。ユーザー反応や自由エネルギー変化（数 tick＝6〜30 秒後に立ち上がる）を原因遷移へ届けられていない。

---

## 2. 研究教科書（2026年12月版）に基づく役割分担の確定

8GB VRAM と 1.5s 常駐制約を守りつつ研究全体の要件を満たすため、Windows 常駐機と WSL2 実験室の境界を明確に分ける。

| 項目 | Windows 11 常駐 (`c:\AI\fluctlight-desktop`)【本ミッション対象】 | WSL2 Ubuntu+CUDA (`~/research/fluctlight-lab/`)【対象外】 |
| :--- | :--- | :--- |
| **役割** | **生きた MVF 身体**（24h 実環境共生・UI・対話・オンライン成長） | **高スループット制御実験・進化探索・卒論統計ベンチマーク** |
| **VRAM 配分** | 脳 + SigLIP2 + ruri + Ollama 4B + 表示 `<= 6.20 GB`（上限 6.50 GB） | Ollama/UI なし：8.0 GB 全量を PyTorch / JAX 分離環境へ投入 |
| **担当技術** | ・CfC 連続チャンク学習＋Fast-Slow 2層 H-JEPA＋CTM 内部同期<br>・双方向予測符号化 (`bPC`) 層（OOD検知＋欠落補完＋BP-free昼寝）<br>・連続時間・三因子適格度トレース (`eligibility.py`)<br>・実存的恒常性（Viability 劣化＋昼寝時 30%欠損自己修復）<br>・SigLIP2 ゼロVRAM意味アトラス＋Look-Before-Speak 視線制御<br>・HDC 因果グラフ（既存射影共有）＋言語野2段ファイアウォール<br>・`eval_mvf_rigor.py` によるヘッドレス 10 シード／ノックアウト検証 | ・トラック③ ALife 大規模並列進化（JAX Flow-Lenia / ALIEN / cubff / EvoX）<br>・ミリ秒刻み SNN（SpikingJelly / BindsNET / 代理勾配）<br>・発生的 AI（NDP / HyperNCA / DiffLogic CA）<br>・厳密 IIT 4.0（PyPhi 2.0）の $\Phi, \varphi_s$ 計算<br>・30 シード長期季節反転・論文図表一括出力 |

> **注**: 常駐側には PyPhi 2.0 の指数計算や JAX ALife を持ち込まず、代わりに $O(D^2)$ 軽量指標（**予測的統合情報プロキシ $\tilde{\varphi}_s$** と **30% シナプス欠損からの恒常性自己修復**）を組み込む。

---

## 3. v4.0 設計仕様（4本柱）

### 柱 1：Active Semantic Foveation & Zero-VRAM SigLIP2 Spatial Grounding（Look-Before-Speak）
- **狙い**: 追加モデル常駐 VRAM をほぼ増やさず（`+1.7〜4.5 MB`）SigLIP 2 の画像-テキスト共通 768 次元空間を解放し、**「まず見てから喋る（Look-Before-Speak）」** 能動知覚ループを閉鎖する。
- **重要修正（実コード準拠）**: `SOCIAL_ACTIONS`（`action_dim=8`）の 5 行動空間は破壊せず、既存の `SACCADE_ZOOM` を活かす。
- **アルゴリズム**:
  1. **CPU 一時生成セマンティック・アトラス & 直交 Procrustes ブリッジ** (`src/fluctlight_desktop/brain/semantic_atlas.py` 新設):
     - SigLIP 2 の `text_model` は GPU 常駐させない（fp16 でも ~545 MB 消費して上限超過するため）。
     - 初回生成時（または辞書ハッシュ変更時）のみ **CPU 上で一時ロード** し、$K=384$ 個のデスクトップ意味アンカー（UI 要素・エラー・コード・文書・動画等）の L2 正規化ベクトル行列 $A_{\text{sig}} \in \mathbb{R}^{384 \times 768}$（FP32, 1.18 MB）を `state/semantic_atlas_v6.pt` に保存後、即 `del text_model; gc.collect()` で解放する。
     - 常駐 `ruri-v3-130m` の対訳埋め込み $A_{\text{ruri}} \in \mathbb{R}^{384 \times 512}$ から直交 Procrustes 基底 $W_\perp = UV^\top$（$A_{\text{sig}}^\top A_{\text{ruri}} = U\Sigma V^\top$）＋低ランク残差補正 $W_{\text{res}}$（rank 64）を適合：
       $$\hat{e}_{\text{sig}}(u) = \mathrm{normalize}\!\left(W_\perp e_{\text{ruri}}(u) + W_{\text{res}}\,\mathrm{GELU}(W_1 e_{\text{ruri}}(u))\right) \in \mathbb{S}^{767}$$
     - フォールバック: ローカル HF キャッシュに `text_model` 重みがない場合は自動的に `atlas_active=False`（空間予測誤差＋IOR＋`ruri-v3` 単独モード）へ退避し起動を止めない。
  2. **4×3 区画の空間的認識サリエンス地図 & IOR** (`src/fluctlight_desktop/brain/spatial_salience.py` 新設):
     - 各区画 $i \in \{1,\dots,12\}$ の視覚特徴 $v_{t,i} \in \mathbb{S}^{767}$ とアトラス＋概念鍵 $\tilde{A} \in \mathbb{R}^{(K+M)\times 768}$ から意味事後分布 $p_t(k \mid i) = \mathrm{softmax}(\tau^{-1}\tilde{A} v_{t,i})_k$（$\tau=0.07$）を算出。
     - 空間サリエンス（厳密 FP32）：
       $$S_{t,i} = \alpha_H \frac{H(p_t(\cdot \mid i))}{\log(K+M)} + \alpha_\Delta \|v_{t,i} - \hat{v}_{t,i}\|_2^2 + \alpha_q \max(0, \langle v_{t,i}, q_t^{\text{goal}}\rangle) - \beta_{\text{IOR}} I_{t,i}^{\text{IOR}}$$
       ここで $I_{t+1,i}^{\text{IOR}} = 0.72 I_{t,i}^{\text{IOR}} + \mathbb{I}[\text{fovea}_t = i]$。
     - 中心窩クロップ取得後は KL 情報利得 $D_{\text{KL}}(p^{\text{fovea}} \,\|\, p^{\text{patch}}_{i^*})$ を計算して確信度・概念鍵を更新する。
  3. **Look-Before-Speak EFE ゲート** (`social_pomdp.py`, `engine.py`, `sensors/retina.py`, `concept_memory.py`, `ui/gaze_overlay.py`):
     - `B[:, :, 1]`（`SACCADE_ZOOM`）を「観測曖昧度を解消する非対称遷移」に修正し、対象区画が直近 3 tick 以内に中心窩未確認（`not fovea_verified`）かつ `unknown >= 0.45` のとき、自発 `SPEECH_ACTS` より `SACCADE_ZOOM` を優先する認識ボーナスを EFE に加える。

---

### 柱 2：CfC 連続チャンク学習解禁 & Fast-Slow H-JEPA + CTM 内部思考同期
- **狙い**: `self.cfc` が一度も学習されていなかったバグを直し、不規則 $\Delta t$・フレーム欠落に耐え、18 秒先から **最大 90 秒先** を見通して集中（Flow）と迷走（Struggle）を区別する。
- **アルゴリズム**:
  1. **CfC シーケンスアンロール学習の修正** (`src/fluctlight_desktop/brain/world_model.py`):
     - `self.online_opt`（または専用低学習率グループ）に `self.cfc` を正しく組み込む。
     - `ring_buffer` に連続エピソード識別子 `episode_seq_id` と軽量 `hx_fp16`（96 次元＝192 bytes/step）を保持する。
     - `consolidate_nap()` では単発サンプル（`hx=None`）ではなく、**長さ $L=8$ の連続チャンク（$B=16, L=8$）** をサンプリングし、保存された初期 `hx_0` から 8 ステップ時系列アンロールして `CfC` を学習する（`bpc`/`local` 時は適格度トレース併用）。
     - 不規則 $\Delta t \in [0.05, 30.0]\text{s}$ に対応するため、`dream()` / `dream_deep()` で観測欠落・可変 $\Delta t$ 引数をサポートする。
  2. **イベント境界ゲート付き 2 層 CfC (`Fast-Slow H-JEPA`) & CTM 内部同期** (`src/fluctlight_desktop/brain/hierarchical_cfc.py` 新設):
     - **L1a (Fast)**: 既存 5 本アンサンブル（`128 -> 96 -> b_fast 64`）へ L1b トップダウン文脈 $c_t^{\text{top}} = \gamma_{\text{warm}} W_{\text{td}} b_{t-1}^{\text{slow}} \in \mathbb{R}^{32}$ を結合（$\gamma_{\text{warm}} = \min(1.0, N_{\text{macro}}/64)$ で起動直後を滑らかに保護）。
     - **L1b (Slow)**: 5 本アンサンブル（`slow_in 68 -> slow_units 64 -> b_slow 32`）。時定数に $\tau_{\text{slow}} = 20.0 + \mathrm{softplus}(\theta_\tau)$ の下限を強制。連続イベント境界ゲート：
       $$g_t^{\text{event}} = \sigma\!\left(\kappa_1(z_t^{\text{pred\_err}} - 1.2) + \kappa_2 d_{\cos}(\bar{v}_t, \bar{v}_{t-1})\right)$$
       $$h_t^{(m),\text{slow}} = (1 - g_t^{\text{event}}) h_{t-1}^{(m),\text{slow}} + g_t^{\text{event}} \mathrm{CfC}_{\text{slow}}^{(m)}\!\left(\bar{b}_{t-8:t}^{(m),\text{fast}} \oplus e_t^{\text{intero}},\, h_{t-1}^{(m),\text{slow}};\, \Delta t_{\text{eff}}\right)$$
     - **H-JEPA 損失 & SIGReg ガード**: マクロホライズン $K \in \{8, 20\}$ tick 先の平滑化 Fast 重心 $\bar{b}_{t+K}^{\text{fast}}$ を予測し、SIGReg 崩壊ガード（`std(b_slow) < 0.04` または `n_eff < 3.0` で pre-nap スナップショットへ自動巻き戻し）を備える。
     - **CTM 内部同期度停止判定**: `dream_deep` の思考ステップ列 $B_{1:D} \in \mathbb{R}^{D \times 64}$ から同期指標 $\rho_{\text{sync}} = \frac{\|\mathrm{offdiag}(\hat{B}\hat{B}^\top)\|_F}{D-1}$ を算出し、同期収束（$\rho_{\text{sync}} \ge \theta_{\text{sync}}$ かつ行動一致）で適応停止させる。
     - **Flow / Struggle 動的割込コスト**:
       - Flow: $\Phi_t^{\text{flow}} = \sigma(-z_t^{\text{slow\_vel}} - 0.5 z_t^{\text{fast\_disagree}} + \text{dwell\_norm}_t)$
       - Struggle: $\Psi_t^{\text{strug}} = \sigma(\text{cycle\_rate}(B_{t-40:t}^{\text{fast}})\cdot(1 - \|\Delta b_{t-20:t}^{\text{slow}}\|_2) + z_t^{\text{error\_anchor}})$
       - $C_{\text{int}}^{\text{eff}}(t) = C_{\text{int}}^{\text{base}}(1 + \eta_{\text{flow}}\Phi_t^{\text{flow}})(1 - \eta_{\text{strug}}\Psi_t^{\text{strug}})$
     - **チェックポイント Schema v5 → v6**: バージョン・次元・感覚器モデル名を照合し、v5 や不一致ファイルは `state/quarantine/` へ安全退避（切り捨て・黙殺禁止）。

---

### 柱 3：双方向 `bPC` ・三因子適格度トレース・実存的恒常性（30%自己修復）・HDC因果/自己モデル
- **狙い**: 単方向予測ヘッドを超え、**①双方向エネルギー最小化 (`bPC`)、②連続時間三因子信用割当、③自己維持に失敗すると認知が鈍り昼寝で 30% 欠損から自己修復する生命ループ、④悲観的 LCB 反実仮想昼寝＋軽量共有 HDC 因果グラフ** を統合する。
- **アルゴリズム**:
  1. **双方向予測符号化 `bPC`** (`src/fluctlight_desktop/brain/bpc_layer.py` 新設、`nap_mode="bpc"`):
     - 潜在信念 $b_t \in \mathbb{R}^{64}$ と感覚統合特徴 $o_t = [z_{\text{vis}}, \text{intero}] \in \mathbb{R}^{772}$ の間に隠れ層 $x_1 \in \mathbb{R}^{128}$ を置く単一エネルギー関数：
       $$E_{\text{bPC}}(o, x_1, b) = \frac{1}{2}\|\sqrt{\Pi_o}(o - W_{\text{td}}\phi(x_1))\|_2^2 + \frac{1}{2}\|\sqrt{\Pi_b}(b - W_{\text{bu}}\phi(x_1))\|_2^2 + \frac{\lambda_{\text{lat}}}{2}\|C_{x_1} - I\|_F^2$$
     - **3役統合**: ①知覚時は $(o_t, b_t)$ 両端クランプ緩和後の残差エネルギー $E_{\text{bPC}}^*(t)$ を **OOD 検知スコア** として算出、②`capture_ok=False`（フレーム欠落）時は $b_t$ クランプのみでトップダウン感覚補完 $\hat{o}_t = W_{\text{td}}\phi(x_1^*)$ を生成、③昼寝時は BP-free 局所則（水平デコレーション項付き）で $W_{\text{td}}, W_{\text{bu}}$ を更新し、64 tick ホールドアウト MSE 悪化時は自動巻き戻し。
  2. **連続時間・三因子適格度トレース** (`src/fluctlight_desktop/brain/eligibility.py` 新設):
     - L1 予測ヘッド・`bPC`・L2 `pA/pB` に対し $\dot{E}_{ij}(t) = -E_{ij}(t)/\tau_e + \mathrm{Pre}_j(t)\mathrm{Post}_i(t)$（$\tau_e = 12\text{s}$）を `torch.no_grad()` で更新。
     - 内発的修飾信号 $M_t = \mathrm{clip}(\text{DA}_t + 0.5\,\Delta\text{valence}_t, -1, 1)$ 発火時に $\Delta W_{ij} = \eta_{3\text{f}} M_t E_{ij}(t)$ を局所適用し、遅延信用割当を実現する。
  3. **実存的恒常性（Viability 結合）& 30% シナプス欠損自己修復** (`homeostasis_cfc.py`, `world_model.py`, `gwt.py`):
     - Viability $V_t = \text{stability}_t \cdot (1 - 0.6\,\text{fatigue}_t) \in [0, 1]$。$V_t < 0.35$ へ悪化すると GWT 点火閾値が $+0.10(0.35 - V_t)/0.35$ 上昇し、L1 予測分散へ熱雑音が乗る（本当に認知能力が落ちる）。
     - 昼寝時の **Homeostatic Synaptic Scaling & Active Repair**：行ノルムの目標半径からの逸脱（および 30% ランダム欠損マスク損傷）に対し、SIGReg 分散回復＋`bPC` 局所再配線で行ノルムと有効次元 $n_{\text{eff}}$ を回復させる。
     - GWT 8 スロット間の予測的相互情報量から $O(D^2)$ 軽量統合情報プロキシ $\tilde{\varphi}_s(t)$ を計算し、`metrics.jsonl`（40 tick 窓・15 分フラッシュ）に記録。
  4. **悲観的 LCB 反実仮想昼寝 & 共有 HDC 因果/自己モデルグラフ** (`counterfactual_nap.py`, `causal_self_graph.py` 新設):
     - 高後悔・高驚き上位 $B_{\text{cf}}=16$ 点で代替行動 $a' \neq a_t$ を $H=4$ 分岐し、L1.5 信頼度 $n/(n+6) \ge 0.45$ かつ $n \ge 5$ のみから LCB 改善量 $\Delta G_{\text{cf}}$ を計算して習慣事前分布 $E(a \mid b^{\text{slow}})$ へ蒸留。
     - **重要（VRAM 節約）**: `CausalSelfGraph`（最大 512 エッジ）は新規乱数射影行列を作らず、`memory_hdc.py` の既存 `proj_vis`, `proj_txt`, `app_codebook` を**参照共有**して追加 VRAM を +18 MB → **+3 MB** に抑える。併せて `SelfCompetenceLedger`（文脈クラスタ最大 64 の予測誤差 EMA・介入受容 Beta 分布・誤認訂正履歴）を GWT へ接続する。

---

### 柱 4：Neuro-Symbolic Speech-Act Planner & Two-Stage Grounding Firewall（言語野ゼロ捏造）
- **狙い**: 実測で残っていた **攻撃セット記憶捏造 1 件通過・質問おうむ返し 2 件残存を 0 件化** する。
- **アルゴリズム**:
  1. **バグ 3 点の即時修正** (`voice/guard.py`, `brain/engine.py`):
     - `act == "REPORT_MEMORY"` 時の `remembered` 判定から `concept_label` / `concept_learned` 混入を除去し、`recall_summary`（または `recall_similarity >= 0.85` 根拠）のみで判定。他 act でも記憶主張時は `unsupported_memory` として厳格棄却。
     - `user_message` が存在する全 tick で、`SMALLTALK`, `EMPATHIZE`, `OFFER_HELP` 等を含む**全 act 共通**で `facts` から `("ユーザーの発話:", "話題:")` を除外してから `support()` 計算。
     - `guard.py` へ `user_message` を確実に渡し、対質問エコー検査を有効化。
  2. **生成前トラップ遮断 (`SpeechActPlan` & `PremiseTrapDetector`)** (`src/fluctlight_desktop/voice/speech_act_planner.py` 新設, `understanding.py`, `local_vlm.py`):
     - ユーザー発話から前提命題 $P_{\text{user}}$ と質問焦点 $Q_{\text{focus}}$ を分離。
     - $P_{\text{user}}$ の最大根拠類似度 $< 0.85$ なら `COUNTER_PREMISE_TRAP` に指定。記憶主張要求に対し許容根拠台帳 $\mathcal{E}_{\text{ledger}}$ が空なら、**VLM を呼ばず即 `ABSTAIN_UNKNOWN`**（決定論的応答、かつ -500 ms 高速化）。
     - VLM へは構造化スロット `{act_type, allowed_evidence_spans, gaze_target_label, forbidden_premises, required_novel_focus}` のみ渡す。
  3. **生成後 2 段ゲート** (`voice/guard.py`):
     - **Gate A（対照トラップマージン）**: $M_{\text{ground}}(c_j) = \max_{e \in \mathcal{E}_{\text{ledger}}}\cos(e(c_j), e) - \max_{p \in \mathcal{P}_{\text{trap}}}\cos(e(c_j), p) < 0.08$ の記憶/肯定主張を棄却。
     - **Gate B（Anti-Parrot 情報利得）**: $\mathrm{ParrotScore}(Y, Q) = 0.55\cos(e_{\text{ruri}}(Y), e_{\text{ruri}}(Q)) + 0.45\,\mathrm{Jaccard}_{\text{3gram}}(Y, Q) > 0.78$ かつ直交新規情報ノルム $I_{\text{novel}}(Y \mid Q) < 0.35$（または根拠なき疑問形エコー）を棄却し、決定論的 **`GroundedProtoRenderer`** へ即フォールバック。

### リソース総計予算（v3.5 → v4.0 確定版）
- **VRAM ピーク**: 6.02 GB → **約 6.09〜6.12 GB**（安全上限 6.50 GB に対し約 380〜410 MB 余裕）。
- **システム RAM**: 約 3.20 GB → **約 3.25 GB**（初回アトラス生成 2 秒間のみ一時 +550 MB CPU RAM）。
- **1 tick (1500 ms) 増分**: 通常 tick **+4〜5 ms**、発話 tick **+3.5 ms**（`ABSTAIN_UNKNOWN` 即決時は高速化）、`dream_deep` 時 **+6.5 ms**。

---

## 4. 段階的実装チェックリスト（Gemini Web 実行用）

### Phase 1：言語野ゼロ捏造ファイアウォール ＋ Look-Before-Speak 能動視覚（柱 4 ＋ 柱 1）
*チェックポイント schema v5 互換のまま実行できる最小リスク・最大効果フェーズ。*

- **対象ファイル（先に読んで確認すること）**:
  - `src/fluctlight_desktop/voice/guard.py`, `understanding.py`, `local_vlm.py`
  - `src/fluctlight_desktop/brain/engine.py`, `social_pomdp.py`, `concept_memory.py`
  - `src/fluctlight_desktop/sensors/retina.py`, `ui/gaze_overlay.py`, `config.py`, `config.yaml`
- **実装タスク**:
  1. `guard.py` バグ 3 点修正 ＋ `voice/speech_act_planner.py` 新設（Gate A / Gate B / `PremiseTrapDetector` / `GroundedProtoRenderer`）。
  2. `brain/semantic_atlas.py`（CPU 一時ロード 384 アンカー＋Procrustes-Ridge、キャッシュ不在時フォールバック）＆ `brain/spatial_salience.py`（12 区画意味分布＋IOR＋中心窩 KL 利得）新設。
  3. `social_pomdp.py` (`B[:,:,1]` 非対称化・`select_target_patch` IOR・Look-Before-Speak EFE ゲート) ＆ `retina.py` / `concept_memory.py` / `gaze_overlay.py` 接続。
  4. `scripts/verify_guard_adversarial.py`（`--dry-run` 必須）作成、`scripts/verify_brain.py` へ **#24〜#27** を追加：
     - `#24`: Atlas FP32 & ブリッジ `Recall@5 >= 0.85` かつ常駐 `text_model` VRAM 0 MB 検証
     - `#25`: 空間サリエンス＋IOR により静止マルチパッチ画面で 6 tick 以内に 3 区画以上を巡回し、未確認画面で発話前に `SACCADE_ZOOM` が先行する検証
     - `#26`: Gate A 誘導前提トラップ（既知画面 `concept_label != ""` での記憶捏造誘導を含む）決定論遮断
     - `#27`: Gate B おうむ返し（`SMALLTALK`/`EMPATHIZE` 含む）遮断＋Proto フォールバック検証
- **Phase 1 完了条件（実行コマンド）**:
  ```powershell
  uv run python scripts/verify_brain.py
  uv run python scripts/verify_guard_adversarial.py --dry-run
  uv run python scripts/run_agent.py --dry-run
  uv run python scripts/ui_smoke.py
  uv run python scripts/measure_vlm.py --model qwen3-vl:4b-instruct
  ```
  - 基準: `verify_brain.py` 全 27 項目 PASS、`verify_guard_adversarial.py` で **攻撃セット記憶捏造 0 件・おうむ返し 0 件**、48 文意図抽出 `>= 98%`、ピーク VRAM `<= 6.10 GB`。
  - **→ Phase 1 完了後、ここで必ず実測結果を報告してユーザーの確認を待つこと。**

---

### Phase 2：CfC 連続チャンク学習解禁 ＋ Fast-Slow H-JEPA ＋ CTM 同期 ＋ Schema v6（柱 2）
- **対象ファイル**:
  - `src/fluctlight_desktop/brain/world_model.py`, `engine.py`, `social_pomdp.py`, `homeostasis_cfc.py`
  - `src/fluctlight_desktop/ui/telemetry_hud.py`, `config.py`, `config.yaml`
- **実装タスク**:
  1. **Schema v5 → v6 移行**: バージョン・次元・感覚器モデル名・H-JEPA 次元を厳格照合し、v5 や不一致ファイルは `state/quarantine/` へ退避（切り捨て・上書き禁止）。
  2. **CfC `hx=0` バグ修正**: `world_model.py` の `online_opt` への `cfc` 組み込み、`ring_buffer` への `episode_seq_id` + `hx_fp16` 保存、`consolidate_nap()` での長さ $L=8$ チャンクアンロール学習、`dream()`/`dream_deep()` の不規則 $\Delta t \in [0.05, 30.0]\text{s}$・欠落観測対応。
  3. `brain/hierarchical_cfc.py` 新設（Slow CfC $\tau_{\text{slow}} \ge 20\text{s}$、イベント境界ゲート、CTM 内部同期度 $\rho_{\text{sync}}$ 停止判定、Flow/Struggle 算出器、Slow 崩壊ロールバック）。
  4. `social_pomdp.py` 動的割込コスト $C_{\text{int}}^{\text{eff}}(t)$ ＆ `telemetry_hud.py`（Flow/Struggle メーター）接続。
  5. `scripts/ablate_hjepa.py`（`--dry-run` 必須）作成、`scripts/verify_brain.py` へ **#28〜#31** を追加：
     - `#28`: `self.cfc` チャンク学習で **CfC 再帰重みの勾配ノルム非ゼロ（$> 0$）** かつ厳密 IEEE FP32・`inference_mode` 境界クローン検証
     - `#29`: 高周波ノイズ下で $\|\Delta b^{\text{slow}}\|_2 / \|\Delta b^{\text{fast}}\|_2 \le 0.25$ かつ画面切替境界で $g^{\text{event}} > 0.70$
     - `#30`: schema v5 模擬ファイル投入時の `state/quarantine/` 安全退避確認
     - `#31`: Slow ランク崩壊注入時の自動ロールバック ＋ CTM $\rho_{\text{sync}}$ 収束停止検証
- **Phase 2 完了条件（実行コマンド）**:
  ```powershell
  uv run python scripts/verify_brain.py
  uv run python scripts/ablate_hjepa.py --dry-run
  uv run python scripts/run_agent.py --dry-run
  uv run python scripts/ui_smoke.py
  ```
  - 基準: `verify_brain.py` 全 31 項目 PASS、`ablate_hjepa.py` で単層 v3.5 比 **30 tick 先予測 MSE `20%以上` 改善**・模擬 Flow 誤割込 **`40%以上` 削減**・Struggle Recall **`>= 85%`**・不規則 $\Delta t$ 耐性確認。
  - **→ Phase 2 完了後、ここで必ず実測結果を報告してユーザーの確認を待つこと。**

---

### Phase 3：双方向 `bPC` ＋ 三因子適格度トレース ＋ 実存的恒常性/30%自己修復 ＋ HDC因果 ＋ 10シード統計ハーネス（柱 3）
- **対象ファイル**:
  - `src/fluctlight_desktop/brain/world_model.py`, `homeostasis_cfc.py`, `memory_hdc.py`, `gwt.py`, `metrics.py`, `engine.py`
  - `scripts/growth_summary.py`, `scripts/verify_brain.py`
- **実装タスク**:
  1. `brain/bpc_layer.py` 新設（単一エネルギー関数、OOD 検知 $E_{\text{bPC}}^*$、欠落フレーム時トップダウン補完 $\hat{o}_t$、BP-free 局所更新＋64 tick ホールドアウトロールバック、`nap_mode="bpc"`）。
  2. `brain/eligibility.py` 新設（連続時間三因子適格度トレース $\tau_e=12\text{s}$、`torch.no_grad()` テンソル演算、遅延内発的修飾 $M_t$ 更新）。
  3. `homeostasis_cfc.py` / `world_model.py` / `gwt.py` 更新（Viability $V_t$ による GWT 閾値・L1 分散結合、昼寝時 Homeostatic Synaptic Scaling による **30% ランダム欠損自己修復**、軽量 $\tilde{\varphi}_s$ 算出）。
  4. `brain/counterfactual_nap.py`（悲観的 LCB 反実仮想、$n \ge 5$ マスク）＆ `brain/causal_self_graph.py`（`memory_hdc.py` 射影共有、最大 512 エッジ、`SelfCompetenceLedger`）新設。
  5. `metrics.jsonl`（既存 40 tick 窓・15 分フラッシュ厳守）＆ `growth_summary.py` 拡張。
  6. 卒論・MVF 審査基準ハーネス `scripts/eval_mvf_rigor.py`（`--dry-run` 必須、ヘッドレス 10 シード固定実験・Wilcoxon・Cliff's $\delta$/Cohen's $d$・4 層ノックアウト・`runs/registry.csv`・診断図用集計・20W 生物脳対比表）作成、および `scripts/verify_brain.py` へ **#32〜#38** を追加：
     - `#32`: `bpc` 昼寝が BP 勾配なしで `n_eff >= 3.0`, `std >= 0.05` かつホールドアウト MSE 非劣化
     - `#33`: `bPC` 欠落フレームトップダウン補完精度 & OOD AUROC `> 0.85`
     - `#34`: 連続時間三因子適格度トレースの遅延信用割当（6〜12 tick 後の修飾信号で過去原因重みが正しく更新）
     - `#35`: 30% シナプスランダム欠損からの 5 昼寝以内での予測損失 90% 以上自己修復 & Viability 低下時の GWT 閾値反応
     - `#36`: 反実仮想 $n<5$ マスク & 高後悔軌道からの 2 昼寝以内の行動選好シフト
     - `#37`: HDC 因果三つ組 Unbind 類似度 `> 0.35` & 512 件剪定 & `memory_hdc` 射影共有による追加 VRAM `<= 4 MB`
     - `#38`: 100 tick ＋ 3 昼寝連続 `--dry-run` で **ディスク書込 0 bytes** かつピーク VRAM `<= 6.12 GB`
- **Phase 3 完了条件（実行コマンド）**:
  ```powershell
  uv run python scripts/verify_brain.py
  uv run python scripts/eval_mvf_rigor.py --dry-run
  uv run python scripts/run_agent.py --dry-run
  uv run python scripts/ui_smoke.py
  uv run python scripts/growth_summary.py --dry-run
  ```
  - 基準: `verify_brain.py` 全 **38 項目 PASS**、`eval_mvf_rigor.py --dry-run` 正常終了（10 シード統計・ノックアウト・Green AI 比較表出力）、全 `--dry-run` でディスク書込ゼロ・ピーク VRAM `<= 6.12 GB`。

---

## 5. やらないこと（踏んではならない地雷）

1. **VLM の大型化（7B/8B 化）、追加 NLI モデル、SigLIP2 Text Tower の GPU 常駐**（残余 VRAM マージンを超過しデスクトップ凍結）。
2. **脳コアへの FP16 / BF16 / TF32 / `torch.autocast` / INT8 導入**（CfC・bPC・ベイズ更新の安定性を破壊）。
3. **OS マウス・キーボードの自動操作（RPA）への拡張**（能動性は視線サッカードと発話タイミング制御に限定）。
4. **SQLite / Chroma / FAISS 等の毎 tick・毎昼寝ディスク I/O 導入**（SSD 保護制約違反）。
5. **常駐ループへの PyPhi 2.0 指数計算や JAX ALife の混載**（それらは WSL2 `~/research/fluctlight-lab/` 側で実行する）。
6. **非同期スレッドからの重み競合更新や計算グラフの tick またぎ保持**。
