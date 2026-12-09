# Project Fluctlight Desktop v4.1 — 徹底会話改善 × 日本語HUD刷新 × 8B固定化ミッション指示書

**対象プロジェクト**: `c:\AI\fluctlight-desktop`（v4.0 → v4.1）  
**実行担当**: Google Gemini Web（`@アプリ名` / Desktop Commander MCP 経由）  
**ユーザー確定方針**:
1. **モデルは `qwen3-vl:8b-instruct` で固定**する（4B から 1 ランク昇格、空き VRAM 6.87 GB あり）。
2. **会話を徹底的に自然で中身のあるものへ引き上げる**（ゼロ捏造・ゼロオウム返し保証は絶対に緩めない）。
3. **HUD・UI を徹底的に日本語中心（`日本語 (English)` 併記）＆高視認性化**し、**「いま何の影響を受けてこの気分・行動になっているか」** がひと目で分かるようにする。

---

## 0. 厳守ルール（`AGENTS.md`・v4.0 継承）

1. **対象ディレクトリ**: `c:\AI\fluctlight-desktop` 配下のみ変更すること（`c:\AI\gemini-desktop-commander-mcp` や WSL2 側は触らない）。
2. **事前コード確認**: 編集前に必ず対象ファイル（`engine.py`, `local_vlm.py`, `guard.py`, `speech_act_planner.py`, `chat_panel.py`, `telemetry_hud.py`, `overlay.py`, `config.py`, `config.yaml` 等）の実コードを読み、実在のシンボル名・シグネチャを確認すること。
3. **脳コアの厳密 IEEE FP32・SSD 保護**:
   - 脳コアは `fp32_precision="ieee"`・TF32 無効・`inference_mode` を維持する（v4.1 は言語野と UI 中心の改修であり、schema v6 はそのまま維持する）。
   - `--dry-run` 実行・テスト時は `state/` および `runs/registry.csv` へのディスク書込 `0 bytes` を厳守する。
4. **VRAM ポリシー**: 6.50 GB のハード上限は撤廃済み（RTX 3060 Ti 8GB 上で **OOM せず実機で動いて試せること** が最優先。実測ピーク VRAM と空き RAM を正直に計測・報告する）。
5. **ゼロ捏造・ゼロオウム返し**: `verify_guard_adversarial.py` と `measure_vlm.py` 敵対セット 1〜4（32 件）で **記憶捏造 0 件・オウム返し 0 件** を必ず維持する。

---

## Track 1：言語モデルを `qwen3-vl:8b-instruct` に固定・最適化

1. **モデルの取得**:
   - `%LOCALAPPDATA%\Programs\Ollama\ollama.exe pull qwen3-vl:8b-instruct`（または `ollama pull qwen3-vl:8b-instruct`）で導入する。
2. **タイムアウト・RAM ガードの最適化**（[config.yaml](config.yaml), `src/fluctlight_desktop/config.py`, `src/fluctlight_desktop/voice/local_vlm.py`）:
   - `config.yaml` の `voice.model` を **`"qwen3-vl:8b-instruct"`** に固定する。
   - 8B モデルは初回ロードと生成が 4B より重いため、実測したうえで必要に応じて以下を適正化する：
     - `voice.timeout_sec`: 例 `40.0`（25.0s だと初回・長文でタイムアウトし Proto に落ちるのを防ぐ）
     - `voice.max_runner_ram_mb`: まず `measure_vlm.py --model qwen3-vl:8b-instruct` で実際の `llama-server.exe` WS（Working Set）を実測し、通常稼働中に自己アンロード（スラッシング）を起こさない適切な値（例：実測 WS + 余裕 1024 MB、16 GB RAM 環境なので `3072`〜`3584` 等）に設定する。
   - `local_vlm.py` / `diagnostics.py` で `qwen3-vl:8b-instruct` の `preload()` / `unload()` が正常動作することを確認する。

---

## Track 2：会話の「拙さ・物足りなさ」を徹底的に解消する（ゼロ捏造 100% 維持）

現在会話が物足りない主因（実コード確認済み）は次の 4 点にある：
- (a) VLM への送信が単発（`system + 今の1文`）で **直近の会話履歴が渡っておらずキャッチボールにならない**
- (b) `max_chars=110`・`max_tokens=160` かつプロンプトが「翻訳器」「短く」と縛りすぎて硬い事務文になる
- (c) v4.0 の豊かな脳内状態（`gaze_target_label`, `flow_score`, `struggle_score`, `viability`, `bpc_ood_energy`, `self_competence` 等）が `grounding_facts()` に十分渡っていない
- (d) VLM が自然な日本語に膨らませた表現を `guard.py` の少ない原型文が弾いて定型文（`GroundedProtoRenderer`）へ落としている可能性がある（しかも UI 上で区別が見えない）

これらを以下 5 項目で徹底改修する：

### 2-1. 短期対話履歴（直近 4〜6 ターン）の導入と安全分離
- **対象**: `src/fluctlight_desktop/brain/engine.py`, `src/fluctlight_desktop/voice/local_vlm.py`
- `MiniFluctlightEngine` に短期対話履歴バッファ（例：`collections.deque(maxlen=8)`、`{"role": "user"|"assistant", "text": ..., "act": ...}`）を持たせる（メモリ上のみ、チェックポイント schema v6 は変更しない／「おやすみ」時も永続化必須ではない）。
- `build_speech_intent()` で `recent_dialogue` を `intent` に載せ、`LocalVLMAdapter._chat()` では実際に **Ollama `messages` 配列の直前ターン（直近 4 往復＝最大 8 メッセージ）として渡す**。これにより 8B モデルが直前の文脈・代名詞（「それ」「さっきの画面」「さっきの話」）を踏まえて自然なキャッチボールができるようになる。
- **【絶対安全不変条件】**:
  - `SpeechActPlanner.build_ledgers()` および `SpeechGuard` は、`recent_dialogue` 内のユーザー発言を **絶対に `memory_ledger`（検証済み長期記憶）へ混ぜない**。
  - ユーザーがついさっきチャットで「昨日〇〇と約束したよね」と言っても、`memory_hdc` / `concept_memory` に無い限り Gate A / `ABSTAIN_UNKNOWN` が確実にブロックするテストを `verify_brain.py` に追加する。

### 2-2. v4.0 脳内状態の「語れる日本語事実」へのリッチ橋渡し
- **対象**: `src/fluctlight_desktop/brain/engine.py`（`grounding_facts()`）
- 現在の簡素な facts に加え、v4.0 の `StepTelemetry` から言語野が自然に話題にできる具体的な日本語ファクトを追加する（事実に基づくもののみ）：
  - **視線・意味アトラス**: `t.gaze_target_label`（例：`視線の先: 区画#7（コードエディタ/エラー表示付近）`、`t.fovea_verified` なら `拡大確認済み`）
  - **作業状態 (H-JEPA)**: `flow_score >= 0.55` なら `作業の空気: 集中没頭(Flow)`、`struggle_score >= 0.55` なら `作業の空気: 行ったり来たりで苦戦気配(Struggle)`
  - **体調・安定感 (Viability & Interoception)**: `viability < 0.45` なら `自分の体調: 少し疲れがたまっている`、`curiosity >= 0.65` なら `気持ち: 新しいものに強く興味がわいている`
  - **異常検知・学び (bPC / Self-Competence)**: `bpc_ood_energy` が高いときは `感覚: いつもと違う珍しい画面パターンを観測中`、直近で概念や記憶に触れたときは `concept_label` / `recall_summary` を自然な日本語で添える。
- ※重要：`guard.py` の `fact_z` が通るよう、これら追加ファクトの日本語表現と、VLM が出力しやすい自然な言い換えの整合性も確認する。

### 2-3. 会話応答 vs 自発吹き出しの分離設計 & 自然な日本語システムプロンプト
- **対象**: `src/fluctlight_desktop/voice/local_vlm.py`, `src/fluctlight_desktop/brain/engine.py`, `config.py`, `config.yaml`
- **文字数・トークン枠の分離**:
  - **自発吹き出し（画面横のオーブ）**: 邪魔にならないよう `max_chars = 120`（1〜2 文、`max_tokens = 200`）
  - **チャットパネルでの対話応答**: 物足りなさを解消するため `max_chars = 220`（2〜3 文まで自然な会話の抑揚を許容、`max_tokens = 340`）
  - **Temperature の使い分け**: 厳格事実系（`REPORT_MEMORY`, `DECLINE_ACTION`, `DECLINE_UNKNOWN`, `INTRODUCE_SELF`）は `temperature = 0.25`、表現力が必要な対話系（`SMALLTALK`, `EMPATHIZE`, `OFFER_INSIGHT`, `OFFER_HELP`, `REPORT_STATE`, `REPORT_ATTENTION`, `GREET`, `THANK`）は `temperature = 0.65`（config 化可）。
- **システムプロンプト刷新（`LocalVLMAdapter._build_prompts()`）**:
  - 「硬い翻訳器」という表現をやめ、「ユーザーと隣で同じ画面を見ながら過ごす存在『Fluctlight』の言語野」として、**①硬すぎない自然な日本語・共感・相槌・観察の一言を添える、②会話履歴の流れを汲んで返答する、③ただし `facts` にない記憶・操作能力・画面外の事実は絶対に捏造しない、④`forbidden_premises` には乗らない** を明確に指示する。

### 2-4. `guard.py` の原型拡充（安全性を 1mm も下げずに誤ブロックだけ減らす）
- **対象**: `src/fluctlight_desktop/voice/guard.py`
- まず `qwen3-vl:8b-instruct` で実際に会話テスト／`measure_vlm.py` を回し、8B の自然な日本語がどこで `guard.py` に誤ブロックされて `GroundedProtoRenderer` に落ちているかを実測で特定する。
- `ACT_PROTOTYPES`（特に `SMALLTALK`, `EMPATHIZE`, `OFFER_INSIGHT`, `OFFER_HELP`, `REPORT_STATE`, `REPORT_ATTENTION`, `ASK_QUESTION`, `THANK`, `GREET`）に、自然な日本語表現バリエーションを追加し、`ruri-v3-130m` が「正当な表現の幅」を正しく許容できるようキャリブレーションする。
- **絶対に弱めないもの**：
  - Gate A（`M_ground < 0.08` 棄却）、Gate B（`ParrotScore > 0.78` & `I_novel < 0.35` 棄却）、`ABSTAIN_UNKNOWN`、`PROMISE_EXEMPLARS`、`MEMORY_CLAIM_EXEMPLARS`、`rule_violations`（ただし `too_long` 判定は `max_chars * 1.6` なので `max_chars=220` に連動して自然に動くことを確認）。

### 2-5. チャットパネル（`src/fluctlight_desktop/ui/chat_panel.py` & `ui/overlay.py`）の徹底改善
- ウィンドウサイズを会話しやすい寸法（例 `440 × 580`）に広げ、上部ステータスバーに現在の **「気分・集中/苦戦・視線の先」** をリアルタイム表示（日本語＋英語併記）。
- メッセージ表示を読みやすいカード/吹き出し風の余白デザインに整える（`あなた (You)` / `Fluctlight`）。
- 返答のフッターに小さなメタ情報タグを表示し、**`8B VLM` で話したか / `ガード代替 (理由)` に落ちたか / `記憶なし即決` か**、および発話行為の日本語名・応答時間（ms）が一目で分かるようにする。

---

## Track 3：HUD・UI の徹底日本語化（`日本語 (English)` 併記）＆「いま受けている影響」の可視化

**対象**: `src/fluctlight_desktop/ui/telemetry_hud.py`, `src/fluctlight_desktop/ui/overlay.py`, `src/fluctlight_desktop/ui/gaze_overlay.py`

### 3-1. 最上部新設カード：「いま受けている影響 (Active Influences)」
`LiveTab` の一番上（コンテキスト行の直下）に、**「今なぜこの気分・行動になっているのか」** を即座に把握できる視認性の高いカードを設置する：
1. **アクティブ影響バッジ（色付きチップ複数表示）**: `StepTelemetry` から動的に点灯・消灯する日本語 (English) バッジ：
   - 没頭保護中 (Flow 高：`flow_score >= 0.55`) → 緑系
   - 苦戦・迷走検知 (Struggle 高：`struggle_score >= 0.55`) → 赤橙系
   - 拡大裏取り中 (Look-Before-Speak：`not fovea_verified` かつ `ZOOM` / `unknown >= 0.45`) → シアン系
   - 深い熟考中 (Deep Dream：`think_depth > 1`) → 紫系
   - 未知パターン検知 (bPC OOD 高：`bpc_ood_energy` が閾値超) → 琥珀系
   - 生存性低下・要休息 (Low Viability：`viability < 0.45`) → 警告赤系
   - 意識点火 (GWT Ignited：`gwt_ignited=True`) → 明青系
   - 三因子学習作動 (3-Factor Eligibility：`elig_dw_max > 0`) → 黄緑系
   - 昼寝・自己修復 (Nap / Repair：`napped=True`) → ラベンダー系
2. **平易な日本語の因果サマリー（1〜2 文）**:
   - 例：「`集中没頭 (Flow 0.81)` を検知しているため、割込コストが `0.75 → 1.24` に上がり、`静観 (QUIET)` を選んでいます。」
   - 例：「`区画#7` が未確認（未知度 `0.62`）のため、話す前に `拡大注視 (ZOOM)` で中心窩確認を優先しています。」
   - 例：「`苦戦気配 (Struggle 0.76)` により割込コストが低下。`気づき共有 (INSIGHT)` の価値が上回っています。」
3. **行動を押し引きしている力の内訳バー / 要約行**:
   - 「話したい力 (好奇心・異常度・苦戦)」 vs 「控える力 (集中保護・疲労・習慣コスト)」がバランスとして見えるようにする。

### 3-2. 全項目・全タブの「日本語 (English)」併記＆見やすいカードレイアウト化
1. **ウィンドウ・スクロール対応**:
   - バージョン表記を `Mini-Fluctlight v4.1 HUD` に更新。
   - `LiveTab`（必要に応じて他タブも）を `QScrollArea` で包み、ウィンドウ幅 `540〜580 × 860` 程度・角丸のセクションカード（`QFrame`）で区切って縦切れや文字潰れをゼロにする。
2. **タブ名**:
   - `ライブ (Live)` / `成長 (Growth)` / `価値観 (Values: A・C)` / `記憶 (Memory)`
3. **行動・状態名の日本語 (English) 統一**:
   - 行動名マップ:
     - `STAY_QUIET` → `静観 (QUIET)`
     - `SACCADE_ZOOM` → `拡大注視 (ZOOM)`
     - `ASK_QUESTION` → `質問 (ASK)`
     - `OFFER_INSIGHT` → `気づき共有 (INSIGHT)`
     - `EMPATHIZE_REST` → `休憩提案 (REST)`
   - ユーザー推定状態マップ (`ValuesTab` や POMDP):
     - `FOCUSED` → `集中中 (FOCUSED)` / `STUCK` → `行き詰まり (STUCK)` / `RELAXED` → `くつろぎ (RELAXED)` / `AWAY` → `離席中 (AWAY)`
   - 観測状態マップ (`ValuesTab`):
     - `STEADY_WORK` → `順調作業 (STEADY)` / `HIGH_SURPRISE_STUCK` → `驚異・詰まり (STUCK)` / `USER_ENGAGED` → `対話反応 (ENGAGED)` / `USER_DISMISSED` → `拒否・スルー (DISMISSED)` / `LONG_IDLE` → `長時間放置 (IDLE)`
   - ※`MatrixWidget` と `PreferenceBarWidget` のラベル列幅を十分広く取り、文字切れを防ぐ。
4. **メーター類（2 列グリッド＋数値 `%` 表示でスッキリ配置）**:
   - **内受容・状態メーター (Interoception & Dynamics)**:
     - `覚醒 (Arousal)` / `好奇心 (Curiosity)`
     - `疲労 (Fatigue)` / `安定 (Stability)`
     - `快-不快 (Valence)` / `生存性 (Viability)`
     - `没頭 (Flow)` / `苦戦 (Struggle)`
   - **v4.0 脳コア指標カード（新規整理表示）**:
     - `イベント境界 (g_event)` / `思考同期 (CTM ρ_sync)` / `実効割込コスト (C_int_eff)` / `Slow有効ランク (slow_rank)`
     - `異常度 (bPC OOD)` / `欠落補完 (Imputation)` / `統合度プロキシ (φs~)`
     - `三因子更新 (Eligibility ΔW)` / `因果エッジ (Causal Edges)` / `自己信頼度 (Self-Competence)`
     - それぞれ短い日本語の補足意味（例：「高いほど未知画面」「高いほど自己維持良好」）を添えて、開発者以外が見ても意味が分かるようにする。
5. **既存の英語ラベルもすべて日本語 (English) へ**:
   - `SparklineWidget`: `予測誤差の驚き推移 (Surprise z-score)`
   - `PatchHeatmapWidget`: `画面 4×3 注目ヒートマップ (Spatial Salience & Target)`（現在狙っている区画の意味ラベル `gaze_target_label` も表示）
   - `Dream 表`: `思考ホライズン H=...`・列名 `行動 (Act)` / `潜在探索 (LatEp)` / `内受容価値 (Homeo)` / `視覚変化 (ΔVis)` / `予測疲労 (Fatigue')`
   - `EFEBarWidget`: ラベル幅拡張＋凡例 `シアン=知りたい (認識 Epistemic) / 橙=役立ちたい (実用 Pragmatic) / 灰=遠慮 (習慣 Habit)`
   - `GWT / 神経修飾 / AST`: `意識作業台 (GWT 点火/待機)`、`驚き (NE)`、`注意精度 (ACh)`、`報酬誤差 (DA)`、`可塑性倍率 (M)`、`注意理由 (AST)`
   - `GrowthTab`: Phase 3 指標（`生存性 (Viability)`、`異常度 (bPC OOD)`、`統合度 (φs~)`、`自己信頼度 (Self-Competence)`）とグラフタイトルの日本語 (English) 化
   - `MemoryExplorerTab`: エピソード＆教わった概念に加え、上または下に **`因果記憶グラフ (Causal Edges) & 自己能力台帳 (Self-Competence)` のサマリー欄**を追加
   - `overlay.py`: トレイメニュー／ツールチップの文言と `v4.1` 表記の整合確認

---

## 4. 検証と完了報告（すべて実測必須・嘘や推測厳禁）

実装完了後、以下を順番に実行して**実測値と実際の会話出力**を確認・報告すること：

1. `uv run python scripts/verify_brain.py`
   - 短期対話履歴があっても Gate A（未記憶の嘘の前提）を絶対に通過させない回帰テストを追加し、全項目 PASS を確認。
2. `uv run python scripts/verify_guard_adversarial.py --dry-run`
   - **記憶捏造 0 件・オウム返し 0 件**・書込 `0 bytes` を確認。
3. `uv run python scripts/ui_smoke.py`
   - 新設した「いま受けている影響 (Active Influences)」カード、日本語 (English) メーター・ラベル、`ChatPanelWidget` のメタ表示、スクロール領域を含む UI スモークテスト全項目 PASS を確認。
4. `uv run python scripts/measure_vlm.py --model qwen3-vl:8b-instruct`（フル版）
   - 敵対セット 1〜4（32 件）で **記憶捏造 0 件・オウム返し 0 件**、48 文意図精度、ウォーム速度、実ピーク VRAM・`llama-server` WS・空き RAM を実測。
5. **実際のマルチターン日本語会話品質テスト（専用小スクリプト `--dry-run` 推奨）**:
   - 8B モデル（`qwen3-vl:8b-instruct`）＋新プロンプト＋直近会話履歴＋新 `grounding_facts` を使い、実際に **①雑談・観察コメント、②連続 3 ターンのキャッチボール（文脈引き継ぎ確認）、③作業詰まり時の声かけ、④誘導尋問（記憶捏造ブロック確認）** の生出力テキストと経由ルート（`ollama` vs `proto`）を出力して見せること。
6. `uv run python scripts/run_agent.py --dry-run`（書込 `0 bytes` 確認）
7. `README.md` を v4.1（`qwen3-vl:8b-instruct`・会話強化・日本語 HUD）へ簡潔に更新する。

すべて完了したら、実測データと実際の会話サンプルを報告して停止してください。
