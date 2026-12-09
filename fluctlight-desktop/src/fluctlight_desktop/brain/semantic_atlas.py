"""Offline SigLIP 2 <-> ruri-v3 Semantic Atlas & Orthogonal Procrustes + Rank-64 Residual Alignment (v4.0 Phase 1).

Hardware & precision contract:
- SiglipTextModel is ONLY loaded temporarily on CPU during one-time atlas construction, then
  immediately deleted + gc.collect() -> 0 MB persistent VRAM.
- All alignment matrices, anchor banks, and inference projections stay in strict IEEE FP32.
- When allow_disk_write=False (--dry-run), 0 bytes are written to disk.
"""

from __future__ import annotations

import gc
import hashlib
import os
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

ATLAS_VERSION = 6

# 16 desktop/work categories x 24 anchors = 384 anchors: (label_ja, prompt_en, category)
_CATEGORY_ANCHORS: dict[str, list[tuple[str, str]]] = {
    "code_editor": [
        ("ソースコードエディタ", "source code editor window with syntax highlighted code"),
        ("Pythonコード編集画面", "python source code in a dark theme code editor"),
        ("C#スクリプト編集画面", "c sharp script file open in an ide editor"),
        ("TypeScriptコード画面", "typescript code with type annotations in editor"),
        ("HTML/CSS編集画面", "html and css web code inside a text editor"),
        ("JSON設定ファイル", "json configuration file with curly braces in editor"),
        ("YAML設定ファイル", "yaml config file with indented key value pairs"),
        ("Markdownドキュメント", "markdown document with headings and bullet lists"),
        ("関数定義のコード", "function definition and code block with indentation"),
        ("クラス定義のコード", "class definition with methods in source code"),
        ("インポート文の一覧", "import statements at the top of a source file"),
        ("コード補完ポップアップ", "autocomplete dropdown popup menu in a code editor"),
        ("構文エラーの赤波線", "red squiggly syntax error underline in code editor"),
        ("警告の黄波線", "yellow warning squiggly underline in source code"),
        ("差分表示ビュー", "side by side git diff view with green and red lines"),
        ("ファイルエクスプローラ", "left sidebar file tree explorer panel in ide"),
        ("検索と置換パネル", "find and replace search bar in a code editor"),
        ("デバッガのブレークポイント", "debugger red breakpoint dot and variables panel"),
        ("コールスタック表示", "debugger call stack trace list in ide sidebar"),
        ("ミニマップ付きエディタ", "code editor with vertical minimap scrollbar on right"),
        ("タブバーの複数ファイル", "multiple open file tabs along top of code editor"),
        ("ステータスバー表示", "bottom status bar showing line column and git branch"),
        ("コードコメント記述", "commented documentation block in source code"),
        ("リファクタリングメニュー", "quick fix lightbulb refactoring popup in ide"),
    ],
    "terminal_cli": [
        ("コマンドプロンプト", "black terminal console window with command line text"),
        ("PowerShell端末", "blue powershell command line terminal window"),
        ("エラーのスタックトレース", "python traceback error message in red text on terminal"),
        ("コンパイルエラー出力", "compiler error and warning log lines in terminal"),
        ("テスト実行結果ログ", "automated unit test pass fail summary in terminal"),
        ("Gitコマンド出力", "git status and commit log output in command line"),
        ("パッケージインストール画面", "package manager installing dependencies progress bar"),
        ("サーバー起動ログ", "local development server startup logs in terminal"),
        ("ビルド進行バー", "build progress percentage bar in command line"),
        ("JSON出力ログ", "structured json log output printed in console"),
        ("ディレクトリ一覧表示", "directory listing output in terminal window"),
        ("プロセス監視画面", "system resource monitor and process table in terminal"),
        ("GPU使用率表示", "nvidia smi gpu memory and utilization table in terminal"),
        ("SSHリモート端末", "remote linux ssh shell session in dark terminal"),
        ("Dockerコンテナログ", "docker container build and runtime logs in console"),
        ("Python対話シェル", "interactive python repl prompt with triple arrows"),
        ("警告メッセージのログ", "yellow warning log lines printed in terminal"),
        ("成功メッセージの出力", "green ok success checkmarks in terminal output"),
        ("長いログ出力画面", "dense scrolling stdout log lines in console"),
        ("ヘルプオプション一覧", "command line usage help flags documentation"),
        ("環境変数一覧", "environment variables key value output in shell"),
        ("ファイル検索結果", "grep ripgrep search matches highlighted in terminal"),
        ("ネットワーク診断出力", "ping curl http response output in terminal"),
        ("仮想環境プロンプト", "virtual environment command prompt waiting for input"),
    ],
    "unity_3d": [
        ("Unityシーンビュー", "unity 3d game engine scene viewport with grid and gizmo"),
        ("Unityヒエラルキー", "unity editor hierarchy tree panel listing game objects"),
        ("Unityインスペクタ", "unity inspector panel with transform position rotation scale"),
        ("Unityプロジェクトパネル", "unity project assets folder browser at bottom"),
        ("Unityコンソールエラー", "unity console window with red error exclamation icons"),
        ("Unityゲームビュー", "unity game preview viewport with play pause buttons"),
        ("Blender3Dビューポート", "blender 3d modeling viewport with wireframe mesh"),
        ("3Dモデルのマテリアル設定", "3d shader node graph and material properties editor"),
        ("アニメーションタイムライン", "keyframe animation timeline curve editor in 3d software"),
        ("ライトとカメラのギズモ", "3d scene transform arrows gizmo axes red green blue"),
        ("シェーダーグラフ", "visual node based shader graph with connected boxes"),
        ("UV展開エディタ", "2d uv texture unwrap layout grid in 3d modeling tool"),
        ("物理コライダー表示", "green wireframe collision box around 3d object"),
        ("パーティクルシステム設定", "3d particle effect emitter preview in game engine"),
        ("UIキャンバス編集", "2d ui canvas layout rectangle inside game engine"),
        ("アセットストア画面", "game engine asset library thumbnails grid"),
        ("ビルド設定ダイアログ", "game build settings platform target dialog window"),
        ("プロファイラ波形", "game engine cpu gpu frame time profiler graph"),
        ("ボーンとリグ表示", "3d character skeleton armature bones rigging view"),
        ("テレイン地形編集", "3d terrain landscape heightmap brush editor"),
        ("ライティングベイク設定", "3d global illumination lighting settings panel"),
        ("プレハブ編集画面", "blue prefab object editing mode in unity"),
        ("パッケージマネージャ", "unity package manager installed libraries list"),
        ("ゲームプレイデバッグ画面", "3d video game running in window with fps counter"),
    ],
    "web_browser": [
        ("Webブラウザの検索結果", "web browser search engine results page with blue links"),
        ("技術ドキュメントページ", "software api documentation webpage with sidebar navigation"),
        ("GitHubリポジトリ画面", "github repository webpage with file list and readme"),
        ("GitHubプルリクエスト", "github pull request code review page with diff"),
        ("GitHubのIssue一覧", "github issues tracker list with colored labels"),
        ("Q&A技術フォーラム", "programming question and answer forum webpage"),
        ("ニュース記事ページ", "online news article webpage with headline and photo"),
        ("Wikipedia解説記事", "encyclopedia article webpage with table of contents"),
        ("動画配信サイト画面", "video streaming website player with recommended thumbnails"),
        ("SNSタイムライン", "social media feed timeline with posts and icons"),
        ("ECショッピング画面", "online shopping product page with price and buy button"),
        ("PDF論文ビューア", "academic research paper pdf viewer with two columns"),
        ("Webメール受信トレイ", "webmail inbox list with unread email subjects"),
        ("地図アプリ画面", "interactive digital map with roads and location pins"),
        ("翻訳サイト画面", "side by side online language translation webpage"),
        ("ブラウザのタブ一覧", "web browser top bar with many open tabs and address bar"),
        ("ログインフォーム画面", "website login screen with username and password inputs"),
        ("開発者ツール検証画面", "browser developer tools dom inspector and console panel"),
        ("クラウド管理コンソール", "cloud dashboard webpage with metrics and resource list"),
        ("オンラインチャット画面", "web chat application with channels and message bubbles"),
        ("AIチャット画面", "conversational ai chat interface with prompt input box"),
        ("ブックマーク一覧", "browser bookmarks bar and favorites folder menu"),
        ("エラーページ404", "browser error page 404 not found or connection error"),
        ("ダウンロード進捗バー", "browser file download notification popup bar"),
    ],
    "documents_writing": [
        ("ワープロ文書編集", "word processor document page with formatted paragraphs"),
        ("小説の原稿画面", "creative writing manuscript text editor with japanese text"),
        ("論文執筆画面", "academic paper draft with citations and section headings"),
        ("メモ帳テキスト画面", "plain text notepad window with simple notes"),
        ("箇条書きのメモ", "bullet point checklist and todo notes document"),
        ("スライド資料編集", "presentation slide editor with title and bullet points"),
        ("スライド一覧サムネイル", "presentation slide deck left thumbnail strip"),
        ("PDF資料の閲覧", "pdf document viewer showing report page and diagrams"),
        ("数式を含む文書", "mathematical equations and formulas in a document"),
        ("表を含むレポート", "document page containing a structured data table"),
        ("コメント付き校正画面", "document review view with margin comments and highlights"),
        ("目次付きドキュメント", "document with outline navigation sidebar on the left"),
        ("履歴書・申請書フォーム", "structured form document with text fields and checkboxes"),
        ("ノートアプリの階層", "knowledge base note taking app with nested pages"),
        ("縦書き原稿画面", "vertical japanese text writing editor layout"),
        ("電子書籍リーダー", "ebook reader window displaying book text pages"),
        ("印刷プレビュー画面", "print preview layout showing white paper pages"),
        ("文字数カウント表示", "writing app status bar showing character and word count"),
        ("書式設定ツールバー", "rich text formatting toolbar with bold italic font buttons"),
        ("引用と参考文献リスト", "bibliography references section at bottom of paper"),
        ("アイデア整理マップ", "mind map diagram with connected topic nodes"),
        ("日記・ジャーナル画面", "daily journal entry page with date header"),
        ("契約書・規約テキスト", "dense legal terms and policy text document"),
        ("議事録ドキュメント", "meeting minutes document with action items and dates"),
    ],
    "spreadsheet_data": [
        ("表計算スプレッドシート", "spreadsheet grid with rows columns and numeric cells"),
        ("折れ線グラフ表示", "line chart plotting time series data with axes"),
        ("棒グラフ比較表示", "bar chart comparing categories with colored bars"),
        ("円グラフ・割合表示", "pie chart showing percentage breakdown"),
        ("散布図データ分析", "scatter plot with data points and trend line"),
        ("ヒートマップ行列", "colored heatmap matrix chart with color bar legend"),
        ("数式バーと関数", "spreadsheet formula bar with sum average expression"),
        ("ピボットテーブル集計", "pivot table summary report in spreadsheet"),
        ("CSVデータテーブル", "tabular csv data grid with column headers"),
        ("Jupyterノートブック", "jupyter notebook with python code cells and plot output"),
        ("データベースクエリ画面", "sql database client showing query editor and result grid"),
        ("財務・家計簿シート", "budget expense spreadsheet with currency numbers"),
        ("進捗管理ガントチャート", "project timeline gantt chart with horizontal bars"),
        ("KPIダッシュボード", "analytics dashboard with big metric numbers and charts"),
        ("フィルター設定メニュー", "spreadsheet column sort and filter dropdown menu"),
        ("条件付き書式セル", "spreadsheet cells highlighted in red green yellow"),
        ("学習曲線グラフ", "machine learning training loss and accuracy curve plot"),
        ("混同行列グラフ", "confusion matrix evaluation grid chart"),
        ("ヒストグラム分布", "histogram frequency distribution bar plot"),
        ("エラーバー付きグラフ", "scientific plot with error bars and legend"),
        ("カレンダー予定表", "monthly weekly calendar grid with scheduled event blocks"),
        ("タスク管理カンバン", "kanban task board with todo doing done columns"),
        ("チェックボックス管理表", "tracking table with checked and unchecked boxes"),
        ("データフレーム出力", "pandas dataframe table printed in notebook"),
    ],
    "creative_art": [
        ("イラスト描画キャンバス", "digital painting canvas with illustration and color wheel"),
        ("ドット絵エディタ", "pixel art sprite editor with zoomed pixel grid"),
        ("レイヤーパネル", "image editor layers panel with visibility eye icons"),
        ("カラーパレット選択", "color picker wheel and rgb hex swatches panel"),
        ("ブラシツール設定", "digital brush size opacity settings toolbar"),
        ("写真レタッチ画面", "photo editing software with exposure and contrast sliders"),
        ("ベクター図形デザイン", "vector graphic design canvas with shapes and anchor points"),
        ("UIデザインツール", "ui ux design tool canvas with app screen mockups"),
        ("画像ビューア表示", "photo image viewer displaying full picture"),
        ("サムネイル画像一覧", "grid of image photo thumbnails in gallery folder"),
        ("動画編集タイムライン", "video editing software with multi track timeline and preview"),
        ("音声波形エディタ", "audio waveform editor showing sound tracks"),
        ("作曲DAWピアノロール", "music production daw piano roll midi notes grid"),
        ("フォント見本一覧", "typography font preview specimens list"),
        ("アイコン素材一覧", "grid of minimalist ui icons and symbols"),
        ("カラーヒストグラム", "image color histogram curves adjustment graph"),
        ("切り抜きトリミング枠", "crop selection rectangle overlay on an image"),
        ("アニメ絵コンテ画面", "storyboard frames drawing grid layout"),
        ("漫画コマ割り画面", "manga comic page panels layout in drawing app"),
        ("スクリーンショット編集", "annotated screenshot with arrows and highlight boxes"),
        ("図解フローチャート", "diagramming tool with boxes arrows and flowchart"),
        ("3Dテクスチャ画像", "flat 2d texture map image for 3d model"),
        ("ロゴデザイン作業", "minimalist graphic logo design on grid canvas"),
        ("スライド背景デザイン", "graphic poster layout design with bold typography"),
    ],
    "communication": [
        ("チャットメッセージ画面", "chat messaging app with conversation bubbles and input box"),
        ("Discordチャンネル画面", "discord dark theme chat server with channels and users"),
        ("Slackワークスペース", "slack team messaging workspace with threads"),
        ("メール作成ウィンドウ", "email compose window with to subject and message body"),
        ("メール一覧リスト", "email inbox list with sender names and timestamps"),
        ("ビデオ通話画面", "video conference call window with webcam grid and mute button"),
        ("音声通話コントロール", "voice call panel with microphone and speaker icons"),
        ("通知ポップアップ", "desktop toast notification popup in corner of screen"),
        ("スタンプ・絵文字ピッカー", "emoji and sticker picker popup grid"),
        ("メンション通知一覧", "mentions and unread notifications bell panel"),
        ("連絡先アドレス帳", "contacts directory list with profile avatars"),
        ("ファイル添付ダイアログ", "file upload attachment preview inside chat message"),
        ("スレッド返信パネル", "side thread reply panel in team chat application"),
        ("カレンダー招待詳細", "meeting invitation details card with accept decline buttons"),
        ("オンライン状態表示", "user list with green online and yellow away status dots"),
        ("画面共有コントロール", "screen sharing toolbar banner at top of display"),
        ("チャット検索バー", "message search results list in chat app"),
        ("未読バッジアイコン", "red unread notification badge counter on app icon"),
        ("ボイスチャンネル一覧", "voice chat rooms list with connected participant names"),
        ("ダイレクトメッセージ一覧", "direct messages sidebar list with user avatars"),
        ("メール添付ファイル", "email attachment download chips pdf and zip"),
        ("スケジュール調整画面", "poll or meeting time slot voting card"),
        ("プロフィールカード", "user profile popup card with bio and status"),
        ("リアクション絵文字行", "emoji reaction counters underneath chat message"),
    ],
    "os_system": [
        ("Windowsデスクトップ", "desktop wallpaper screen with shortcut icons"),
        ("タスクバーと時計", "windows bottom taskbar with app icons and system clock"),
        ("スタートメニュー", "windows start menu popup with pinned application icons"),
        ("ファイルエクスプローラ窓", "windows file explorer folder view with file list"),
        ("タスクマネージャ画面", "windows task manager cpu memory gpu performance graphs"),
        ("システム設定画面", "operating system settings window with toggle switches"),
        ("ファイル保存ダイアログ", "save file dialog box with folder tree and filename input"),
        ("ファイル選択ダイアログ", "open file chooser dialog window"),
        ("確認ダイアログボックス", "modal confirmation dialog with ok and cancel buttons"),
        ("エラー警告ダイアログ", "system error alert popup box with red cross icon"),
        ("右クリックメニュー", "context right click dropdown menu list"),
        ("音量・ネットワーク設定", "quick settings flyout for wifi volume and brightness"),
        ("コントロールパネル", "system control panel utilities icons window"),
        ("ストレージ容量表示", "disk drive storage space bar usage indicator"),
        ("コピー進捗ウィンドウ", "file copy transfer progress bar graph window"),
        ("ZIPアーカイブ画面", "compressed zip archive file list viewer"),
        ("アプリ一覧・アンインストール", "installed applications list in system settings"),
        ("ディスプレイ解像度設定", "multi monitor display arrangement settings screen"),
        ("セキュリティ警告画面", "security firewall or permission prompt dialog"),
        ("アップデート進行画面", "operating system software update progress bar"),
        ("電源・スリープメニュー", "power menu showing sleep shut down and restart"),
        ("クリップボード履歴", "clipboard history popup list of copied text"),
        ("仮想デスクトップ切替", "window switcher overview showing open app thumbnails"),
        ("システムトレイアイコン", "bottom right system tray hidden icons popup"),
    ],
    "ui_controls": [
        ("ツールバーとアイコン群", "horizontal application toolbar with small action icons"),
        ("メニューバー項目", "top menu bar with file edit view help items"),
        ("検索入力ボックス", "rounded search input text box with magnifying glass icon"),
        ("青い実行ボタン", "prominent blue primary action submit button"),
        ("赤い削除・停止ボタン", "red danger delete or stop action button"),
        ("緑の開始・保存ボタン", "green start play or save confirmation button"),
        ("トグルスイッチ設定", "on off toggle switch controls in settings list"),
        ("スライダー調整バー", "horizontal slider control with draggable thumb"),
        ("ドロップダウン選択欄", "dropdown select combobox with downward arrow"),
        ("ラジオボタン選択肢", "radio button option group list"),
        ("チェックボックス項目", "list of checkboxes with tick marks"),
        ("プログレスバー読み込み", "horizontal loading progress bar indicator"),
        ("読み込みスピナー", "circular loading spinner animation icon"),
        ("スクロールバー領域", "vertical scrollbar track along window edge"),
        ("タブ切り替えヘッダ", "tabbed navigation bar with active highlighted tab"),
        ("サイドバーナビゲーション", "vertical left navigation sidebar with icons and labels"),
        ("モーダルポップアップ窓", "centered modal dialog overlay on dimmed background"),
        ("ツールチップ説明枠", "small floating tooltip text box near cursor"),
        ("パンくずリスト表示", "breadcrumb navigation path with separator arrows"),
        ("ページネーション番号", "page number pagination bar next previous buttons"),
        ("アコーディオン展開枠", "collapsible accordion section headers"),
        ("ステータスバッジ表示", "small colored status pill badges active error warning"),
        ("閉じる・最大化ボタン", "window title bar minimize maximize close buttons"),
        ("ドラッグハンドル境界線", "resizable split pane divider line between panels"),
    ],
    "errors_alerts": [
        ("赤いエラーバナー", "red error alert banner message at top of screen"),
        ("黄色い警告バナー", "yellow caution warning banner with triangle icon"),
        ("スタックトレース強調", "highlighted exception line in red traceback"),
        ("クラッシュレポート画面", "application crash report dialog window"),
        ("接続エラー表示", "network disconnected offline error message"),
        ("タイムアウトエラー", "request timeout failed retry error message"),
        ("アクセス拒否エラー", "permission denied 403 forbidden error message"),
        ("メモリ不足警告", "out of memory resource exhausted warning"),
        ("コンパイル失敗表示", "red build failed x errors indicator"),
        ("テスト失敗リスト", "red failed test cases list with assertion diff"),
        ("構文エラーポップアップ", "syntax error hover explanation popup box"),
        ("未保存変更の警告", "unsaved changes confirmation prompt save dont save"),
        ("証明書・セキュリティ警告", "browser ssl certificate security warning page"),
        ("ディスク容量不足警告", "low disk space warning notification"),
        ("型エラー表示", "type mismatch static analysis error message"),
        ("依存関係エラー", "missing dependency package not found error"),
        ("ポート競合エラー", "address already in use port conflict error"),
        ("入力バリデーションエラー", "red form field validation error text under input"),
        ("読み込み失敗プレースホルダ", "broken image icon or failed to load placeholder"),
        ("APIレート制限エラー", "rate limit exceeded 429 error response"),
        ("Null参照エラー", "null pointer reference exception error line"),
        ("デッドロック・応答なし", "application not responding frozen grayed window"),
        ("Gitコンフリクト表示", "git merge conflict markers head incoming changes"),
        ("バージョン不整合警告", "version incompatibility deprecation warning message"),
    ],
    "media_entertainment": [
        ("動画プレイヤー再生中", "video player with play bar timestamp and volume control"),
        ("音楽プレイヤー画面", "music streaming player with album art and playlist"),
        ("ライブ配信とチャット欄", "livestream video player with scrolling live chat sidebar"),
        ("アニメ・映画の再生画面", "widescreen movie or anime scene playing in media player"),
        ("ゲームライブラリ画面", "pc game launcher library with cover art and play button"),
        ("ゲーム画面HUD表示", "video game screen with health bar minimap and hud"),
        ("ゲーム設定メニュー", "video game graphics and audio options menu"),
        ("電子コミック閲覧画面", "comic manga viewer page with speech bubbles"),
        ("配信サムネイル一覧", "grid of youtube video thumbnails with duration badges"),
        ("ポッドキャスト再生画面", "podcast audio player with episode list"),
        ("字幕付き動画画面", "video frame with subtitle captions at the bottom"),
        ("再生リスト一覧", "numbered playlist queue of songs or videos"),
        ("コメント欄表示", "user comments section underneath a video"),
        ("全画面動画コントローラ", "translucent video playback overlay controls"),
        ("画像スライドショー", "fullscreen photo slideshow viewer"),
        ("ラジオ・BGM再生画面", "ambient lofi music stream video screen"),
        ("小説投稿サイト閲覧", "web novel reading page with chapter navigation"),
        ("イラスト投稿サイト", "illustration gallery webpage with artwork grid"),
        ("ニュース動画クリップ", "news broadcast video player window"),
        ("スコア・ランキング画面", "game leaderboard high score screen"),
        ("チュートリアル動画画面", "coding tutorial screencast video playing"),
        ("音声ミキサー画面", "audio volume mixer sliders for multiple apps"),
        ("録画・配信ソフトOBS", "streaming recording software with scene preview and audio bars"),
        ("メディア変換ツール", "video audio encoder conversion queue window"),
    ],
    "ai_ml_research": [
        ("ニューラルネット図解", "neural network architecture block diagram with arrows"),
        ("損失関数の推移グラフ", "deep learning loss curve decreasing over epochs"),
        ("GPUメモリ監視グラフ", "gpu vram utilization chart and temperature readout"),
        ("テンソル形状ログ", "pytorch tensor shapes and float32 dtype output"),
        ("プロンプト評価表", "llm evaluation benchmark results comparison table"),
        ("画像認識バウンディングボックス", "computer vision object detection bounding boxes on image"),
        ("アテンション可視化マップ", "attention heatmap overlay highlighting salient regions"),
        ("埋め込み空間散布図", "t sne or umap 2d embedding cluster scatter plot"),
        ("モデル重みファイル一覧", "model checkpoint safetensors and pt files in folder"),
        ("ハイパーパラメータ設定", "machine learning hyperparameters yaml configuration"),
        ("論文の数式導出", "arxiv paper variational free energy mathematical equations"),
        ("実験結果比較テーブル", "ablation study metrics table in research paper"),
        ("ベンチマーク実行画面", "inference latency tokens per second benchmark terminal"),
        ("データセット統計表", "dataset class distribution and sample count summary"),
        ("混同行列とF1スコア", "precision recall f1 score classification report"),
        ("強化学習報酬グラフ", "reinforcement learning episode reward curve plot"),
        ("確率分布ヒストグラム", "bayesian posterior probability density curve plot"),
        ("ロボット制御シミュレータ", "3d robotics physics simulation viewport"),
        ("画像生成プレビュー", "ai generated image preview grid with prompt box"),
        ("モデルカタログ画面", "huggingface model hub webpage with model card"),
        ("トークナイザ出力表示", "tokenized text chunks highlighted in different colors"),
        ("知識グラフ可視化", "network graph of connected concept nodes and edges"),
        ("システムアーキテクチャ図", "software architecture diagram with layered modules"),
        ("実験ノート記録画面", "experiment tracking dashboard with run logs and charts"),
    ],
    "hardware_iot": [
        ("電子回路図エディタ", "electronic circuit schematic diagram with wires and resistors"),
        ("基板PCBレイアウト", "printed circuit board pcb layout with copper traces"),
        ("マイコンコード編集", "arduino esp32 c++ microcontroller code in ide"),
        ("シリアルモニタ出力", "serial monitor baud rate sensor values scrolling log"),
        ("3D CAD部品設計", "3d cad mechanical part modeling viewport with dimensions"),
        ("スライサー3Dプリント", "3d printer slicer preview with layer height and supports"),
        ("センサー波形プロッタ", "real time sensor signal waveform plotter graph"),
        ("ピン配置図表", "microcontroller gpio pinout reference diagram"),
        ("データシート仕様表", "electronic component pdf datasheet electrical specs table"),
        ("部品ショップ注文画面", "electronics components online store catalog page"),
        ("デバイスマネージャ", "windows device manager com ports hardware tree"),
        ("ハードウェア温度監視", "pc hardware monitor cpu gpu temperature fan speed"),
        ("ベンチマークスコア画面", "pc gpu cpu performance benchmark result window"),
        ("オシロスコープ波形", "digital oscilloscope voltage waveform trace display"),
        ("ネットワーク構成図", "network topology diagram with router switch and devices"),
        ("ファームウェア書き込み", "flashing firmware upload progress bar to microcontroller"),
        ("モーター制御設定", "servo stepper motor pid tuning parameters panel"),
        ("VRヘッドセット設定", "vr headset tracking and controller status window"),
        ("コントローラ入力テスト", "gamepad joystick axis and button input tester"),
        ("バッテリー電圧グラフ", "battery voltage discharge curve chart"),
        ("Bluetooth接続管理", "bluetooth paired devices list in system settings"),
        ("USBシリアル接続設定", "com port connection settings dialog"),
        ("論理アナライザ波形", "logic analyzer digital square wave timing diagram"),
        ("図面寸法ビュー", "technical mechanical blueprint drawing with measurements"),
    ],
    "workspace_context": [
        ("画面左上の領域", "top left corner area of application window"),
        ("画面中央上の領域", "top center header region of desktop screen"),
        ("画面右上の領域", "top right corner window controls and toolbar area"),
        ("画面左側のサイドバー", "left vertical sidebar panel of an application"),
        ("画面中央のメイン領域", "main central workspace content area"),
        ("画面右側のプロパティ欄", "right inspector or details sidebar panel"),
        ("画面下部の出力パネル", "bottom docked output console or status panel"),
        ("画面右下の通知領域", "bottom right corner notification and clock area"),
        ("空白の白い領域", "clean blank white empty background space"),
        ("暗いダークテーマ背景", "dark gray or black theme empty window background"),
        ("分割画面の左ペイン", "left half of a split screen multi window layout"),
        ("分割画面の右ペイン", "right half of a split screen multi window layout"),
        ("重なったウィンドウ", "overlapping floating desktop window on top of another"),
        ("小さなポップアップ窓", "small floating utility popup window"),
        ("テキストが密集した領域", "dense block of small readable text lines"),
        ("アイコンとボタンの帯", "compact strip of colorful toolbar icons"),
        ("グラフと数値のカード", "visual dashboard card with chart and metric"),
        ("リスト項目の縦並び", "vertical scrollable list of selectable items"),
        ("グリッド状のカード一覧", "multi column grid layout of content cards"),
        ("フォーム入力欄の並び", "vertical form with labeled text input fields"),
        ("画像プレビュー領域", "large visual image or viewport preview area"),
        ("ダイアログのボタン行", "bottom row of dialog action buttons"),
        ("見出しとタイトル領域", "large bold page title and section header"),
        ("進捗とステータス領域", "status indicator bar with progress and badges"),
    ],
    "desktop_activity": [
        ("集中してコード執筆中", "active coding session with cursor in source code"),
        ("エラー原因を調査中", "debugging code alongside terminal error traceback"),
        ("技術資料を閲覧中", "reading technical documentation and code examples"),
        ("文章を執筆・推敲中", "writing and editing long form japanese prose"),
        ("データを集計・分析中", "analyzing numbers and charts in spreadsheet"),
        ("3Dシーンを構築中", "arranging 3d objects and inspector values in editor"),
        ("画像や素材を制作中", "drawing or editing graphics on digital canvas"),
        ("メッセージを確認中", "reading and replying to messages in chat app"),
        ("ファイルを整理中", "organizing folders and files in file explorer"),
        ("Webで調べもの中", "browsing search results and web articles"),
        ("設定を変更・調整中", "adjusting options in application settings panel"),
        ("ビルドとテスト待ち", "waiting for build or test suite to finish in console"),
        ("動画や音楽を視聴中", "watching video or listening to music player"),
        ("AIと対話・相談中", "chatting with an ai assistant in browser"),
        ("Gitの変更を確認中", "reviewing git diff and commit history"),
        ("論文やPDFを精読中", "reading academic pdf paper with figures"),
        ("予定とタスクを確認中", "checking calendar schedule and task list"),
        ("回路や部品を設計中", "working on electronics schematic or cad model"),
        ("ゲームをプレイ・検証中", "playing or testing a 3d game window"),
        ("システム状態を監視中", "monitoring cpu gpu memory usage graphs"),
        ("離席・アイドル画面", "static idle desktop screen with no active changes"),
        ("ウィンドウを切替中", "switching between multiple open desktop windows"),
        ("エラー解消後の確認", "verifying green passing tests after bug fix"),
        ("作業の区切り・休憩前", "finished document or summary screen before break"),
    ],
}


def build_anchor_specs() -> list[dict[str, str]]:
    """Return the deterministic list of 384 semantic anchor definitions."""
    specs: list[dict[str, str]] = []
    idx = 0
    for cat, items in _CATEGORY_ANCHORS.items():
        for label_ja, prompt_en in items:
            specs.append({
                "id": f"a{idx:03d}",
                "label_ja": label_ja,
                "prompt_en": prompt_en,
                "category": cat,
            })
            idx += 1
    return specs


def _anchor_hash(specs: list[dict[str, str]], vision_model_name: str) -> str:
    h = hashlib.sha256()
    h.update(f"v{ATLAS_VERSION}|{vision_model_name}|{len(specs)}".encode("utf-8"))
    for s in specs:
        h.update(f"|{s['id']}:{s['label_ja']}:{s['prompt_en']}:{s['category']}".encode("utf-8"))
    return h.hexdigest()[:16]


class ResidualProjector(nn.Module):
    """Semi-Orthogonal Procrustes W_orth (in_dim -> out_dim) + Rank-r Residual MLP in strict IEEE FP32."""

    def __init__(self, in_dim: int = 512, out_dim: int = 768, rank: int = 64) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.rank = int(rank)
        self.register_buffer("w_orth", torch.zeros((self.in_dim, self.out_dim), dtype=torch.float32))
        self.fc1 = nn.Linear(self.in_dim, self.rank, bias=True, dtype=torch.float32)
        self.fc2 = nn.Linear(self.rank, self.out_dim, bias=True, dtype=torch.float32)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.005)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        x = t.to(dtype=torch.float32)
        base = x @ self.w_orth
        delta = self.fc2(F.gelu(self.fc1(x)))
        return F.normalize(base + delta, p=2, dim=-1, eps=1e-8)

    def delta_norm_sq(self, t: torch.Tensor) -> torch.Tensor:
        x = t.to(dtype=torch.float32)
        delta = self.fc2(F.gelu(self.fc1(x)))
        return (delta.pow(2).sum(dim=-1)).mean()


@torch.no_grad()
def _encode_siglip_text_cpu(prompts: list[str], model_name: str, batch_size: int = 64) -> torch.Tensor:
    """Temporarily load SiglipTextModel on CPU, encode prompts in strict FP32, and immediately free."""
    from transformers import AutoTokenizer, SiglipTextModel

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    text_model = SiglipTextModel.from_pretrained(model_name, local_files_only=True, dtype=torch.float32)
    text_model = text_model.to(device="cpu", dtype=torch.float32)
    text_model.eval()
    vecs: list[torch.Tensor] = []
    try:
        for i in range(0, len(prompts), batch_size):
            batch = [p.lower() for p in prompts[i : i + batch_size]]
            enc = tokenizer(batch, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            out = text_model(input_ids=enc["input_ids"])
            v = F.normalize(out.pooler_output.detach().to(device="cpu", dtype=torch.float32), p=2, dim=-1, eps=1e-8)
            vecs.append(v)
        return torch.cat(vecs, dim=0)
    finally:
        del text_model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _compute_recall_at_k(pred: torch.Tensor, target: torch.Tensor, k: int = 5) -> float:
    with torch.no_grad():
        sim = pred.to(torch.float32) @ target.to(torch.float32).T
        topk = sim.topk(min(k, sim.size(1)), dim=1).indices
        gt = torch.arange(sim.size(0), device=sim.device).unsqueeze(1)
        hits = (topk == gt).any(dim=1).float().mean().item()
        return float(hits)


def _fit_procrustes_residual(
    t_anchor: torch.Tensor,
    v_anchor: torch.Tensor,
    rank: int = 64,
    steps: int = 240,
    lr: float = 3e-3,
    tau: float = 0.07,
    lambda_delta: float = 0.05,
    seed: int = 42,
) -> tuple[ResidualProjector, float, float]:
    """Fit Orthogonal Procrustes W_orth + Rank-r Residual MLP in strict FP32 on CPU."""
    t_cpu = F.normalize(t_anchor.detach().to(device="cpu", dtype=torch.float32), p=2, dim=-1, eps=1e-8)
    v_cpu = F.normalize(v_anchor.detach().to(device="cpu", dtype=torch.float32), p=2, dim=-1, eps=1e-8)

    # 1. Exact Orthogonal Procrustes: minimize ||T W - V||_F s.t. W^T W = I
    u, _, vh = torch.linalg.svd(t_cpu.T @ v_cpu, full_matrices=False)
    w_orth = (u @ vh).to(dtype=torch.float32)

    torch.manual_seed(seed)
    proj = ResidualProjector(in_dim=int(t_cpu.size(1)), out_dim=int(v_cpu.size(1)), rank=int(rank))
    proj.w_orth.copy_(w_orth)

    # Measure pure Procrustes baseline
    with torch.no_grad():
        base_r5 = _compute_recall_at_k(F.normalize(t_cpu @ w_orth, p=2, dim=-1, eps=1e-8), v_cpu, k=5)

    # 2. Rank-r Residual refinement with symmetric InfoNCE + cosine + residual norm regularization
    opt = torch.optim.AdamW(proj.parameters(), lr=lr, weight_decay=1e-3)
    labels = torch.arange(t_cpu.size(0), dtype=torch.long)
    proj.train()
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        pred = proj(t_cpu)
        logits = (pred @ v_cpu.T) / float(tau)
        loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        loss_cos = (1.0 - (pred * v_cpu).sum(dim=-1)).mean()
        loss_reg = proj.delta_norm_sq(t_cpu)
        loss = loss_nce + 0.5 * loss_cos + float(lambda_delta) * loss_reg
        loss.backward()
        opt.step()

    proj.eval()
    with torch.no_grad():
        final_r5 = _compute_recall_at_k(proj(t_cpu), v_cpu, k=5)
    return proj, base_r5, final_r5


def evaluate_heldout_recall(
    t_anchor: torch.Tensor,
    v_anchor: torch.Tensor,
    rank: int = 64,
    ridge_lambda: float = 0.01,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[float, float]:
    """Evaluate 80/20 held-out Recall@5 (Procrustes vs Procrustes+Residual) to check overfitting."""
    t_cpu = F.normalize(t_anchor.detach().to(device="cpu", dtype=torch.float32), p=2, dim=-1, eps=1e-8)
    v_cpu = F.normalize(v_anchor.detach().to(device="cpu", dtype=torch.float32), p=2, dim=-1, eps=1e-8)
    n = int(t_cpu.size(0))
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen)
    n_train = max(1, min(n - 1, int(round(n * float(train_ratio)))))
    tr_idx, te_idx = perm[:n_train], perm[n_train:]
    proj, _, _ = _fit_procrustes_residual(
        t_cpu[tr_idx], v_cpu[tr_idx], rank=rank, lambda_delta=float(ridge_lambda), seed=seed
    )
    with torch.no_grad():
        t_te, v_te = t_cpu[te_idx], v_cpu[te_idx]
        base_r5 = _compute_recall_at_k(F.normalize(t_te @ proj.w_orth, p=2, dim=-1, eps=1e-8), v_te, k=5)
        res_r5 = _compute_recall_at_k(proj(t_te), v_te, k=5)
    return float(base_r5), float(res_r5)


class SemanticAtlas:
    """Offline SigLIP 2 <-> ruri-v3 Semantic Atlas in strict IEEE FP32 (0 MB GPU text tower)."""

    def __init__(
        self,
        specs: list[dict[str, str]],
        v_anchor: torch.Tensor | None,
        projector: ResidualProjector | None,
        vision_model_name: str,
        anchor_hash: str,
        active: bool = True,
        recall_at_5: float = 0.0,
        procrustes_recall_at_5: float = 0.0,
        built_from_cache: bool = False,
        device: str = "cpu",
    ) -> None:
        self.specs = specs
        self.labels_ja = [s["label_ja"] for s in specs]
        self.categories = [s["category"] for s in specs]
        self.vision_model_name = vision_model_name
        self.anchor_hash = anchor_hash
        self.active = bool(active and v_anchor is not None and projector is not None)
        self.recall_at_5 = float(recall_at_5)
        self.procrustes_recall_at_5 = float(procrustes_recall_at_5)
        self.built_from_cache = bool(built_from_cache)
        self.device = torch.device(device)
        if self.active and v_anchor is not None and projector is not None:
            self.v_anchor = F.normalize(
                v_anchor.detach().to(device=self.device, dtype=torch.float32), p=2, dim=-1, eps=1e-8
            )
            self.projector = projector.to(device=self.device, dtype=torch.float32).eval()
        else:
            self.v_anchor = None
            self.projector = None

    @property
    def num_anchors(self) -> int:
        return len(self.specs)

    def to_payload(self) -> dict[str, Any]:
        if not self.active or self.v_anchor is None or self.projector is None:
            raise RuntimeError("Cannot serialize an inactive SemanticAtlas")
        return {
            "atlas_version": ATLAS_VERSION,
            "vision_model_name": self.vision_model_name,
            "anchor_hash": self.anchor_hash,
            "num_anchors": len(self.specs),
            "rank": self.projector.rank,
            "in_dim": self.projector.in_dim,
            "out_dim": self.projector.out_dim,
            "recall_at_5": self.recall_at_5,
            "procrustes_recall_at_5": self.procrustes_recall_at_5,
            "v_anchor": self.v_anchor.detach().to(device="cpu", dtype=torch.float32),
            "w_orth": self.projector.w_orth.detach().to(device="cpu", dtype=torch.float32),
            "fc1_weight": self.projector.fc1.weight.detach().to(device="cpu", dtype=torch.float32),
            "fc1_bias": self.projector.fc1.bias.detach().to(device="cpu", dtype=torch.float32),
            "fc2_weight": self.projector.fc2.weight.detach().to(device="cpu", dtype=torch.float32),
            "fc2_bias": self.projector.fc2.bias.detach().to(device="cpu", dtype=torch.float32),
        }

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        torch.save(self.to_payload(), tmp)
        os.replace(tmp, target)
        return target

    @classmethod
    def from_cache(
        cls,
        path: Path | str,
        vision_model_name: str = "google/siglip2-base-patch16-224",
        device: str = "cpu",
    ) -> "SemanticAtlas | None":
        p = Path(path)
        if not p.exists():
            return None
        specs = build_anchor_specs()
        expected_hash = _anchor_hash(specs, vision_model_name)
        try:
            data = torch.load(p, map_location="cpu", weights_only=True)
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        if (
            int(data.get("atlas_version", -1)) != ATLAS_VERSION
            or str(data.get("anchor_hash", "")) != expected_hash
            or int(data.get("num_anchors", -1)) != len(specs)
        ):
            return None
        in_dim = int(data.get("in_dim", data["w_orth"].shape[0]))
        out_dim = int(data.get("out_dim", data["w_orth"].shape[1]))
        rank = int(data.get("rank", 64))
        proj = ResidualProjector(in_dim=in_dim, out_dim=out_dim, rank=rank)
        with torch.no_grad():
            proj.w_orth.copy_(data["w_orth"].to(torch.float32))
            proj.fc1.weight.copy_(data["fc1_weight"].to(torch.float32))
            proj.fc1.bias.copy_(data["fc1_bias"].to(torch.float32))
            proj.fc2.weight.copy_(data["fc2_weight"].to(torch.float32))
            proj.fc2.bias.copy_(data["fc2_bias"].to(torch.float32))
        return cls(
            specs=specs,
            v_anchor=data["v_anchor"].to(torch.float32),
            projector=proj,
            vision_model_name=vision_model_name,
            anchor_hash=expected_hash,
            active=True,
            recall_at_5=float(data.get("recall_at_5", 0.0)),
            procrustes_recall_at_5=float(data.get("procrustes_recall_at_5", 0.0)),
            built_from_cache=True,
            device=device,
        )

    @classmethod
    def load_or_build(
        cls,
        cache_path: Path | str | None,
        text_encoder: Any,
        vision_model_name: str = "google/siglip2-base-patch16-224",
        rank: int = 64,
        ridge_lambda: float = 0.01,
        allow_disk_write: bool = True,
        device: str = "cpu",
    ) -> "SemanticAtlas":
        if cache_path is not None:
            cached = cls.from_cache(cache_path, vision_model_name=vision_model_name, device=device)
            if cached is not None:
                return cached

        specs = build_anchor_specs()
        expected_hash = _anchor_hash(specs, vision_model_name)
        try:
            v_anchor = _encode_siglip_text_cpu([s["prompt_en"] for s in specs], vision_model_name)
            with torch.no_grad():
                t_vecs = [
                    text_encoder.encode(f"{s['label_ja']} ({s['prompt_en']})", "semantic")
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                    .view(-1)
                    for s in specs
                ]
            t_anchor = F.normalize(torch.stack(t_vecs, dim=0), p=2, dim=-1, eps=1e-8)
            proj, base_r5, final_r5 = _fit_procrustes_residual(
                t_anchor, v_anchor, rank=rank, lambda_delta=float(ridge_lambda)
            )
            atlas = cls(
                specs=specs,
                v_anchor=v_anchor,
                projector=proj,
                vision_model_name=vision_model_name,
                anchor_hash=expected_hash,
                active=True,
                recall_at_5=final_r5,
                procrustes_recall_at_5=base_r5,
                built_from_cache=False,
                device=device,
            )
            if allow_disk_write and cache_path is not None:
                atlas.save(cache_path)
            return atlas
        except Exception:
            return cls(
                specs=specs,
                v_anchor=None,
                projector=None,
                vision_model_name=vision_model_name,
                anchor_hash=expected_hash,
                active=False,
                recall_at_5=0.0,
                procrustes_recall_at_5=0.0,
                built_from_cache=False,
                device=device,
            )

    @torch.no_grad()
    def project_text(self, t_vec: torch.Tensor) -> torch.Tensor:
        """Project a ruri-v3 768-D vector (or batch) onto the SigLIP 2 768-D unit sphere in FP32."""
        if not self.active or self.projector is None:
            return F.normalize(t_vec.detach().to(device=self.device, dtype=torch.float32), p=2, dim=-1, eps=1e-8)
        x = F.normalize(t_vec.detach().to(device=self.device, dtype=torch.float32), p=2, dim=-1, eps=1e-8)
        return self.projector(x)

    @torch.no_grad()
    def encode_query(self, text: str, text_encoder: Any) -> torch.Tensor:
        """Encode Japanese/English text with ruri-v3 and project to SigLIP 2 space (768-D FP32 unit)."""
        t = text_encoder.encode(text, "semantic").detach().to(device=self.device, dtype=torch.float32).view(-1)
        return self.project_text(t)

    @torch.no_grad()
    def match_anchors(self, patch_vecs: torch.Tensor, top_k: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (indices, similarities) of top-k anchors for patch_vecs of shape (N, 768) or (768,)."""
        single = patch_vecs.ndim == 1
        p = patch_vecs.unsqueeze(0) if single else patch_vecs
        p = F.normalize(p.detach().to(device=self.device, dtype=torch.float32), p=2, dim=-1, eps=1e-8)
        if not self.active or self.v_anchor is None:
            idx = torch.zeros((p.size(0), top_k), dtype=torch.long, device=self.device)
            sim = torch.zeros((p.size(0), top_k), dtype=torch.float32, device=self.device)
            return (idx[0], sim[0]) if single else (idx, sim)
        scores = p @ self.v_anchor.T
        vals, idx = scores.topk(min(top_k, self.v_anchor.size(0)), dim=-1)
        return (idx[0], vals[0]) if single else (idx, vals)

    @torch.no_grad()
    def patch_label(self, patch_vec: torch.Tensor) -> tuple[str, str, float]:
        """Return (label_ja, category, similarity) for the closest semantic anchor to patch_vec."""
        if not self.active or self.v_anchor is None:
            return ("画面領域", "unknown", 0.0)
        idx, val = self.match_anchors(patch_vec, top_k=1)
        i = int(idx[0].item())
        return (self.labels_ja[i], self.categories[i], float(val[0].item()))
