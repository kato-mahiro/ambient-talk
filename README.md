# ambient-talk — 常時稼働アンビエント音声対話エージェント

PC の前で普通に話すだけで、呼びかけ・質問・会話の続きにだけ声で応答し、人間同士の会話や独り言・テレビの音は静かに聞き流す常駐音声対話システムです。  
調査・ファイル編集・コマンド実行などの重い作業は裏のコーディングエージェントへ委譲し、危険な操作だけ声またはキーボードで承認を取ります。

> **設計方針**: `ambient-talk` 本体は「音声 I/O（STT / TTS / AEC / バージイン）」「常時対話の制御」「任意エージェントと対象プロジェクトの安全な接続」に専念します。特定のエージェント製品や個人設定に依存せず、どのプロジェクトフォルダでも使えます。

---

## モード一覧（4 つの切り替え軸）

`ambient-talk` の挙動は次の 4 つの軸で決まります。

| 軸 | モード / オプション | 内容 |
|---|---|---|
| **1. 稼働状態**（実行中） | **ACTIVE** ↔ **SLEEP**（`Ctrl+M` / 無音タイムアウト） | **ACTIVE**: 常時 STT で聞き取り・自律応答。<br>**SLEEP**: STT を止めて API コスト 0 にし、呼びかけ語か `Ctrl+M` で復帰（裏タスクは継続）。 |
| **2. 画面 UI** | **デバッグ TUI**（既定） / **表情画面**（`--face`） / **スマホ接続**（`--phone`） | 既定はログ・裏タスク・顔スコア・承認待ち・テキスト入力欄を表示する監視/開発画面。<br>`--face` は大きな目のアニメーション＋チャット履歴＋カメラ顔認識（注視・口動き・安定度）を表示する会話向け画面。<br>`--phone` は Tailscale HTTPS の QR コードを表示し、スマホのマイク・スピーカー・ブラウザ Face UI から対話。 |
| **3. 使うエージェント** | `--agent` / `--main-agent` / `--sub-agent` | `claude`（Claude Code CLI）、`opencode`、`acp`、ユーザー定義名（`agents.toml`）、または `"agy acp"` 等の ACP コマンド直接指定。メインと裏で別エージェントを混在可能。 |
| **4. センサー入力** | **フル**（マイク＋カメラ） / `--no-camera` / `--no-mic` | カメラなし（音声のみ）や、マイクなし（TUI のテキスト入力のみで開発・テスト）にも対応。AEC は macOS=CoreAudio VPIO、Linux=PipeWire を自動利用。 |

---

## よくある起動パターン

```bash
# 1) 現在のフォルダで起動（既定のデバッグ TUI）
uv run ambient-talk run

# 2) 会話向けの表情画面で起動
uv run ambient-talk run --face

# 2b) スマホから対話（Tailscale HTTPS + QRコード + WebRTC スピーカーフォン）
uv run ambient-talk run --phone
uv run ambient-talk run --phone --phone-port 8443

# 3) 別のプロジェクトフォルダを対象にして起動（対象リポジトリを汚さない）
uv run ambient-talk run -C ~/Projects/my-app

# 4) 好きな ACP 対応エージェントで起動（例: agy / opencode / gemini）
uv run ambient-talk run --agent "agy acp" --trust-agent
uv run ambient-talk run --agent opencode
uv run ambient-talk run --agent "gemini --acp" --trust-agent

# 5) メイン窓口と裏エージェントを別々に組み合わせる
uv run ambient-talk run --main-agent "agy acp" --sub-agent claude --trust-agent
uv run ambient-talk run --main-agent claude --model sonnet --sub-agent opencode

# 6) カメラなし / マイクなし（テキスト入力だけで動作確認）
uv run ambient-talk run --no-camera
uv run ambient-talk run --no-camera --no-mic
```

### 任意のエージェントを短い名前で登録する（`~/.ambient-talk/agents.toml`）

毎回コマンド全体や `--trust-agent` を打つ代わりに、`~/.ambient-talk/agents.toml` に好きなエージェントを定義できます（特定エージェント名をコードへ固定しない設計です）。

```toml
[agents.agy]
command = "agy acp"
trust_unverified = true
# model = "..."  # 必要なら既定モデルを指定

[agents.gemini]
command = "gemini --acp"
trust_unverified = true

[agents.opencode]
command = "opencode acp"
```

登録すると以降は短い名前で起動できます：

```bash
uv run ambient-talk run --agent agy
uv run ambient-talk run --main-agent agy --sub-agent gemini
```

> **セキュリティ**: 未検証 ACP エージェントの起動許可（`trust_unverified = true`）はユーザー自身の `~/.ambient-talk/agents.toml`、CLI の `--trust-agent`、または `.env` の `ACP_TRUST_UNVERIFIED_AGENT=true` からのみ有効です。クローンしたリポジトリ内の `.ambient-talk/agents.toml` からは許可されません。また実行中も未承認の危険ツールが動こうとした場合はホスト側ガードが即座に中断します。  
> ※現在サポートしているプロトコルは **Claude CLI（`stream-json`）** と **標準 ACP（Agent Client Protocol）** です。ACP 非対応 CLI（例: `pi --mode rpc`）は外部 ACP ブリッジまたは将来の個別アダプタで対応予定です。

---

## 設定ファイルとフォルダの役割

設定は **「喋り方」「プロジェクト作業方針」「エージェント定義」「環境変数」「セッション状態」** に分離されています。

| ファイル / 場所 | 役割 | 優先順位・備考 |
|---|---|---|
| `src/ambient_talk/prompts/*.md` | **アプリ同梱のシステムプロンプト** | `<speak>` / `<silent/>` 規約・裏エージェント共通ルール（配布・更新で自動追従） |
| `~/.ambient-talk/response.md` | **応答方針（喋り方・表記・反応スタイル）** | 全プロジェクト共通・初回自動生成。ひらがな出力や口調・長さはここに書く |
| `<project>/.ambient-talk/project.md` | **プロジェクト作業方針**（コード規約・進め方） | メイン・裏エージェント共通で適用（任意） |
| `<project>/.ambient-talk/config.toml` | **プロジェクト別の既定エージェント・安全設定** | `CLI 引数 > config.toml > .env > 既定値` |
| `<project>/AGENTS.md` | **エージェント共通の開発ガイド** | どのコーディングエージェントからも参照可能 |
| `~/.ambient-talk/agents.toml` | **ユーザー定義エージェントプリセット** | 任意の ACP エージェントを短縮名で登録 |
| `~/.ambient-talk/projects/<slug>_<hash>/` | **セッション ID 等の永続状態** | 対象リポジトリ内にゴミを作らないための外部保存先 |
| `.env` | **API キー・DB 接続・名前・音声/閾値設定** | 機密情報を含むため絶対にコミットしない |

---

## アーキテクチャ

```mermaid
flowchart LR
    Mic[マイク] --> AEC[AEC<br/>macOS VPIO / Linux PipeWire]
    AEC --> STT[Soniox STT<br/>raw + kana + 話者]
    Cam[カメラ] --> Face[顔ID / 視線 / 口]
    AEC --> ASD[LR-ASD<br/>音声と口の同期]
    Face --> ASD
    STT --> Orch[Orchestrator<br/>ACTIVE / SLEEP]
    ASD --> Orch
    Face --> Orch
    Orch <--> Main[メイン窓口セッション<br/>Claude / ACP]
    Main -->|dispatch_task / resume| Sub[裏サブエージェント<br/>Claude / ACP]
    Sub -->|危険な操作| Perm[承認フロー<br/>声 / Ctrl+Y・N]
    Perm --> Orch
    Main --> TTS[TTS<br/>Gateway / Supertonic / Kokoro / VOICEVOX]
    TTS --> Spk[スピーカー]
    Spk -.回り込み.-> AEC
    Orch --> DB[(MySQL 8<br/>発話ログ)]
    Sub -.db-search.-> DB
    Orch --> UI[Textual TUI / --face 表情画面]
    Phone[スマホブラウザ --phone<br/>Tailscale HTTPS + WebRTC] <-->|双方向音声 + Face UI| Orch
```

| 役割 | 使うもの |
|---|---|
| 音声認識 (STT) | [Soniox](https://soniox.com) リアルタイム（話者分離付き）＋ SudachiPy のひらがな読み |
| 視覚認識（ローカル） | MediaPipe FaceLandmarker による顔向き・注視率・口動き・距離感・認識安定度（複数フレーム平滑化 `VisualScene`）、PC では顔 ID / LR-ASD ONNX にも対応（LLM への補助参照情報として利用） |
| 頭脳・裏エージェント | Claude Code CLI（`claude`）および任意の ACP 対応エージェント（`agy acp` / `opencode acp` / `gemini --acp` 等） |
| 音声合成 (TTS) | Vercel AI Gateway（ElevenLabs Flash v2.5）またはローカル Supertonic / Kokoro / VOICEVOX |
| エコー対策 | macOS: CoreAudio `VoiceProcessingIO`（自動有効） / Linux: PipeWire WebRTC AEC / スマホ: WebRTC ハードウェア AEC ＋ アプリ側 `EchoGuard` |
| スマホ接続（`--phone`） | Tailscale Serve（自動 HTTPS）＋ WebRTC（`aiortc`）双方向音声 ＋ モバイル Face Web UI（QR 接続・ワンタイムトークン認証） |
| ログ・診断 | MySQL 8（ngram 全文検索）＋ ローテーション付き構造化ターンログ（`logs/turns.jsonl`） |

---

## スマホから対話する（`--phone`）

PC のマイク・スピーカーを使わず、**Android / iPhone のスピーカーフォンとブラウザ画面**から `ambient-talk` と対話できます（外出先からも接続可能）。

### 前提
- PC とスマホの両方が同じ [Tailscale](https://tailscale.com) ネットワーク（tailnet）に接続されていること
- Tailscale 管理画面（DNS 設定）で **MagicDNS** と **HTTPS Certificates** が有効になっていること

### 使い方
```bash
# 専用 HTTPS ポート（既定: 8443 から空きポート自動選択）で起動し、QR コードを表示
uv run ambient-talk run --phone

# ポートを明示する場合
uv run ambient-talk run --phone --phone-port 8443
```

1. PC ターミナルにワンタイムトークン付き URL の **QR コード** が表示されます（既存の `tailscale serve` ポートは避けて一時公開し、`Ctrl+C` 終了時に自動解除されます）。
2. スマホで QR を読み取り、画面の **「通話をつなぐ（スピーカーフォン）」** をタップすると双方向音声が開始します。
3. スマホ画面では PC の `--face` と同じドット絵の表情・ライブ文字起こし・会話ログを見ながら、**声での会話／承認**に加え、**許可・拒否ボタンのタップ・テキスト送信・マイクミュート・カメラ ON/OFF・音声停止（割り込み）・SLEEP 切替** が行えます。
4. **ローカル視覚認識（カメラ ON 時のみ・既定 OFF）**: スマホブラウザ内で軽量な MediaPipe FaceLandmarker のみをローカル実行し、**生映像は一切送らず軽量な顔・視線・口動きの参照 JSON だけ**を母艦 LLM へ送信します（モデル・WASM は母艦から同一オリジン配信＋ブラウザキャッシュ）。
5. 通話中は Screen Wake Lock で画面スリープを防ぎ、回線瞬断時は自動再接続します。同時接続は 1 台までに制限され、トークン不一致のアクセスはすべて拒否されます。

---

## インストールと初期セットアップ

### 必要な環境
- **OS**: macOS（Apple Silicon / Intel）または Linux（PipeWire + WirePlumber）
- **Python**: 3.12（`>=3.12,<3.13`）と [uv](https://docs.astral.sh/uv/)
- **エージェント CLI**: 利用したいものいずれか 1 つ以上（`claude` / `agy` / `opencode` / `gemini` 等、ログイン済み）
- **API キー**: Soniox（音声認識）、Vercel AI Gateway（クラウド TTS・返答待ち相槌判定用。ローカル TTS のみなら任意）
- **任意**: Docker + Docker Compose（MySQL 8 発話ログ保存用）、Web カメラ（`--no-camera` で省略可）、Tailscale（`--phone` でスマホ接続する場合）

### セットアップ手順

```bash
git clone <このリポジトリの URL> ambient-talk
cd ambient-talk

# 1) 依存関係インストール
uv sync

# 2) 設定ファイル作成（API キー・エージェント名・呼びかけ語などを記入）
cp .env.example .env
$EDITOR .env

# 3) MySQL を起動（発話ログを使う場合）
docker compose up -d mysql

# 4) 環境・疎通チェック
uv run ambient-talk check --skip-claude
# ACP エージェントを指定して確認する場合の例:
uv run ambient-talk check --skip-claude --agent "agy acp" --trust-agent
```

ONNX / MediaPipe モデルは初回起動時に `models/` へ自動ダウンロードされます。  
カメラを使う場合は、最初にオーナーの顔を登録しておくとバージイン（割り込み停止）と誤反応防止の精度が上がります：

```bash
uv run ambient-talk cam-test --enroll-owner         # 本人の顔を face_owner として登録
uv run ambient-talk cam-test --list                 # 登録済み ID 一覧
uv run ambient-talk cam-test --pin face_001 "名前"  # 同席者を名前付きで固定
```

---

## エコー対策（OS 別）

### macOS
標準の CoreAudio **`VoiceProcessingIO`** を使った全二重ハードウェア補助 AEC が**自動で有効**になります（仮想オーディオドライバやイヤホン不要、人間の割り込み発話もそのまま通ります）。起動ログおよび `ambient-talk check` で `AEC: macOS CoreAudio VoiceProcessingIO` と表示されていれば有効です。無効化したい場合は `.env` で `MACOS_AEC_ENABLED=false` を設定します。

### Linux（PipeWire）
WebRTC AEC を通した仮想マイク `ambient_aec_source` を作成すると、`ambient-talk` が起動時に自動で `PULSE_SOURCE=ambient_aec_source` を選択します（macOS では無視されます）。

```bash
mkdir -p ~/.config/pipewire/pipewire.conf.d
cat > ~/.config/pipewire/pipewire.conf.d/60-ambient-echo-cancel.conf <<'EOF'
context.modules = [
    {
        name = libpipewire-module-echo-cancel
        args = {
            monitor.mode = true
            library.name = "aec/libspa-aec-webrtc"
            node.latency = 1024/48000
            aec.args = {
                webrtc.gain_control = true
                webrtc.high_pass_filter = true
            }
            capture.props = {
                node.name = "ambient_aec_capture"
                node.passive = true
            }
            source.props = {
                node.name = "ambient_aec_source"
                node.description = "Ambient Echo-Cancelled Mic"
                media.class = "Audio/Source"
            }
        }
    }
]
EOF
systemctl --user restart pipewire pipewire-pulse wireplumber
pactl list short sources | grep ambient_aec_source
```

---

## TUI 操作キーと CLI コマンド

### TUI キー操作
| キー | 動作 |
|---|---|
| `Ctrl+M` | ACTIVE / SLEEP モード切替 |
| `Ctrl+S` | TTS 再生を即停止（バージイン） |
| `Ctrl+Y` / `Ctrl+N` | 承認待ちの操作・裏タスクを 許可 / 拒否 |
| `Ctrl+←` / `Ctrl+→` | ASD 口動き閾値を調整（±0.20） |
| `Ctrl+Q` | 終了 |

### サブコマンド一覧
| コマンド | 用途 |
|---|---|
| `ambient-talk run` | 本体起動（`--face`, `--phone`, `--phone-port`, `--agent`, `--main-agent`, `--sub-agent`, `--model`, `--sub-model`, `--trust-agent`, `-C/--dir`, `--no-camera`, `--no-mic`, `--session`, `--new-session`, `--device`, `--camera`, `--workspace`） |
| `ambient-talk check` | 環境・API・AEC・エージェント実行ファイル・ACP 起動設定の一括チェック（`--skip-claude` 対応） |
| `ambient-talk diag-turns` | 直近ターンの遅延・エコー・バージイン・エラー診断（`--last 10`, `--errors`, `--type turn\|barge_in\|tts_synth`, `--outcome ...`, `--json`, `--fixture`） |
| `ambient-talk db-recent` / `db-search` | MySQL 発話ログの直近取得（`--minutes 10`）および ngram 全文検索 |
| `ambient-talk stt-test` | マイク→Soniox 文字起こし単体テスト（`--list-devices` でマイク番号確認） |
| `ambient-talk tts-test` | TTS 音声合成テスト・声比較（`--backend gateway\|supertonic\|kokoro`, `--compare`, `--no-play`） |
| `ambient-talk cam-test` / `asd-test` | カメラ顔認識 / LR-ASD 発話判定の単体テスト |

---

## 主な環境変数（`.env`）

全項目は [.env.example](.env.example) と [src/ambient_talk/config.py](src/ambient_talk/config.py) を参照してください。

| 変数 | 既定値 | 意味 |
|---|---|---|
| `AGENT_NAME` / `AGENT_ALIASES` / `WAKE_WORD` | `アシスタント` / (空) / (空) | エージェントの表示名・呼びかけ名・SLEEP 復帰ワード |
| `MAIN_BACKEND` / `SUB_BACKEND` | `claude` / `claude` | メイン窓口・裏タスクのバックエンド（`claude` / `acp`） |
| `ACP_COMMAND` / `ACP_MAIN_COMMAND` / `ACP_SUB_COMMAND` | `opencode acp` / (空) / (空) | ACP 起動コマンド（メイン・裏を個別指定可） |
| `ACP_MODEL` / `ACP_MAIN_MODEL` | (空) | ACP の既定モデル（空ならエージェント側の既定） |
| `ACP_TRUST_UNVERIFIED_AGENT` | `false` | 未検証の汎用 ACP エージェントを許可するか |
| `CLAUDE_MAIN_MODEL` / `CLAUDE_SUB_MODEL` | `sonnet` / `opus` | Claude バックエンド時のメイン・裏モデル |
| `SONIOX_API_KEY` | (空) | Soniox リアルタイム STT の API キー |
| `AI_GATEWAY_API_KEY` | (空) | Vercel AI Gateway の API キー（クラウド TTS / 返答待ち相槌判定用） |
| `TTS_BACKEND` | `gateway` | `gateway` / `supertonic` / `kokoro` / `voicevox` |
| `MACOS_AEC_ENABLED` | `true` | macOS ネイティブ VoiceProcessingIO AEC の有効/無効 |
| `ACTIVE_TIMEOUT_SECONDS` | `600` | 無音でこの秒数経過すると自動 SLEEP |
| `BARGE_IN_ON_OWNER_MOUTH` / `BARGE_IN_MIN_CHARS` | `true` / `4` | オーナー発話による TTS 即停止条件 |
| `PERMISSION_TIMEOUT_SEC` | `90` | 承認待ちを放置したときの自動拒否秒数 |
| `MYSQL_HOST` / `PORT` / `DATABASE` / `USER` / `PASSWORD` | `127.0.0.1` / `3306` / `ambient_talk` / `ambient` / (空) | 発話ログ MySQL 接続先 |

---

## 主な機能

- **自律応答と聞き流し**: 呼びかけ・質問・直前会話の続きにだけ `<speak>` で答え、雑談や独り言は `<silent/>` で聞き流します。後から「さっきの話どう思う？」と振られても直前の内容を踏まえて返答できます。
- **複数話者・背景ラジオ対策**: 話者ごとに発話終了・応答待機タイマーを分離し、裏でラジオやテレビが鳴り続けていてもユーザーへの応答が詰まりません。各話者の会話/聞き流し実績と直近の対話話者 ID を参照情報として LLM へ渡し、背景音声とオーナーの発話を文脈で柔軟に見分けます。
- **スマホブリッジ（`--phone`）**: Tailscale Serve の自動 HTTPS と WebRTC 音声により、Android / iPhone のスピーカーフォン＋ブラウザ版 Face UI から外出先でも対話できます。
- **裏サブエージェントと自然な完了報告**: 重い調査や実装は `<dispatch_task>` で裏エージェントへ委譲します。会話が続いている間は静かになったタイミングでそのまま報告し、長い沈黙のあとだけ先に確認してから報告します。追加依頼は `<dispatch_task resume="t01">` で前回の文脈を引き継いで続行できます。
- **目的付きの承認フロー（声・キーボード・スマホ）**: 通常の読み取り・検索は自動実行し、削除・`sudo`・`git push`・外部送信・保護対象ファイル編集などは「何のためにどんな操作が必要か」を自然な言葉で説明したうえで、声（「いいよ」「だめ」）・`Ctrl+Y` / `Ctrl+N`・スマホ画面タップで確認を取ります。`rm -rf /` 等の致命的破壊操作は常に拒否します。
- **割り込み停止（バージイン）**: オーナーが話し出すと STT 途中結果の時点で TTS と生成を即停止し、相槌と自己発話エコーは無視します。中断時にどこまで読み上げたかも記録し、次の返答へ自然に繋ぎます。
- **自動スリープ**: 一定時間無音なら SLEEP に移行して STT 課金を停止し、呼びかけ語・`Ctrl+M`・スマホ画面の SLEEP ボタンで復帰します。

---

## 開発・テスト

```bash
uv run pytest
uv run ruff check .
```

開発規約・責務方針は [AGENTS.md](AGENTS.md) を参照してください。

## トラブルシュート

| 症状 | 確認すること |
|---|---|
| 自分の声に反応してしまう | `ambient-talk check` で AEC 状態を確認（macOS は `VoiceProcessingIO`、Linux は `ambient_aec_source`）。`diag-turns --errors --last 15` で `ECHO_DROP` の有無も確認可能 |
| 何も聞き取らない | SLEEP になっていないか（`Ctrl+M`）。`SONIOX_API_KEY` と `stt-test --list-devices` でマイク番号を確認 |
| ACP エージェントが「未確認のため起動しません」と出る | `--trust-agent` を付けるか、`~/.ambient-talk/agents.toml` に `trust_unverified = true` を設定 |
| 応答が聞き流し扱い・無音になる | `diag-turns --errors --last 10` でエージェント認証エラーやプロトコル異常を確認 |
| 声が出ない / TTS エラー | `AI_GATEWAY_API_KEY` を確認するか、`tts-test --backend kokoro --no-play` 等でローカル TTS を切り分け |
| カメラが開かない | `--camera N` や `cam-test` で確認。カメラ不要なら `--no-camera` |
| `--phone` が起動できない / スマホでマイクが使えない | Tailscale がログイン済みか、管理画面で MagicDNS と HTTPS Certificates が有効か確認。ポート競合時は `--phone-port` で空きポートを指定 |
| ログの場所 | `logs/ambient-talk.log`（アプリログ）、`logs/turns.jsonl`（構造化ターン診断ログ） |

## セキュリティ・プライバシー

- `.env`、`logs/`、`data/`（顔の特徴量）、`backups/` は絶対にコミット・公開しないでください（`.gitignore` 済み）。
- 常時マイク・カメラを利用し、発話内容が設定した STT・LLM・TTS サービスへ送信されます。同居人・来客がいる環境では事前に周知してください。
- 裏エージェントに追加で許可するディレクトリは `CLAUDE_ADD_DIRS` で明示したものだけです（既定は空）。

## License

MIT License（LICENSE ファイルを参照）
