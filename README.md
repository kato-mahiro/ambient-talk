# ambient-talk

ボタンを押さず、普段どおり声で話すだけで使える**常時稼働の音声対話エージェント**です。  
Claude Code や任意の ACP 対応コーディングエージェント（OpenCode / agy / Gemini 等）を指定して接続し、呼びかけ・質問にだけ声で応答、独り言や周囲の会話・テレビの音は静かに聞き流します。

## できること

- **好きなエージェントを指定・組み合わせ**: Claude Code だけでなく OpenCode / `agy acp` / `gemini --acp` 等を指定可能。会話用（メイン）と実装用（裏）で別エージェントを混ぜられます。
- **ハンズフリー会話＆自動聞き流し**: ウェイクワード不要。独り言や周囲の会話は聞き流し、後から「さっきの話どう思う？」と振れば文脈を踏まえて返答します。
- **重い作業の裏委譲**: 調査・編集・テストは裏エージェントへ任せ、待っている間も会話を続けられます。
- **危険操作だけの承認フロー**: 削除・`sudo`・`git push` 等は理由を声で説明し、「いいよ」「だめ」（または `Ctrl+Y` / `Ctrl+N`）で確認します。
- **割り込み停止＆イヤホン不要**: 話し出せば読み上げを即停止（バージイン）。macOS（CoreAudio VPIO）/ Linux（PipeWire）の AEC でスピーカー出力のまま使えます。
- **スマホからスピーカーフォン対話（`--phone`）**: Tailscale HTTPS の QR コード経由で、スマホのマイク・スピーカー・ブラウザ画面から会話できます。

---

## セットアップ

### 前提
- macOS または Linux（PipeWire）、Python 3.12、[uv](https://docs.astral.sh/uv/)
- 使いたいエージェント CLI がインストール＆ログイン済み（`claude` / `opencode` / `agy` / `gemini` 等）

### インストール & `.env` 設定

```bash
git clone <このリポジトリの URL> ambient-talk
cd ambient-talk
uv sync
cp .env.example .env
```

`.env` に必要な環境変数を設定します（全項目は [.env.example](.env.example) 参照）：

| 環境変数 | 必須 | 説明 |
|---|---|---|
| `SONIOX_API_KEY` | **必須** | リアルタイム音声認識（[Soniox](https://soniox.com)）の API キー |
| `AI_GATEWAY_API_KEY` | 既定 TTS 時は必須 | [Vercel AI Gateway](https://vercel.com/ai-gateway) の API キー（高速クラウド TTS・相槌判定用）。ローカル TTS を使う場合は不要 |
| `TTS_BACKEND` | 任意 | `gateway`（既定）/ `supertonic` / `kokoro`（ローカル CPU）/ `voicevox` |
| `AGENT_NAME` / `AGENT_ALIASES` | 任意 | 呼びかけ名・愛称（例: `AGENT_NAME=アシスタント`, `AGENT_ALIASES=ねえ,もしもし`） |
| `MYSQL_PASSWORD` | 任意 | 発話ログを MySQL 8 に保存する場合（`docker compose up -d mysql`） |

```dotenv
# 最小構成の例
SONIOX_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxx
AI_GATEWAY_API_KEY=vck_xxxxxxxxxxxxxxxxxxxxxxxx
TTS_BACKEND=gateway          # ローカル音声合成のみなら supertonic か kokoro
AGENT_NAME=アシスタント
```

### 疎通チェック

```bash
uv run ambient-talk check --skip-claude
# （任意）カメラで自分の顔を登録しておくと割り込み・注視判定の精度が上がります
uv run ambient-talk cam-test --enroll-owner
```

---

## 使い方・試せる例

### 1. 音声あり・表情画面（`--face`）で話す

```bash
uv run ambient-talk run --face
# カメラを使わない場合
uv run ambient-talk run --face --no-camera
```

起動したら普通に話しかけてみてください（詳細ログを見たいときは `--face` なしで起動）：
- 「こんにちは、聞こえてる？」 → 声で返答
- 独り言や動画音声 → 黙って聞き流し（「さっきの話どう思う？」で文脈参照）
- 返事の途中で「ちょっと待って」 → 読み上げを即停止（バージイン）
- 「このプロジェクトの構成を調べて」 → 裏エージェントが調査して完了報告

### 2. 使うエージェントを指定する

```bash
# OpenCode を使う
uv run ambient-talk run --face --agent opencode

# 任意の ACP コマンドを指定する（未検証エージェントは --trust-agent が必要）
uv run ambient-talk run --face --agent "agy acp" --trust-agent
uv run ambient-talk run --face --agent "gemini --acp" --trust-agent

# メイン（会話）と裏（実装）で別エージェントを組み合わせる
uv run ambient-talk run --face --main-agent claude --model sonnet --sub-agent opencode
```

`~/.ambient-talk/agents.toml` に登録すれば `--agent agy` のように短縮名で起動できます：

```toml
[agents.agy]
command = "agy acp"
trust_unverified = true
```

### 3. 別リポジトリで作業を任せる

```bash
uv run ambient-talk run -C ~/Projects/my-app --face
uv run ambient-talk run -C ~/Projects/my-app --face --agent opencode
```

セッション状態は `~/.ambient-talk/` へ保存されるため対象リポジトリを汚しません。危険な操作の確認が出たら声で **「いいよ」／「だめ」**（または `Ctrl+Y` / `Ctrl+N`）で応答します。

### 4. スマホからスピーカーフォンで話す（`--phone`）

Tailscale（MagicDNS + HTTPS Certificates 有効）があれば、QR コードを読み取るだけでスマホから対話できます：

```bash
uv run ambient-talk run --phone
uv run ambient-talk run --phone --agent opencode -C ~/Projects/my-app
```

---

## 設定ファイル・操作キー

| ファイル | 役割 |
|---|---|
| `~/.ambient-talk/response.md` | 喋り方・口調・長さ（全プロジェクト共通、初回自動生成） |
| `<project>/.ambient-talk/project.md` | プロジェクト固有の作業方針（任意） |
| `<project>/.ambient-talk/config.toml` | プロジェクト別の既定エージェント等（`CLI > config.toml > .env`） |
| `~/.ambient-talk/agents.toml` | 任意の ACP エージェントの短縮名登録 |

- **キー操作**: `Ctrl+M`（SLEEP/ACTIVE 切替・無音 10 分で自動 SLEEP）、`Ctrl+S`（音声停止）、`Ctrl+Y` / `Ctrl+N`（承認 / 拒否）、`Ctrl+←` / `→`（ASD 閾値）、`Ctrl+Q`（終了）
- **補助コマンド**: `check`（環境確認）、`stt-test` / `tts-test` / `cam-test` / `asd-test`（単体テスト）、`diag-turns --errors`（遅延・エコー・エラー診断）、`db-recent` / `db-search`（MySQL 検索）
- **エコー対策**: macOS は CoreAudio `VoiceProcessingIO` が自動で有効（`MACOS_AEC_ENABLED=false` で無効化可）。Linux は PipeWire の `ambient_aec_source` を自動検出します。

---

## 開発・注意事項

- 開発規約・パッケージ構成・テストコマンド（`uv run pytest` / `uv run ruff check .`）は [AGENTS.md](AGENTS.md) を参照してください。
- `.env`、`data/`（顔特徴量）、`logs/`、`backups/` は絶対にコミットしないでください。
- License: MIT（[LICENSE](LICENSE)）
