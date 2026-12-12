# ambient-talk — 常時稼働アンビエント音声対話エージェント「ドロシー」

PC の前で普通に話すだけで、呼びかけ・質問・会話の続きにだけ声で答える常駐エージェントです（愛称「ドリー」）。
人間同士の会話や独り言、テレビの音は聞き流します。重い作業は裏のサブエージェントに任せ、危険な操作は声で承認を取ります。

| 役割 | 使うもの |
|---|---|
| 音声認識 (STT) | [Soniox](https://soniox.com) リアルタイム（話者分離付き）＋ SudachiPy のひらがな読み |
| 顔・口の認識 | MediaPipe + InsightFace(MobileFaceNet) による顔 ID、LR-ASD (ONNX) による「実際に話している人」の判定 |
| 頭脳 | Claude Code（`claude` CLI を子プロセスで常駐起動。メイン=sonnet、裏タスク=sonnet/opus） |
| 音声合成 (TTS) | ElevenLabs Flash v2.5（Vercel AI Gateway 経由）。ローカルの Supertonic / Kokoro / VOICEVOX も選択可 |
| エコー対策 | Linux: PipeWire WebRTC AEC / macOS: CoreAudio VoiceProcessingIO（自動有効）＋ アプリ側 `EchoGuard` |
| ログ | MySQL 8（ngram 全文検索） |

## アーキテクチャ

```mermaid
flowchart LR
    Mic[マイク] --> AEC[PipeWire echo-cancel<br/>ambient_aec_source]
    AEC --> STT[Soniox STT<br/>raw + kana + 話者]
    Cam[カメラ] --> Face[顔ID / 視線 / 口]
    AEC --> ASD[LR-ASD<br/>音声と口の同期]
    Face --> ASD
    STT --> Orch[Orchestrator<br/>ACTIVE / SLEEP]
    ASD --> Orch
    Face --> Orch
    Orch <--> Main[Claude メインセッション<br/>speak / silent を判定]
    Main -->|dispatch_task| Sub[裏サブエージェント<br/>sonnet / opus]
    Sub -->|危険な操作| Perm[承認フロー<br/>声 / Ctrl+Y・N]
    Perm --> Orch
    Main --> TTS[TTS<br/>ElevenLabs Flash 等]
    TTS --> Spk[スピーカー]
    Spk -.回り込み.-> AEC
    Orch --> DB[(MySQL<br/>発話ログ)]
    Sub -.db-search.-> DB
    Orch --> UI[Textual TUI / --face 表情画面]
```

主なコード（`src/ambient_talk/`）:

- `config.py` / `reading.py` … 設定（`.env` / 環境変数）と SudachiPy のひらがな読み変換
- `cli/` … エントリポイント（`__init__.py`）、ヘルスチェック（`check.py`）、DB 検索（`db_commands.py`）、診断コマンド（`diag_audio.py`, `diag_camera.py`）
- `runtime/` … 実行時制御。`orchestrator.py`（全体制御）、`speech_io.py`（STT/スリープ復帰）、`turn_handler.py`（発話処理と応答）、`barge_in.py`（割り込み・相槌・フィラー）、`approval.py`（承認・確認フロー）、`subagents.py`（裏タスク管理）、`report_arbiter.py`（報告タイミング調停）
- `stt/` … 音声認識。`soniox.py`、`elevenlabs.py`、`local_shadow.py`（ローカル影 STT）、`wake_monitor.py`（SLEEP 中の呼びかけ監視）
- `tts/` … 音声合成・出力。`player.py`（先読み再生・音量正規化・進捗追跡）、`gateway.py` / `supertonic.py` / `kokoro.py` / `voicevox.py`、`echo_guard.py`（自己発話エコー除去）、`sound_cues.py`（効果音）
- `agents/` … 頭脳と裏エージェント。`protocol.py`（`<speak>` 等のプロトコル解析）、`presets.py`（エージェント選択プリセット）、`instructions.py`（`response.md` / `project.md` / `config.toml` の読み込み）、`claude_session.py` / `claude_tasks.py`（Claude Code）、`acp_transport.py` / `acp_session.py` / `acp_tasks.py`（ACP/OpenCode）、`permissions.py`（操作の許可/確認/禁止判定）、`workspace.py`（作業フォルダ・状態ディレクトリ管理）、`jev.py` / `decision.py`（Jev 事前フィルタ）
- `perception/` … 顔 ID・視線・口（`face.py`）、LR-ASD（`asd.py`）、顔登録（`registry.py`）、カメラワーカー（`camera_worker.py`）、モデル自動 DL（`models.py`）
- `storage/mysql_store.py` … 発話ログ（`sql/init.sql` がスキーマ）
- `tui/` … デバッグ TUI（`app.py`）と表情画面（`face.py`, `face_art.py`）
- `tools/` … 補助ツール（`astrology.py`, `stt_compare.py`）

## 必要な環境

- Linux（PipeWire + WirePlumber 環境で動作確認済み）または macOS（イヤホンまたは OS のボイスアイソレーション併用推奨）
- Python 3.12（`>=3.12,<3.13`）と [uv](https://docs.astral.sh/uv/)
- Docker + Docker Compose（MySQL 8.4、任意で VOICEVOX 用）。自前の MySQL 8 でも可（ngram パーサ必須）
- Web カメラ（顔・口の認識用。`--no-camera` でカメラなしも可）とマイク・スピーカー
- [Claude Code](https://docs.claude.com/en/docs/claude-code) の `claude` CLI（インストール済みでログイン済み）
- API キー: **Soniox**、**Vercel AI Gateway**（TTS 用。`USE_JEV=true` なら Jev 判定にも使用）

## インストール

```bash
git clone <このリポジトリの URL> ambient-talk
cd ambient-talk

# 1) 依存関係
uv sync

# 2) 設定ファイル（キーを自分の値に書き換える）
cp .env.example .env
$EDITOR .env

# 3) MySQL を起動（初回に sql/init.sql でテーブルが作られる）
docker compose up -d mysql          # VOICEVOX も使うなら `docker compose up -d`

# 4) 接続確認（API・DB・モデル）
uv run ambient-talk check            # Claude 確認を飛ばすなら --skip-claude
```

ONNX / MediaPipe のモデル（顔検出、顔埋め込み、LR-ASD、VAD）は、初回起動時に `models/` へ自動ダウンロードされます。
`.env` の `MYSQL_PASSWORD` / `MYSQL_ROOT_PASSWORD` を変える場合は、MySQL コンテナ作成**前**に設定してください（作成後に変えるなら `docker compose down -v` で作り直し。ログも消えます）。

### オーナーの顔を登録する

```bash
uv run ambient-talk cam-test --enroll-owner   # 本人の顔を face_owner として登録
uv run ambient-talk cam-test --list           # 登録済み ID を確認
uv run ambient-talk cam-test --pin face_001 "名前"   # 他の人を名前付きで固定
```

顔の特徴量は `data/faces.json` にローカル保存されます（個人の生体情報なので公開しないこと。`.gitignore` 済み）。

## 設定（環境変数）

すべて `.env`（または環境変数）で上書きできます。名前は `src/ambient_talk/config.py` の項目名の大文字版です。全項目は `.env.example` と `config.py` を参照してください。主なもの:

| 変数 | 既定値 | 意味 |
|---|---|---|
| `AI_GATEWAY_API_KEY` | (空) | Vercel AI Gateway のキー。TTS と Jev 判定に使用 |
| `SONIOX_API_KEY` | (空) | Soniox STT のキー |
| `MYSQL_HOST` / `PORT` / `DATABASE` / `USER` / `PASSWORD` | 127.0.0.1 / 3306 / ambient_talk / ambient / (空) | 発話ログ DB の接続先。**`MYSQL_PASSWORD` は必須（既定値なし）** |
| `MYSQL_ROOT_PASSWORD` | (なし・必須) | docker-compose の root パスワード（`docker compose` 実行時に必要） |
| `TTS_BACKEND` | `gateway` | `gateway` / `supertonic` / `kokoro` / `voicevox` |
| `GATEWAY_TTS_VOICE` | `morioki` | ElevenLabs の声プリセット |
| `TTS_NORMALIZE_ENABLED` | `true` | 文ごとの音量正規化（RMS 目標、ゲイン 0.5〜2.0 倍に制限） |
| `TTS_DUCKING_ENABLED` / `TTS_DUCK_GAIN` | `false` / `0.2` | 他者発話中の TTS 音量低下。有効でもオーナーの顔が見えて口が動いているときだけ作動 |
| `BARGE_IN_ON_OWNER_MOUTH` | `true` | オーナーが口を動かして話し出したら、STT の途中結果の時点で TTS を即停止 |
| `BARGE_IN_MIN_CHARS` | `4` | 途中結果が何文字で停止するか。相槌（「うん」等）とエコーは無視。「ストップ」「待って」等は即停止 |
| `USE_JEV` | `false` | `true` で Jev による事前フィルタを使う（既定は Claude が直接判定） |
| `ACTIVE_TIMEOUT_SECONDS` | `600` | 無操作でこの秒数経過すると自動スリープ |
| `AGENT_NAME` / `AGENT_ALIASES` / `WAKE_WORD` | ドロシー / ドリー,ドロシー / ドリー | 呼びかけ名 |
| `CLAUDE_MAIN_MODEL` / `CLAUDE_SUB_MODEL` | `sonnet` / `opus` | メイン会話と裏タスクの既定モデル |
| `CLAUDE_WORKSPACE_DIR` | `~/.ambient-talk` | Claude の専用ワークスペース。初回に `CLAUDE.md` を自動生成 |
| `CLAUDE_SESSION_ID` / `CLAUDE_SESSION_NAME` | (空) / `ambient-talk-dory` | 固定セッション。空ならワークスペースの `session.json` に保存して再利用 |
| `CLAUDE_AUTOCOMPACT_PCT` | `20` | メインセッションを自動コンパクションする閾値（コンテキスト使用率 %）。`0` で Claude 既定 |
| `OBSIDIAN_VAULT_DIR` | (空=ノート連携なし) | Obsidian Vault 等のノート置き場。例: `/path/to/your/vault` |
| `CLAUDE_ADD_DIRS` | (空=追加なし) | 裏エージェントに追加で許すディレクトリ（カンマ区切り）。例: `/path/to/your/vault,/path/to/your/projects` |
| `PERMISSION_TIMEOUT_SEC` | `90` | 承認待ちを放置したときの自動拒否までの秒数 |
| `CAMERA_INDEX` / `CAMERA_FPS` | `0` / `12` | カメラ番号とフレームレート |
| `ADDRESS_THRESHOLD` など | 0.60 前後 | 呼びかけ・割り込み等の判定しきい値（Jev モードで主に使用） |

## PipeWire の echo-cancel 設定

スピーカーから出た自分の声をマイクが拾って自己応答するのを防ぐため、WebRTC AEC を通した仮想マイク `ambient_aec_source` を作ります。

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
systemctl --user restart pipewire pipewire-pulse wireplumber   # 設定の反映
pactl list short sources | grep ambient_aec_source               # 出ていれば成功
```

このファイルがあると、ambient-talk は自動で `PULSE_SOURCE=ambient_aec_source` を設定し、入力に AEC 済みマイクを選びます（`cli/__init__.py` / `stt/soniox.py`）。ファイルが無い場合は既定のマイクをそのまま使うため、スピーカー使用時は自己応答しやすくなります（イヤホンなら不要）。

## 起動方法

```bash
uv run ambient-talk run            # デバッグ・監視 TUI（スコア、ログ、裏タスク、承認待ちを表示）
uv run ambient-talk run --face     # 会話用の表情画面（大きな目のアニメーション＋チャット履歴）
```

主なオプション:

- `--agent claude|opencode|acp` … メイン・裏のエージェントを一括指定（`--main-agent` / `--sub-agent` で個別指定も可）
- `--model MODEL` / `--sub-model MODEL` … メイン窓口 / 裏タスクのモデルを起動時に上書き
- `-C DIR` / `--dir DIR`（`--project DIR`）… 作業対象フォルダを指定（省略時は起動時のカレントディレクトリ）。セッション状態は `~/.ambient-talk/projects/...` へ外部保存され、対象リポジトリを汚しません
- 応答方針（喋り方）とプロジェクト方針の分離：デフォルトの喋り方は `~/.ambient-talk/response.md`（プロジェクト固有 `.ambient-talk/response.md` があれば上書き）。プロジェクト固有の作業方針・設定は `.ambient-talk/project.md` と `.ambient-talk/config.toml` に分離して管理できます
- `--no-camera` / `--no-mic` … カメラ・マイクを使わない
- `--camera N` / `--device N` … カメラ番号 / 音声入力デバイス番号（`stt-test --list-devices` で確認）
- `--use-jev` / `--no-jev` … Jev 事前フィルタの切替
- `--session ID` / `--new-session` … Claude セッションの指定 / 作り直し
- `--workspace DIR` … Claude の専用ワークスペース

TUI のキー: `Ctrl+M` スリープ/アクティブ切替、`Ctrl+S` TTS 停止、`Ctrl+Y` / `Ctrl+N` 承認 / 拒否、`Ctrl+↑/↓` 話しかけ閾値、`Ctrl+←/→` ASD 閾値、`Ctrl+Q` 終了。

動作確認用コマンド: `check`、`stt-test`、`cam-test`、`asd-test`、`jev-test`、`tts-test`。過去の発話は `db-recent --minutes 10` と `db-search "キーワード"`。直近ターンの遅延・エコー・バージイン診断は `diag-turns --last 10`（`--errors` / `--json` / `--fixture` 対応）。

## 主な機能

- **自動スリープ**: `ACTIVE_TIMEOUT_SECONDS`（既定 600 秒）の無音でスリープし、Soniox を止めて API コストを 0 にします。`Ctrl+M` で復帰。スリープ中も裏タスクは続行します。
- **自律応答**: 呼びかけ・質問・直前の会話の続きにだけ `<speak>` で返答し、それ以外は `<silent/>` で聞き流します。後から「さっきの話どう思う？」と聞かれれば、聞いていた内容を踏まえて答えます。
- **割り込み停止（バージイン）**: オーナーの顔が見え、LR-ASD が口の動きを確認したうえで発話が始まると、STT の途中結果の時点で TTS と生成を即停止します（相槌と自分の声のエコーは除外）。
- **音量正規化**: TTS を 1 文ごとに音量を揃えて再生。ダッキングは既定オフ。
- **自動コンパクション**: メインの Claude セッションが `CLAUDE_AUTOCOMPACT_PCT`（既定 20%）に達すると自動で要約し、常時稼働でも文脈があふれません。
- **顔・口の認識による誤反応防止**: テレビや動画の声は、口が動いていない人の発話として扱い、反応しません。
- **サブエージェント**: メインが `dispatch_task` で裏タスク（調査、Obsidian ノートの読み書き、コマンド実行、実装など）を依頼。軽作業は sonnet、本格的な設計・実装は opus。完了すると声で報告し、「止めて」で中止します。
- **承認フロー**: 裏エージェントのツール操作は `permissions.py` で判定します。通常の読み書きは自動実行、`sudo` / `rm` / `git push` / 外部への送信 / `ssh` / パッケージ管理などは声で「ちょっと確認していい？」と聞きます。「いいよ」「だめ」または `Ctrl+Y` / `Ctrl+N` で応答し、`PERMISSION_TIMEOUT_SEC` で自動拒否。`rm -rf /`、ディスク破壊、`/usr/share/omarchy/` の変更は常に禁止です。
- **発話ログ**: すべての発話を MySQL に保存（ngram 全文検索）。サブエージェントが過去の会話を検索できます。

## テスト

```bash
uv run pytest
uv run ruff check .
```

## トラブルシュート

| 症状 | 確認すること |
|---|---|
| 自分の声に反応して勝手に答える | `pactl list short sources` に `ambient_aec_source` があるか。無ければ上記の PipeWire 設定を作り再起動。スピーカーの音量を下げる/イヤホン使用も有効 |
| 何も聞き取らない | SLEEP になっていないか（`Ctrl+M`）。`SONIOX_API_KEY`、`stt-test --list-devices` でマイク番号を確認し `--device` で指定 |
| 声が出ない / TTS エラー | `AI_GATEWAY_API_KEY`。`tts-test --backend kokoro --no-play` 等でローカル TTS に切り替えて切り分け |
| DB に接続できない | `docker compose ps`、`.env` の `MYSQL_*` と compose の値が一致しているか。パスワード変更後は DB の作り直しが必要 |
| カメラが開かない / 顔が出ない | `--camera N`、`cam-test`。使えない環境では `--no-camera`（口の判定なしで動作） |
| 割り込み停止が効かない / 効きすぎる | オーナー登録（`cam-test --enroll-owner`）の有無、`BARGE_IN_MIN_CHARS`、`BARGE_IN_ON_OWNER_MOUTH` を調整 |
| 承認が通らない | 短く「いいよ」/「だめ」と言う、または `Ctrl+Y`/`Ctrl+N`。質問調の発話は承認として扱われません |
| Claude が起動しない | `claude` が PATH にありログイン済みか。`ambient-talk check` で確認 |
| ログの場所 | `logs/ambient-talk.log`（アプリ） |

## セキュリティ・プライバシー

- `.env`、`logs/`、`data/`（顔の特徴量）、`backups/` は公開しないこと（`.gitignore` 済み）。
- 常時マイク・カメラを使い、発話内容が Soniox（STT）・Claude・AI Gateway（TTS）へ送信されます。同居人・来客がいる環境では事前に周知してください。
- 裏エージェントが触れる追加ディレクトリは `CLAUDE_ADD_DIRS` で明示したものだけです（既定は空）。範囲は必要最小限に絞ってください。

## License

MIT License（LICENSE ファイルを参照）
