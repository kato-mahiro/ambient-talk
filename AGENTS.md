# AGENTS.md — ambient-talk 開発ガイド

このファイルは、どのコーディングエージェント（Claude Code / OpenCode / Codex 等）でも共通して参照する `ambient-talk` リポジトリの開発規約と構造ガイドです。特定エージェント固有の設定ファイルに依存しない設計を維持します。

## パッケージ構成（`src/ambient_talk/`）

| パッケージ / ファイル | 責務 |
|---|---|
| `config.py` | 環境変数・`.env` からの設定モデル（`Settings` / `load_settings`） |
| `reading.py` | SudachiPy によるひらがな読み変換（STT 誤変換の文脈復元用） |
| `cli/` | CLI エントリポイント（`__init__.py`）、ヘルスチェック（`check.py`）、DB 検索（`db_commands.py`）、音声/カメラ診断（`diag_audio.py`, `diag_camera.py`） |
| `agents/` | 頭脳・裏エージェント制御。`protocol.py`（`<speak>` 等パーサ）、`presets.py`（`--agent` プリセット）、`instructions.py`（`response.md` / `project.md` / `config.toml` 読み込み）、`permissions.py`（ツール権限判定）、`workspace.py`（作業フォルダ・状態ディレクトリ解決）、`jev.py`（返答待ち相槌/フィラー分類）、`claude_session.py` / `claude_tasks.py`、`acp_transport.py` / `acp_session.py` / `acp_tasks.py` |
| `prompts/` | パッケージ同梱のシステムプロンプト Markdown 群（`main.md`, `default_response.md`, `acp_no_tools.md`, `acp_readonly_tools.md`, `subagent.md`）とローダー（`load_prompt`） |
| `runtime/` | 実行時オーケストレーション。`orchestrator.py`（全体ライフサイクル）、`speech_io.py`（STT / SLEEP 復帰）、`turn_handler.py`（発話処理・応答）、`barge_in.py`（割り込み停止・相槌除外・フィラー）、`approval.py`（音声/TUI 承認・自己改変確認）、`subagents.py`（裏タスク管理・重複抑止）、`report_arbiter.py`（完了報告タイミング調停） |
| `stt/` | リアルタイム音声認識（`soniox.py`, `elevenlabs.py`）、影ローカル STT（`local_shadow.py`）、SLEEP 中の呼びかけ監視（`wake_monitor.py`） |
| `tts/` | 音声合成・再生（`player.py`）、各バックエンド（`gateway.py`, `supertonic.py`, `kokoro.py`, `voicevox.py`）、自己発話エコー除去（`echo_guard.py`）、効果音（`sound_cues.py`） |
| `perception/` | カメラ知覚。共通視覚シーンコンテキスト（`scene.py`）、顔 ID・視線・口（`face.py`）、軽量姿勢推定（`pose.py`）、LR-ASD ONNX（`asd.py`）、顔登録（`registry.py`）、カメラワーカー（`camera_worker.py`）、モデル自動 DL・スマホ向けアセットキャッシュ（`models.py`） |
| `storage/` | MySQL 8 発話ログ永続化（`mysql_store.py`、スキーマは `sql/init.sql`） |
| `tui/` | デバッグ監視 TUI（`app.py`）と会話用表情画面（`face.py`, `face_art.py`） |
| `phone/` | スマホ接続ブリッジ（`--phone`）。Tailscale HTTPS & QR 表示（`tailscale.py`）、WebRTC 双方向音声（`audio.py`）、モバイル Face Web UI・WebSocket サーバー（`server.py`, `static/index.html`）、ヘッドレスランナー（`runner.py`） |
| `tools/` | 補助ツール（`astrology.py`, `stt_compare.py`） |

## 設計原則

1. **エージェント非依存**: 特定エージェント固有のファイル名・コマンド・モデル名をハードコードしない。`presets.py`・`instructions.py`・ACP/Claude 抽象化を通じて切り替えられる状態を保つ。
2. **個人設定の非ハードコード**: エージェント名・愛称・呼びかけ語・個人パスなどはコードに固定せず、`Settings`（`.env`）や `~/.ambient-talk/response.md` / `<project>/.ambient-talk/` から読み込む。
3. **応答方針とプロジェクト方針の分離**:
   - 喋り方・表記・反応スタイル（全プロジェクト共通）: `~/.ambient-talk/response.md`
   - プロジェクト作業方針・設定（プロジェクト固有）: `<project>/.ambient-talk/project.md`, `.ambient-talk/config.toml`
4. **対象リポジトリ無汚染**: 永続セッションやキャッシュ等の状態ファイルは `~/.ambient-talk/projects/<key>/` へ外部保存し、作業対象フォルダ内には生成しない。
5. **責務の分離**: `ambient-talk` 本体は音声 I/O・常時対話制御・エージェント接続に専念する。git ブランチ/worktree 運用、diff 確認、リポジトリ解析などはコーディングエージェントや既存ツールへ委ねる。

## 開発・検証コマンド

```bash
# ユニットテスト
uv run pytest
# (仮想環境を直接使う場合)
.venv/bin/pytest -q

# Lint チェック
uv run ruff check .

# 環境・設定チェック（Claude API 疎通を省略）
uv run ambient-talk check --skip-claude

# 直近ターンの構造化診断ダンプ（遅延・エコー・バージイン原因調査）
uv run ambient-talk diag-turns --last 10
uv run ambient-talk diag-turns --errors --last 15
```

## 自己改変・コントリビュートのルール

- **稼働中の本体を壊さない運用**: 稼働中の `ambient-talk` 自身に大きめの変更や実験的な修正を行う場合は、直接稼働ツリーを汚さず `git worktree` や別ブランチ上で作業し、テストと lint を通してからマージ・適用を提案する。
- **検証必須**: コードを変更したら、変更範囲に関連するユニットテストを追加・実行し、`ruff check` に通ることを確認してから完了報告する。
- **安全性とレイテンシの保護**:
  - `permissions.py` の禁止ルール・承認ルールを無断で緩和しない。
  - `echo_guard.py`・`barge_in.py`・`protocol.py`（`<speak>` ストリーミング抽出）の挙動を壊さない。
- **機密・個人データの扱い**: `.env`, `data/faces.json`, `logs/`, `backups/` などの機密・生体・ログデータは絶対にコミット・外部送信しない。
