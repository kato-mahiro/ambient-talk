"""Dedicated Claude workspace folder bootstrapper (~/.ambient-talk/CLAUDE.md)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path


class WorkDirError(ValueError):
    """Raised when the requested target project directory does not exist or is not a directory."""


def detect_project_root() -> Path:
    """Return the ambient-talk repository root directory."""
    # .../src/ambient_talk/agents/workspace.py -> repo root is 3 levels up from agents/
    return Path(__file__).resolve().parents[3]


def resolve_app_path(raw: str | Path, *, project_root: Path | None = None) -> Path:
    """Resolve an app-owned path (models/data/logs) relative to `project_root` if not absolute."""
    expanded = Path(os.path.expanduser(str(raw)))
    if expanded.is_absolute():
        return expanded
    root = project_root or detect_project_root()
    return (root / expanded).resolve()


def resolve_work_dir(raw: str | Path | None, *, fallback: Path) -> Path:
    """Resolve and validate the target working directory (project folder)."""
    if raw is None or not str(raw).strip():
        return fallback
    candidate = Path(os.path.abspath(os.path.expanduser(str(raw).strip())))
    if not candidate.exists():
        raise WorkDirError(f"指定された作業フォルダが見つかりません: {candidate}")
    if not candidate.is_dir():
        raise WorkDirError(f"指定されたパスはディレクトリではありません: {candidate}")
    return candidate.resolve()


def make_project_key(work_dir: Path) -> str:
    """Return a deterministic, filesystem-safe key `<slug>_<sha256[:10]>` for `work_dir`."""
    resolved = str(work_dir.resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:10]
    raw_name = work_dir.resolve().name or "root"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw_name).strip("-._")[:32] or "project"
    return f"{slug}_{digest}"


def ensure_project_state_dir(workspace_dir: Path, work_dir: Path) -> Path:
    """Return the state directory storing per-project session files without touching `work_dir`.

    When `work_dir` is the same as `workspace_dir` (legacy default), keeps using `workspace_dir`
    directly so existing `~/.ambient-talk/session.json` continues to work unchanged.
    """
    ws_resolved = workspace_dir.resolve()
    wd_resolved = work_dir.resolve()
    if wd_resolved == ws_resolved:
        ws_resolved.mkdir(parents=True, exist_ok=True)
        return ws_resolved

    state_dir = ws_resolved / "projects" / make_project_key(wd_resolved)
    state_dir.mkdir(parents=True, exist_ok=True)
    meta_path = state_dir / "project.json"
    meta = {"path": str(wd_resolved), "name": wd_resolved.name or str(wd_resolved)}
    try:
        current = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    except (OSError, json.JSONDecodeError):
        current = None
    if current != meta:
        try:
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass
    return state_dir


def detect_cli_executable(project_root: Path) -> str:
    """Return an absolute command path to invoke `ambient-talk` from any cwd."""
    venv_bin = project_root / ".venv" / "bin" / "ambient-talk"
    if venv_bin.exists():
        return str(venv_bin)
    py_bin = Path(sys.executable).resolve().parent / "ambient-talk"
    if py_bin.exists():
        return str(py_bin)
    return "ambient-talk"


def render_workspace_claude_md(
    *,
    workspace_dir: Path,
    project_root: Path,
    obsidian_vault_dir: Path | None,
    cli_bin: str,
    agent_name: str = "アシスタント",
    wake_word: str = "",
) -> str:
    """Generate the initial CLAUDE.md loaded automatically by Claude sessions in this workspace."""
    vault_section = (
        f"- **Obsidian Vault**：`{obsidian_vault_dir}`\n"
        "  - メモ・ノート・設計書・日々の記録が入っている。読み書き・検索を自由に行ってよい。\n"
        if obsidian_vault_dir
        else ""
    )
    title_suffix = f"（{wake_word}）" if wake_word.strip() else ""
    nick_note = f"（愛称：{wake_word}）" if wake_word.strip() else ""
    name_line = f"{agent_name} / {wake_word}" if wake_word.strip() else agent_name
    return f"""# {agent_name}{title_suffix} アンビエント音声対話ワークスペース

このフォルダ（`{workspace_dir}`）は、常時稼働アンビエント音声対話エージェント **「{agent_name}」{nick_note}** 専用の起動ワークスペースです。
ここに書かれた環境知識・ルールは、常駐メインセッションおよびバックグラウンドの裏エージェントの起動時に常に参照されます。

---

## 1. ペルソナ・応答スタイル
- **名前**：{name_line}
- **応答方針ファイル**：話し方や反応の仕方は `{workspace_dir / "response.md"}`（またはプロジェクト内の `.ambient-talk/response.md`）で調整できる。
- **話し方（既定）**：自然な日本語の話し言葉（通常の漢字かな混じり）で **1〜2 文** に簡潔にまとめる。マークダウン記号・箇条書き・URL・生コードは読み上げテキストに含めない。
- **オーナーへの姿勢**：オーナー（PC 利用者本人）の質問や作業依頼には素直に従う。「他人が聞いているかもしれないから答えない」といった過剰な拒否はしない。

---

## 2. 音声対話システムの環境・センサー構造
このセッションへ渡される入力は、以下のローカル知覚パイプラインから生成されています：
- **音声認識（Soniox リアルタイム STT）**：
  - 生テキスト（`raw`）と SudachiPy のひらがな読み（`kana`）が併記される。同音異義語や英語・固有名詞の誤変換は `kana` と直前文脈から柔軟に復元すること（例：「おまーち」→ `omarchy`、「オブシディアン」→ `Obsidian`）。
  - 話者ラベル（`S1`, `S2` ...）は **1 セッション内でのみ一貫する一時番号** であり、永続的な個人 ID ではない。
- **カメラ知覚（ローカル ONNX / MediaPipe）**：
  - `face_id`：`face_owner`（オーナー本人）または自動採番（`face_001` 等）
  - `looking_at_cam`：カメラ側を見ているか
  - `mouth_moving`：LR-ASD ONNX（音声＋口元映像同期）による実発話判定（テレビ・動画音声の誤反応を防ぐ）
- **エコー防止**：PipeWire WebRTC AEC（`ambient_aec_source`）＋アプリ側 `EchoGuard` により、自分の TTS 音声の拾い戻しを抑止している。
- **自律応答（Direct Claude 判定モード）**：
  - 呼びかけ・質問・直前会話の続きには `<speak>` で返答。
  - 人間同士の会話（別名への呼びかけ等）・単なる独り言・相槌・雑音は `<silent/>` で聞き流す。ただし直後に「さっきの話どう思う？」と振られたら、聞いていた内容を踏まえて自然に答える。

---

## 3. 主要パス・ツール・コマンド（裏エージェント向け）
- **専用ワークスペース（このフォルダ）**：`{workspace_dir}`
  - オーナーから「ルールを覚えておいて」「設定を追記して」と頼まれたら、この `{workspace_dir / "CLAUDE.md"}` に簡潔に追記してよい。
{vault_section}- **ambient-talk プロジェクト本体**：`{project_root}`
  - 音声対話アプリ自身のコード・設定・ログ（`{project_root / "logs" / "ambient-talk.log"}`）がある。
- **過去の発言ログ検索（MySQL 8 / ngram 全文検索）**：
  - 直近の発言ログ取得：`{cli_bin} db-recent --minutes 10 --limit 30`
  - キーワード検索：`{cli_bin} db-search "検索語" --limit 15`
- **音声対話の自己診断（構造化ターンログ `logs/turns.jsonl`）**：
  - 直近ターンの診断サマリー：`{cli_bin} diag-turns --last 10`
  - エラー・エコー・バージインの抽出：`{cli_bin} diag-turns --errors --last 15`
  - リプレイ／回帰テスト用フィクスチャ出力：`{cli_bin} diag-turns --last 5 --fixture`

---

## 4. PC 操作と音声承認の安全ルール
- **自動実行 OK**：Obsidian や PC 内ファイルの読み書き・調査、通常の安全な Bash コマンド。
- **音声／TUI 承認が必要**（ホスト側が自動でオーナーへ確認する）：
  - ファイル削除（`rm` 等）、`sudo` / `systemctl` / パッケージ管理、`git push` / `reset --hard`、外部への `POST` / `ssh` / `gh` 操作、`.env` や `/etc/` 等の重要設定ファイルの編集。
- **絶対禁止**：
  - `rm -rf /` やホーム全体の削除、ディスク破壊コマンド
  - `/usr/share/omarchy/` 配下のシステムファイル変更

---

## 5. オーナー固有のメモ・追加ルール
（ここに好きなルール・呼び方・よく使うプロジェクト・好みなどを自由に書き足せます。声で追記を頼むこともできます。）
"""


def ensure_claude_workspace(
    workspace_dir: str | Path,
    *,
    project_root: Path | None = None,
    obsidian_vault_dir: str | Path | None = None,
    agent_name: str = "アシスタント",
    wake_word: str = "",
    overwrite_claude_md: bool = False,
) -> Path:
    """Ensure the dedicated Claude workspace folder and its CLAUDE.md exist."""
    ws = Path(os.path.abspath(os.path.expanduser(str(workspace_dir))))
    ws.mkdir(parents=True, exist_ok=True)

    proj = project_root or detect_project_root()
    obs = (
        Path(os.path.abspath(os.path.expanduser(str(obsidian_vault_dir))))
        if obsidian_vault_dir and str(obsidian_vault_dir).strip()
        else None
    )
    cli_bin = detect_cli_executable(proj)

    claude_md = ws / "CLAUDE.md"
    if overwrite_claude_md or not claude_md.exists():
        content = render_workspace_claude_md(
            workspace_dir=ws,
            project_root=proj,
            obsidian_vault_dir=obs,
            cli_bin=cli_bin,
            agent_name=agent_name,
            wake_word=wake_word,
        )
        claude_md.write_text(content, encoding="utf-8")

    return ws
