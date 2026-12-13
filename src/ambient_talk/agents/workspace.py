"""Workspace & target project directory resolution (~/.ambient-talk/)."""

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


def ensure_workspace_dir(workspace_dir: str | Path) -> Path:
    """Ensure the agent-agnostic workspace directory (e.g. ~/.ambient-talk) exists."""
    ws = Path(os.path.abspath(os.path.expanduser(str(workspace_dir))))
    ws.mkdir(parents=True, exist_ok=True)
    return ws
