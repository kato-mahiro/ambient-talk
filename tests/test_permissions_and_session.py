"""Tests for persistent Claude sessions, tool permission policy, and voice approval."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from ambient_talk.agents.claude_session import ClaudeMainSession, resolve_persistent_session
from ambient_talk.agents.permissions import (
    PermissionRequest,
    classify_tool_permission,
    parse_voice_approval,
)
from ambient_talk.agents.workspace import ensure_claude_workspace
from ambient_talk.config import Settings
from ambient_talk.runtime.orchestrator import AmbientOrchestrator


def test_classify_tool_permission_policy():
    # Normal reads, Obsidian edits, and standard bash commands -> auto-allow
    assert classify_tool_permission("Read", {"file_path": "/tmp/vault/Notes/a.md"}).action == "allow"
    assert classify_tool_permission("Edit", {"file_path": "/tmp/vault/Notes/daily.md"}).action == "allow"
    assert classify_tool_permission("Write", {"file_path": "/tmp/hello.txt"}).action == "allow"
    assert classify_tool_permission("Bash", {"command": "ls -la /tmp/vault"}).action == "allow"
    assert classify_tool_permission("Bash", {"command": "git status"}).action == "allow"
    assert classify_tool_permission("Bash", {"command": "rg TODO /tmp/vault"}).action == "allow"

    # Deletion, sudo, external push/send, sensitive file writes -> ask user
    assert classify_tool_permission("Bash", {"command": "rm /tmp/old_note.txt"}).action == "ask"
    assert classify_tool_permission("Bash", {"command": "sudo systemctl restart pipewire"}).action == "ask"
    assert classify_tool_permission("Bash", {"command": "git push origin main"}).action == "ask"
    assert classify_tool_permission("Bash", {"command": "curl -X POST https://example.com/hook -d '{}'"}).action == "ask"
    assert classify_tool_permission("Edit", {"file_path": "/tmp/project/.env"}).action == "ask"
    assert classify_tool_permission("Write", {"file_path": "/etc/hosts"}).action == "ask"
    # .env.example is safe to edit without prompt
    assert classify_tool_permission("Edit", {"file_path": "/tmp/project/.env.example"}).action == "allow"

    # Catastrophic commands / omarchy system directory -> hard-deny
    assert classify_tool_permission("Bash", {"command": "rm -rf /"}).action == "deny"
    assert classify_tool_permission("Bash", {"command": "rm -rf ~"}).action == "deny"
    assert classify_tool_permission("Bash", {"command": "mkfs.ext4 /dev/sda1"}).action == "deny"
    assert classify_tool_permission("Edit", {"file_path": "/usr/share/omarchy/config.conf"}).action == "deny"


def test_parse_voice_approval():
    # Clear allow
    assert parse_voice_approval("いいよ") == "allow"
    assert parse_voice_approval("許可して") == "allow"
    assert parse_voice_approval("お願い") == "allow"
    assert parse_voice_approval("OK") == "allow"
    assert parse_voice_approval("はい。") == "allow"

    # Clear deny
    assert parse_voice_approval("だめ") == "deny"
    assert parse_voice_approval("やめて") == "deny"
    assert parse_voice_approval("キャンセルして") == "deny"
    assert parse_voice_approval("いや、だめだよ") == "deny"

    # Questions or normal sentences -> None (pass through to Claude)
    assert parse_voice_approval("どのファイルを消すの？") is None
    assert parse_voice_approval("それ消して大丈夫か確認して？") is None
    assert parse_voice_approval("ちょっと詳しくコマンドを教えて") is None


def test_persistent_session_store_and_cli_flags(tmp_path: Path):
    store = tmp_path / "claude_session.json"

    # 1. First run creates and saves a new UUID
    sid1, resume1 = resolve_persistent_session(store_path=store)
    assert sid1 is not None
    assert resume1 is False
    assert store.exists()

    sess1 = ClaudeMainSession(model="sonnet", session_store_path=store, session_name="dory-main")
    assert sess1.session_id == sid1
    cmd1 = sess1._build_cmd()
    assert "--session-id" in cmd1
    assert sid1 in cmd1
    assert "--system-prompt-snapshot" in cmd1
    assert "off" in cmd1

    # 2. Marking persisted switches future restarts to --resume
    sess1._mark_session_persisted(sid1)
    cmd_resumed = sess1._build_cmd()
    assert "--resume" in cmd_resumed
    assert sid1 in cmd_resumed

    # 3. Reset creates a different UUID
    sid2, resume2 = resolve_persistent_session(store_path=store, reset=True)
    assert sid2 is not None and sid2 != sid1
    assert resume2 is False

    # 4. Explicit display name always uses --resume
    sess_named = ClaudeMainSession(model="sonnet", session_id="my-existing-session")
    cmd_named = sess_named._build_cmd()
    assert "--resume" in cmd_named
    assert "my-existing-session" in cmd_named


@pytest.mark.asyncio
async def test_voice_permission_approval_flow_and_owner_guard(tmp_path: Path):
    settings = Settings(
        ai_gateway_api_key="",
        soniox_api_key="",
        data_dir=str(tmp_path),
        claude_workspace_dir=str(tmp_path / "ws"),
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    orch.tts.enqueue = AsyncMock()  # type: ignore[method-assign]

    # Safety guard checks
    tv_faces = [{"face_id": "face_001", "is_owner_face": False, "mouth_moving": False}]
    assert orch._is_owner_voice_authorized(tv_faces, is_manual=False)[0] is False

    owner_quiet = [{"face_id": "face_owner", "is_owner_face": True, "mouth_moving": False}]
    assert orch._is_owner_voice_authorized(owner_quiet, is_manual=False)[0] is True

    bystander_faces = [
        {"face_id": "face_owner", "is_owner_face": True, "mouth_moving": False},
        {"face_id": "face_001", "is_owner_face": False, "mouth_moving": True},
    ]
    assert orch._is_owner_voice_authorized(bystander_faces, is_manual=False)[0] is False

    owner_talking = [{"face_id": "face_owner", "is_owner_face": True, "mouth_moving": True}]
    assert orch._is_owner_voice_authorized(owner_talking, is_manual=False)[0] is True
    assert orch._is_owner_voice_authorized(tv_faces, is_manual=True)[0] is True

    # End-to-end pending permission resolution
    loop = asyncio.get_running_loop()
    req = PermissionRequest(
        request_id="req-1",
        task_id="t01",
        tool_name="Bash",
        tool_input={"command": "rm /tmp/demo.txt"},
        reason="ファイル削除コマンド",
        spoken_summary="ファイルを削除するコマンドを実行してもいい？",
        detail="Bash: rm /tmp/demo.txt",
        future=loop.create_future(),
    )

    waiter = asyncio.create_task(orch._on_permission_request(req))
    await asyncio.sleep(0.02)
    assert orch.active_permission is req
    assert orch.get_status().pending_permission is req

    resolved = await orch.resolve_permission(True, source="voice:S1", speak_ack=True)
    assert resolved is True
    assert await waiter is True
    assert orch.active_permission is None


def test_workspace_bootstrap_creates_and_preserves_claude_md(tmp_path: Path):
    ws = tmp_path / "agent_home"
    created = ensure_claude_workspace(ws, obsidian_vault_dir=tmp_path / "vault")
    assert created == ws.resolve()
    claude_md = ws / "CLAUDE.md"
    assert claude_md.exists()
    content = claude_md.read_text(encoding="utf-8")
    assert "ドロシー" in content
    assert "db-recent" in content
    assert str((tmp_path / "vault").resolve()) in content

    # User edits must be preserved on subsequent startups
    claude_md.write_text(content + "\n- カスタムルール: 関西弁禁止\n", encoding="utf-8")
    ensure_claude_workspace(ws, obsidian_vault_dir=tmp_path / "vault")
    assert "カスタムルール: 関西弁禁止" in claude_md.read_text(encoding="utf-8")

    # Orchestrator wires workspace cwd into both main and sub-agent
    settings = Settings(ai_gateway_api_key="", soniox_api_key="", claude_workspace_dir=str(ws))
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    assert orch.workspace_dir == ws.resolve()
    assert orch.claude_main.cwd == ws.resolve()
    assert orch.opus_manager.cwd == ws.resolve()
    assert orch.claude_main.session_store_path == ws.resolve() / "session.json"
