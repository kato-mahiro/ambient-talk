"""Tests ensuring Claude/ACP errors and untagged replies are never misclassified as silent."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from ambient_talk.agents.acp_session import AcpMainSession
from ambient_talk.agents.claude_session import ClaudeMainSession
from ambient_talk.agents.claude_tasks import OpusTaskManager
from ambient_talk.agents.protocol import ClaudeTurnResult
from ambient_talk.config import Settings
from ambient_talk.runtime.orchestrator import AmbientOrchestrator


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


class _FakeStreamProc:
    """Minimal fake asyncio subprocess emitting pre-canned JSONL lines on stdout."""

    def __init__(self, lines: list[dict[str, object]], *, rc: int = 0) -> None:
        self.returncode: int | None = None
        self._rc = rc
        self._stdout_reader = asyncio.StreamReader()
        for item in lines:
            self._stdout_reader.feed_data((json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8"))
        self._stdout_reader.feed_eof()
        self._stderr_reader = asyncio.StreamReader()
        self._stderr_reader.feed_eof()
        self.stdout = self._stdout_reader
        self.stderr = self._stderr_reader
        self.stdin = _FakeStdin()

    async def wait(self) -> int:
        self.returncode = self._rc
        return self._rc

    def terminate(self) -> None:
        self.returncode = self._rc

    def kill(self) -> None:
        self.returncode = self._rc


class _FakeStdin:
    def __init__(self) -> None:
        self.written: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.written.append(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        return None


async def test_claude_main_raises_on_is_error_and_empty_response() -> None:
    logs: list[str] = []
    sess = ClaudeMainSession(model="sonnet", on_log=logs.append)
    auth_err_proc = _FakeStreamProc(
        [
            {
                "type": "assistant",
                "is_api_error_message": True,
                "error": "authentication_failed",
                "message": {
                    "content": [
                        {
                            "type": "text",
                            "text": "Failed to authenticate: OAuth session expired and could not be refreshed",
                        }
                    ]
                },
            },
            {
                "type": "result",
                "is_error": True,
                "terminal_reason": "api_error",
                "subtype": "success",
                "result": "Failed to authenticate: OAuth session expired and could not be refreshed",
            },
        ],
        rc=1,
    )
    sess._proc = auth_err_proc  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="Failed to authenticate"):
        await sess.send("もしもし")
    assert any("[CLAUDE API ERR]" in line for line in logs)

    # Empty result must also raise instead of becoming silent
    empty_proc = _FakeStreamProc([{"type": "result", "is_error": False, "result": ""}], rc=0)
    sess._proc = empty_proc  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="empty response"):
        await sess.send("もしもし")


async def test_claude_subagent_marks_is_error_as_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    done: asyncio.Queue = asyncio.Queue()

    async def _on_complete(task):  # type: ignore[no-untyped-def]
        await done.put(task)

    fake_proc = _FakeStreamProc(
        [
            {
                "type": "result",
                "is_error": True,
                "terminal_reason": "api_error",
                "result": "Failed to authenticate: OAuth session expired",
            }
        ],
        rc=1,
    )

    async def _fake_exec(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    logs: list[str] = []
    mgr = OpusTaskManager(on_complete=_on_complete, on_permission_log=logs.append)
    mgr.dispatch("何か確認して")
    finished = await asyncio.wait_for(done.get(), timeout=5.0)
    assert finished.status == "failed"
    assert "Failed to authenticate" in finished.result_text
    assert any("API error" in line for line in logs)


async def test_acp_main_raises_on_error_stop_reason_or_empty_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs: list[str] = []
    sess = AcpMainSession("fake-acp", trust_unverified=True, on_log=logs.append)
    sess.session_id = "ses_test"
    monkeypatch.setattr(sess, "_ensure_started", AsyncMock(return_value=None))

    # 1) Non-normal stopReason (e.g. refusal/error)
    monkeypatch.setattr(sess, "request", AsyncMock(return_value={"stopReason": "refusal"}))
    with pytest.raises(RuntimeError, match="ACP stopReason=refusal"):
        await sess.send("もしもし")

    # 2) Explicit isError flag
    monkeypatch.setattr(
        sess,
        "request",
        AsyncMock(return_value={"stopReason": "end_turn", "isError": True, "error": "token expired"}),
    )
    with pytest.raises(RuntimeError, match="token expired"):
        await sess.send("もしもし")

    # 3) Empty response with end_turn
    monkeypatch.setattr(sess, "request", AsyncMock(return_value={"stopReason": "end_turn"}))
    with pytest.raises(RuntimeError, match="empty response"):
        await sess.send("もしもし")


async def test_turn_handler_reports_errors_and_untagged_replies_without_calling_them_silent(
    tmp_path: Path,
) -> None:
    logs: list[str] = []
    chats: list[tuple[str, str, str]] = []
    orch = AmbientOrchestrator(
        _settings(),
        use_camera=False,
        use_mic=False,
        workspace_dir=tmp_path / "ws",
        work_dir=tmp_path / "proj" if (tmp_path / "proj").mkdir() or True else None,
        on_log=logs.append,
        on_chat=lambda r, s, t: chats.append((r, s, t)),
    )

    # Case 1: Backend raises API/auth error -> logged & shown in chat, never "聞き流し"
    orch.claude_main.send = AsyncMock(side_effect=RuntimeError("OAuth session expired"))  # type: ignore[method-assign]
    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="もしもし",
        is_manual=True,
        forced_action=None,
        faces=[],
        ai_speaking=False,
        now_ts=1.0,
    )
    assert any("[AGENT ERR]" in m and "OAuth session expired" in m for m in logs)
    assert any(s == "ERR" and "OAuth session expired" in t for _, s, t in chats)
    assert not any("聞き流し" in m for m in logs)

    # Case 2: Backend returns untagged raw text (no <speak>, no <silent/>) -> WARN, not "聞き流し"
    logs.clear()
    chats.clear()
    orch.claude_main.send = AsyncMock(  # type: ignore[method-assign]
        return_value=ClaudeTurnResult(
            session_id="s1",
            full_text="Rate limit exceeded",
            spoken_segments=[],
            is_silent=False,
        )
    )
    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="もしもし",
        is_manual=True,
        forced_action=None,
        faces=[],
        ai_speaking=False,
        now_ts=2.0,
    )
    assert any("応答異常" in m and "Rate limit exceeded" in m for m in logs)
    assert any(s == "WARN" and "Rate limit exceeded" in t for _, s, t in chats)
    assert not any("聞き流し" in m for m in logs)

    # Case 3: Explicit <silent/> is still classified as "聞き流し"
    logs.clear()
    chats.clear()
    orch.claude_main.send = AsyncMock(  # type: ignore[method-assign]
        return_value=ClaudeTurnResult(
            session_id="s1",
            full_text="<silent/>",
            spoken_segments=[],
            is_silent=True,
        )
    )
    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="うーん、どうしようかな",
        is_manual=True,
        forced_action=None,
        faces=[],
        ai_speaking=False,
        now_ts=3.0,
    )
    assert any("聞き流し" in m for m in logs)
    assert not any("応答異常" in m for m in logs)
