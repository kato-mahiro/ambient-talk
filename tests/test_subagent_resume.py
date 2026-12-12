"""Unit tests for sub-agent multi-turn session resume (#6)."""

from __future__ import annotations

import asyncio
import json
import shlex
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ambient_talk.agents.acp_tasks import AcpTaskManager
from ambient_talk.agents.claude_tasks import OpusTaskManager
from ambient_talk.agents.protocol import (
    BackgroundTask,
    DispatchedSpec,
    SpeakStreamParser,
    extract_dispatch_tasks,
    extract_speak_segments,
)
from ambient_talk.runtime.approval import ApprovalMixin
from ambient_talk.runtime.subagents import SubagentMixin

FAKE_ACP = Path(__file__).with_name("fake_acp_agent.py")
FAKE_ACP_CMD = f"{shlex.quote(sys.executable)} {shlex.quote(str(FAKE_ACP))}"


# ---- Protocol parsing -------------------------------------------------------


def test_extract_dispatch_tasks_parses_resume_attribute():
    text = (
        "<speak>さっきの続きでテストを足すね。</speak>\n"
        '<dispatch_task resume="t01">テストを追加して</dispatch_task>\n'
        '<dispatch_task model="opus" resume="t02">リファクタリングも続けて</dispatch_task>\n'
        '<dispatch_task resume="t03" model="sonnet">lint確認して</dispatch_task>\n'
        '<dispatch_task model="sonnet">通常の調査</dispatch_task>'
    )
    specs = extract_dispatch_tasks(text)
    assert specs == [
        DispatchedSpec(goal="テストを追加して", model=None, resume_task_id="t01"),
        DispatchedSpec(goal="リファクタリングも続けて", model="opus", resume_task_id="t02"),
        DispatchedSpec(goal="lint確認して", model="sonnet", resume_task_id="t03"),
        DispatchedSpec(goal="通常の調査", model="sonnet", resume_task_id=None),
    ]


def test_speak_parser_ignores_dispatch_task_with_resume_attribute():
    raw = (
        "<speak>了解、さっきの続きを進めるね。</speak>"
        '<dispatch_task resume="t01"><speak>これは読み上げない</speak>テスト追加</dispatch_task>'
    )
    assert extract_speak_segments(raw) == ["了解、さっきの続きを進めるね。"]
    parser = SpeakStreamParser()
    out = parser.feed(raw) + parser.flush()
    assert out == ["了解、さっきの続きを進めるね。"]


# ---- Claude sub-agent resume ------------------------------------------------


class _FakeStdin:
    def __init__(self) -> None:
        self.writes: list[str] = []
        self.closed = False

    def write(self, data: bytes) -> None:
        self.writes.append(data.decode("utf-8"))

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class _FakeStream:
    def __init__(self, lines: list[str]) -> None:
        self._lines = [f"{line}\n".encode() for line in lines]

    async def readline(self) -> bytes:
        if self._lines:
            return self._lines.pop(0)
        return b""

    async def read(self, _n: int = -1) -> bytes:
        return b""


class _FakeClaudeProc:
    def __init__(self, stdout_lines: list[str]) -> None:
        self.stdin = _FakeStdin()
        self.stdout = _FakeStream(stdout_lines)
        self.stderr = _FakeStream([])
        self.returncode: int | None = None

    async def wait(self) -> int:
        self.returncode = 0
        return 0

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = 0


async def test_claude_subagent_captures_session_id_and_resumes():
    captured_cmds: list[list[str]] = []
    captured_inputs: list[dict] = []
    done: asyncio.Queue[BackgroundTask] = asyncio.Queue()

    responses = [
        [
            json.dumps({"type": "system", "subtype": "init", "session_id": "sess-claude-001"}),
            json.dumps({"type": "result", "session_id": "sess-claude-001", "result": "バグ修正完了"}),
        ],
        [
            json.dumps({"type": "system", "subtype": "init", "session_id": "sess-claude-001"}),
            json.dumps({"type": "result", "session_id": "sess-claude-001", "result": "テスト追加完了"}),
        ],
    ]

    async def fake_exec(*cmd, **_kwargs):
        captured_cmds.append(list(cmd))
        proc = _FakeClaudeProc(responses.pop(0))
        orig_write = proc.stdin.write

        def _record_write(data: bytes) -> None:
            orig_write(data)
            captured_inputs.append(json.loads(data.decode("utf-8")))

        proc.stdin.write = _record_write  # type: ignore[method-assign]
        return proc

    async def on_complete(task: BackgroundTask) -> None:
        await done.put(task)

    mgr = OpusTaskManager(model="opus", on_complete=on_complete)
    with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
        t1 = mgr.dispatch("バグを直して", model="sonnet")
        r1 = await asyncio.wait_for(done.get(), 5)
        assert r1.task_id == t1.task_id == "t01"
        assert r1.status == "completed"
        assert r1.session_id == "sess-claude-001"
        assert "--resume" not in captured_cmds[0]

        t2 = mgr.dispatch("テストも追加して", resume_task_id="t01")
        r2 = await asyncio.wait_for(done.get(), 5)
        assert r2.task_id == t2.task_id == "t02"
        assert r2.parent_task_id == "t01"
        assert r2.turn_count == 2
        assert r2.model == "sonnet"  # inherited parent's model
        assert r2.session_id == "sess-claude-001"
        assert "--resume" in captured_cmds[1]
        idx = captured_cmds[1].index("--resume")
        assert captured_cmds[1][idx + 1] == "sess-claude-001"
        assert captured_inputs[1]["message"]["content"] == "テストも追加して"


async def test_claude_subagent_fallback_handoff_when_parent_has_no_session_id():
    captured_cmds: list[list[str]] = []
    captured_inputs: list[dict] = []
    done: asyncio.Queue[BackgroundTask] = asyncio.Queue()

    async def fake_exec(*cmd, **_kwargs):
        captured_cmds.append(list(cmd))
        proc = _FakeClaudeProc([json.dumps({"type": "result", "session_id": "sess-new", "result": "再実行OK"})])
        orig_write = proc.stdin.write

        def _record_write(data: bytes) -> None:
            orig_write(data)
            captured_inputs.append(json.loads(data.decode("utf-8")))

        proc.stdin.write = _record_write  # type: ignore[method-assign]
        return proc

    async def on_complete(task: BackgroundTask) -> None:
        await done.put(task)

    mgr = OpusTaskManager(model="opus", on_complete=on_complete)
    mgr.tasks["t01"] = BackgroundTask(
        task_id="t01",
        goal="初回調査",
        model="sonnet",
        status="failed",
        result_text="タイムアウトしました",
        finished_at=time.monotonic() - 10,
        session_id=None,
    )
    mgr._seq = 1

    with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
        t2 = mgr.dispatch("もう少し絞って調べて", resume_task_id="t01")
        r2 = await asyncio.wait_for(done.get(), 5)
        assert r2.task_id == t2.task_id == "t02"
        assert r2.parent_task_id == "t01"
        assert "--resume" not in captured_cmds[0]
        sent_text = captured_inputs[0]["message"]["content"]
        assert "前回タスク t01 からの引き継ぎ" in sent_text
        assert "タイムアウトしました" in sent_text
        assert "もう少し絞って調べて" in sent_text


# ---- ACP sub-agent resume ---------------------------------------------------


def _acp_manager(tmp_path: Path, monkeypatch, scenario: str):
    log = tmp_path / f"acp_{scenario}.jsonl"
    monkeypatch.setenv("FAKE_ACP_SCENARIO", scenario)
    monkeypatch.setenv("FAKE_ACP_LOG", str(log))
    done: asyncio.Queue[BackgroundTask] = asyncio.Queue()
    logs: list[str] = []

    async def on_complete(task: BackgroundTask) -> None:
        await done.put(task)

    mgr = AcpTaskManager(
        FAKE_ACP_CMD,
        trust_unverified=True,
        request_timeout_sec=10,
        cwd=tmp_path,
        cli_bin="ambient-talk",
        on_complete=on_complete,
        on_permission_log=logs.append,
    )
    return mgr, done, log, logs


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def test_acp_subagent_resumes_with_session_load_and_ignores_replay(tmp_path, monkeypatch):
    mgr, done, log, logs = _acp_manager(tmp_path, monkeypatch, "task_resume")
    t1 = mgr.dispatch("ファイルを調査して")
    r1 = await asyncio.wait_for(done.get(), 20)
    assert r1.status == "completed"
    assert r1.task_id == t1.task_id == "t01"
    assert r1.session_id == "s1"

    log.write_text("", encoding="utf-8")
    t2 = mgr.dispatch("テストも追加して", resume_task_id="t01")
    r2 = await asyncio.wait_for(done.get(), 20)
    assert r2.status == "completed"
    assert r2.task_id == t2.task_id == "t02"
    assert r2.parent_task_id == "t01"
    assert r2.session_id == "s1"
    # Replayed history chunk "<speak>過去の履歴</speak>" and replayed rogue tool_call must be ignored
    assert r2.result_text == "完了しました"

    msgs = _read_jsonl(log)
    methods = [m.get("method") for m in msgs]
    assert methods[:3] == ["initialize", "session/load", "session/prompt"]
    assert msgs[1]["params"]["sessionId"] == "s1"
    # Resumed session sends the follow-up prompt directly without repeating <instructions>
    prompt_text = msgs[2]["params"]["prompt"][0]["text"]
    assert prompt_text == "テストも追加して"
    assert any("セッションを再開しました" in m for m in logs)


async def test_acp_subagent_falls_back_to_new_session_when_load_fails(tmp_path, monkeypatch):
    mgr, done, log, logs = _acp_manager(tmp_path, monkeypatch, "task_resume_fail")
    mgr.dispatch("初回修正")
    r1 = await asyncio.wait_for(done.get(), 20)
    assert r1.status == "completed"
    assert r1.session_id == "s1"

    log.write_text("", encoding="utf-8")
    mgr.dispatch("追加修正して", resume_task_id="t01")
    r2 = await asyncio.wait_for(done.get(), 20)
    assert r2.status == "completed"
    assert r2.parent_task_id == "t01"

    msgs = _read_jsonl(log)
    methods = [m.get("method") for m in msgs]
    assert methods[:4] == ["initialize", "session/load", "session/new", "session/prompt"]
    prompt_text = msgs[3]["params"]["prompt"][0]["text"]
    assert "前回タスク t01 からの引き継ぎ" in prompt_text
    assert "追加修正して" in prompt_text
    assert any("セッション再開に失敗したため新規作成します" in m for m in logs)


# ---- SubagentMixin orchestration --------------------------------------------


class _DummyMgr:
    def __init__(self) -> None:
        self.tasks: dict[str, BackgroundTask] = {}
        self.dispatched_calls: list[dict] = []
        self._seq = 0

    def dispatch(self, goal: str, *, model=None, proactive=False, resume_task_id=None) -> BackgroundTask:
        self._seq += 1
        tid = f"t{self._seq:02d}"
        parent = self.tasks.get(resume_task_id) if resume_task_id else None
        task = BackgroundTask(
            task_id=tid,
            goal=goal,
            model=model or (parent.model if parent else "opus"),
            proactive=proactive,
            parent_task_id=parent.task_id if parent else None,
        )
        self.tasks[tid] = task
        self.dispatched_calls.append(
            {"goal": goal, "model": model, "proactive": proactive, "resume_task_id": resume_task_id}
        )
        return task

    async def abort(self, _target: str) -> list[str]:
        return []


class _DummyHost(SubagentMixin, ApprovalMixin):
    def __init__(self) -> None:
        self.settings = SimpleNamespace(
            recent_tasks_window_sec=900.0,
            dispatch_dedup_threshold=0.6,
            dispatch_dedup_window_sec=900.0,
            agent_name="Assistant",
        )
        self.opus_manager = _DummyMgr()
        self._subagent_action_lock = asyncio.Lock()
        self._subagent_action_tasks: set[asyncio.Task] = set()
        self.logs: list[str] = []
        self.confirm_calls: list[dict] = []

    def _log(self, msg: str) -> None:
        self.logs.append(msg)

    async def _confirm_subagent_action(self, action: str, goal: str, *, self_modification: bool = False) -> bool:
        self.confirm_calls.append({"action": action, "goal": goal, "self_modification": self_modification})
        return True


async def test_subagent_mixin_resume_flow_and_guards():
    host = _DummyHost()
    now = time.monotonic()
    # Finished self-modify task (even unreported) + running task
    host.opus_manager.tasks["t01"] = BackgroundTask(
        task_id="t01",
        goal="src/ambient_talk/runtime/subagents.py を修正する",
        status="completed",
        finished_at=now - 20,
        reported=False,
        session_id="sid-1",
    )
    host.opus_manager.tasks["t02"] = BackgroundTask(
        task_id="t02",
        goal="別の調査タスク",
        status="running",
        started_at=now - 5,
    )
    host.opus_manager._seq = 2

    status_txt = host._task_status_lines()
    assert "t01 [completed" in status_txt and "継続可" in status_txt
    assert "t02 [実行中" in status_txt

    # Resuming a running task must be skipped
    await host._apply_subagent_actions(
        [],
        [DispatchedSpec(goal="続きをやって", resume_task_id="t02")],
        proactive=False,
    )
    assert host.opus_manager.dispatched_calls == []
    assert any("まだ実行中のため継続起動しません" in m for m in host.logs)

    # Resuming t01 with similar/follow-up goal is NOT blocked by dedup and inherits self_modification check
    await host._apply_subagent_actions(
        [],
        [DispatchedSpec(goal="テストも追加して", resume_task_id="t01")],
        proactive=False,
    )
    assert len(host.opus_manager.dispatched_calls) == 1
    assert host.opus_manager.dispatched_calls[0]["resume_task_id"] == "t01"
    assert host.confirm_calls[0]["self_modification"] is True
    assert "t01 の継続" in host.confirm_calls[0]["goal"]

    # Lineage shows up in task status lines
    assert "t03<-t01" in host._task_status_lines()
