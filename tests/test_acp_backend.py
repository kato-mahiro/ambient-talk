"""ACP background-task backend against a fake ACP agent (no real model calls)."""

import asyncio
import json
import shlex
import sys
from pathlib import Path

import pytest

from ambient_talk.agents.acp_session import AcpMainSession
from ambient_talk.agents.acp_tasks import AcpTaskManager
from ambient_talk.agents.acp_transport import (
    AcpUnsafeConfigError,
    acp_tool_to_host,
    build_agent_launch,
    opencode_no_tools_config,
)

FAKE = Path(__file__).with_name("fake_acp_agent.py")
FAKE_CMD = f"{shlex.quote(sys.executable)} {shlex.quote(str(FAKE))}"


# ---- launch / safety configuration -------------------------------------------------


def test_opencode_gets_ask_overlay():
    argv, env = build_agent_launch("opencode acp", base_env={})
    assert argv == ["opencode", "acp"]
    rules = json.loads(env["OPENCODE_CONFIG_CONTENT"])["permissions"]
    assert rules[0] == {"action": "*", "resource": "*", "effect": "ask"}
    assert {"action": "read", "resource": "*.env", "effect": "deny"} in rules


def test_opencode_without_force_ask_is_refused():
    with pytest.raises(AcpUnsafeConfigError):
        build_agent_launch("opencode acp", force_ask=False, base_env={})


def test_opencode_remote_server_is_refused():
    with pytest.raises(AcpUnsafeConfigError):
        build_agent_launch("opencode --server http://x acp", base_env={})


def test_existing_config_content_is_not_overwritten():
    with pytest.raises(AcpUnsafeConfigError):
        build_agent_launch("opencode acp", base_env={"OPENCODE_CONFIG_CONTENT": "{}"})


def test_unknown_agent_requires_explicit_trust():
    with pytest.raises(AcpUnsafeConfigError):
        build_agent_launch("gemini --acp", base_env={})
    argv, _ = build_agent_launch("gemini --acp", trust_unverified=True, base_env={})
    assert argv == ["gemini", "--acp"]


def test_tool_mapping():
    assert acp_tool_to_host({"kind": "execute", "rawInput": {"command": "ls"}}) == ("Bash", {"command": "ls"})
    assert acp_tool_to_host({"kind": "edit", "rawInput": {"filePath": "/etc/x"}}) == ("Edit", {"file_path": "/etc/x"})
    name, inp = acp_tool_to_host({"kind": "delete", "locations": [{"path": "/tmp/a"}]})
    assert name == "Bash" and inp["command"].startswith("rm ")
    assert acp_tool_to_host({"kind": "read", "locations": [{"path": "/a"}]})[0] == "Read"
    assert acp_tool_to_host({"kind": "other", "title": "external_directory"})[0] == "acp:external_directory"


# ---- end-to-end with the fake agent -------------------------------------------------


def _manager(tmp_path, monkeypatch, scenario, *, approve=None, model=""):
    log = tmp_path / "agent_log.jsonl"
    monkeypatch.setenv("FAKE_ACP_SCENARIO", scenario)
    monkeypatch.setenv("FAKE_ACP_LOG", str(log))
    done: asyncio.Queue = asyncio.Queue()
    perms: list = []

    async def on_complete(task):
        await done.put(task)

    async def on_update(task):
        if task.status == "aborted":
            await done.put(task)

    async def on_perm(req):
        perms.append(req)
        if approve is None:
            return await asyncio.sleep(3600)
        return approve

    mgr = AcpTaskManager(
        FAKE_CMD,
        default_model=model,
        trust_unverified=True,
        request_timeout_sec=10,
        cwd=tmp_path,
        cli_bin="ambient-talk",
        on_update=on_update,
        on_complete=on_complete,
        on_permission_request=on_perm,
    )
    return mgr, done, perms, log


def _sent(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


async def test_completes_with_streamed_text_and_model(tmp_path, monkeypatch):
    mgr, done, perms, log = _manager(tmp_path, monkeypatch, "ok", model="opencode-go/x")
    task = mgr.dispatch("ノートを要約して", model="opus")
    assert task.model == "opencode-go/x"  # Claude alias -> ACP default model
    finished = await asyncio.wait_for(done.get(), 20)
    assert finished.status == "completed"
    assert finished.result_text == "完了しました"
    assert perms == []  # `ls` is auto-allowed by the host policy
    msgs = _sent(log)
    methods = [m.get("method") for m in msgs]
    assert methods[:4] == ["initialize", "session/new", "session/set_config_option", "session/prompt"]
    assert msgs[2]["params"]["value"] == "opencode-go/x"
    prompt_text = msgs[3]["params"]["prompt"][0]["text"]
    assert "ノートを要約して" in prompt_text and "バックグラウンドのサブエージェント" in prompt_text
    assert msgs[0]["params"]["clientCapabilities"]["terminal"] is False


async def test_no_model_option_when_default(tmp_path, monkeypatch):
    mgr, done, _, log = _manager(tmp_path, monkeypatch, "ok")
    mgr.dispatch("x")
    assert (await asyncio.wait_for(done.get(), 20)).status == "completed"
    assert "session/set_config_option" not in [m.get("method") for m in _sent(log)]


@pytest.mark.parametrize("approve,expected", [(True, "selected:once"), (False, "selected:reject")])
async def test_permission_goes_to_voice_approval(tmp_path, monkeypatch, approve, expected):
    mgr, done, perms, _ = _manager(tmp_path, monkeypatch, "ask", approve=approve)
    mgr.dispatch("消して")
    finished = await asyncio.wait_for(done.get(), 20)
    assert finished.status == "completed"
    assert len(perms) == 1 and perms[0].tool_name == "Bash" and "rm notes.txt" in perms[0].detail
    assert f"outcome={expected}" in finished.result_text


async def test_hard_deny_never_reaches_user(tmp_path, monkeypatch):
    mgr, done, perms, _ = _manager(tmp_path, monkeypatch, "hard_deny", approve=True)
    mgr.dispatch("x")
    finished = await asyncio.wait_for(done.get(), 20)
    assert perms == []
    assert "outcome=selected:reject" in finished.result_text


async def test_unapproved_dangerous_tool_kills_task(tmp_path, monkeypatch):
    logs: list[str] = []
    mgr, done, _, _ = _manager(tmp_path, monkeypatch, "rogue")
    mgr.on_permission_log = logs.append
    mgr.dispatch("x")
    finished = await asyncio.wait_for(done.get(), 20)
    assert finished.status == "failed"
    assert "承認していない操作" in finished.result_text
    assert any("ACP GUARD" in m for m in logs)


async def test_abort_while_waiting_for_approval(tmp_path, monkeypatch):
    mgr, done, perms, _ = _manager(tmp_path, monkeypatch, "wait_permission")
    task = mgr.dispatch("x")
    for _ in range(200):
        if perms:
            break
        await asyncio.sleep(0.05)
    assert perms, "permission request never arrived"
    assert await mgr.abort(task.task_id) == [task.task_id]
    finished = await asyncio.wait_for(done.get(), 20)
    assert finished.status == "aborted"
    await asyncio.sleep(0.2)
    assert not mgr._procs


def test_module_exports_backend_name():
    assert AcpTaskManager.backend_name == "acp"


# ---- orchestrator wiring -------------------------------------------------------------


def _orch(tmp_path, **kw):
    from ambient_talk.config import Settings
    from ambient_talk.runtime.orchestrator import AmbientOrchestrator

    settings = Settings(
        _env_file=None,  # never depend on the developer's .env
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path / "ws"),
        **kw,
    )
    return AmbientOrchestrator(settings, use_camera=False, use_mic=False)


def test_default_backend_stays_claude(tmp_path):
    orch = _orch(tmp_path)
    assert type(orch.opus_manager).__name__ == "OpusTaskManager"
    assert orch._backend_notice == ""


def test_acp_backend_selected(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising=False)
    orch = _orch(tmp_path, sub_backend="acp", acp_command="opencode acp", acp_model="opencode-go/x")
    assert isinstance(orch.opus_manager, AcpTaskManager)
    assert "OPENCODE_CONFIG_CONTENT" in orch.opus_manager.env
    assert "[ACP]" in orch._backend_notice


def test_unsafe_acp_config_falls_back_to_claude(tmp_path):
    orch = _orch(tmp_path, sub_backend="acp", acp_command="opencode acp", acp_force_ask=False)
    assert type(orch.opus_manager).__name__ == "OpusTaskManager"
    assert "無効化" in orch._backend_notice


def test_default_main_stays_claude(tmp_path):
    orch = _orch(tmp_path)
    assert type(orch.claude_main).__name__ == "ClaudeMainSession"
    assert orch._main_notice == ""


def test_acp_main_selected(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising=False)
    orch = _orch(tmp_path, main_backend="acp", acp_command="opencode acp", acp_model="opencode-go/x")
    assert isinstance(orch.claude_main, AcpMainSession)
    assert orch.claude_main.model == "opencode-go/x"
    assert orch.main_model_label == "acp:opencode-go/x"
    rules = json.loads(orch.claude_main.env["OPENCODE_CONFIG_CONTENT"])["permissions"]
    assert rules == [{"action": "*", "resource": "*", "effect": "deny"}]
    # acp_main_model overrides acp_model
    orch2 = _orch(tmp_path, main_backend="acp", acp_command="opencode acp", acp_model="a", acp_main_model="b")
    assert orch2.claude_main.model == "b"


def test_unsafe_acp_main_falls_back_to_claude(tmp_path):
    orch = _orch(tmp_path, main_backend="acp", acp_command="gemini --acp")
    assert type(orch.claude_main).__name__ == "ClaudeMainSession"
    assert "無効化" in orch._main_notice


# ---- main (conversational) session -------------------------------------------------


def _main_session(tmp_path, monkeypatch, scenario, **kw):
    log = tmp_path / "main.log"
    monkeypatch.setenv("FAKE_ACP_SCENARIO", scenario)
    monkeypatch.setenv("FAKE_ACP_LOG", str(log))
    sess = AcpMainSession(
        FAKE_CMD,
        system_prompt="SYSTEM-RULES",
        cwd=tmp_path,
        session_store_path=tmp_path / "session-acp.json",
        trust_unverified=True,
        request_timeout_sec=10,
        **kw,
    )
    return sess, log


def _logged(log):
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def test_opencode_main_gets_deny_all_overlay():
    _, env = build_agent_launch("opencode acp", base_env={}, overlay=opencode_no_tools_config())
    rules = json.loads(env["OPENCODE_CONFIG_CONTENT"])["permissions"]
    assert rules == [{"action": "*", "resource": "*", "effect": "deny"}]


def test_main_session_streams_speak_and_persists(tmp_path, monkeypatch):
    async def run():
        sess, log = _main_session(tmp_path, monkeypatch, "main", model="m-1")
        spoken: list[str] = []

        async def on_speak(p):
            spoken.append(p)

        r1 = await sess.send("一回目", on_speak=on_speak)
        r2 = await sess.send("二回目", on_speak=on_speak)
        await sess.close()
        return sess, log, spoken, r1, r2

    _, log, spoken, r1, _ = asyncio.run(run())
    assert "".join(r1.spoken_segments) == "こんにちは、今日はいい天気ですね。"
    assert r1.spoken_segments and not r1.is_silent and not r1.cancelled
    assert "".join(spoken).count("こんにちは") == 2
    msgs = _logged(log)
    prompts = [m["params"]["prompt"][0]["text"] for m in msgs if m.get("method") == "session/prompt"]
    assert prompts[0].startswith("<instructions>\nSYSTEM-RULES") and prompts[0].endswith("一回目")
    assert prompts[1] == "二回目"  # instructions only on the first turn of a session
    assert sum(1 for m in msgs if m.get("method") == "initialize") == 1  # one persistent process
    assert any(m.get("method") == "session/set_config_option" and m["params"]["value"] == "m-1" for m in msgs)
    saved = json.loads((tmp_path / "session-acp.json").read_text(encoding="utf-8"))
    assert saved["session_id"] == "s1"


def test_main_session_resumes_saved_session(tmp_path, monkeypatch):
    # Pre-seed a saved session whose instructions_hash already matches -> no redundant resend.
    probe, _ = _main_session(tmp_path, monkeypatch, "main")
    matching_hash = probe._instructions_hash()
    (tmp_path / "session-acp.json").write_text(
        json.dumps({"session_id": "s1", "command": FAKE_CMD, "instructions_hash": matching_hash}),
        encoding="utf-8",
    )

    async def run():
        sess, log = _main_session(tmp_path, monkeypatch, "main")
        r = await sess.send("続き")
        await sess.close()
        return log, r

    log, r = asyncio.run(run())
    msgs = _logged(log)
    assert any(m.get("method") == "session/load" for m in msgs)
    assert not any(m.get("method") == "session/new" for m in msgs)
    prompts = [m["params"]["prompt"][0]["text"] for m in msgs if m.get("method") == "session/prompt"]
    assert prompts == ["続き"]  # resumed session already has matching instructions
    assert "過去の履歴" not in r.full_text  # replayed history is not part of the reply


def test_main_session_resends_instructions_when_prompt_changed(tmp_path, monkeypatch):
    # Legacy or stale saved session (different/missing instructions_hash) must re-inject updated instructions.
    (tmp_path / "session-acp.json").write_text(
        json.dumps({"session_id": "s1", "command": FAKE_CMD, "instructions_hash": "oldhash"}),
        encoding="utf-8",
    )

    async def run():
        sess, log = _main_session(tmp_path, monkeypatch, "main")
        await sess.send("ひらがなテスト")
        await sess.send("二回目")
        await sess.close()
        return sess, log

    sess, log = asyncio.run(run())
    msgs = _logged(log)
    assert any(m.get("method") == "session/load" for m in msgs)
    assert not any(m.get("method") == "session/new" for m in msgs)
    prompts = [m["params"]["prompt"][0]["text"] for m in msgs if m.get("method") == "session/prompt"]
    assert prompts[0].startswith("<instructions>\n※システム指示・応答方針が更新されました。")
    assert "SYSTEM-RULES" in prompts[0]
    assert prompts[0].endswith("ひらがなテスト")
    assert prompts[1] == "二回目"
    saved = json.loads((tmp_path / "session-acp.json").read_text(encoding="utf-8"))
    assert saved["instructions_hash"] == sess._instructions_hash()


def test_main_session_falls_back_to_new_when_load_fails(tmp_path, monkeypatch):
    (tmp_path / "session-acp.json").write_text(json.dumps({"session_id": "gone", "command": FAKE_CMD}), encoding="utf-8")

    async def run():
        sess, log = _main_session(tmp_path, monkeypatch, "main")
        await sess.send("やあ")
        await sess.close()
        return log

    msgs = _logged(asyncio.run(run()))
    assert any(m.get("method") == "session/new" for m in msgs)
    prompts = [m["params"]["prompt"][0]["text"] for m in msgs if m.get("method") == "session/prompt"]
    assert prompts[0].startswith("<instructions>")


def test_main_session_rejects_tool_permission(tmp_path, monkeypatch):
    async def run():
        sess, _ = _main_session(tmp_path, monkeypatch, "main_ask")
        r = await sess.send("ls して")
        await sess.close()
        return r

    r = asyncio.run(run())
    assert r.is_silent
    assert "reject" in r.full_text


def test_main_session_approves_readonly_permission_only(tmp_path, monkeypatch):
    sess, _ = _main_session(tmp_path, monkeypatch, "main", readonly_tools=True)
    sent: list[dict] = []

    async def fake_write(msg):
        sent.append(msg)

    sess._write = fake_write
    options = [
        {"optionId": "once", "kind": "allow_once"},
        {"optionId": "reject", "kind": "reject_once"},
    ]

    def req(rid, call):
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "method": "session/request_permission",
            "params": {"sessionId": "s1", "toolCall": call, "options": options},
        }

    read_call = {"toolCallId": "r1", "title": "read", "kind": "read", "locations": [{"path": "/a"}]}
    bash_call = {"toolCallId": "r2", "title": "bash", "kind": "execute", "rawInput": {"command": "ls"}}
    env_call = {"toolCallId": "r3", "title": "read", "kind": "read", "locations": [{"path": "/home/u/.env"}]}
    for rid, call in ((1, read_call), (2, bash_call), (3, env_call)):
        asyncio.run(sess._handle_request(req(rid, call)))

    assert sent[0]["result"]["outcome"] == {"outcome": "selected", "optionId": "once"}
    assert sent[1]["result"]["outcome"] == {"outcome": "selected", "optionId": "reject"}
    assert sent[2]["result"]["outcome"] == {"outcome": "selected", "optionId": "reject"}


def test_main_session_barge_in_cancel(tmp_path, monkeypatch):
    async def run():
        sess, log = _main_session(tmp_path, monkeypatch, "main_cancel")
        spoken: list[str] = []

        async def on_speak(p):
            spoken.append(p)
            asyncio.get_running_loop().call_soon(lambda: asyncio.ensure_future(sess.cancel_current()))

        r = await sess.send("話して", on_speak=on_speak)
        alive = sess.proc.returncode is None
        await sess.close()
        return r, log, alive

    r, log, alive = asyncio.run(run())
    assert r.cancelled and r.spoken_segments == []
    assert alive  # cancel keeps the persistent process
    assert any(m.get("method") == "session/cancel" for m in _logged(log))
