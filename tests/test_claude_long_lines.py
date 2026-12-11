"""stream-json lines over 64 KiB must not break either reader."""

import asyncio
import sys

from ambient_talk.agents import claude_session, claude_tasks

_FAKE_CLI = """
import json, sys
sys.stdin.readline()
sys.stderr.write("e" * 300000)  # more than a pipe buffer
sys.stderr.flush()
big = "x" * 200000
print(json.dumps({"type": "user", "pad": big}))
print(json.dumps({"type": "result", "result": "<silent/>" + big}), flush=True)
"""


def _patch_spawn(monkeypatch):
    real = asyncio.create_subprocess_exec

    async def fake(*_cmd, **kwargs):
        return await real(sys.executable, "-c", _FAKE_CLI, **kwargs)

    monkeypatch.setattr(claude_session.asyncio, "create_subprocess_exec", fake)
    monkeypatch.setattr(claude_tasks.asyncio, "create_subprocess_exec", fake)


def test_main_session_reads_long_line(monkeypatch):
    _patch_spawn(monkeypatch)

    async def run():
        session = claude_session.ClaudeMainSession()
        try:
            return await asyncio.wait_for(session.send("hi"), timeout=20)
        finally:
            await session.close()

    assert len(asyncio.run(run()).full_text) > 200000


def test_background_task_reads_long_line(monkeypatch):
    _patch_spawn(monkeypatch)

    async def run():
        manager = claude_tasks.OpusTaskManager()
        task = manager.dispatch("hi")
        await asyncio.wait_for(asyncio.gather(*manager._runners), timeout=20)
        return task

    task = asyncio.run(run())
    assert task.status == "completed"
    assert len(task.result_text) > 200000
