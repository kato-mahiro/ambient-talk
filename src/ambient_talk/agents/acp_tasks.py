"""ACP background sub-agent task manager."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from .acp_transport import (
    _CLAUDE_ALIASES,
    _AcpConnection,
    build_agent_launch,
)
from .claude_tasks import OpusTaskManager
from .permissions import PermissionRequest
from .protocol import _STREAM_LIMIT, BackgroundTask, _drain_stderr, _kill_process, _stderr_tail

class AcpTaskManager(OpusTaskManager):
    """Background task manager that drives any ACP agent (e.g. ``opencode acp``)."""

    backend_name = "acp"

    def __init__(
        self,
        command: str = "opencode acp",
        *,
        default_model: str = "",
        force_ask: bool = True,
        trust_unverified: bool = False,
        request_timeout_sec: float = 60.0,
        cwd: Path | str | None = None,
        add_dirs: list[str] | None = None,
        obsidian_vault_dir: str = "",
        cli_bin: str | None = None,
        extra_instructions: str = "",
        protected_self_root: Path | str | None = None,
        permission_timeout_sec: float = 90.0,
        on_update: Callable[[BackgroundTask], Awaitable[None]] | None = None,
        on_complete: Callable[[BackgroundTask], Awaitable[None]] | None = None,
        on_permission_request: Callable[[PermissionRequest], Awaitable[bool]] | None = None,
        on_permission_log: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(
            model=default_model or "acp",
            cwd=cwd,
            add_dirs=add_dirs,
            obsidian_vault_dir=obsidian_vault_dir,
            cli_bin=cli_bin,
            extra_instructions=extra_instructions,
            protected_self_root=protected_self_root,
            permission_timeout_sec=permission_timeout_sec,
            on_update=on_update,
            on_complete=on_complete,
            on_permission_request=on_permission_request,
            on_permission_log=on_permission_log,
        )
        self.command = command
        self.default_model = default_model
        self.force_ask = force_ask
        self.trust_unverified = trust_unverified
        self.request_timeout_sec = request_timeout_sec
        # Validate eagerly so a misconfiguration is reported at startup, not per task.
        self.argv, self.env = build_agent_launch(
            command,
            force_ask=force_ask,
            trust_unverified=trust_unverified,
        )

    def dispatch(
        self,
        goal: str,
        *,
        model: str | None = None,
        proactive: bool = False,
        resume_task_id: str | None = None,
    ) -> BackgroundTask:
        eff = (model or "").strip()
        eff_model = None if (not eff or eff.lower() in _CLAUDE_ALIASES) else eff
        return super().dispatch(
            goal, model=eff_model, proactive=proactive, resume_task_id=resume_task_id
        )

    def _log(self, msg: str) -> None:
        if self.on_permission_log:
            self.on_permission_log(msg[:500])

    async def _run_task(self, task: BackgroundTask) -> None:
        if self.on_update:
            await self.on_update(task)

        proc: asyncio.subprocess.Process | None = None
        stderr_task: asyncio.Task[str] | None = None
        conn: _AcpConnection | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *self.argv,
                cwd=str(self.cwd) if self.cwd is not None else None,
                env=self.env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=_STREAM_LIMIT,
            )
            self._procs[task.task_id] = proc
            assert proc.stderr is not None
            stderr_task = asyncio.create_task(_drain_stderr(proc.stderr))
            conn = _AcpConnection(self, task, proc)
            text = await conn.run_turn(
                self._build_prompt(task, resumed=False),
                resume_session_id=task.resume_session_id,
                resume_prompt=self._build_prompt(task, resumed=True),
            )

            if task.status == "aborted":
                return
            task.finished_at = time.monotonic()
            if conn.guard_violation:
                task.status = "failed"
                task.current_step = "安全ガードで停止"
                task.result_text = conn.guard_violation
            else:
                task.status = "completed"
                task.current_step = "done"
                task.result_text = text.strip() or "作業を完了しました。"
        except Exception as exc:
            if task.status == "aborted":
                return
            stderr_data = await _stderr_tail(stderr_task) if proc is not None and proc.returncode is not None else ""
            task.status = "failed"
            task.current_step = "exception"
            task.result_text = (conn.guard_violation if conn and conn.guard_violation else "") or str(exc)
            task.finished_at = time.monotonic()
            self._log(f"acp task {task.task_id} failed: {type(exc).__name__}: {exc} {stderr_data[-300:]}")
        finally:
            if conn is not None:
                conn.close_transport()
            if proc is not None:
                await _kill_process(proc)
            if stderr_task is not None and not stderr_task.done():
                stderr_task.cancel()
            self._procs.pop(task.task_id, None)
            fut = self._pending_futures.pop(task.task_id, None)
            if fut is not None and not fut.done():
                fut.set_result(False)
            if self.on_update:
                await self.on_update(task)
            if task.status in ("completed", "failed") and self.on_complete:
                await self.on_complete(task)

    def _build_prompt(self, task: BackgroundTask, *, resumed: bool = False) -> str:
        # ACP agents may not support systemPrompt (OpenCode v2.4.5 does not advertise it),
        # so the guard instructions are prepended to the first user message instead.
        if resumed:
            return task.goal
        if task.fallback_context:
            return (
                f"<instructions>\n{self._build_guard(task)}\n</instructions>\n\n"
                f"{task.fallback_context}\n\n[今回の追加指示]\n{task.goal}"
            )
        return f"<instructions>\n{self._build_guard(task)}\n</instructions>\n\n{task.goal}"

