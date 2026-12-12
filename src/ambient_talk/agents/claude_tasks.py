"""Asynchronous Claude Code background sub-agent task manager with tool approval."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from .permissions import PermissionRequest, classify_tool_permission
from .protocol import (
    _STREAM_LIMIT,
    BackgroundTask,
    _drain_stderr,
    _expand_valid_dirs,
    _kill_process,
    _stderr_tail,
    _summarize_tool_use,
)
from .workspace import detect_cli_executable, detect_project_root

class OpusTaskManager:
    """Runs asynchronous sub-agent tasks in the background with PC access & voice/TUI tool approval."""

    def __init__(
        self,
        model: str = "opus",
        *,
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
        self.model = model
        self.cwd: Path | None = Path(os.path.abspath(os.path.expanduser(str(cwd)))) if cwd is not None else None
        self.add_dirs = _expand_valid_dirs(add_dirs)
        self.obsidian_vault_dir = (
            os.path.abspath(os.path.expanduser(obsidian_vault_dir)) if obsidian_vault_dir.strip() else ""
        )
        self.cli_bin = cli_bin or detect_cli_executable(detect_project_root())
        self.extra_instructions = extra_instructions.strip()
        self.protected_self_root: Path | None = (
            Path(os.path.abspath(os.path.expanduser(str(protected_self_root))))
            if protected_self_root is not None
            else None
        )
        self.permission_timeout_sec = permission_timeout_sec
        self.on_update = on_update
        self.on_complete = on_complete
        self.on_permission_request = on_permission_request
        self.on_permission_log = on_permission_log
        self._seq = 0
        self.tasks: dict[str, BackgroundTask] = {}
        self._procs: dict[str, asyncio.subprocess.Process] = {}
        self._runners: set[asyncio.Task[None]] = set()
        self._pending_futures: dict[str, asyncio.Future[bool]] = {}

    @property
    def running_tasks(self) -> list[BackgroundTask]:
        return [t for t in self.tasks.values() if t.status == "running"]

    @property
    def pending_reports(self) -> list[BackgroundTask]:
        return [t for t in self.tasks.values() if t.status in ("completed", "failed") and not t.reported]

    def _resolve_resume(self, resume_task_id: str | None) -> tuple[BackgroundTask | None, str | None, str]:
        """Resolve a previous task to continue, returning (parent, session_id, fallback_context)."""
        rid = (resume_task_id or "").strip()
        if not rid:
            return None, None, ""
        parent = self.tasks.get(rid)
        if parent is None:
            if self.on_permission_log:
                self.on_permission_log(
                    f"[SUBAGENT] resume 対象のタスク {rid} が見つからないため新規セッションで実行します"
                )
            return None, None, ""
        if parent.status == "running":
            if self.on_permission_log:
                self.on_permission_log(
                    f"[SUBAGENT] {rid} はまだ実行中のため既存セッションへ接続せず新規セッションで実行します"
                )
            return None, None, ""
        parent_sid = (parent.session_id or "").strip() or None
        prev_result = (parent.result_text or "").strip()[:800]
        fallback_context = (
            f"[前回タスク {parent.task_id} からの引き継ぎ（status={parent.status}）]\n"
            f"前回の指示: {parent.goal}\n"
            f"前回の結果: {prev_result or '(なし)'}"
        )
        return parent, parent_sid, fallback_context

    def dispatch(
        self,
        goal: str,
        *,
        model: str | None = None,
        proactive: bool = False,
        resume_task_id: str | None = None,
    ) -> BackgroundTask:
        self._seq += 1
        task_id = f"t{self._seq:02d}"
        parent, resume_sid, fallback_ctx = self._resolve_resume(resume_task_id)
        eff_model = model or (parent.model if parent is not None else self.model)
        task = BackgroundTask(
            task_id=task_id,
            goal=goal,
            model=eff_model,
            proactive=proactive,
            parent_task_id=parent.task_id if parent is not None else None,
            resume_session_id=resume_sid,
            fallback_context=fallback_ctx,
            turn_count=(parent.turn_count + 1) if parent is not None else 1,
        )
        self.tasks[task_id] = task
        runner = asyncio.create_task(self._run_task(task))
        self._runners.add(runner)
        runner.add_done_callback(self._runners.discard)
        return task

    async def abort(self, target: str) -> list[str]:
        stopped: list[str] = []
        if target.lower() == "all":
            ids = [
                tid
                for tid, t in self.tasks.items()
                if tid in self._procs or (t.status in ("running", "completed", "failed") and not t.reported)
            ]
        else:
            ids = [target]

        for tid in ids:
            fut = self._pending_futures.pop(tid, None)
            if fut is not None and not fut.done():
                fut.set_result(False)
            proc = self._procs.get(tid)
            task = self.tasks.get(tid)
            did_stop = False
            if proc is not None and proc.returncode is None:
                proc.terminate()
                did_stop = True
            if task is not None and (did_stop or not task.reported):
                task.status = "aborted"
                task.current_step = "aborted by user"
                task.finished_at = task.finished_at or time.monotonic()
                task.reported = True
                did_stop = True
                if self.on_update:
                    await self.on_update(task)
            if did_stop:
                stopped.append(tid)
        return stopped

    async def close_all(self) -> None:
        await self.abort("all")
        for r in list(self._runners):
            r.cancel()

    async def _send_control_response(
        self,
        proc: asyncio.subprocess.Process,
        request_id: str,
        *,
        allow: bool,
        updated_input: dict[str, Any] | None = None,
        deny_message: str = "",
    ) -> None:
        if proc.stdin is None or proc.returncode is not None:
            return
        inner: dict[str, Any]
        if allow:
            inner = {"behavior": "allow", "updatedInput": updated_input or {}}
        else:
            inner = {
                "behavior": "deny",
                "message": deny_message or "ユーザーにより実行が拒否されました。",
            }
        resp = {
            "type": "control_response",
            "response": {
                "subtype": "success",
                "request_id": request_id,
                "response": inner,
            },
        }
        proc.stdin.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
        await proc.stdin.drain()

    async def _handle_control_request(
        self,
        task: BackgroundTask,
        proc: asyncio.subprocess.Process,
        event: dict[str, Any],
    ) -> None:
        request_id = str(event.get("request_id") or "")
        req = event.get("request") or {}
        if req.get("subtype") != "can_use_tool":
            return

        tool_name = str(req.get("tool_name") or "")
        tool_input = req.get("input") if isinstance(req.get("input"), dict) else {}
        verdict = await self._resolve_permission(task, request_id, tool_name, tool_input)
        if verdict is None:
            return
        allow, deny_message = verdict
        if allow:
            await self._send_control_response(proc, request_id, allow=True, updated_input=tool_input)
        else:
            await self._send_control_response(proc, request_id, allow=False, deny_message=deny_message)

    async def _resolve_permission(
        self,
        task: BackgroundTask,
        request_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
    ) -> tuple[bool, str] | None:
        """Apply the host policy (+ voice/TUI approval when needed).

        Returns (allow, deny_message), or None when the task was aborted while waiting.
        Shared by the Claude stream-json backend and the ACP backend.
        """
        decision = classify_tool_permission(
            tool_name, tool_input, protected_self_root=self.protected_self_root
        )

        if decision.action == "allow":
            return True, ""

        if decision.action == "deny":
            if self.on_permission_log:
                self.on_permission_log(f"[PERM BLOCK] [{task.task_id}] {decision.detail} ({decision.reason})")
            return False, f"安全ポリシーによりブロックされました: {decision.reason}"

        # decision.action == "ask" -> pause and request voice/TUI approval
        if self.on_permission_request is None:
            return False, "承認ハンドラが未設定のため拒否しました。"

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        self._pending_futures[task.task_id] = fut
        perm_req = PermissionRequest(
            request_id=request_id,
            task_id=task.task_id,
            tool_name=tool_name,
            tool_input=tool_input,
            reason=decision.reason,
            spoken_summary=decision.spoken_summary,
            detail=decision.detail,
            future=fut,
        )
        task.current_step = f"⏳ 承認待ち: {decision.detail[:32]}"
        if self.on_update:
            await self.on_update(task)

        try:
            approved = await asyncio.wait_for(
                self.on_permission_request(perm_req),
                timeout=self.permission_timeout_sec,
            )
        except asyncio.TimeoutError:
            approved = False
            if not fut.done():
                fut.set_result(False)
            if self.on_permission_log:
                self.on_permission_log(f"[PERM TIMEOUT] [{task.task_id}] {decision.detail} -> 自動拒否")
        except asyncio.CancelledError:
            approved = False
            raise
        finally:
            self._pending_futures.pop(task.task_id, None)

        if task.status == "aborted":
            return None

        if approved:
            task.current_step = f"許可済: {decision.detail[:32]}"
            if self.on_update:
                await self.on_update(task)
            return True, ""
        task.current_step = f"拒否済: {decision.detail[:32]}"
        if self.on_update:
            await self.on_update(task)
        return False, "ユーザーが実行を拒否しました。この操作は中止し、必要なら安全な代替案を簡潔に報告してください。"

    def _build_guard(self, task: BackgroundTask) -> str:
        """Instruction text appended to every background task (shared with the ACP backend)."""
        cwd_line = (
            f"現在の作業対象フォルダは {self.cwd} です。原則としてこのフォルダを基準に調査・編集・コマンド実行を行ってください。\n"
            if self.cwd is not None
            else ""
        )
        guard = (
            "これはバックグラウンドのサブエージェント作業です。完了したら結果を簡潔な日本語の要約（3行以内）で報告してください。\n"
            + cwd_line
            + (f"オーナーの Obsidian Vault は {self.obsidian_vault_dir} にあります。" if self.obsidian_vault_dir else "")
            + "Obsidian のノートやこの PC 内のファイル読み書き・コマンド実行は自由に実行できます"
            "（削除・sudo・外部送信などの危険操作はホスト側が自動でユーザーへ音声承認を求めます）。\n"
            "なお、rm -rf / やディスク破壊・/usr/share/omarchy/ 変更などの致命的な破壊コマンドは絶対に実行しないでください。\n"
            "周囲の会話ログ・過去の発言を調べる場合は、以下のコマンドが使えます:\n"
            f"  - 直近の発言ログ取得: {self.cli_bin} db-recent --minutes 10 --limit 30\n"
            f"  - キーワード全文検索: {self.cli_bin} db-search \"検索語\" --limit 15\n"
            "音声対話の挙動（遅延・エコー・バージイン・聞き流し判定の原因）を診断する場合は以下が使えます:\n"
            f"  - 直近ターンの構造化診断: {self.cli_bin} diag-turns --last 10\n"
            f"  - 問題・エコー・バージイン抽出: {self.cli_bin} diag-turns --errors --last 15"
        )
        if self.extra_instructions:
            guard += f"\n\n{self.extra_instructions}"
        if task.proactive:
            guard += (
                "\nまた、これは先回りの自律調査・準備タスクです。既存コードや外部サービスを破壊的に変更・送信せず、"
                "調査・分析・下調べを中心に安全に進めてください。"
            )
        return guard

    async def _run_task(self, task: BackgroundTask) -> None:
        if self.on_update:
            await self.on_update(task)

        guard = self._build_guard(task)

        cmd = [
            "claude",
            "-p",
            "--model",
            task.model,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--permission-mode",
            "manual",
            "--permission-prompt-tool",
            "stdio",
            "--append-system-prompt",
            guard,
        ]
        for extra_dir in self.add_dirs:
            cmd.extend(["--add-dir", extra_dir])
        if task.resume_session_id:
            cmd.extend(["--resume", task.resume_session_id])

        user_prompt = (
            f"{task.fallback_context}\n\n[今回の追加指示]\n{task.goal}"
            if (not task.resume_session_id and task.fallback_context)
            else task.goal
        )

        proc: asyncio.subprocess.Process | None = None
        stderr_task: asyncio.Task[str] | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(self.cwd) if self.cwd is not None else None,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=_STREAM_LIMIT,
            )
            self._procs[task.task_id] = proc
            assert proc.stdin is not None
            assert proc.stdout is not None
            assert proc.stderr is not None
            stderr_task = asyncio.create_task(_drain_stderr(proc.stderr))

            init_msg = json.dumps(
                {"type": "user", "message": {"role": "user", "content": user_prompt}},
                ensure_ascii=False,
            )
            proc.stdin.write((init_msg + "\n").encode("utf-8"))
            await proc.stdin.drain()

            final_chunks: list[str] = []
            got_result = False
            api_error_detail: str | None = None
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                sid = event.get("session_id")
                if isinstance(sid, str) and sid.strip():
                    task.session_id = sid.strip()

                ev_type = event.get("type")
                if ev_type == "control_request":
                    await self._handle_control_request(task, proc, event)
                elif ev_type == "assistant":
                    msg = event.get("message", {})
                    chunk_texts: list[str] = []
                    for block in msg.get("content", []):
                        btype = block.get("type")
                        if btype == "tool_use":
                            task.current_step = _summarize_tool_use(block)
                            if self.on_update:
                                await self.on_update(task)
                        elif btype == "text":
                            txt = str(block.get("text", ""))
                            chunk_texts.append(txt)
                            final_chunks.append(txt)
                    if event.get("is_api_error_message") or event.get("error"):
                        err_code = str(event.get("error") or "api_error")
                        err_body = " ".join(t.strip() for t in chunk_texts if t.strip())
                        api_error_detail = f"{err_code}: {err_body}" if err_body else err_code
                elif ev_type == "result":
                    result_str = event.get("result") if isinstance(event.get("result"), str) else ""
                    if result_str.strip():
                        final_chunks = [result_str.strip()]
                    if (
                        event.get("is_error")
                        or event.get("terminal_reason") == "api_error"
                        or str(event.get("subtype") or "").startswith("error")
                    ):
                        api_error_detail = (
                            result_str.strip()
                            or api_error_detail
                            or str(event.get("subtype") or event.get("terminal_reason") or "unknown error")
                        )
                    got_result = True
                    break

            # Close stdin so stream-json subprocess exits cleanly after turn completion
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                rc = await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                proc.terminate()
                rc = await proc.wait()
            stderr_data = await _stderr_tail(stderr_task)

            if task.status == "aborted":
                return

            task.finished_at = time.monotonic()
            if api_error_detail:
                task.status = "failed"
                task.current_step = "api error"
                task.result_text = api_error_detail
                if self.on_permission_log:
                    self.on_permission_log(f"task {task.task_id} API error: {api_error_detail[:500]}")
            elif got_result or rc == 0:
                task.status = "completed"
                task.current_step = "done"
                task.result_text = "\n".join(final_chunks).strip() or "作業を完了しました。"
            else:
                task.status = "failed"
                task.current_step = f"error (exit {rc})"
                task.result_text = stderr_data or f"exit code {rc}"
                if self.on_permission_log:
                    self.on_permission_log(f"task {task.task_id} failed (exit {rc}): {stderr_data[-500:]}")
        except Exception as exc:
            task.status = "failed"
            task.current_step = "exception"
            task.result_text = str(exc)
            task.finished_at = time.monotonic()
            if self.on_permission_log:
                self.on_permission_log(f"task {task.task_id} failed: {type(exc).__name__}: {exc}"[:500])
        finally:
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

