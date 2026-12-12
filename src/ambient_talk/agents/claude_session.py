"""Persistent Claude Code CLI main session and session-ID persistence helpers."""

from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path

from .protocol import (
    _APPROVE_TOOL_RE,
    _DENY_TOOL_RE,
    _SILENT_RE,
    _STOP_TTS_RE,
    _STREAM_LIMIT,
    _WAIT_RE,
    MAIN_SYSTEM_PROMPT,
    ClaudeTurnResult,
    SpeakStreamParser,
    _drain_stderr,
    _kill_process,
    _stderr_tail,
    extract_abort_tasks,
    extract_dispatch_tasks,
    extract_speak_segments,
)

def _is_valid_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
        return True
    except (ValueError, AttributeError):
        return False


def _encode_claude_project_dir(cwd: Path) -> str:
    """Encode a directory path the way Claude Code names ~/.claude/projects/<dir>."""
    return re.sub(r"[^A-Za-z0-9_-]", "-", str(cwd.resolve()))


def _session_exists_on_disk(session_id: str, *, cwd: Path | None = None) -> bool:
    """Return True if Claude Code already persisted a transcript for `session_id`."""
    projects_dir = Path.home() / ".claude" / "projects"
    try:
        if not projects_dir.exists():
            return False
        if cwd is not None:
            encoded = _encode_claude_project_dir(cwd)
            if (projects_dir / encoded / f"{session_id}.jsonl").exists():
                return True
        return any(projects_dir.glob(f"*/{session_id}.jsonl"))
    except OSError:
        return False


def resolve_persistent_session(
    *,
    store_path: Path | None = None,
    explicit_session: str | None = None,
    cwd: Path | None = None,
    reset: bool = False,
) -> tuple[str | None, bool]:
    """Resolve (session_id, should_resume) for a fixed/persistent Claude main session.

    - If `explicit_session` is specified:
      - Non-UUID strings are treated as Claude session display names (`--resume <name>`).
      - UUIDs check local Claude storage: `--resume` if existing, `--session-id` if new.
    - If `store_path` is provided and no explicit session:
      - Reuse the saved UUID in `store_path` (unless `reset=True`), auto-creating a new UUID on first run.
    - If neither is provided: returns `(None, False)` (ephemeral session).
    """
    exp = (explicit_session or "").strip()
    if exp:
        if not _is_valid_uuid(exp):
            return exp, True
        return exp, _session_exists_on_disk(exp, cwd=cwd)

    if store_path is None:
        return None, False

    if not reset and store_path.exists():
        try:
            data = json.loads(store_path.read_text(encoding="utf-8"))
            saved_id = str(data.get("session_id") or "").strip()
            if saved_id:
                exists = _session_exists_on_disk(saved_id, cwd=cwd) if _is_valid_uuid(saved_id) else True
                return saved_id, exists
        except Exception:
            pass

    new_id = str(uuid.uuid4())
    try:
        store_path.parent.mkdir(parents=True, exist_ok=True)
        store_path.write_text(
            json.dumps({"session_id": new_id, "created": False}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
    return new_id, False



class ClaudeMainSession:
    """Maintains a single persistent Claude Code CLI process (stream-json) across turns.

    Keeps the `claude` subprocess alive via `--input-format stream-json --output-format stream-json`
    so every turn avoids Node/CLI startup overhead (~2-3s saved per reply) while retaining full
    conversational context and prompt caching. Supports reusing a fixed/saved session across
    restarts via `--session-id` / `--resume` with `--system-prompt-snapshot off` inside a
    dedicated workspace directory (`cwd`) whose `CLAUDE.md` is automatically loaded.
    """

    def __init__(
        self,
        model: str = "sonnet",
        *,
        system_prompt: str = MAIN_SYSTEM_PROMPT,
        cwd: Path | str | None = None,
        session_id: str | None = None,
        session_store_path: Path | None = None,
        session_name: str = "ambient-talk",
        reset_session: bool = False,
        autocompact_pct: int = 0,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.on_log = on_log
        self._stderr_task: asyncio.Task[str] | None = None
        self.autocompact_pct = autocompact_pct
        self.model = model
        self.system_prompt = system_prompt
        self.cwd: Path | None = Path(os.path.abspath(os.path.expanduser(str(cwd)))) if cwd is not None else None
        self.session_store_path = session_store_path
        self.session_name = session_name
        self._explicit_session = (session_id or "").strip() or None
        resolved_id, should_resume = resolve_persistent_session(
            store_path=session_store_path,
            explicit_session=self._explicit_session,
            cwd=self.cwd,
            reset=reset_session,
        )
        self.session_id: str | None = resolved_id
        self._should_resume: bool = should_resume
        self.busy: bool = False
        self._proc: asyncio.subprocess.Process | None = None
        self._cancel_requested: bool = False
        self._lock = asyncio.Lock()

    def _mark_session_persisted(self, sid: str) -> None:
        self.session_id = sid
        self._should_resume = True
        if self.session_store_path is not None and not self._explicit_session:
            try:
                self.session_store_path.parent.mkdir(parents=True, exist_ok=True)
                self.session_store_path.write_text(
                    json.dumps({"session_id": sid, "created": True}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass

    def _build_cmd(self) -> list[str]:
        cmd = [
            "claude",
            "-p",
            "--model",
            self.model,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--tools",
            "",
            "--disable-slash-commands",
            "--system-prompt-snapshot",
            "off",
            "--system-prompt",
            self.system_prompt,
        ]
        if self.session_id:
            if self._should_resume:
                cmd.extend(["--resume", self.session_id])
            elif _is_valid_uuid(self.session_id):
                cmd.extend(["--session-id", self.session_id])
                if self.session_name:
                    cmd.extend(["-n", self.session_name])
            else:
                cmd.extend(["--resume", self.session_id])
        return cmd

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if 0 < self.autocompact_pct <= 100:
            env["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = str(int(self.autocompact_pct))
        return env

    async def _ensure_started(self) -> asyncio.subprocess.Process:
        if self._proc is not None and self._proc.returncode is None:
            return self._proc

        cmd = self._build_cmd()
        env = self._build_env()
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            env=env,
            cwd=str(self.cwd) if self.cwd is not None else None,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_STREAM_LIMIT,
        )
        self._stderr_task = (
            asyncio.create_task(_drain_stderr(self._proc.stderr)) if self._proc.stderr is not None else None
        )
        return self._proc

    async def start(self) -> None:
        """Pre-warm the persistent Claude CLI subprocess so Turn 1 starts immediately."""
        async with self._lock:
            await self._ensure_started()

    async def close(self) -> None:
        """Cleanly terminate the persistent Claude CLI subprocess."""
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    async def cancel_current(self) -> bool:
        """Immediately halt the current turn (barge-in); next turn auto-resumes via session_id."""
        proc = self._proc
        if proc is not None and proc.returncode is None and self.busy:
            self._cancel_requested = True
            proc.terminate()
            return True
        return False

    async def send(
        self,
        prompt: str,
        *,
        silent_mode: bool = False,
        on_speak: Callable[[str], Awaitable[None]] | None = None,
    ) -> ClaudeTurnResult:
        async with self._lock:
            self.busy = True
            self._cancel_requested = False
            try:
                proc = await self._ensure_started()
                assert proc.stdin is not None
                assert proc.stdout is not None
                assert proc.stderr is not None

                payload = json.dumps(
                    {"type": "user", "message": {"role": "user", "content": prompt}},
                    ensure_ascii=False,
                )
                try:
                    proc.stdin.write((payload + "\n").encode("utf-8"))
                    await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    # Respawn once if idle process died unexpectedly
                    self._proc = None
                    proc = await self._ensure_started()
                    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
                    proc.stdin.write((payload + "\n").encode("utf-8"))
                    await proc.stdin.drain()

                streamed_deltas: list[str] = []
                assistant_chunks: list[str] = []
                stream_parser = SpeakStreamParser()
                emitted_via_stream = False
                emitted_spoken: list[str] = []
                cost_usd: float | None = None
                got_result = False
                api_error_detail: str | None = None

                while True:
                    try:
                        raw_line = await proc.stdout.readline()
                    except Exception as exc:
                        # The stream is unusable now: drop the child so the next turn respawns.
                        await _kill_process(proc)
                        self._proc = None
                        if self.on_log:
                            self.on_log(f"claude main read failed: {type(exc).__name__}: {exc}"[:500])
                        raise
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if event.get("session_id"):
                        self._mark_session_persisted(str(event["session_id"]))

                    ev_type = event.get("type")
                    if ev_type == "stream_event":
                        inner = event.get("event", {})
                        if inner.get("type") == "content_block_delta":
                            delta = inner.get("delta", {})
                            if delta.get("type") == "text_delta":
                                txt = delta.get("text", "")
                                if txt:
                                    streamed_deltas.append(txt)
                                    emitted_via_stream = True
                                    if on_speak and not silent_mode:
                                        for phrase in stream_parser.feed(txt):
                                            emitted_spoken.append(phrase)
                                            await on_speak(phrase)
                    elif ev_type == "assistant":
                        msg = event.get("message", {})
                        chunk_texts: list[str] = []
                        for block in msg.get("content", []):
                            if block.get("type") == "text":
                                text_val = str(block.get("text", ""))
                                chunk_texts.append(text_val)
                                assistant_chunks.append(text_val)
                        if event.get("is_api_error_message") or event.get("error"):
                            err_code = str(event.get("error") or "api_error")
                            err_body = " ".join(t.strip() for t in chunk_texts if t.strip())
                            api_error_detail = f"{err_code}: {err_body}" if err_body else err_code
                    elif ev_type == "result":
                        cost_usd = event.get("total_cost_usd")
                        result_str = event.get("result") if isinstance(event.get("result"), str) else ""
                        if not assistant_chunks and not streamed_deltas and result_str:
                            assistant_chunks.append(result_str)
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

                full_text = ("".join(assistant_chunks) or "".join(streamed_deltas)).strip()

                if api_error_detail:
                    if self.on_log:
                        self.on_log(f"[CLAUDE API ERR] {api_error_detail[:500]}")
                    raise RuntimeError(f"Claude API error: {api_error_detail}")

                if not got_result:
                    rc = await proc.wait()
                    stderr_data = await _stderr_tail(self._stderr_task)
                    self._proc = None
                    if self._cancel_requested or rc in (-15, 143, -9, 137):
                        return ClaudeTurnResult(
                            session_id=self.session_id,
                            full_text=full_text,
                            spoken_segments=[],
                            cancelled=True,
                        )
                    if self.on_log:
                        self.on_log(f"claude main exited unexpectedly ({rc}): {stderr_data[-500:]}")
                    raise RuntimeError(f"claude exited unexpectedly ({rc}): {stderr_data}")

                if not full_text:
                    raise RuntimeError("Claude returned an empty response")

                if emitted_via_stream and not silent_mode:
                    for phrase in stream_parser.flush():
                        emitted_spoken.append(phrase)
                        if on_speak:
                            await on_speak(phrase)
                    spoken = emitted_spoken or extract_speak_segments(full_text)
                else:
                    spoken = [] if silent_mode else extract_speak_segments(full_text)
                    if on_speak and not silent_mode:
                        for seg in spoken:
                            await on_speak(seg)

                is_silent = bool(_SILENT_RE.search(full_text)) and not spoken
                is_wait = bool(_WAIT_RE.search(full_text)) and not spoken
                stop_tts = bool(_STOP_TTS_RE.search(full_text))
                approve_tool = bool(_APPROVE_TOOL_RE.search(full_text))
                deny_tool = bool(_DENY_TOOL_RE.search(full_text))

                return ClaudeTurnResult(
                    session_id=self.session_id,
                    full_text=full_text,
                    spoken_segments=spoken,
                    dispatched_tasks=extract_dispatch_tasks(full_text),
                    aborted_tasks=extract_abort_tasks(full_text),
                    cost_usd=cost_usd,
                    is_silent=is_silent,
                    is_wait=is_wait,
                    stop_tts=stop_tts,
                    approve_tool=approve_tool,
                    deny_tool=deny_tool,
                )
            finally:
                self.busy = False



async def run_claude_probe(model: str = "haiku") -> ClaudeTurnResult:
    """Run a single lightweight Claude Code CLI turn using stream-json output."""
    session = ClaudeMainSession(model=model)
    prompt = (
        "これは疎通テストです。声に出す返事だけを <speak>...</speak> で囲み、"
        "「準備完了です。」と1文だけ返してください。"
    )
    try:
        return await session.send(prompt)
    finally:
        await session.close()
