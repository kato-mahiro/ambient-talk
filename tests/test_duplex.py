"""Unit tests for the experimental 2-tier Gemini Live Full-Duplex mode."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ambient_talk.agents.instructions import (
    ProjectConfig,
    ResponseStyle,
    compose_duplex_system_prompt,
)
from ambient_talk.agents.permissions import PermissionRequest
from ambient_talk.agents.protocol import BackgroundTask
from ambient_talk.cli import build_parser
from ambient_talk.config import Settings, _resolve_worktree_parent_env
from ambient_talk.duplex.audio_io import compute_pcm16_rms, pcm16_bytes_to_float32
from ambient_talk.duplex.gemini_live import GeminiLiveClient, ToolCallEvent, build_duplex_tools
from ambient_talk.duplex.orchestrator import DuplexOrchestrator
from ambient_talk.tui.app import AmbientDebugApp
from ambient_talk.tui.face import AmbientFaceApp
from ambient_talk.tui.face_art import FaceState, state_from_snapshot


class _FakeAudioBridge:
    def __init__(self) -> None:
        self.started = False
        self.muted = False
        self.aec_backend = "fake:aec"
        self.output_chunks: list[bytes] = []
        self.cleared_count = 0
        self._speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False

    def set_mic_muted(self, muted: bool) -> None:
        self.muted = muted

    def enqueue_output_pcm24k(self, pcm_bytes: bytes) -> None:
        self.output_chunks.append(pcm_bytes)
        self._speaking = True

    def clear_output(self) -> None:
        self.cleared_count += 1
        self._speaking = False


class _FakeLiveClient:
    def __init__(self) -> None:
        self.connected = True
        self.started = False
        self.sent_audio: list[bytes] = []
        self.sent_texts: list[tuple[str, bool]] = []

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False
        self.connected = False

    def push_audio_pcm16(self, pcm_bytes: bytes) -> None:
        self.sent_audio.append(pcm_bytes)

    async def send_text_turn(self, text: str, *, end_of_turn: bool = True) -> None:
        self.sent_texts.append((text, end_of_turn))


class _FakeTaskManager:
    def __init__(self) -> None:
        self.tasks: dict[str, BackgroundTask] = {}
        self._seq = 0
        self.aborted_targets: list[str] = []

    def dispatch(
        self,
        goal: str,
        *,
        model: str | None = None,
        proactive: bool = False,
        resume_task_id: str | None = None,
    ) -> BackgroundTask:
        self._seq += 1
        tid = f"t{self._seq:02d}"
        task = BackgroundTask(
            task_id=tid,
            goal=goal,
            model=model or "opus",
            proactive=proactive,
            parent_task_id=resume_task_id,
        )
        self.tasks[tid] = task
        return task

    async def abort(self, target: str) -> list[str]:
        self.aborted_targets.append(target)
        if target == "all":
            ids = list(self.tasks.keys())
            for t in self.tasks.values():
                t.status = "aborted"
            return ids
        t = self.tasks.get(target)
        if t is None:
            return []
        t.status = "aborted"
        return [target]


def test_pcm16_helpers() -> None:
    assert compute_pcm16_rms(b"") == 0.0
    silence = np.zeros(160, dtype="<i2").tobytes()
    assert compute_pcm16_rms(silence) == pytest.approx(0.0)
    full = np.full(160, 16384, dtype="<i2").tobytes()
    assert compute_pcm16_rms(full) == pytest.approx(0.5, abs=0.01)
    f32 = pcm16_bytes_to_float32(full)
    assert f32.dtype == np.float32
    assert f32.size == 160
    assert float(f32[0]) == pytest.approx(0.5, abs=0.01)


def test_build_duplex_tools_declarations() -> None:
    tools_nb = build_duplex_tools(non_blocking=True)
    decls = tools_nb[0].function_declarations
    assert decls is not None
    names = [d.name for d in decls]
    assert names == ["dispatch_task", "list_tasks", "abort_task", "resolve_permission"]
    assert all(str(d.behavior).endswith("NON_BLOCKING") for d in decls)

    tools_sync = build_duplex_tools(non_blocking=False)
    assert all(d.behavior is None for d in tools_sync[0].function_declarations or [])


def test_gemini_live_tuned_config() -> None:
    # Gemini 4 Live uses thinking_level + v1beta (proactive audio is always-on by default)
    c4 = GeminiLiveClient(
        api_key="dummy",
        model="gemini-4-live",
        thinking_level="MINIMAL",
        proactive_audio=True,
        vad_start_sensitivity="LOW",
        vad_end_sensitivity="HIGH",
        vad_silence_ms=400,
        context_compression=False,
    )
    assert c4.api_version == "v1beta"
    cfg4 = c4._build_config()
    assert cfg4.thinking_config is not None
    assert str(cfg4.thinking_config.thinking_level).endswith("MINIMAL")
    assert cfg4.thinking_config.thinking_budget is None
    assert cfg4.proactivity is None
    assert cfg4.context_window_compression is None
    assert cfg4.realtime_input_config is not None
    aad = cfg4.realtime_input_config.automatic_activity_detection
    assert aad is not None
    assert str(aad.start_of_speech_sensitivity).endswith("START_SENSITIVITY_LOW")
    assert str(aad.end_of_speech_sensitivity).endswith("END_SENSITIVITY_HIGH")
    assert aad.silence_duration_ms == 400

    # Legacy 2.5 native audio uses thinking_budget + v1alpha + explicit proactive_audio
    c25 = GeminiLiveClient(
        api_key="dummy",
        model="gemini-2.5-flash-native-audio-preview-12-2025",
        thinking_budget=0,
        proactive_audio=True,
    )
    assert c25.api_version == "v1alpha"
    cfg25 = c25._build_config()
    assert cfg25.thinking_config is not None
    assert cfg25.thinking_config.thinking_budget == 0
    assert cfg25.proactivity is not None
    assert cfg25.proactivity.proactive_audio is True


def test_compose_duplex_system_prompt(tmp_path: Path) -> None:
    settings = Settings(agent_name="テストAI", wake_word="てすと")
    prompt = compose_duplex_system_prompt(
        settings=settings,
        workspace_dir=tmp_path,
        work_dir=tmp_path,
        response_style=ResponseStyle(content="- フレンドリーに話す", source="builtin"),
        project=ProjectConfig(work_dir=tmp_path, test_command="uv run pytest"),
    )
    assert "dispatch_task" in prompt
    assert "resolve_permission" in prompt
    assert "テストAI" in prompt
    assert "フレンドリーに話す" in prompt
    assert "uv run pytest" in prompt


def test_worktree_parent_env_fallback(tmp_path: Path) -> None:
    main_repo = tmp_path / "main-repo"
    wt_gitdir = main_repo / ".git" / "worktrees" / "exp"
    wt_gitdir.mkdir(parents=True)
    main_env = main_repo / ".env"
    main_env.write_text("GEMINI_API_KEY=test\n", encoding="utf-8")

    wt_repo = tmp_path / "wt-repo"
    wt_repo.mkdir()
    (wt_repo / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")

    assert _resolve_worktree_parent_env(wt_repo) == main_env


@pytest.mark.asyncio
async def test_gemini_live_client_message_handling() -> None:
    audio_received: list[bytes] = []
    interrupted = []
    in_tr: list[tuple[str, bool]] = []
    out_tr: list[tuple[str, bool]] = []
    tool_responses_sent: list[Any] = []

    class _FakeSession:
        async def send_tool_response(self, *, function_responses: Any) -> None:
            tool_responses_sent.append(function_responses)

    async def _on_tool(ev: ToolCallEvent) -> tuple[dict[str, Any], str | None]:
        return {"ok": True, "echo": ev.args.get("goal")}, "WHEN_IDLE"

    client = GeminiLiveClient(
        api_key="dummy",
        model="gemini-test",
        on_audio=audio_received.append,
        on_interrupted=lambda: interrupted.append(True),
        on_input_transcript=lambda text, fin: in_tr.append((text, fin)),
        on_output_transcript=lambda text, fin: out_tr.append((text, fin)),
        on_tool_call=_on_tool,
    )
    fake_session = _FakeSession()

    msg = SimpleNamespace(
        session_resumption_update=SimpleNamespace(resumable=True, new_handle="handle-123"),
        go_away=None,
        tool_call_cancellation=None,
        tool_call=SimpleNamespace(
            function_calls=[
                SimpleNamespace(id="fc-1", name="dispatch_task", args={"goal": "run tests"})
            ]
        ),
        server_content=SimpleNamespace(
            interrupted=True,
            interim_input_transcription=None,
            input_transcription=SimpleNamespace(text="テストして", finished=True),
            output_transcription=SimpleNamespace(text="了解したよ", finished=True),
            model_turn=SimpleNamespace(
                parts=[SimpleNamespace(inline_data=SimpleNamespace(data=b"\x01\x02\x03\x04"))]
            ),
            turn_complete=True,
        ),
    )
    await client._handle_server_message(fake_session, msg)
    await asyncio.sleep(0.02)

    assert client._resume_handle == "handle-123"
    assert audio_received == [b"\x01\x02\x03\x04"]
    assert interrupted == [True]
    assert in_tr == [("テストして", True)]
    assert out_tr == [("了解したよ", True)]
    assert len(tool_responses_sent) == 1
    fr = tool_responses_sent[0][0]
    assert fr.id == "fc-1"
    assert fr.name == "dispatch_task"
    assert fr.response == {"ok": True, "echo": "run tests"}


@pytest.mark.asyncio
async def test_duplex_orchestrator_tools_reports_and_permissions(tmp_path: Path) -> None:
    audio = _FakeAudioBridge()
    live = _FakeLiveClient()
    tasks = _FakeTaskManager()
    chats: list[tuple[str, str, str]] = []
    settings = Settings(gemini_api_key="test-key", sound_cues=False)

    orch = DuplexOrchestrator(
        settings,
        use_mic=True,
        workspace_dir=tmp_path,
        work_dir=tmp_path,
        response_style=ResponseStyle(content="", source="builtin"),
        project_config=ProjectConfig(work_dir=tmp_path),
        audio_bridge=audio,  # type: ignore[arg-type]
        live_client=live,  # type: ignore[arg-type]
        task_manager=tasks,  # type: ignore[arg-type]
        on_chat=lambda r, s, t: chats.append((r, s, t)),
    )
    await orch.start()
    assert audio.started is True
    assert live.started is True

    # 1. dispatch_task + duplicate guard
    res1, sched1 = await orch._handle_tool_call(
        ToolCallEvent(call_id="c1", name="dispatch_task", args={"goal": "テストを実行して結果を確認する"})
    )
    assert res1["status"] == "dispatched"
    assert sched1 == "WHEN_IDLE"
    tid = res1["task_id"]
    assert tid in tasks.tasks

    res_dup, _ = await orch._handle_tool_call(
        ToolCallEvent(call_id="c2", name="dispatch_task", args={"goal": "テストを実行して結果を確認する"})
    )
    assert res_dup["status"] == "duplicate_skipped"

    # 2. FaceState reflects running subagent
    assert state_from_snapshot(orch.get_status(), listening=False) == FaceState.SUBAGENT

    # 3. Permission request -> voice approval via tool call
    loop = asyncio.get_running_loop()
    perm_req = PermissionRequest(
        request_id="req-1",
        task_id=tid,
        tool_name="Bash",
        tool_input={"command": "rm -rf tmp_dir"},
        reason="ファイル削除コマンド",
        spoken_summary="ファイルを削除してもいい？",
        detail="rm -rf tmp_dir",
        future=loop.create_future(),
    )
    perm_task = asyncio.create_task(orch._on_permission_request(perm_req))
    await asyncio.sleep(0.01)
    assert state_from_snapshot(orch.get_status(), listening=False) == FaceState.APPROVAL
    assert any("[PERMISSION_REQUEST]" in txt for txt, _ in live.sent_texts)

    perm_res, _ = await orch._handle_tool_call(
        ToolCallEvent(call_id="c3", name="resolve_permission", args={"allowed": True, "note": "いいよ"})
    )
    assert perm_res["status"] == "resolved"
    assert await perm_task is True

    # 4. Task completion while SLEEP is queued and flushed on ACTIVE resume
    await orch.toggle_mode()
    assert orch.mode == "SLEEP"
    assert audio.muted is True
    assert state_from_snapshot(orch.get_status(), listening=False) == FaceState.SLEEP

    t_obj = tasks.tasks[tid]
    t_obj.status = "completed"
    t_obj.result_text = "全テスト通過しました"
    await orch._on_task_complete(t_obj)
    assert len(orch._pending_reports) == 1
    assert not any("[TASK_COMPLETED]" in txt for txt, _ in live.sent_texts)

    await orch.toggle_mode()
    assert orch.mode == "ACTIVE"
    assert audio.muted is False
    assert any("[TASK_COMPLETED]" in txt and "全テスト通過しました" in txt for txt, _ in live.sent_texts)

    # 5. Manual text input
    await orch.submit_manual_text("おはよう")
    assert ("user", "MANUAL", "おはよう") in chats
    assert ("おはよう", True) in live.sent_texts

    await orch.stop()


def test_cli_duplex_flags_and_tui_injection(tmp_path: Path) -> None:
    parser = build_parser()
    args1 = parser.parse_args(["duplex", "--face", "--duplex-model", "gemini-4-live", "--duplex-voice", "Kore"])
    assert args1.command == "duplex"
    assert args1.face is True
    assert args1.duplex_model == "gemini-4-live"
    assert args1.duplex_voice == "Kore"

    args2 = parser.parse_args(["run", "--duplex", "--face"])
    assert args2.command == "run"
    assert args2.duplex is True
    assert args2.face is True

    settings = Settings(gemini_api_key="test-key", sound_cues=False)
    orch = DuplexOrchestrator(
        settings,
        use_mic=False,
        workspace_dir=tmp_path,
        work_dir=tmp_path,
        response_style=ResponseStyle(content="", source="builtin"),
        project_config=ProjectConfig(work_dir=tmp_path),
        audio_bridge=_FakeAudioBridge(),  # type: ignore[arg-type]
        live_client=_FakeLiveClient(),  # type: ignore[arg-type]
        task_manager=_FakeTaskManager(),  # type: ignore[arg-type]
    )
    debug_app = AmbientDebugApp(settings, orchestrator=orch)
    assert debug_app.orchestrator is orch
    face_app = AmbientFaceApp(settings, orchestrator=orch)
    assert face_app.orchestrator is orch
