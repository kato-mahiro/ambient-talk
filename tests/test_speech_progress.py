"""Tests for per-clause TTS progress tracking and one-shot interruption notes."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from ambient_talk.agents.protocol import ClaudeTurnResult
from ambient_talk.config import Settings
from ambient_talk.runtime.orchestrator import AmbientOrchestrator
from ambient_talk.tts.player import SpeechInterruption, SpeechProgressTracker


def test_speech_progress_tracker_done_playing_pending():
    tracker = SpeechProgressTracker()
    s1 = tracker.add("こんにちは。", gen=1)
    s2 = tracker.add("今日の天気は晴れです。", gen=1)
    tracker.add("お出かけ日和ですね。", gen=1)

    tracker.mark_playing(s1)
    tracker.mark_done(s1)
    tracker.mark_playing(s2)
    s2.played_frac = 0.5  # halfway through s2

    snap = tracker.interrupt(gen=1)
    assert snap is not None
    assert snap.spoken == "こんにちは。"
    assert snap.partial == "今日の天気は晴れです。"
    assert snap.partial_frac == pytest.approx(0.5)
    assert snap.unspoken == "お出かけ日和ですね。"
    assert "こんにちは。" in snap.spoken_text
    assert "お出かけ日和ですね。" in snap.remaining_text

    # Second interrupt on empty tracker returns None
    assert tracker.interrupt(gen=1) is None


def test_speech_progress_tracker_returns_none_when_all_done():
    tracker = SpeechProgressTracker()
    s1 = tracker.add("了解です。", gen=2)
    tracker.mark_playing(s1)
    tracker.mark_done(s1)
    assert tracker.interrupt(gen=2) is None


@pytest.mark.asyncio
async def test_interruption_note_attached_once_to_next_claude_input(tmp_path: Path):
    settings = Settings(
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path / "ws"),
        tts_progress_tracking_enabled=True,
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    orch.tts.enqueue = AsyncMock()  # type: ignore[method-assign]

    captured_prompts: list[str] = []

    async def _fake_send(prompt: str, *, silent_mode: bool = False, on_speak=None) -> ClaudeTurnResult:
        captured_prompts.append(prompt)
        return ClaudeTurnResult(session_id="s1", full_text="<speak>了解。</speak>", spoken_segments=["了解。"])

    orch.claude_main.send = _fake_send  # type: ignore[method-assign]

    snap = SpeechInterruption("最初の文です。", "途中の文です。", 0.5, "最後の文です。")
    orch._remember_interruption(snap, source="barge-in")

    faces = [{"face_id": "face_owner", "looking_at_cam": True, "mouth_moving": True}]
    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="ちょっと待って",
        is_manual=False,
        forced_action=None,
        faces=faces,
        ai_speaking=False,
        now_ts=time.monotonic(),
    )
    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="それでね",
        is_manual=False,
        forced_action=None,
        faces=faces,
        ai_speaking=False,
        now_ts=time.monotonic(),
    )

    assert len(captured_prompts) == 2
    assert "前回のあなたの発話は割り込みで中断されました" in captured_prompts[0]
    assert "最初の文です。" in captured_prompts[0]
    assert "前回のあなたの発話は割り込みで中断されました" not in captured_prompts[1]


def test_interruption_tracking_can_be_disabled(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path / "ws"),
        tts_progress_tracking_enabled=False,
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    snap = SpeechInterruption("話した。", "", 0.0, "残り。")
    orch._remember_interruption(snap, source="barge-in")
    assert orch._pending_interruption is None
    note, popped = orch._take_interruption_note()
    assert note == ""
    assert popped is None


def test_interruption_handles_malformed_data_safely(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path / "ws"),
        tts_progress_tracking_enabled=True,
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)

    # Non-SpeechInterruption input must not raise
    orch._remember_interruption("corrupted_string", source="barge-in")  # type: ignore[arg-type]
    assert orch._pending_interruption is None

    # Corrupted _pending_interruption must not crash _take_interruption_note
    orch._pending_interruption = object()  # type: ignore[assignment]
    note, popped = orch._take_interruption_note()
    assert note == ""
    assert popped is None


@pytest.mark.asyncio
async def test_resume_unspoken_remainder_after_silent(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path / "ws"),
        stt_speak_quiet_sec=0,
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    orch.tts.enqueue = AsyncMock()  # type: ignore[method-assign]
    snap = SpeechInterruption(
        "最初の文です。",
        "途中の文です。",
        0.5,
        "最後の文です。",
        reason="no_face_min_chars",
        source="partial",
    )

    assert await orch._resume_interrupted_speech(snap) is True
    orch.tts.enqueue.assert_awaited_once()
    resumed = orch.tts.enqueue.await_args.args[0]
    assert "最後の文です。" in resumed
    assert orch._ai_dialogue_history[-1]["resumed"] is True


@pytest.mark.asyncio
async def test_resume_skips_explicit_stop_and_stale_interruption(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path / "ws"),
        stt_speak_quiet_sec=0,
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    orch.tts.enqueue = AsyncMock()  # type: ignore[method-assign]

    stopped = SpeechInterruption("話した。", "", 0.0, "残り。", reason="stop_word", source="partial")
    assert await orch._resume_interrupted_speech(stopped) is False

    stale = SpeechInterruption("話した。", "", 0.0, "残り。", reason="no_face_min_chars")
    stale.created_at -= 60.0
    assert await orch._resume_interrupted_speech(stale) is False
    assert orch.tts.enqueue.await_count == 0


@pytest.mark.asyncio
async def test_new_turn_marks_old_audio_as_unheard_without_queuing_stale_note(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path / "ws"),
        stt_speak_quiet_sec=0,
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    snap = SpeechInterruption("最初の文です。", "途中の文です。", 0.5, "最後の文です。")
    orch._ai_dialogue_history.append(
        {"role": "ai", "speaker_label": "AI", "text": "最初の文です。途中の文です。最後の文です。"}
    )

    class _FakeTts:
        available = False
        is_speaking = True
        has_pending = False
        speaking_since = 0.0
        last_ended_at = 0.0

        def __init__(self) -> None:
            self.enqueued: list[str] = []

        def stop(self):
            return snap

        async def enqueue(self, text: str) -> None:
            self.enqueued.append(text)

        def unduck(self) -> None:
            pass

    fake_tts = _FakeTts()
    orch.tts = fake_tts  # type: ignore[assignment]

    async def _fake_send(prompt: str, *, silent_mode: bool = False, on_speak=None) -> ClaudeTurnResult:
        if on_speak is not None:
            await on_speak("新しい返事です。")
        return ClaudeTurnResult(
            session_id="s1",
            full_text="<speak>新しい返事です。</speak>",
            spoken_segments=["新しい返事です。"],
        )

    orch.claude_main.send = _fake_send  # type: ignore[method-assign]
    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="ちょっと待って",
        is_manual=False,
        forced_action=None,
        faces=[],
        ai_speaking=True,
        now_ts=time.monotonic(),
    )

    assert orch._pending_interruption is None
    assert snap.reason == "new_turn"
    assert orch._ai_dialogue_history[-3]["interrupted"] is True
    assert "新しい返事です。" in fake_tts.enqueued
