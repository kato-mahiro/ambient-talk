"""Tests for per-clause TTS progress tracking and one-shot interruption notes."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from ambient_talk.audio.tts_player import SpeechInterruption, SpeechProgressTracker
from ambient_talk.clients.claude import ClaudeTurnResult
from ambient_talk.config import Settings
from ambient_talk.runtime.orchestrator import AmbientOrchestrator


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
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False, use_jev=False)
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
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path / "ws"),
        tts_progress_tracking_enabled=False,
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False, use_jev=False)
    snap = SpeechInterruption("話した。", "", 0.0, "残り。")
    orch._remember_interruption(snap, source="barge-in")
    assert orch._pending_interruption is None
    note, popped = orch._take_interruption_note()
    assert note == ""
    assert popped is None


def test_interruption_handles_malformed_data_safely(tmp_path: Path):
    settings = Settings(
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path / "ws"),
        tts_progress_tracking_enabled=True,
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False, use_jev=False)

    # Non-SpeechInterruption input must not raise
    orch._remember_interruption("corrupted_string", source="barge-in")  # type: ignore[arg-type]
    assert orch._pending_interruption is None

    # Corrupted _pending_interruption must not crash _take_interruption_note
    orch._pending_interruption = object()  # type: ignore[assignment]
    note, popped = orch._take_interruption_note()
    assert note == ""
    assert popped is None
