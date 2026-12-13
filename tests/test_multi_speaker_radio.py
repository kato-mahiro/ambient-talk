"""Tests for multi-speaker separation, per-speaker quiet waits, and background radio suppression."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from ambient_talk.agents.protocol import ClaudeTurnResult
from ambient_talk.config import Settings
from ambient_talk.runtime.orchestrator import AmbientOrchestrator


def _make_orch(tmp_path: Path, **overrides: object) -> AmbientOrchestrator:
    settings = Settings(
        _env_file=None,
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path / "ws"),
        **overrides,  # type: ignore[arg-type]
    )
    return AmbientOrchestrator(settings, use_camera=False, use_mic=False)


def test_enqueue_endpoint_segments_preserves_distinct_speakers(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path, stt_merge_endpoint_segments=True)
    orch._enqueue_endpoint_segments(
        [
            ("S1", "次のニュース"),
            ("S1", "をお伝えします。"),
            ("S2", "ねえ、今何時？"),
            ("S1", "続いて天気です。"),
        ]
    )
    items = []
    while not orch._utterance_queue.empty():
        spk, text, *_ = orch._utterance_queue.get_nowait()
        items.append((spk, text))
    assert items == [
        ("S1", "次のニュース をお伝えします。"),
        ("S2", "ねえ、今何時？"),
        ("S1", "続いて天気です。"),
    ]


@pytest.mark.asyncio
async def test_per_speaker_endpoint_hold_and_speak_quiet_ignore_continuous_radio(tmp_path: Path) -> None:
    orch = _make_orch(
        tmp_path,
        stt_endpoint_hold_sec=0.12,
        stt_endpoint_hold_max_sec=3.0,
        stt_speak_quiet_sec=0.12,
        stt_speak_max_wait_sec=3.0,
    )
    orch._background_speakers.add("S1")
    now = time.monotonic()
    orch._last_partial_by_speaker["S2"] = now - 0.02
    orch._last_partial_by_speaker["S1"] = now

    # Radio S1 keeps emitting partials continuously while owner S2 has stopped talking.
    stop_radio = False

    async def _radio_chatter() -> None:
        while not stop_radio:
            orch._last_partial_by_speaker["S1"] = time.monotonic()
            await asyncio.sleep(0.03)

    radio_task = asyncio.create_task(_radio_chatter())
    try:
        t0 = time.monotonic()
        orch._hold_endpoint_segments([("S1", "ラジオのニュースです"), ("S2", "今何時？")])
        await asyncio.wait_for(orch._utterance_queue.get(), timeout=0.8)
        elapsed_hold = time.monotonic() - t0
        # Flushed based on S2's quiet (~0.12s), NOT blocked up to max_hold (3.0s) by S1 radio!
        assert elapsed_hold < 0.7

        t1 = time.monotonic()
        await asyncio.wait_for(orch._wait_for_owner_quiet(speaker="S2"), timeout=0.6)
        elapsed_speak_wait = time.monotonic() - t1
        assert elapsed_speak_wait < 0.5
    finally:
        stop_radio = True
        await radio_task


@pytest.mark.asyncio
async def test_background_speaker_auto_marked_filtered_and_unmarked_on_callout(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path, background_speaker_silent_streak=2)
    orch.claude_main.send = AsyncMock(  # type: ignore[method-assign]
        return_value=ClaudeTurnResult(session_id="s1", full_text="<silent/>", spoken_segments=[], is_silent=True)
    )

    # Two consecutive <silent/> turns from S1 (radio) with no camera faces -> S1 marked background
    for line in ("次のニュースをお伝えします。", "関東地方の天気です。"):
        await orch._handle_direct_utterance(
            spk="S1",
            raw_seg=line,
            is_manual=False,
            forced_action=None,
            faces=[],
            ai_speaking=False,
            now_ts=time.monotonic(),
        )
    assert orch.claude_main.send.await_count == 2
    assert "S1" in orch._background_speakers

    # 3rd turn from S1 without callout -> skipped locally without calling LLM!
    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="ここでコマーシャルです。",
        is_manual=False,
        forced_action=None,
        faces=[],
        ai_speaking=False,
        now_ts=time.monotonic(),
    )
    assert orch.claude_main.send.await_count == 2  # unchanged!

    # Mixed batch [S1 radio, S2 owner] -> S1 is stripped, ONLY S2 reaches the LLM
    captured_prompts: list[str] = []

    async def _capture_send(prompt: str, *, silent_mode: bool = False, on_speak=None) -> ClaudeTurnResult:
        captured_prompts.append(prompt)
        return ClaudeTurnResult(
            session_id="s1",
            full_text="<speak>じゅうにじ だよ。</speak>",
            spoken_segments=["じゅうにじ だよ。"],
        )

    orch.claude_main.send = _capture_send  # type: ignore[method-assign]
    await orch._utterance_queue.put(("S2", "今何時？", False, None))
    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="ただいまの時刻をお知らせします。",
        is_manual=False,
        forced_action=None,
        faces=[],
        ai_speaking=False,
        now_ts=time.monotonic(),
    )
    assert len(captured_prompts) == 1
    latest_section = captured_prompts[0].split("最新発話:", 1)[1]
    assert "今何時？" in latest_section
    assert "ただいまの時刻をお知らせします。" not in latest_section
    assert any(
        e["speaker_label"] == "S1" and "ただいまの時刻をお知らせします。" in e["text"]
        for e in orch._ambient_background_log
    )
    assert "S2" in orch._active_dialogue_speakers

    # Safety valve: if S1 utters a callout keyword, background status is immediately cleared
    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="もしもし、聞こえる？",
        is_manual=False,
        forced_action=None,
        faces=[],
        ai_speaking=False,
        now_ts=time.monotonic(),
    )
    assert "S1" not in orch._background_speakers
    assert len(captured_prompts) == 2


@pytest.mark.asyncio
async def test_local_no_mouth_does_not_pollute_dialogue_history(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path, background_speaker_silent_streak=2)
    orch.claude_main.send = AsyncMock()  # type: ignore[method-assign]
    silent_face = [{"face_id": "face_001", "looking_at_cam": False, "mouth_moving": False}]

    # Both consecutive TV/radio sentences must be skipped (not turn engaged_recently=True on #2!)
    for text in ("最初のニュースです。", "二つ目のニュースです。"):
        await orch._handle_direct_utterance(
            spk="S1",
            raw_seg=text,
            is_manual=False,
            forced_action=None,
            faces=silent_face,
            ai_speaking=False,
            now_ts=time.monotonic(),
        )
    assert orch.claude_main.send.await_count == 0
    assert len(orch._ai_dialogue_history) == 0
    assert "S1" in orch._background_speakers
