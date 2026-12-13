"""Tests for multi-speaker separation, per-speaker quiet waits, and LLM speaker context."""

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
        orch._hold_endpoint_segments([("S2", "今何時？")])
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
async def test_all_speakers_reach_llm_with_speaker_context_and_no_other_speaker_filler(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path)
    orch.tts.available = True
    filler_mock = AsyncMock(return_value=False)
    orch._maybe_play_filler = filler_mock  # type: ignore[method-assign]

    captured_prompts: list[str] = []
    next_result: list[ClaudeTurnResult] = [
        ClaudeTurnResult(session_id="s1", full_text="<silent/>", spoken_segments=[], is_silent=True),
        ClaudeTurnResult(session_id="s1", full_text="<silent/>", spoken_segments=[], is_silent=True),
        ClaudeTurnResult(
            session_id="s1",
            full_text="<speak>うん、きこえてるよ。</speak>",
            spoken_segments=["うん、きこえてるよ。"],
        ),
        ClaudeTurnResult(session_id="s1", full_text="<silent/>", spoken_segments=[], is_silent=True),
        ClaudeTurnResult(
            session_id="s1",
            full_text="<speak>じゅうにじ だよ。</speak>",
            spoken_segments=["じゅうにじ だよ。"],
        ),
    ]

    async def _capture_send(prompt: str, *, silent_mode: bool = False, on_speak=None) -> ClaudeTurnResult:
        await asyncio.sleep(0)
        captured_prompts.append(prompt)
        return next_result.pop(0)

    orch.claude_main.send = _capture_send  # type: ignore[method-assign]

    # 1-2) Two <silent/> turns from S1 -> no hardcoded drop; both reach LLM and record factual stats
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
    assert len(captured_prompts) == 2

    # 3) Owner S2 talks and receives a reply -> becomes _last_dialogue_speaker
    await orch._handle_direct_utterance(
        spk="S2",
        raw_seg="聞こえてる？",
        is_manual=False,
        forced_action=None,
        faces=[],
        ai_speaking=False,
        now_ts=time.monotonic(),
    )
    assert orch._last_dialogue_speaker == "S2"
    filler_mock.reset_mock()

    # 4) Another S1 line arrives -> still reaches LLM (no code auto-filter!), with rich speaker context,
    #    and does NOT trigger speculative filler because S1 != last dialogue speaker S2.
    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="発表では動かせる？",
        is_manual=False,
        forced_action=None,
        faces=[],
        ai_speaking=False,
        now_ts=time.monotonic(),
    )
    assert len(captured_prompts) == 4
    prompt_s1 = captured_prompts[3]
    assert "話者情報(参照): 今回の話者=[S1]" in prompt_s1
    assert "直近で会話していた話者=S2" in prompt_s1
    assert "今回とは別話者" in prompt_s1
    assert "S1(会話0回・聞き流し2回)" in prompt_s1
    assert "S2(会話1回・聞き流し0回)" in prompt_s1
    assert filler_mock.await_count == 0

    # 5) Owner S2 speaks again -> prompt notes "今回と同じ話者" and filler is allowed
    await orch._handle_direct_utterance(
        spk="S2",
        raw_seg="今何時？",
        is_manual=False,
        forced_action=None,
        faces=[],
        ai_speaking=False,
        now_ts=time.monotonic(),
    )
    assert len(captured_prompts) == 5
    assert "今回と同じ話者" in captured_prompts[4]
    assert filler_mock.await_count == 1


@pytest.mark.asyncio
async def test_silent_face_still_reaches_llm_and_silent_reply_does_not_pollute_dialogue_history(
    tmp_path: Path,
) -> None:
    orch = _make_orch(tmp_path)
    orch.claude_main.send = AsyncMock(  # type: ignore[method-assign]
        return_value=ClaudeTurnResult(session_id="s1", full_text="<silent/>", spoken_segments=[], is_silent=True)
    )
    silent_face = [{"face_id": "face_001", "looking_at_cam": False, "mouth_moving": False}]

    # Camera is soft context (no hardcoded LOCAL_NO_MOUTH drop): LLM decides <silent/>,
    # and listen-through turns never pollute _ai_dialogue_history.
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
    assert orch.claude_main.send.await_count == 2
    assert len(orch._ai_dialogue_history) == 0
    assert orch._speaker_stats["S1"]["silent"] == 2
