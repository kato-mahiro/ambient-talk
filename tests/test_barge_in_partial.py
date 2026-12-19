"""Partial speech only ducks provisionally; endpoint content goes to the LLM for arbitration."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from ambient_talk.config import Settings
from ambient_talk.runtime.orchestrator import AmbientOrchestrator
from ambient_talk.tts.echo_guard import EchoGuard

OWNER = [{"face_id": "face_owner", "mouth_moving": True}]


class _BargeHarness(AmbientOrchestrator):
    """Minimal orchestrator surface for barge-in unit tests (no audio / no subprocesses)."""

    def __init__(self, spoken: str | None = None, **overrides: object) -> None:
        self.settings = Settings(_env_file=None, **overrides)  # type: ignore[arg-type]
        self.echo_guard = EchoGuard()
        self.tts = SimpleNamespace(
            is_speaking=False,
            has_pending=False,
            speaking_since=0.0,
            duck=Mock(),
            unduck=Mock(),
        )
        self._log = lambda _msg: None
        if spoken:
            self.echo_guard.record_ai_speech(spoken)


def _orch(spoken: str | None = None, **overrides: object) -> _BargeHarness:
    return _BargeHarness(spoken, **overrides)


def _check(o, text):
    return o._should_duck_for_partial(text, OWNER)


def test_echo_partial_does_not_trigger_provisional_duck():
    o = _orch("了解、裏で調べておくね。終わったら知らせるよ。")
    assert _check(o, "裏で調べておくね") is False
    assert _check(o, "了解裏で調べ") is False


def test_short_fragment_does_not_trigger_provisional_duck():
    o = _orch()
    assert _check(o, "えっと") is False
    assert _check(o, "あれ") is False
    assert _check(o, "なるほど") is False


def test_words_have_no_special_partial_override():
    o = _orch()
    # No phrase list decides to stop playback; all words use the same generic threshold.
    assert o._should_duck_for_partial("待って", []) is False
    assert o._should_duck_for_partial("明日の天気", []) is False
    assert o._should_duck_for_partial("明日の天気はどうかな", []) is True


def test_camera_less_short_speech_uses_higher_threshold():
    o = _orch()
    other = [{"face_id": "face_001", "mouth_moving": True}]
    assert o._should_duck_for_partial("明日の天気", []) is False  # 5 chars < no-face 8
    assert o._should_duck_for_partial("明日の天気はどうかな", []) is True  # 10 chars >= 8
    assert o._should_duck_for_partial("明日の天気", other) is False


def test_call_alias_does_not_bypass_generic_threshold():
    o = _orch(agent_aliases="ドロシー")
    assert o._should_duck_for_partial("ドロシー", []) is False
    assert o._should_duck_for_partial("ドロシー、ちょっと聞いて", []) is True


def test_long_partial_triggers_duck_and_can_be_disabled():
    o = _orch()
    long_text = "あ" * 5 + "いろはにほへとちりぬるをわかよたれそつねならむうゐのおくやまけふこえてあさき"
    assert o._should_duck_for_partial(long_text, []) is True
    o.settings = Settings(
        _env_file=None,
        barge_in_long_chars=0,
        barge_in_min_chars=999,
        barge_in_min_chars_no_face=999,
    )
    assert o._should_duck_for_partial(long_text, []) is False


def test_camera_mode_threshold_is_configurable():
    assert _orch()._should_duck_for_partial("明日の天気はどうかな", []) is True
    assert _orch(barge_in_min_chars_no_face=12)._should_duck_for_partial(
        "明日の天気はどうかな", []
    ) is False


def test_camera_mode_ignore_and_gate():
    ignore = _orch(barge_in_camera_mode="ignore")
    assert ignore._should_duck_for_partial("明日の天気", []) is True  # 5 >= 4

    gate = _orch(barge_in_camera_mode="gate")
    assert gate._should_duck_for_partial("明日の天気はどうかな", []) is False
    assert gate._should_duck_for_partial("ちょっと待って", []) is False  # legacy gate affects duck only


def test_garbled_echo_partial_does_not_trigger_duck():
    o = _orch("うん、再起動ありがとう。ドリーって呼ばれたときと、長めの発話のときだけ、とまるようにしてあるよ。")
    assert _check(o, "うん、再起動ありがと") is False
    assert _check(o, "うん、再起動ありがとお") is False


def test_fuzzy_echo_threshold_zero_disables():
    o = _orch("こちらこそ、ありがとう。またいつでも、よんでね。")
    assert o.echo_guard.fuzzy_echo_similarity("こちらこそあり") >= 0.9
    o.settings = Settings(_env_file=None, barge_in_echo_fuzzy_threshold=0)
    assert o.settings.barge_in_echo_fuzzy_threshold == 0


def test_generic_qualifying_speech_triggers_duck():
    o = _orch("うん、再起動ありがとう。")
    assert _check(o, "ちょっとまってそれはちがうよ") is True


async def test_partial_candidate_ducks_reversibly_without_stopping():
    o = _orch()
    o.settings = Settings(_env_file=None, tts_duck_gain=0.25)

    o._duck_for_partial_candidate(reason="no_face_min_chars")
    assert o._partial_candidate_ducked is True
    o.tts.duck.assert_called_once_with(0.25)
    o.tts.unduck.assert_not_called()

    o._release_partial_candidate_duck()
    assert o._partial_candidate_ducked is False
    o.tts.unduck.assert_called_once_with()


# ---------------------------------------------------------------- endpoint hold (話し途中で返さない)
import asyncio
import time
from collections import deque


def _hold_orch(**settings):
    o = object.__new__(AmbientOrchestrator)
    o.settings = Settings(_env_file=None, **settings)
    o._stopped = False
    o._last_partial_ts = time.monotonic()
    o._endpoint_hold_task = None
    o._endpoint_hold_segs = []
    o._endpoint_hold_started_ts = 0.0
    o._utterance_queue = asyncio.Queue()
    o._stt_enqueue_times = deque()
    o._log = lambda _msg: None
    return o


async def test_endpoint_waits_until_partials_stop():
    o = _hold_orch(stt_endpoint_hold_sec=0.2, stt_endpoint_hold_max_sec=2.0)
    AmbientOrchestrator._hold_endpoint_segments(o, [("S1", "だから、")])
    await asyncio.sleep(0.05)
    assert o._utterance_queue.empty()  # still speaking -> no turn yet
    await asyncio.sleep(0.3)
    spk, text, *_ = o._utterance_queue.get_nowait()
    assert (spk, text) == ("S1", "だから、")
    assert o._endpoint_hold_task is None


async def test_endpoint_continuation_is_merged():
    o = _hold_orch(stt_endpoint_hold_sec=0.2, stt_endpoint_hold_max_sec=2.0)
    AmbientOrchestrator._hold_endpoint_segments(o, [("S1", "だから、")])
    await asyncio.sleep(0.05)
    o._last_partial_ts = time.monotonic()  # owner kept talking
    AmbientOrchestrator._hold_endpoint_segments(o, [("S1", "今までできてたでしょ。")])
    await asyncio.sleep(0.1)
    assert o._utterance_queue.empty()
    await asyncio.sleep(0.25)
    _, text, *_ = o._utterance_queue.get_nowait()
    assert text == "だから、 今までできてたでしょ。"


async def test_endpoint_hold_zero_disables():
    o = _hold_orch(stt_endpoint_hold_sec=0)
    AmbientOrchestrator._hold_endpoint_segments(o, [("S1", "すぐ返事")])
    _, text, *_ = o._utterance_queue.get_nowait()
    assert text == "すぐ返事"


async def test_short_utterance_while_reply_is_pending_reaches_llm(tmp_path):
    from ambient_talk.agents.protocol import ClaudeTurnResult

    settings = Settings(
        _env_file=None,
        ai_gateway_api_key="",
        soniox_api_key="",
        sound_cues=False,
        claude_workspace_dir=str(tmp_path / "ws"),
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    orch.tts._speaking = True
    orch.claude_main.send = AsyncMock(  # type: ignore[method-assign]
        return_value=ClaudeTurnResult(
            session_id="s1", full_text="<silent/>", spoken_segments=[], is_silent=True
        )
    )

    await orch._process_utterance("S1", "まだ？", False, None)

    orch.claude_main.send.assert_awaited_once()
    prompt = orch.claude_main.send.await_args.args[0]
    assert "最新発話:" in prompt and "raw=まだ？" in prompt
    assert "会話文脈と視覚情報も参考に判断" in prompt
    assert orch.tts.is_speaking is True  # <silent/> lets the existing reply continue
