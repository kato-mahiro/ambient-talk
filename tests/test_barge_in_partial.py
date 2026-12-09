"""Partial-result barge-in filtering: echo / short fragments / stop-intent words."""

from types import SimpleNamespace

from ambient_talk.audio.echo_guard import EchoGuard
from ambient_talk.config import Settings
from ambient_talk.runtime.orchestrator import AmbientOrchestrator

OWNER = [{"face_id": "face_owner", "mouth_moving": True}]


def _orch(spoken: str | None = None):
    guard = EchoGuard()
    if spoken:
        guard.record_ai_speech(spoken)
    return SimpleNamespace(
        settings=Settings(),
        echo_guard=guard,
        _BACKCHANNEL_PARTIALS=AmbientOrchestrator._BACKCHANNEL_PARTIALS,
        _STOP_INTENT_WORDS=AmbientOrchestrator._STOP_INTENT_WORDS,
    )


def _check(o, text):
    return AmbientOrchestrator._should_barge_in_on_partial(o, text, OWNER)


def test_echo_partial_does_not_barge_in():
    o = _orch("了解、裏で調べておくね。終わったら知らせるよ。")
    assert _check(o, "裏で調べておくね") is False
    assert _check(o, "了解裏で調べ") is False


def test_short_fragment_does_not_barge_in():
    o = _orch()
    assert _check(o, "えっと") is False
    assert _check(o, "あれ") is False
    assert _check(o, "なるほど") is False


def test_stop_intent_words_barge_in_even_when_short():
    o = _orch()
    for w in ("ストップ", "止まって", "待って", "うるさい", "黙って"):
        assert _check(o, w) is True
    assert _check(o, "明日の天気は") is True


def test_background_short_or_cameraless_does_not_barge_in():
    o = _orch()
    other = [{"face_id": "face_001", "mouth_moving": True}]
    assert AmbientOrchestrator._should_barge_in_on_partial(o, "明日の天気はどうかな", []) is False
    assert AmbientOrchestrator._should_barge_in_on_partial(o, "明日の天気はどうかな", other) is False


def test_call_words_barge_in_without_face():
    o = _orch()
    assert AmbientOrchestrator._should_barge_in_on_partial(o, "ちょっと待って", []) is False
    assert AmbientOrchestrator._should_barge_in_on_partial(o, "ドロシー聞いて", []) is True


def test_long_utterance_barge_in_and_disable():
    o = _orch()
    long_text = "あ" * 5 + "いろはにほへとちりぬるをわかよたれそつねならむうゐのおくやまけふこえてあさき"
    assert AmbientOrchestrator._should_barge_in_on_partial(o, long_text, []) is True
    o.settings = Settings(barge_in_long_chars=0)
    assert AmbientOrchestrator._should_barge_in_on_partial(o, long_text, []) is False


def test_garbled_echo_partial_does_not_barge_in():
    o = _orch("うん、再起動ありがとう。ドリーって呼ばれたときと、長めの発話のときだけ、とまるようにしてあるよ。")
    assert _check(o, "うん、再起動ありがと") is False
    assert _check(o, "うん、再起動ありがとお") is False


def test_fuzzy_echo_threshold_zero_disables():
    o = _orch("こちらこそ、ありがとう。またいつでも、よんでね。")
    assert o.echo_guard.fuzzy_echo_similarity("こちらこそあり") >= 0.9
    o.settings = Settings(barge_in_echo_fuzzy_threshold=0)
    assert o.settings.barge_in_echo_fuzzy_threshold == 0


def test_unrelated_speech_still_barges_in():
    o = _orch("うん、再起動ありがとう。")
    assert _check(o, "ちょっとまってそれはちがうよ") is True


# ---------------------------------------------------------------- endpoint hold (話し途中で返さない)
import asyncio
import time
from collections import deque


def _hold_orch(**settings):
    o = object.__new__(AmbientOrchestrator)
    o.settings = Settings(**settings)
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
