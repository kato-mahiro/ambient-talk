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
