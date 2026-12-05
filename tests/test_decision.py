"""Unit tests for Jev score-to-action routing and single-parameter threshold tuning."""

from ambient_talk.clients.jev import JevScores
from ambient_talk.config import Settings
from ambient_talk.pipeline.decision import decide_action


def _scores(**kwargs) -> JevScores:
    defaults = dict(
        is_addressed=0.1,
        is_turn_complete=0.9,
        is_barge_in_intent=None,
        is_meaningful_log=0.8,
        needs_proactive_action=0.1,
        raw={},
    )
    defaults.update(kwargs)
    return JevScores(**defaults)


def test_decide_respond_and_wait_more():
    s = Settings()
    assert decide_action(_scores(is_addressed=0.85, is_turn_complete=0.90), s) == "RESPOND"
    assert decide_action(_scores(is_addressed=0.85, is_turn_complete=0.25), s) == "WAIT_MORE"
    assert decide_action(_scores(is_addressed=0.85, is_turn_complete=0.25), s, force_complete=True) == "RESPOND"


def test_decide_proactive_log_and_ignore():
    s = Settings()
    assert decide_action(_scores(is_addressed=0.2, needs_proactive_action=0.82), s) == "PROACTIVE"
    assert decide_action(_scores(is_addressed=0.2, needs_proactive_action=0.2, is_meaningful_log=0.7), s) == "LOG_ONLY"
    assert decide_action(_scores(is_addressed=0.1, needs_proactive_action=0.1, is_meaningful_log=0.1), s) == "IGNORED"


def test_single_parameter_address_threshold_tuning():
    s = Settings()
    borderline = _scores(is_addressed=0.55, is_turn_complete=0.9)
    # Conservative threshold -> silent log
    assert decide_action(borderline, s, address_threshold=0.75) == "LOG_ONLY"
    # Proactive threshold -> responds
    assert decide_action(borderline, s, address_threshold=0.45) == "RESPOND"


def test_decide_noise_or_tv_choice_is_ignored():
    s = Settings()
    tv_scores = _scores(
        is_addressed=0.05,
        is_other_or_self=0.10,
        is_noise_or_tv=0.85,
        is_meaningful_log=0.15,
        needs_proactive_action=0.80,
        target_choice="noise_or_tv",
    )
    assert decide_action(tv_scores, s) == "IGNORED"
