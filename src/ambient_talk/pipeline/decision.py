"""Threshold-based action routing on top of Jev probability scores."""

from __future__ import annotations

from typing import Literal

from ..clients.jev import JevScores
from ..config import Settings

ActionKind = Literal["RESPOND", "WAIT_MORE", "PROACTIVE", "LOG_ONLY", "IGNORED"]


def decide_action(
    scores: JevScores,
    settings: Settings,
    *,
    address_threshold: float | None = None,
    proactive_threshold: float | None = None,
    force_complete: bool = False,
) -> ActionKind:
    """Convert raw Jev probabilities into an explicit surface action using configurable thresholds."""
    addr_th = settings.address_threshold if address_threshold is None else address_threshold
    proact_th = settings.proactive_threshold if proactive_threshold is None else proactive_threshold
    complete = force_complete or (scores.is_turn_complete >= settings.turn_complete_threshold)

    if scores.is_addressed >= addr_th:
        return "RESPOND" if complete else "WAIT_MORE"

    if scores.needs_proactive_action >= proact_th and scores.is_noise_or_tv < 0.50:
        return "PROACTIVE" if complete else "WAIT_MORE"

    if scores.is_meaningful_log >= settings.meaningful_log_threshold and scores.is_noise_or_tv < 0.60:
        return "LOG_ONLY"

    return "IGNORED"
