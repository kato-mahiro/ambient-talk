"""Speech arbitration for background-task reports.

Background task completions are never narrated straight away. Instead they are queued here and,
once the conversation has been quiet for a while, the orchestrator speaks a *short offer*
("◯◯の件、終わったよ。いま話してもいい？"). Only after the owner agrees is the full report
generated. "Later" answers (or no answer) push the report back for a later retry; after
``max_attempts`` offers, or on an explicit "いらない", the report is discarded.

This module is pure logic (no asyncio / TTS) so it can be unit tested in isolation.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Literal, Protocol

ReportReply = Literal["allow", "later", "discard"]


class _TaskLike(Protocol):
    task_id: str
    goal: str
    status: str
    reported: bool


@dataclass
class ReportEntry:
    task: _TaskLike
    attempts: int = 0  # how many times the offer has been spoken
    not_before: float = 0.0  # monotonic time before which the offer must not be repeated


@dataclass
class ActiveOffer:
    entry: ReportEntry
    asked_at: float
    text: str


_DISCARD_RE = re.compile(r"(いらない|要らない|いらん|不要|聞かなくていい|きかなくていい|捨てて|すてて|破棄|忘れて|わすれて)")
_LATER_RE = re.compile(
    r"(あとで|後で|のちほど|後ほど|今はいい|いまはいい|今じゃない|いまじゃない|待って|まって|"
    r"だめ|ダメ|駄目|やめて|いや[、。！]?$|いいえ|ちょっと後|ちょっとあと|また今度|あとにして|後にして|ストップ|no\b|later\b)",
    re.IGNORECASE,
)
_ALLOW_RE = re.compile(
    r"(いいよ|いいですよ|いいです|どうぞ|教えて|おしえて|聞かせて|きかせて|話して|はなして|聞く|きく|"
    r"お願い|おねがい|オッケー|おっけー|オーケー|オッケ|ok\b|okay\b|yes\b|"
    r"^はい[、。！]?$|^うん[、。！]?$|^ええ[、。！]?$|^いい[、。！]?$|^どうなった|^どうだった)",
    re.IGNORECASE,
)


def parse_report_reply(text: str) -> ReportReply | None:
    """Classify a short owner answer to a report offer. None = unrelated / ambiguous."""
    cleaned = re.sub(r"\s+", "", text or "").strip()
    if not cleaned:
        return None
    if _DISCARD_RE.search(cleaned):
        return "discard"
    if _LATER_RE.search(cleaned):
        return "later"
    # Allow only for concise utterances so a long unrelated sentence is not taken as consent.
    if len(cleaned) <= 20 and _ALLOW_RE.search(cleaned):
        return "allow"
    return None


_URLISH_RE = re.compile(r"(https?://\S+|\S*/\S+|`[^`]*`)")
_CLAUSE_SPLIT_RE = re.compile(r"[。．.!！?？\n]")
_SOFT_SPLIT_RE = re.compile(r"[、,，:：（(「『\[]")


def short_task_label(goal: str, max_chars: int = 24) -> str:
    """A short spoken label for a task goal (first clause, no paths/URLs, truncated)."""
    text = _URLISH_RE.sub("", goal or "").strip()
    text = _CLAUSE_SPLIT_RE.split(text, maxsplit=1)[0].strip()
    if len(text) > max_chars:
        head = _SOFT_SPLIT_RE.split(text, maxsplit=1)[0].strip()
        text = head if 4 <= len(head) <= max_chars else text[:max_chars]
    text = text.strip(" 、,。・-")
    return text or "たのまれてた作業"


def build_report_offer(task: _TaskLike, *, max_chars: int = 24, retry: bool = False) -> str:
    label = short_task_label(task.goal, max_chars)
    again = "さっきの、" if retry else ""
    if task.status == "failed":
        return f"{again}{label}のけん、うまくいかなかったみたい。いま話してもいい？"
    return f"{again}{label}のけん、おわったよ。いま話してもいい？"


@dataclass
class ReportQueue:
    """FIFO of finished tasks waiting to be offered, plus the single in-flight offer."""

    max_attempts: int = 3
    retry_delay_sec: float = 60.0
    answer_timeout_sec: float = 25.0
    _items: deque[ReportEntry] = field(default_factory=deque)
    current: ActiveOffer | None = None

    def __len__(self) -> int:
        return len(self._items) + (1 if self.current is not None else 0)

    @staticmethod
    def _alive(task: _TaskLike) -> bool:
        return not task.reported and task.status != "aborted"

    def contains(self, task_id: str) -> bool:
        if self.current is not None and self.current.entry.task.task_id == task_id:
            return True
        return any(e.task.task_id == task_id for e in self._items)

    def add(self, task: _TaskLike) -> bool:
        if not self._alive(task) or self.contains(task.task_id):
            return False
        self._items.append(ReportEntry(task))
        return True

    def prune(self) -> None:
        self._items = deque(e for e in self._items if self._alive(e.task))
        if self.current is not None and not self._alive(self.current.entry.task):
            self.current = None

    def next_ready(self, now: float) -> ReportEntry | None:
        """Oldest entry whose retry delay has passed (strict order: one at a time)."""
        if self.current is not None:
            return None
        self.prune()
        for entry in self._items:
            if entry.not_before <= now:
                return entry
        return None

    def start_offer(self, entry: ReportEntry, now: float, text: str) -> ActiveOffer:
        self._items.remove(entry)
        entry.attempts += 1
        self.current = ActiveOffer(entry=entry, asked_at=now, text=text)
        return self.current

    def offer_expired(self, now: float) -> bool:
        return self.current is not None and (now - self.current.asked_at) >= self.answer_timeout_sec

    def accept(self) -> _TaskLike | None:
        """Owner agreed: hand back the task for the full report."""
        if self.current is None:
            return None
        task = self.current.entry.task
        self.current = None
        return task

    def defer(
        self,
        now: float,
        *,
        count_attempt: bool = True,
        delay_sec: float | None = None,
    ) -> Literal["requeued", "dropped", "none"]:
        """Put the current offer back (front of the queue) or drop it after max attempts.

        ``count_attempt=False`` is for offers pre-empted by higher-priority speech (they do not
        use up an attempt). ``delay_sec`` defaults to ``retry_delay_sec``.
        """
        if self.current is None:
            return "none"
        entry = self.current.entry
        self.current = None
        if not count_attempt:
            entry.attempts = max(0, entry.attempts - 1)
        if self.max_attempts > 0 and entry.attempts >= self.max_attempts:
            entry.task.reported = True
            return "dropped"
        if delay_sec is None:
            delay_sec = self.retry_delay_sec if count_attempt else 0.0
        entry.not_before = now + max(0.0, delay_sec)
        self._items.appendleft(entry)
        return "requeued"

    def discard(self) -> _TaskLike | None:
        if self.current is None:
            return None
        task = self.current.entry.task
        task.reported = True
        self.current = None
        return task

    def requeue_front(self, task: _TaskLike) -> None:
        """Put a task back at the head (e.g. the full report was cut off before any speech)."""
        if self._alive(task) and not self.contains(task.task_id):
            self._items.appendleft(ReportEntry(task, attempts=0))
