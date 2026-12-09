"""Speech arbitration: background-task report offers and permission prompts vs. normal replies."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from types import SimpleNamespace

from ambient_talk.clients.claude import BackgroundTask
from ambient_talk.clients.permissions import PermissionRequest
from ambient_talk.config import Settings
from ambient_talk.runtime.orchestrator import AmbientOrchestrator
from ambient_talk.runtime.report_arbiter import (
    ReportQueue,
    build_report_offer,
    parse_report_reply,
    short_task_label,
)


def _task(tid: str = "t01", goal: str = "ログのまとめ", status: str = "completed") -> BackgroundTask:
    return BackgroundTask(task_id=tid, goal=goal, status=status, result_text="結果テキスト")


# ---------------------------------------------------------------- pure logic
def test_parse_report_reply():
    for t in ("いいよ", "うん", "はい", "教えて", "どうぞ", "聞かせて", "オッケー"):
        assert parse_report_reply(t) == "allow", t
    for t in ("あとで", "後でね", "今はいい", "ちょっと待って", "だめ", "また今度"):
        assert parse_report_reply(t) == "later", t
    for t in ("いらない", "それはもう不要", "忘れていいよ"):
        assert parse_report_reply(t) == "discard", t
    assert parse_report_reply("いいよ、でも後で") == "later"
    assert parse_report_reply("明日の天気はどうなるかなあ、雨が降るといやだなあと思ってるんだけど") is None
    assert parse_report_reply("") is None


def test_short_label_and_offer_text():
    assert short_task_label("ログ分析。詳しくは logs/ambient-talk.log を見る") == "ログ分析"
    assert len(short_task_label("あ" * 80, 24)) <= 24
    assert short_task_label("") == "たのまれてた作業"
    offer = build_report_offer(_task(goal="人物トラッカーの試作"))
    assert "人物トラッカーの試作" in offer and offer.endswith("いま話してもいい？")
    assert "うまくいかなかった" in build_report_offer(_task(status="failed"))
    assert build_report_offer(_task(), retry=True).startswith("さっきの")


def test_queue_one_at_a_time_and_in_order():
    q = ReportQueue(max_attempts=3, retry_delay_sec=60, answer_timeout_sec=10)
    a, b = _task("t01"), _task("t02")
    assert q.add(a) and q.add(b)
    assert not q.add(a)  # no duplicates
    e = q.next_ready(0.0)
    assert e is not None and e.task is a
    q.start_offer(e, 0.0, "offer")
    assert q.next_ready(0.0) is None  # nothing else while an offer is open
    assert q.accept() is a
    e2 = q.next_ready(0.0)
    assert e2 is not None and e2.task is b


def test_queue_defer_retry_and_drop():
    q = ReportQueue(max_attempts=2, retry_delay_sec=30, answer_timeout_sec=10)
    t = _task()
    q.add(t)
    q.start_offer(q.next_ready(0.0), 0.0, "x")
    assert q.offer_expired(10.0) and not q.offer_expired(5.0)
    assert q.defer(10.0) == "requeued"
    assert q.next_ready(20.0) is None  # retry delay
    e = q.next_ready(41.0)
    assert e is not None and e.attempts == 1
    q.start_offer(e, 41.0, "x")
    assert q.defer(42.0) == "dropped"
    assert t.reported is True and len(q) == 0


def test_queue_preempt_does_not_use_attempt_and_skips_aborted():
    q = ReportQueue(max_attempts=1)
    t = _task()
    q.add(t)
    q.start_offer(q.next_ready(0.0), 0.0, "x")
    assert q.defer(1.0, count_attempt=False) == "requeued"
    assert q.next_ready(1.0) is not None  # immediately offerable again
    t.status = "aborted"
    assert q.next_ready(1.0) is None and len(q) == 0


# ---------------------------------------------------------------- orchestrator wiring
class _FakeTts:
    def __init__(self) -> None:
        self.is_speaking = False
        self.has_pending = False
        self.last_ended_at = 0.0
        self.spoken: list[str] = []

    async def enqueue(self, text: str) -> None:
        self.spoken.append(text)

    def stop(self):
        return None

    def unduck(self) -> None:
        pass


def _orch(**overrides) -> AmbientOrchestrator:
    o = AmbientOrchestrator.__new__(AmbientOrchestrator)
    o.settings = Settings(_env_file=None, **overrides)
    o.mode = "ACTIVE"
    o._stopped = False
    o.tts = _FakeTts()
    o.claude_main = SimpleNamespace(busy=False)
    o.echo_guard = SimpleNamespace(record_ai_speech=lambda _t: None)
    o.camera = None
    o.cues = SimpleNamespace(play=lambda _n: None)
    o._on_log = None
    o._on_chat = None
    o._log_file = __import__("pathlib").Path("/dev/null")
    o._reports = ReportQueue(
        max_attempts=o.settings.report_offer_max_attempts,
        retry_delay_sec=o.settings.report_offer_retry_delay_sec,
        answer_timeout_sec=o.settings.report_offer_answer_timeout_sec,
    )
    o._report_offer_note = ""
    o._report_in_progress = False
    o._turn_active = False
    o._last_user_utterance_ts = 0.0
    o._last_partial_ts = 0.0
    o._last_ai_reply_ts = 0.0
    o._spoken_permission_ids = set()
    o._pending_permissions = deque()
    o._pending_by_speaker = {}
    o._wait_more_timer = None
    o._utterance_queue = asyncio.Queue()
    o._ai_dialogue_history = deque(maxlen=20)
    o.reported_calls = []

    async def _fake_report(task, *, approved=False):
        task.reported = True
        o.reported_calls.append((task.task_id, approved))

    o._report_task = _fake_report
    return o


def test_floor_quiet_conditions():
    o = _orch()
    now = 100.0
    assert o._floor_is_quiet(4.0, now)
    o._last_partial_ts = 98.0  # owner speaking (partials) 2s ago
    assert not o._floor_is_quiet(4.0, now)
    o._last_partial_ts = 0.0
    o.tts.last_ended_at = 97.0  # AI just finished talking
    assert not o._floor_is_quiet(4.0, now)
    o.tts.last_ended_at = 0.0
    o.tts.is_speaking = True
    assert not o._floor_is_quiet(4.0, now)
    o.tts.is_speaking = False
    o.claude_main.busy = True
    assert not o._floor_is_quiet(4.0, now)
    o.claude_main.busy = False
    o._pending_by_speaker["S1"] = ("あとさ", 0, now, "RESPOND", None)  # WAIT_MORE
    assert not o._floor_is_quiet(4.0, now)
    o._pending_by_speaker.clear()
    o._turn_active = True
    assert not o._floor_is_quiet(4.0, now)


def test_arbiter_offers_only_after_silence_then_reports_on_allow():
    async def run():
        o = _orch()
        o._reports.add(_task("t01", "ログのまとめ"))
        o._reports.add(_task("t02", "人物トラッカーの試作"))
        now = time.monotonic()
        o._last_ai_reply_ts = now - 1.0  # AI spoke 1s ago -> no offer yet
        await o._arbiter_tick(now)
        assert o.tts.spoken == []
        o._last_ai_reply_ts = now - 10.0
        await o._arbiter_tick(now)
        assert len(o.tts.spoken) == 1 and "ログのまとめ" in o.tts.spoken[0]
        assert o.reported_calls == []  # nothing narrated before consent
        # Second report waits while the first offer is open.
        await o._arbiter_tick(time.monotonic() + 1)
        assert len(o.tts.spoken) == 1
        consumed = await o._handle_report_offer_reply("S1", "いいよ", [], is_manual=False)
        assert consumed and o.reported_calls == [("t01", True)]
        # Next report gets its own offer after the next quiet stretch.
        await o._arbiter_tick(time.monotonic() + 30)
        assert len(o.tts.spoken) == 2 and "人物トラッカー" in o.tts.spoken[1]

    asyncio.run(run())


def test_later_defers_and_unrelated_passes_through():
    async def run():
        o = _orch(report_offer_retry_delay_sec=60.0)
        t = _task()
        o._reports.add(t)
        await o._arbiter_tick(time.monotonic() + 10)
        assert await o._handle_report_offer_reply("S1", "あとで", [], is_manual=False) is True
        assert o.reported_calls == [] and o._reports.current is None and not t.reported
        assert o._reports.next_ready(time.monotonic() + 5) is None  # retry delay
        await o._arbiter_tick(time.monotonic() + 100)
        assert o._reports.current is not None and o.tts.spoken[-1].startswith("さっきの")
        # An unrelated utterance is not consumed; the offer goes back to the queue.
        consumed = await o._handle_report_offer_reply("S1", "明日の会議って何時からだっけ、資料の準備もしないと", [], is_manual=False)
        assert consumed is False and o._reports.current is None
        assert "報告の確認" in o._report_offer_prompt_block()
        assert o._report_offer_prompt_block() == ""  # one-shot

    asyncio.run(run())


def test_discard_and_no_answer_timeout():
    async def run():
        o = _orch(report_offer_answer_timeout_sec=5.0, report_offer_max_attempts=1)
        t = _task()
        o._reports.add(t)
        base = time.monotonic() + 10
        await o._arbiter_tick(base)
        assert o._reports.current is not None
        o._reports.current.asked_at = base
        await o._arbiter_tick(base + 6.0)  # no answer -> max_attempts=1 -> dropped
        assert o._reports.current is None and t.reported and len(o._reports) == 0

        t2 = _task("t02")
        o._reports.add(t2)
        await o._arbiter_tick(time.monotonic() + 20)
        assert await o._handle_report_offer_reply("S1", "それはいらない", [], is_manual=False)
        assert t2.reported and o.reported_calls == []

    asyncio.run(run())


def test_no_offer_while_permission_pending_and_sleep():
    async def run():
        o = _orch()
        o._reports.add(_task())
        loop = asyncio.get_running_loop()
        req = PermissionRequest("r1", "t09", "Bash", {}, "削除", "ファイルを消していい？", "rm x", loop.create_future())
        o._pending_permissions.append(req)
        await o._arbiter_tick(time.monotonic() + 10)
        assert o.tts.spoken == []
        o._pending_permissions.clear()
        o.mode = "SLEEP"
        await o._arbiter_tick(time.monotonic() + 10)
        assert o.tts.spoken == []

    asyncio.run(run())


def test_permission_prompt_waits_for_quiet_and_preempts_offer():
    async def run():
        o = _orch(permission_prompt_silence_sec=0.0, permission_prompt_max_wait_sec=5.0)
        o._reports.add(_task())
        await o._arbiter_tick(time.monotonic() + 10)
        assert o._reports.current is not None
        loop = asyncio.get_running_loop()
        req = PermissionRequest("r1", "t09", "Bash", {}, "削除", "ファイルを消していい？", "rm x", loop.create_future())
        o._pending_permissions.append(req)
        o.claude_main.busy = True  # a normal reply is being generated
        speaker = asyncio.create_task(o._speak_permission_prompt_when_free(req))
        await asyncio.sleep(0.5)
        assert not any("消していい" in s for s in o.tts.spoken)
        o.claude_main.busy = False
        await asyncio.wait_for(speaker, 2.0)
        assert "消していい" in o.tts.spoken[-1]
        assert "r1" in o._spoken_permission_ids
        # The open report offer was put back without spending an attempt.
        assert o._reports.current is None and o._reports.next_ready(time.monotonic()) is not None

    asyncio.run(run())


def test_permission_prompt_not_spoken_if_resolved_from_tui():
    async def run():
        o = _orch(permission_prompt_max_wait_sec=30.0)
        o.claude_main.busy = True
        loop = asyncio.get_running_loop()
        req = PermissionRequest("r1", "t09", "Bash", {}, "削除", "消していい？", "rm x", loop.create_future())
        o._pending_permissions.append(req)
        speaker = asyncio.create_task(o._speak_permission_prompt_when_free(req))
        await asyncio.sleep(0.3)
        req.future.set_result(True)
        await asyncio.wait_for(speaker, 2.0)
        assert o.tts.spoken == []

    asyncio.run(run())


def test_task_complete_only_queues():
    async def run():
        o = _orch()
        t = _task()
        await o._on_task_complete(t)
        assert o.tts.spoken == [] and o.reported_calls == [] and len(o._reports) == 1
        await o._on_task_complete(t)  # duplicate callback
        assert len(o._reports) == 1

    asyncio.run(run())


def test_offer_disabled_reports_directly_after_silence():
    async def run():
        o = _orch(report_offer_enabled=False)
        o._reports.add(_task())
        await o._arbiter_tick(time.monotonic() + 10)
        assert o.tts.spoken == [] and o.reported_calls == [("t01", False)]

    asyncio.run(run())
