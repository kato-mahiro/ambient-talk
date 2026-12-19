"""Tests for Claude tag parsing, TTS sentence splitting, and headless Textual TUI launch."""

import pytest

from ambient_talk.agents.protocol import (
    _SILENT_RE,
    _STOP_TTS_RE,
    _WAIT_RE,
    MAIN_SYSTEM_PROMPT,
    ClaudeTurnResult,
    DispatchedSpec,
    SpeakStreamParser,
    extract_abort_tasks,
    extract_dispatch_tasks,
    extract_speak_segments,
    sanitize_for_speech,
)
from ambient_talk.config import Settings
from ambient_talk.tts.player import split_sentences
from ambient_talk.tui.app import AmbientDebugApp


def test_speak_stream_parser_emits_phrases_incrementally():
    parser = SpeakStreamParser()  # first_min_chars=10, next_min_chars=15
    chunks = [
        "思考ログです<spe",
        "ak>ただ、こたえをまるごとたよって、",
        "かんがえるちからがそだたないしんぱいや、",
        "こどものことでだいじだよ。</sp",
        "eak><dispatch_task model=\"sonnet\">DB検索</dispatch_task>",
    ]
    out: list[str] = []
    for c in chunks:
        out.extend(parser.feed(c))
    out.extend(parser.flush())
    assert out == [
        "ただ、こたえをまるごとたよって、",
        "かんがえるちからがそだたないしんぱいや、",
        "こどものことでだいじだよ。",
    ]


def test_speak_stream_parser_avoids_choppy_micro_clips():
    parser = SpeakStreamParser(first_min_chars=10, next_min_chars=15)
    # Short greeting stays smoothly grouped instead of 3 choppy 0.6s clips
    assert parser.feed("<speak>こんにちは、きこえてるよ！どうしたの？</speak>") == [
        "こんにちは、きこえてるよ！",
        "どうしたの？",
    ]
    # Tiny tail (<6 chars) after punctuation merges into the clause
    parser2 = SpeakStreamParser(first_min_chars=10, next_min_chars=15)
    assert parser2.feed("<speak>そうだね、あしたはあめだよ。またね</speak>") == [
        "そうだね、あしたはあめだよ。またね",
    ]


def test_claude_tag_extraction_and_sanitization():
    raw = (
        "内部思考メモ: 調査が必要です\n"
        "<speak>了解、**裏で調べておくね**。https://example.com 見ておくよ。</speak>\n"
        '<dispatch_task model="sonnet">直近のDB発言ログからカプリチョーザの話題を調べる</dispatch_task>\n'
        '<dispatch_task model="opus">認証モジュールのリファクタリングを実装する</dispatch_task>\n'
        "<abort_task>t01</abort_task>"
    )
    assert extract_speak_segments(raw) == ["了解、裏で調べておくね。 見ておくよ。"]
    assert extract_dispatch_tasks(raw) == [
        DispatchedSpec(goal="直近のDB発言ログからカプリチョーザの話題を調べる", model="sonnet"),
        DispatchedSpec(goal="認証モジュールのリファクタリングを実装する", model="opus"),
    ]
    assert extract_abort_tasks(raw) == ["t01"]
    assert sanitize_for_speech("```python\nprint(1)\n```\nテスト`abc`です") == "テスト です"


def test_extract_speak_segments_ignores_speak_examples_inside_dispatch():
    raw = (
        "<speak>うん、わかったよ。</speak>"
        '<dispatch_task model="sonnet">'
        "【調査】1. 特に <speak> タグの抽出（grep -rn 'speak' src/ambient_talk/ | head -60）。\n"
        "2. 現状、<speak>...</speak> の中身だけを読む。\n"
        "</dispatch_task>"
    )
    assert extract_speak_segments(raw) == ["うん、わかったよ。"]


def test_speak_stream_parser_skips_quoted_examples_in_dispatch():
    raw = (
        "<speak>うん、わかったよ。</speak>"
        '<dispatch_task model="sonnet">'
        "【手順】1. <speak> の中身を確認。\n"
        "2. <speak>...</speak> は例示。\n"
        "</dispatch_task>"
        "<speak>またあとでね。</speak>"
    )
    parser = SpeakStreamParser()
    out: list[str] = []
    for i in range(0, len(raw), 9):
        out.extend(parser.feed(raw[i : i + 9]))
    out.extend(parser.flush())
    assert out == ["うん、わかったよ。", "またあとでね。"]


def test_speak_stream_parser_stops_unclosed_speak_before_dispatch():
    raw = (
        '<speak>うん、わかったよ。<dispatch_task model="sonnet">'
        "grep -rn foo src/ambient_talk/ を実行する。ログを確認。"
        "</dispatch_task>"
    )
    parser = SpeakStreamParser()
    out: list[str] = []
    for i in range(0, len(raw), 5):
        out.extend(parser.feed(raw[i : i + 5]))
    out.extend(parser.flush())
    assert out == ["うん、わかったよ。"]


def test_speak_stream_parser_drops_structured_unclosed_tail():
    parser = SpeakStreamParser()
    out = parser.feed("<speak>1. 手順その1、2. 手順その2\n- 箇条書き\n")
    out.extend(parser.flush())
    assert out == []



def test_tts_split_sentences_keeps_short_clauses_together_by_default():
    text = "りょうかい、うらでしらべておくね！おわったらしらせるよ、またあとで詳しく説明するね。"
    assert split_sentences(text) == [
        "りょうかい、うらでしらべておくね！おわったらしらせるよ、",
        "またあとで詳しく説明するね。",
    ]
    assert split_sentences(text, min_chars=8) == [
        "りょうかい、うらでしらべておくね！",
        "おわったらしらせるよ、",
        "またあとで詳しく説明するね。",
    ]


@pytest.mark.asyncio
async def test_wait_more_timer_auto_commits_after_silence(tmp_path):
    import asyncio
    import time

    from ambient_talk.runtime.orchestrator import AmbientOrchestrator

    settings = Settings(ai_gateway_api_key="", soniox_api_key="", claude_workspace_dir=str(tmp_path))
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    ts = time.monotonic()
    orch._pending_by_speaker["S1"] = ("教育とAIのセミナーです。", 1, ts, "RESPOND")
    orch._schedule_wait_more_flush("S1", ts, delay_sec=0.05)

    item = await asyncio.wait_for(orch._utterance_queue.get(), timeout=1.0)
    spk, text, is_manual, forced_action = item
    assert spk == "S1"
    assert text == "教育とAIのセミナーです。"
    assert is_manual is False
    assert forced_action == "RESPOND"
    assert "S1" not in orch._pending_by_speaker


@pytest.mark.asyncio
async def test_abort_suppresses_already_completed_unreported_task():
    from ambient_talk.agents.claude_tasks import OpusTaskManager
    from ambient_talk.agents.protocol import BackgroundTask

    mgr = OpusTaskManager(model="opus")
    task = BackgroundTask(task_id="t03", goal="マーチを調べる", status="completed", reported=False)
    mgr.tasks["t03"] = task

    stopped = await mgr.abort("t03")
    assert stopped == ["t03"]
    assert task.status == "aborted"
    assert task.reported is True
    assert mgr.pending_reports == []


@pytest.mark.asyncio
async def test_tui_headless_boot_and_controls(tmp_path):
    settings = Settings(ai_gateway_api_key="", soniox_api_key="", claude_workspace_dir=str(tmp_path))
    app = AmbientDebugApp(settings, use_camera=False, use_mic=False)
    async with app.run_test() as pilot:
        await pilot.pause(0.2)
        assert app.orchestrator.mode == "ACTIVE"
        await app.action_toggle_mode()
        assert app.orchestrator.mode == "SLEEP"
        await app.action_toggle_mode()
        assert app.orchestrator.mode == "ACTIVE"

        a_before = app.orchestrator.asd_threshold
        app.action_raise_asd()
        assert app.orchestrator.asd_threshold == pytest.approx(a_before + 0.2)
        app.action_lower_asd()
        assert app.orchestrator.asd_threshold == pytest.approx(a_before)


def test_direct_control_tag_patterns():
    assert _SILENT_RE.search("<silent/>")
    assert _SILENT_RE.search("  <SILENT />  ")
    assert _SILENT_RE.search("<silent>")
    assert _WAIT_RE.search("<wait/>")
    assert _STOP_TTS_RE.search("<stop_tts/>")
    assert not _SILENT_RE.search("<speak>こんにちは</speak>")


def test_orchestrator_uses_unified_main_system_prompt(tmp_path):
    from ambient_talk.runtime.orchestrator import AmbientOrchestrator

    settings = Settings(ai_gateway_api_key="", soniox_api_key="", claude_workspace_dir=str(tmp_path))
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    assert orch.claude_main.system_prompt.startswith(MAIN_SYSTEM_PROMPT.rstrip())
    assert "<silent/>" in orch.claude_main.system_prompt
    assert "<speak>" in orch.claude_main.system_prompt


@pytest.mark.asyncio
async def test_direct_mode_passes_no_mouth_scene_to_llm(tmp_path):
    import time
    from unittest.mock import AsyncMock

    from ambient_talk.runtime.orchestrator import AmbientOrchestrator

    settings = Settings(
        _env_file=None,
        ai_gateway_api_key="",
        soniox_api_key="",
        sound_cues=False,
        claude_workspace_dir=str(tmp_path),
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    orch.claude_main.send = AsyncMock(  # type: ignore[method-assign]
        return_value=ClaudeTurnResult(
            session_id="s1", full_text="<silent/>", spoken_segments=[], is_silent=True
        )
    )

    faces = [{"face_id": "face_owner", "looking_at_cam": False, "mouth_moving": False}]
    await orch._handle_direct_utterance(
        spk="S2",
        raw_seg="次のニュースをお伝えします。",
        is_manual=False,
        forced_action=None,
        faces=faces,
        ai_speaking=False,
        now_ts=time.monotonic(),
    )
    orch.claude_main.send.assert_awaited_once()
    prompt = orch.claude_main.send.await_args.args[0]
    assert "次のニュースをお伝えします。" in prompt
    assert "口動き=なし" in prompt
    assert len(orch._ambient_background_log) == 1
    assert orch._ambient_background_log[-1]["text"] == "次のニュースをお伝えします。"


@pytest.mark.asyncio
async def test_direct_mode_silent_wait_and_stop_tts_actions(tmp_path):
    import time
    from unittest.mock import AsyncMock, MagicMock

    from ambient_talk.runtime.orchestrator import AmbientOrchestrator

    settings = Settings(ai_gateway_api_key="", soniox_api_key="", claude_workspace_dir=str(tmp_path))
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    orch.tts.unduck = MagicMock()  # type: ignore[method-assign]
    orch.tts.stop = MagicMock()  # type: ignore[method-assign]

    faces = [{"face_id": "face_owner", "looking_at_cam": True, "mouth_moving": True}]

    # 1. <silent/> while AI was speaking -> unducks TTS and logs ambient
    orch.claude_main.send = AsyncMock(  # type: ignore[method-assign]
        return_value=ClaudeTurnResult(session_id="s1", full_text="<silent/>", spoken_segments=[], is_silent=True)
    )
    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="その説明はあとで聞くね",
        is_manual=False,
        forced_action=None,
        faces=faces,
        ai_speaking=True,
        now_ts=time.monotonic(),
    )
    assert orch.tts.unduck.call_count == 1
    assert orch._ambient_background_log[-1]["text"] == "その説明はあとで聞くね"

    # 2. <stop_tts/> -> stops TTS immediately
    orch.claude_main.send = AsyncMock(  # type: ignore[method-assign]
        return_value=ClaudeTurnResult(session_id="s1", full_text="<stop_tts/>", spoken_segments=[], stop_tts=True)
    )
    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="ちょっと黙って",
        is_manual=False,
        forced_action=None,
        faces=faces,
        ai_speaking=True,
        now_ts=time.monotonic(),
    )
    assert orch.tts.stop.call_count == 1

    # 3. <wait/> -> buffers utterance and schedules auto-commit timer
    orch.claude_main.send = AsyncMock(  # type: ignore[method-assign]
        return_value=ClaudeTurnResult(session_id="s1", full_text="<wait/>", spoken_segments=[], is_wait=True)
    )
    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="えっと、昨日の",
        is_manual=False,
        forced_action=None,
        faces=faces,
        ai_speaking=False,
        now_ts=time.monotonic(),
    )
    assert "S1" in orch._pending_by_speaker
    assert orch._wait_more_timer is not None
    orch._cancel_wait_more_timer()


def test_tts_ducking_disabled_by_default_and_owner_only(tmp_path):
    from ambient_talk.runtime.orchestrator import AmbientOrchestrator

    owner_talking = [{"face_id": "face_owner", "mouth_moving": True}]
    other_talking = [{"face_id": "face_001", "mouth_moving": True}]
    owner_silent = [{"face_id": "face_owner", "mouth_moving": False}]

    settings = Settings(ai_gateway_api_key="", soniox_api_key="", claude_workspace_dir=str(tmp_path))
    assert settings.tts_ducking_enabled is False
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    # Default: ambient audio (no faces) or even owner speech never ducks.
    assert orch._should_duck_for_live_speech([]) is False
    assert orch._should_duck_for_live_speech(owner_talking) is False

    settings_on = Settings(
        ai_gateway_api_key="", soniox_api_key="", claude_workspace_dir=str(tmp_path), tts_ducking_enabled=True
    )
    orch_on = AmbientOrchestrator(settings_on, use_camera=False, use_mic=False)
    assert orch_on._should_duck_for_live_speech([]) is False  # radio / no camera
    assert orch_on._should_duck_for_live_speech(other_talking) is False
    assert orch_on._should_duck_for_live_speech(owner_silent) is False
    assert orch_on._should_duck_for_live_speech(owner_talking) is True


def test_partial_speech_only_ducks_until_llm_arbitrates(tmp_path):
    from ambient_talk.runtime.orchestrator import AmbientOrchestrator

    owner_talking = [{"face_id": "face_owner", "is_owner_face": True, "mouth_moving": True}]
    owner_silent = [{"face_id": "face_owner", "is_owner_face": True, "mouth_moving": False}]
    other_talking = [{"face_id": "face_001", "is_owner_face": False, "mouth_moving": True}]

    settings = Settings(
        _env_file=None,
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path),
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    assert orch._should_duck_for_partial("ちょっと待って", owner_talking) is True
    assert orch._should_duck_for_partial("うん、", owner_talking) is False  # backchannel guard
    assert orch._should_duck_for_partial("なるほど。", owner_talking) is False
    # No phrase (including a stop word) decides to stop; camera only changes provisional ducking.
    assert orch._should_duck_for_partial("ちょっと待って", owner_silent) is False
    assert orch._should_duck_for_partial("ちょっと待って", other_talking) is False
    assert orch._should_duck_for_partial("ちょっと待って", []) is False
    assert orch._should_duck_for_partial("明日の天気はどうかな", owner_silent) is True

    off = Settings(
        _env_file=None,
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path),
        barge_in_on_owner_mouth=False,
    )
    orch_off = AmbientOrchestrator(off, use_camera=False, use_mic=False)
    assert orch_off._should_duck_for_partial("ちょっと待って", owner_talking) is False


@pytest.mark.asyncio
async def test_maybe_play_filler_uses_jev_classifier(tmp_path):
    from unittest.mock import AsyncMock

    from ambient_talk.runtime.orchestrator import AmbientOrchestrator

    settings = Settings(ai_gateway_api_key="test-key", soniox_api_key="", claude_workspace_dir=str(tmp_path))
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)
    orch.tts.available = True
    orch.jev.classify_filler = AsyncMock(return_value="positive")  # type: ignore[method-assign]
    orch.tts.enqueue_cached = AsyncMock(return_value="おおー、なるほど！")  # type: ignore[method-assign]

    played: dict[str, bool] = {"value": False}
    ok = await orch._maybe_play_filler("うまくいったよ！", lambda: False, directed=False, played=played)
    assert ok is True
    assert played["value"] is True
    orch.jev.classify_filler.assert_awaited_once_with("うまくいったよ！")
    orch.tts.enqueue_cached.assert_awaited_once_with("positive")


def test_main_session_autocompact_env(monkeypatch):
    from ambient_talk.agents.claude_session import ClaudeMainSession

    monkeypatch.delenv("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE", raising=False)
    assert "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE" not in ClaudeMainSession(autocompact_pct=0)._build_env()
    assert ClaudeMainSession(autocompact_pct=20)._build_env()["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] == "20"
