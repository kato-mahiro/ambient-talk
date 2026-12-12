"""Tests for structured turn trace logging, rotation, replay fixtures, and `diag-turns` CLI (#4)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from ambient_talk.agents.protocol import ClaudeTurnResult
from ambient_talk.cli import main
from ambient_talk.config import Settings
from ambient_talk.runtime.diagnostics import (
    TurnTraceLogger,
    export_replay_fixture,
    format_trace_summary,
    read_recent_traces,
)
from ambient_talk.runtime.orchestrator import AmbientOrchestrator
from ambient_talk.tts.player import SpeechInterruption


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_trace_logger_rotates_and_reads_across_backups(tmp_path: Path) -> None:
    trace_file = tmp_path / "turns.jsonl"
    logger = TurnTraceLogger(trace_file, max_bytes=1024, backup_count=2)

    for i in range(25):
        logger.record_turn(
            session_id="sess_1",
            work_dir="/tmp/repo",
            main_agent="claude:sonnet",
            speaker="S1",
            raw_text=f"発話テスト {i} " + ("あ" * 40),
            kana_text=f"はつわてすと {i}",
            is_manual=False,
            ai_speaking=False,
            sec_since_ai=5.0,
            faces=[],
            route="direct",
            outcome="DIRECT_RESPOND",
            spoken_segments=[f"応答 {i}"],
        )

    assert trace_file.is_file()
    assert Path(f"{trace_file}.1").is_file()
    assert Path(f"{trace_file}.2").is_file()
    # Backup count is capped (backup_count=2 -> .3 must not exist)
    assert not Path(f"{trace_file}.3").exists()

    # Reads chronologically across .2 -> .1 -> current file
    recent = read_recent_traces(trace_file, last=10)
    assert len(recent) >= 3
    seqs = [r["seq"] for r in recent]
    assert seqs == sorted(seqs)
    assert seqs[-1] == 25


def test_filters_summary_and_replay_fixture_export(tmp_path: Path) -> None:
    trace_file = tmp_path / "turns.jsonl"
    logger = TurnTraceLogger(trace_file)

    logger.record_turn(
        session_id="s1",
        work_dir="/repo",
        main_agent="claude:sonnet",
        speaker="S1",
        raw_text="聞こえてるよ",
        kana_text="きこえてるよ",
        is_manual=False,
        ai_speaking=True,
        sec_since_ai=0.0,
        faces=[{"face_id": "face_001", "is_owner_face": False, "looking_at_cam": True, "mouth_moving": False}],
        route="echo_guard",
        outcome="ECHO_DROP",
        reason="text_match(sim=1.00)",
        echo_checked=True,
        echo_is_echo=True,
        echo_reason="text_match(sim=1.00)",
        echo_similarity=1.0,
        effective_config={"barge_in_min_chars": 4},
    )
    logger.record_turn(
        session_id="s1",
        work_dir="/repo",
        main_agent="claude:sonnet",
        speaker="S1",
        raw_text="もしもし",
        kana_text="もしもし",
        is_manual=False,
        ai_speaking=False,
        sec_since_ai=10.0,
        faces=[],
        route="direct",
        outcome="DIRECT_RESPOND",
        agent_latency_ms=850.0,
        spoken_segments=["はーい。"],
        total_ms=900.0,
    )
    logger.record_barge_in(
        session_id="s1",
        source="partial",
        reason="stop_word",
        partial_text="ちょっと待って",
        faces=[{"face_id": "face_owner", "is_owner_face": True, "looking_at_cam": True, "mouth_moving": True}],
        spoken_before_stop="最初の文",
        remaining_unspoken="残りの文",
        main_cancelled=True,
        effective_config={"barge_in_min_chars": 4},
    )
    logger.record_tts_synth(
        session_id="s1",
        backend="gateway",
        sentence="はーい。",
        synth_ms=420.0,
        audio_sec=0.8,
    )

    echo_only = read_recent_traces(trace_file, last=10, outcome="ECHO_DROP")
    assert len(echo_only) == 1
    assert echo_only[0]["echo_guard"]["is_echo"] is True

    barge_only = read_recent_traces(trace_file, last=10, event_types={"barge_in"})
    assert len(barge_only) == 1
    assert barge_only[0]["reason"] == "stop_word"

    issues = read_recent_traces(trace_file, last=10, errors_only=True)
    assert len(issues) == 2  # ECHO_DROP + barge_in

    summary = format_trace_summary(read_recent_traces(trace_file, last=10))
    assert "ECHO_DROP" in summary
    assert "DIRECT_RESPOND" in summary
    assert "BARGE-IN" in summary
    assert "TTS (gateway)" in summary

    turn_fix = export_replay_fixture(echo_only[0])
    assert turn_fix["fixture_kind"] == "turn_replay"
    assert turn_fix["observed"]["echo_is_echo"] is True
    assert turn_fix["effective_config"]["barge_in_min_chars"] == 4

    barge_fix = export_replay_fixture(barge_only[0])
    assert barge_fix["fixture_kind"] == "barge_in_replay"
    assert barge_fix["partial_text"] == "ちょっと待って"
    assert barge_fix["observed"]["reason"] == "stop_word"


async def test_orchestrator_records_turn_echo_barge_in_and_tts_traces(tmp_path: Path) -> None:
    trace_file = tmp_path / "logs" / "turns.jsonl"
    ws = tmp_path / "ws"
    proj = tmp_path / "proj"
    proj.mkdir()

    orch = AmbientOrchestrator(
        _settings(turn_trace_path=str(trace_file)),
        use_camera=False,
        use_mic=False,
        workspace_dir=ws,
        work_dir=proj,
    )

    # 1) Normal spoken turn
    orch._recent_partials.append("もし")
    orch._recent_partials.append("もしもし")
    orch.claude_main.send = AsyncMock(  # type: ignore[method-assign]
        return_value=ClaudeTurnResult(
            session_id="s1",
            full_text="<speak>聞こえてるよ。</speak>",
            spoken_segments=["聞こえてるよ。"],
        )
    )
    await orch._process_utterance("S1", "もしもし", True, None, None, queue_wait_ms=3.5)

    # 2) Echo drop turn (right after TTS playback ended)
    orch.echo_guard.record_ai_speech("聞こえてるよ。")
    orch.tts._last_ended_at = time.monotonic()
    await orch._process_utterance("S2", "聞こえてるよ。", False, None, None, queue_wait_ms=1.0)

    # 3) Barge-in stop event
    orch.tts.stop = lambda: SpeechInterruption("最初の文", "", 0.0, "残りの文")  # type: ignore[method-assign]
    orch.claude_main.cancel_current = AsyncMock(return_value=True)  # type: ignore[method-assign]
    await orch.barge_in_stop(source="partial", reason="call_word", partial_text="アシスタント")

    # 4) TTS synth metric
    orch._on_tts_synth_done("聞こえてるよ。", 320.0, 0.95)

    records = read_recent_traces(trace_file, last=20)
    assert [r["event_type"] for r in records] == ["turn", "turn", "barge_in", "tts_synth"]

    turn_ok, turn_echo, barge, tts = records
    assert turn_ok["decision"]["outcome"] == "DIRECT_RESPOND"
    assert turn_ok["input"]["partials"] == ["もし", "もしもし"]
    assert turn_ok["timing"]["queue_wait_ms"] == 3.5
    assert "barge_in_min_chars" in turn_ok["effective_config"]

    assert turn_echo["decision"]["outcome"] == "ECHO_DROP"
    assert turn_echo["echo_guard"]["is_echo"] is True

    assert barge["source"] == "partial"
    assert barge["reason"] == "call_word"
    assert barge["interruption"]["remaining"] == "残りの文"
    assert barge["main_cancelled"] is True

    assert tts["synth_ms"] == 320.0


def test_cli_diag_turns_summary_json_and_fixture(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace_file = tmp_path / "turns.jsonl"
    logger = TurnTraceLogger(trace_file)
    logger.record_turn(
        session_id="s1",
        work_dir="/repo",
        main_agent="opencode:fast",
        speaker="S1",
        raw_text="テスト",
        kana_text="てすと",
        is_manual=True,
        ai_speaking=False,
        sec_since_ai=None,
        faces=[],
        route="direct",
        outcome="AGENT_ERR",
        error="auth expired",
    )

    main(["diag-turns", "--trace-file", str(trace_file), "--last", "5"])
    out_summary = capsys.readouterr().out
    assert "AGENT_ERR" in out_summary
    assert "auth expired" in out_summary

    main(["diag-turns", "--trace-file", str(trace_file), "--errors", "--json"])
    out_json = json.loads(capsys.readouterr().out)
    assert len(out_json) == 1
    assert out_json[0]["decision"]["outcome"] == "AGENT_ERR"

    main(["diag-turns", "--trace-file", str(trace_file), "--fixture"])
    out_fix = json.loads(capsys.readouterr().out)
    assert len(out_fix) == 1
    assert out_fix[0]["fixture_kind"] == "turn_replay"
    assert out_fix[0]["observed"]["error"] == "auth expired"
