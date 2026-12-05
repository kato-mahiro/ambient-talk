from types import SimpleNamespace

from ambient_talk.tui.face_art import (
    EYE_H,
    EYE_W,
    EyeParams,
    FaceState,
    append_chat,
    eye_params,
    face_frame,
    mouth_frame,
    render_eye,
    resolve_face_state,
    speaker_color,
    state_from_snapshot,
    subagent_orbit,
)


def _state(**kw):
    base = dict(mode="ACTIVE", tts_speaking=False, claude_main_busy=False)
    base.update(kw)
    return resolve_face_state(**base)


def test_state_priority():
    assert _state() == FaceState.IDLE
    assert _state(listening=True) == FaceState.LISTENING
    assert _state(claude_main_busy=True, listening=True) == FaceState.THINKING
    assert _state(jev_busy=True) == FaceState.THINKING
    assert _state(tts_speaking=True, claude_main_busy=True) == FaceState.SPEAKING
    assert _state(pending_permission=True, tts_speaking=True) == FaceState.APPROVAL
    assert _state(running_subagents=2) == FaceState.SUBAGENT
    assert _state(mode="SLEEP") == FaceState.SLEEP
    assert _state(mode="SLEEP", running_subagents=1) == FaceState.SLEEP
    assert _state(mode="SLEEP", listening=True) == FaceState.SLEEP
    assert _state(mode="SLEEP", pending_permission=True) == FaceState.APPROVAL


def test_state_from_snapshot_counts_running_tasks():
    st = SimpleNamespace(
        mode="ACTIVE",
        tts_speaking=False,
        claude_main_busy=False,
        jev_busy=False,
        pending_permission=None,
        tasks=[SimpleNamespace(status="completed"), SimpleNamespace(status="running")],
    )
    assert state_from_snapshot(st, listening=False) == FaceState.SUBAGENT
    st.pending_permission = object()
    assert state_from_snapshot(st, listening=False) == FaceState.APPROVAL


def test_eye_dimensions_and_closed_eyes():
    for state in FaceState:
        for tick in range(0, 90, 7):
            rows = render_eye(eye_params(state, tick))
            assert len(rows) == EYE_H and all(len(r) == EYE_W for r in rows)
    sleep_rows = render_eye(eye_params(FaceState.SLEEP, 5))
    assert not any(ch in "PWS" for r in sleep_rows for ch in r)


def test_idle_blinks_and_open_otherwise():
    assert eye_params(FaceState.IDLE, 0).openness == 0.0
    assert eye_params(FaceState.IDLE, 10).openness == 1.0
    open_rows = render_eye(EyeParams())
    assert any("P" in r for r in open_rows)


def test_idle_eye_contact_keeps_pupils_centered():
    wandering = {eye_params(FaceState.IDLE, t).pupil_dx for t in range(80)}
    assert len(wandering) > 1
    centered = {eye_params(FaceState.IDLE, t, eye_contact=True).pupil_dx for t in range(80)}
    assert centered == {0.0}


def test_thinking_pupils_rotate():
    positions = {(round(p.pupil_dx, 1), round(p.pupil_dy, 1)) for p in (eye_params(FaceState.THINKING, t) for t in range(12))}
    assert len(positions) >= 8


def test_speaking_mouth_animates():
    frames = {tuple(mouth_frame(FaceState.SPEAKING, t)) for t in range(10)}
    assert len(frames) >= 3
    assert len({tuple(mouth_frame(FaceState.IDLE, t)) for t in range(10)}) == 1


def test_face_frame_label_and_approval_flash():
    a = face_frame(FaceState.APPROVAL, 0)
    b = face_frame(FaceState.APPROVAL, 2)
    assert a.label == "確認させて！"
    assert a.lines != b.lines  # color flashes
    assert len(face_frame(FaceState.IDLE, 5).lines) == EYE_H + 2


def test_subagent_orbit_shows_count_and_moves():
    assert subagent_orbit(0, 3) == ""
    line = subagent_orbit(3, 0, width=21)
    assert line.count("◆") == 3 and len(line) == 21
    assert subagent_orbit(1, 0) != subagent_orbit(1, 1)


def test_append_chat_merges_streaming_segments():
    msgs = []
    append_chat(msgs, "user", "S1", "こんにちは", now=0.0)
    append_chat(msgs, "ai", "ドロシー", "はーい。", now=1.0)
    append_chat(msgs, "ai", "ドロシー", "元気だよ。", now=2.0)
    append_chat(msgs, "ai", "ドロシー", "  ", now=2.5)
    append_chat(msgs, "user", "S2", "やあ", now=3.0)
    append_chat(msgs, "user", "S2", "どうも", now=30.0)
    assert [(m.speaker, m.text) for m in msgs] == [
        ("S1", "こんにちは"),
        ("ドロシー", "はーい。元気だよ。"),
        ("S2", "やあ"),
        ("S2", "どうも"),
    ]


def test_append_chat_caps_history():
    msgs = []
    for i in range(10):
        append_chat(msgs, "user", f"S{i % 2 + 1}", str(i), now=float(i), max_messages=4)
    assert len(msgs) == 4 and msgs[-1].text == "9"


def test_speaker_colors_are_distinct():
    assert speaker_color("ai", "ドロシー") != speaker_color("user", "S1")
    assert speaker_color("user", "S1") != speaker_color("user", "S2")
    assert speaker_color("user", "S1") == speaker_color("user", "S1")
