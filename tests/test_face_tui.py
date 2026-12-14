from types import SimpleNamespace

from ambient_talk.tui.face_art import (
    EYE_H,
    EYE_W,
    SIZE_PROFILES,
    EyeParams,
    FaceState,
    append_chat,
    eye_params,
    face_frame,
    format_face_vision_bar,
    format_face_vision_lines,
    mouth_frame,
    render_eye,
    resolve_face_state,
    select_size_profile,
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


def test_select_size_profile_tiers():
    assert select_size_profile(160, 50).name == "large"
    assert select_size_profile(100, 32).name == "large"
    assert select_size_profile(99, 40).name == "medium"
    assert select_size_profile(100, 31).name == "medium"
    assert select_size_profile(60, 24).name == "medium"
    assert select_size_profile(60, 20).name == "small"
    assert select_size_profile(40, 15).name == "small"
    assert select_size_profile(40, 10).name == "tiny"
    assert select_size_profile(20, 30).name == "tiny"


def test_select_size_profile_extreme_inputs_do_not_raise():
    for w, h in ((0, 0), (-5, 3), (1, 1), (10000, 10000)):
        assert select_size_profile(w, h).name in SIZE_PROFILES
    assert select_size_profile(None, None).name == "tiny"  # type: ignore[arg-type]


def test_all_profiles_render_every_state_within_bounds():
    for prof in SIZE_PROFILES.values():
        for state in FaceState:
            for tick in range(100):
                params = eye_params(state, tick)
                rows = render_eye(params, w=prof.eye_w, h=prof.eye_h)
                assert len(rows) == prof.eye_h
                assert all(len(r) == prof.eye_w for r in rows)
                frame = face_frame(state, tick, profile=prof)
                assert len(frame.lines) == prof.eye_h + prof.mouth_rows
    # open eye keeps a visible pupil even at the smallest sizes
    for prof in SIZE_PROFILES.values():
        assert any("P" in r for r in render_eye(EyeParams(), w=prof.eye_w, h=prof.eye_h))


def test_render_eye_tolerates_degenerate_sizes():
    for w, h in ((1, 1), (2, 2), (3, 3), (0, 0)):
        render_eye(EyeParams(happy=True), w=w, h=h)
        render_eye(EyeParams(openness=0.0), w=w, h=h)
        render_eye(EyeParams(), w=w, h=h)


def test_format_face_vision_lines_and_bar():
    assert "カメラ OFF" in format_face_vision_bar([], camera_connected=False)
    assert "カメラ OFF" in "\n".join(format_face_vision_lines([], camera_connected=False))
    assert "顔なし" in format_face_vision_bar([], camera_connected=True)
    assert "顔なし" in "\n".join(format_face_vision_lines([], camera_connected=True))

    faces = [
        {
            "face_id": "face_owner",
            "is_owner_face": True,
            "looking_at_cam": True,
            "mouth_moving": True,
            "face_facing": "front",
            "yaw_deg": -2.0,
            "asd_score": 0.85,
            "distance": "near",
            "gaze_ratio": 0.88,
            "mouth_ratio": 0.75,
            "presence_conf": 0.95,
        },
        {
            "face_id": "face_002",
            "display_name": "Guest",
            "is_owner_face": False,
            "looking_at_cam": False,
            "mouth_moving": False,
            "face_facing": "right",
            "yaw_deg": 28.0,
            "asd_score": -1.1,
            "distance": "mid",
            "gaze_ratio": 0.15,
            "mouth_ratio": 0.0,
            "presence_conf": 0.30,
        },
    ]
    lines_txt = "\n".join(format_face_vision_lines(faces, camera_connected=True))
    assert "face_owner(OWNER)" in lines_txt
    assert "👀注視88%(正面)" in lines_txt
    assert "🗣口:動(75%)" in lines_txt
    assert "安定95%" in lines_txt
    assert "yaw=-2°" in lines_txt
    assert "asd=+0.85" in lines_txt
    assert "face_002(Guest)" in lines_txt
    assert "·よそ見15%(右)" in lines_txt
    assert "🤐口:静" in lines_txt
    assert "安定30%" in lines_txt

    bar_txt = format_face_vision_bar(faces, camera_connected=True)
    assert "face_owner(OWNER)" in bar_txt
    assert "👀注視88%(正面)" in bar_txt
    assert "🗣口:動" in bar_txt
    assert "安定95%" in bar_txt
    assert "face_002(Guest)" in bar_txt
    assert "·よそ見15%(右)" in bar_txt
    assert "🤐口:静" in bar_txt
