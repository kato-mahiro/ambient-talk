"""Unit tests for lightweight face + mouth VisualScene and soft LLM visual context."""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path

import pytest

from ambient_talk.agents.protocol import ClaudeTurnResult
from ambient_talk.config import Settings
from ambient_talk.perception.camera_worker import CameraWorker
from ambient_talk.perception.face import FaceObservation, FacePerceptor, _FaceTrack
from ambient_talk.perception.scene import (
    PersonVisualState,
    VisualScene,
    classify_face_facing,
    classify_position,
    format_visual_context_for_prompt,
)
from ambient_talk.runtime.orchestrator import AmbientOrchestrator


def test_visual_scene_detects_two_faces_facing_each_other() -> None:
    scene = VisualScene.from_dict(
        {
            "source": "phone",
            "camera_active": True,
            "people": [
                {
                    "id": "face_1",
                    "x_norm": 0.25,
                    "distance": "near",
                    "yaw_deg": 35.0,
                    "pitch_deg": 0.0,
                    "looking_at_cam": False,
                    "mouth_moving": True,
                },
                {
                    "id": "face_2",
                    "x_norm": 0.78,
                    "distance": "near",
                    "yaw_deg": -32.0,
                    "pitch_deg": 2.0,
                    "looking_at_cam": False,
                    "mouth_moving": False,
                },
            ],
        }
    )
    assert scene.person_count == 2
    assert scene.people[0].position == "left"
    assert scene.people[0].face_facing == "right"
    assert scene.people[1].position == "right"
    assert scene.people[1].face_facing == "left"
    assert "facing_each_other" in scene.relations
    assert "互いに向き合っている" in scene.summary

    prompt_txt = format_visual_context_for_prompt(scene)
    assert "スマホカメラ" in prompt_txt
    assert "互いに向き合っている" in prompt_txt
    assert "位置=左" in prompt_txt and "顔向き=右向き" in prompt_txt
    assert "位置=右" in prompt_txt and "顔向き=左向き" in prompt_txt


def test_visual_scene_empty_and_helpers() -> None:
    assert classify_position(0.2) == "left"
    assert classify_position(0.5) == "center"
    assert classify_position(0.85) == "right"
    assert classify_face_facing(0.0, 0.0) == "front"
    assert classify_face_facing(30.0, 0.0) == "right"
    assert classify_face_facing(-30.0, 0.0) == "left"
    assert classify_face_facing(0.0, -28.0) == "down"
    assert classify_face_facing(0.0, 28.0) == "up"

    empty = VisualScene(
        source="local_camera",
        camera_active=True,
        person_count=0,
        seconds_since_last_person=45.2,
    ).finalize()
    assert "約45秒経過" in empty.summary

    speaking = VisualScene(
        source="local_camera",
        camera_active=True,
        people=[
            PersonVisualState(
                id="face_owner",
                is_owner=True,
                position="center",
                distance="mid",
                face_facing="front",
                looking_at_cam=True,
                mouth_moving=True,
            )
        ],
    ).finalize()
    assert "addressing_camera" in speaking.relations
    assert "カメラを見て口が動いている人がいる" in speaking.summary

    inactive = VisualScene(source="none", camera_active=False).finalize()
    assert "カメラ未使用" in format_visual_context_for_prompt(inactive)


def test_camera_worker_no_afterimage_and_distinct_anonymous_faces() -> None:
    """Short presence window prevents stale afterimages; simultaneous unknown faces stay distinct."""
    cw = CameraWorker.__new__(CameraWorker)
    cw._lock = threading.Lock()
    cw._frame_width = 640
    cw._asd = None
    cw._last_audio_ts = 0.0
    now = time.monotonic()
    cw._last_person_seen_ts = now

    # Case 1: Older frame (1.2s ago) had face_001 on the left; latest frame has only face_owner at center.
    # Should NOT merge into 2 people (no afterimage duplication).
    old_face = FaceObservation(
        face_id="face_001",
        is_owner_face=False,
        confidence=0.6,
        looking_at_cam=False,
        mouth_moving=False,
        distance="mid",
        yaw_deg=10.0,
        pitch_deg=0.0,
        eye_gaze_dev=0.2,
        mouth_score=0.01,
        bbox=(40, 80, 160, 220),
    )
    current_owner = FaceObservation(
        face_id="face_owner",
        is_owner_face=True,
        confidence=0.9,
        looking_at_cam=True,
        mouth_moving=True,
        distance="near",
        yaw_deg=-2.0,
        pitch_deg=1.0,
        eye_gaze_dev=0.05,
        mouth_score=0.22,
        bbox=(260, 80, 380, 220),
    )
    cw._history = deque([(now - 1.2, [old_face]), (now - 0.05, [current_owner])])

    scene_single = cw.get_visual_scene(window_sec=2.5)
    assert scene_single.person_count == 1
    assert scene_single.people[0].id == "face_owner"
    assert scene_single.people[0].is_owner is True
    assert scene_single.people[0].position == "center"
    assert scene_single.people[0].mouth_moving is True

    # Case 2: Two simultaneous anonymous faces in the latest frame get distinct face_1 / face_2 IDs.
    anon_left = FaceObservation(
        face_id="face_unknown",
        is_owner_face=False,
        confidence=0.1,
        looking_at_cam=False,
        mouth_moving=True,
        distance="mid",
        yaw_deg=30.0,
        pitch_deg=0.0,
        eye_gaze_dev=0.3,
        mouth_score=0.18,
        bbox=(80, 100, 180, 220),
    )
    anon_right = FaceObservation(
        face_id="face_unknown",
        is_owner_face=False,
        confidence=0.1,
        looking_at_cam=False,
        mouth_moving=False,
        distance="mid",
        yaw_deg=-30.0,
        pitch_deg=0.0,
        eye_gaze_dev=0.3,
        mouth_score=0.01,
        bbox=(460, 100, 560, 220),
    )
    cw._history = deque([(now - 0.1, [anon_right, anon_left])])

    scene_two = cw.get_visual_scene(window_sec=2.5)
    assert scene_two.person_count == 2
    assert [p.id for p in scene_two.people] == ["face_1", "face_2"]
    assert [p.position for p in scene_two.people] == ["left", "right"]
    assert "facing_each_other" in scene_two.relations


@pytest.mark.asyncio
async def test_orchestrator_passes_visual_scene_to_llm_without_hard_camera_gate(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path / "ws"),
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)

    # Inject a phone visual scene with 1 non-looking/non-moving-mouth face -> must NOT be hard-dropped!
    orch.update_external_visual_scene(
        VisualScene.from_dict(
            {
                "source": "phone",
                "camera_active": True,
                "people": [
                    {
                        "id": "face_1",
                        "position": "center",
                        "distance": "mid",
                        "face_facing": "left",
                        "looking_at_cam": False,
                        "mouth_moving": False,
                    }
                ],
            }
        )
    )
    assert orch.get_status().camera_connected is True

    captured: list[str] = []

    async def _send(prompt: str, *, silent_mode: bool = False, on_speak=None) -> ClaudeTurnResult:
        captured.append(prompt)
        return ClaudeTurnResult(session_id="s1", full_text="<silent/>", spoken_segments=[], is_silent=True)

    orch.claude_main.send = _send  # type: ignore[method-assign]

    await orch._handle_direct_utterance(
        spk="S1",
        raw_seg="今日の作業どうしようかな。",
        is_manual=False,
        forced_action=None,
        faces=orch.get_visual_scene().to_legacy_faces(),
        ai_speaking=False,
        now_ts=time.monotonic(),
    )
    assert len(captured) == 1
    assert "視覚コンテキスト(参照 / スマホカメラ)" in captured[0]
    assert "顔向き=左向き" in captured[0]
    assert "口動き=なし" in captured[0]

    # Turning phone camera off clears external visual scene
    orch.update_external_visual_scene(VisualScene(source="phone", camera_active=False))
    assert orch.get_status().camera_connected is False


def test_face_track_identity_hysteresis_and_majority_vote() -> None:
    track = _FaceTrack(
        track_id=1,
        cx=0.5,
        cy=0.5,
        face_id="face_owner",
        is_owner=True,
        confidence=0.80,
        display_name=None,
        last_embed_at=0.0,
        last_seen_at=0.0,
    )
    track.id_votes.append(("face_owner", True, 0.80, None))
    track.id_votes.append(("face_owner", True, 0.78, None))

    # 1-frame or 2-frame unknown glitch must NOT drop face_owner
    FacePerceptor._update_track_identity(track, "face_unknown", False, 0.15, None)
    assert track.face_id == "face_owner"
    assert track.is_owner is True
    FacePerceptor._update_track_identity(track, "face_pending", False, 0.12, None)
    assert track.face_id == "face_owner"

    # A single stray misclassification to face_002 does not override majority face_owner votes
    FacePerceptor._update_track_identity(track, "face_002", False, 0.42, None)
    assert track.face_id == "face_owner"
    assert track.unknown_streak == 0

    # 3 consecutive unknown misses finally release the stale ID and clear old votes
    for _ in range(3):
        FacePerceptor._update_track_identity(track, "face_unknown", False, 0.10, None)
    assert track.face_id == "face_unknown"
    assert track.is_owner is False
    assert len(track.id_votes) == 0

    # A new person (face_002) locking onto the recycled track must NOT be hijacked back to face_owner
    FacePerceptor._update_track_identity(track, "face_002", False, 0.72, "Guest")
    assert track.face_id == "face_002"
    FacePerceptor._update_track_identity(track, "face_002", False, 0.75, "Guest")
    assert track.face_id == "face_002"
    assert track.is_owner is False


def test_camera_worker_multi_frame_smoothing_and_certainty_scores() -> None:
    cw = CameraWorker.__new__(CameraWorker)
    cw._lock = threading.Lock()
    cw._frame_width = 640
    cw._asd = None
    cw._last_audio_ts = 0.0
    now = time.monotonic()
    cw._last_person_seen_ts = now

    def _obs(
        *,
        yaw: float,
        gaze: bool,
        mouth: bool,
        fid: str = "face_owner",
        owner: bool = True,
        track_id: int = 1,
        bbox: tuple[int, int, int, int] = (260, 80, 380, 220),
    ) -> FaceObservation:
        return FaceObservation(
            face_id=fid,
            is_owner_face=owner,
            confidence=0.82 if owner else 0.15,
            looking_at_cam=gaze,
            mouth_moving=mouth,
            distance="near",
            yaw_deg=yaw,
            pitch_deg=0.0,
            eye_gaze_dev=0.1 if gaze else 0.6,
            mouth_score=0.2 if mouth else 0.01,
            bbox=bbox,
            track_id=track_id,
        )

    # 5 recent frames: owner is steadily present with 1 outlier yaw spike (+45°) and 1 blink (gaze=False);
    # a noisy ghost face appears only in the latest 1 frame (presence_conf = 1/5 = 0.20).
    frames = [
        (now - 0.40, [_obs(yaw=-2.0, gaze=True, mouth=True)]),
        (now - 0.30, [_obs(yaw=1.0, gaze=True, mouth=True)]),
        (now - 0.20, [_obs(yaw=45.0, gaze=False, mouth=True)]),  # single-frame outlier
        (now - 0.10, [_obs(yaw=0.0, gaze=True, mouth=True)]),
        (
            now - 0.02,
            [
                _obs(yaw=-1.0, gaze=True, mouth=False),
                _obs(
                    yaw=-35.0,
                    gaze=True,
                    mouth=True,
                    fid="face_unknown",
                    owner=False,
                    track_id=9,
                    bbox=(480, 100, 580, 220),
                ),
            ],
        ),
    ]
    cw._history = deque(frames)

    scene = cw.get_visual_scene(window_sec=1.5)
    assert scene.person_count == 2
    owner = next(p for p in scene.people if p.id == "face_owner")
    ghost = next(p for p in scene.people if p.id != "face_owner")

    # Median yaw ignores the +45° outlier -> stays front!
    assert owner.yaw_deg == 0.0
    assert owner.face_facing == "front"
    assert owner.gaze_ratio == 0.8
    assert owner.looking_at_cam is True
    assert owner.mouth_ratio == 0.8
    assert owner.mouth_moving is True
    assert owner.presence_conf == 1.0

    # Ghost present in 1/5 frames has low certainty (20%) and does not pollute relations
    assert ghost.presence_conf == 0.2
    prompt_txt = format_visual_context_for_prompt(scene)
    assert "カメラ注視=80%" in prompt_txt
    assert "口動き=あり(確度高)" in prompt_txt
    assert "認識安定度=高(100%)" in prompt_txt
    assert "認識安定度=低(20%)" in prompt_txt


def test_camera_worker_asd_score_not_polluted_by_blendshape_mouth_score() -> None:
    from ambient_talk.perception.asd import SpeakingHoldTracker

    cw = CameraWorker.__new__(CameraWorker)
    cw._lock = threading.Lock()
    cw._frame_width = 640
    cw._asd = object()  # type: ignore[assignment]
    cw._asd_tracker = SpeakingHoldTracker(threshold=0.0, hold_sec=1.0)
    now = time.monotonic()
    cw._last_audio_ts = now
    cw._last_person_seen_ts = now

    def _obs(mouth_score: float, asd_score: float | None) -> FaceObservation:
        return FaceObservation(
            face_id="face_owner",
            is_owner_face=True,
            confidence=0.85,
            looking_at_cam=True,
            mouth_moving=asd_score is not None and asd_score > 0.0,
            distance="near",
            yaw_deg=0.0,
            pitch_deg=0.0,
            eye_gaze_dev=0.05,
            mouth_score=mouth_score,
            asd_score=asd_score,
            bbox=(260, 80, 380, 220),
            track_id=1,
        )

    # During LR-ASD warmup (asd_score=None), MediaPipe blendshape mouth_score must NOT leak into asd_score
    cw._history = deque([(now - 0.1, [_obs(0.35, None)]), (now - 0.02, [_obs(0.40, None)])])
    warmup_scene = cw.get_visual_scene(window_sec=1.5)
    assert warmup_scene.people[0].asd_score is None

    # Once LR-ASD produces scores, only real asd_score values are averaged
    cw._asd_tracker.update({"face_owner": 0.9}, now=now)
    cw._history = deque(
        [
            (now - 0.2, [_obs(0.35, None)]),
            (now - 0.1, [_obs(0.35, 0.80)]),
            (now - 0.02, [_obs(0.40, 1.00)]),
        ]
    )
    active_scene = cw.get_visual_scene(window_sec=1.5)
    assert active_scene.people[0].asd_score == 0.9
