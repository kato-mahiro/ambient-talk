"""Unit tests for shared VisualScene schema, pose geometry, and soft visual context in prompts."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ambient_talk.agents.protocol import ClaudeTurnResult
from ambient_talk.config import Settings
from ambient_talk.perception.pose import extract_pose_observation
from ambient_talk.perception.scene import (
    PersonVisualState,
    VisualScene,
    classify_distance_trend,
    classify_face_facing,
    classify_position,
    format_visual_context_for_prompt,
)
from ambient_talk.runtime.orchestrator import AmbientOrchestrator


def _lm(x: float, y: float, z: float = 0.0, visibility: float = 0.95) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z, visibility=visibility)


def test_visual_scene_detects_two_people_facing_each_other() -> None:
    scene = VisualScene.from_dict(
        {
            "source": "phone",
            "camera_active": True,
            "people": [
                {
                    "id": "person_1",
                    "x_norm": 0.25,
                    "distance": "near",
                    "yaw_deg": 35.0,
                    "pitch_deg": 0.0,
                    "body_facing": "right",
                    "looking_at_cam": False,
                    "mouth_moving": True,
                    "posture": "sitting",
                },
                {
                    "id": "person_2",
                    "x_norm": 0.78,
                    "distance": "near",
                    "yaw_deg": -32.0,
                    "pitch_deg": 2.0,
                    "body_facing": "left",
                    "looking_at_cam": False,
                    "mouth_moving": False,
                    "posture": "sitting",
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
    assert "位置=左" in prompt_txt and "顔=右向き" in prompt_txt
    assert "位置=右" in prompt_txt and "顔=左向き" in prompt_txt


def test_visual_scene_empty_and_helpers() -> None:
    assert classify_position(0.2) == "left"
    assert classify_position(0.5) == "center"
    assert classify_position(0.85) == "right"
    assert classify_face_facing(0.0, 0.0) == "front"
    assert classify_face_facing(30.0, 0.0) == "right"
    assert classify_face_facing(-30.0, 0.0) == "left"
    assert classify_distance_trend(0.20, 0.25) == "approaching"
    assert classify_distance_trend(0.25, 0.20) == "leaving"
    assert classify_distance_trend(0.20, 0.21) == "steady"

    empty = VisualScene(
        source="local_camera",
        camera_active=True,
        person_count=0,
        seconds_since_last_person=45.2,
    ).finalize()
    assert "約45秒経過" in empty.summary

    turned = VisualScene(
        source="local_camera",
        camera_active=True,
        people=[
            PersonVisualState(
                id="person_1",
                position="center",
                distance="mid",
                body_facing="back",
                face_facing="away",
                looking_at_cam=False,
                mouth_moving=False,
            )
        ],
    ).finalize()
    assert "all_turned_away" in turned.relations
    assert "背を向けている" in turned.summary


def test_extract_pose_observation_orientations_and_gesture() -> None:
    def _base_landmarks() -> list[SimpleNamespace]:
        return [_lm(0.5, 0.5, 0.0, 0.0) for _ in range(33)]

    # Facing camera (left shoulder image-right > right shoulder image-left), raising right hand
    lms = _base_landmarks()
    lms[0] = _lm(0.50, 0.30, -0.10, 0.95)
    lms[11] = _lm(0.65, 0.45, 0.0, 0.95)  # person's left shoulder
    lms[12] = _lm(0.35, 0.45, 0.0, 0.95)  # person's right shoulder
    lms[16] = _lm(0.22, 0.28, -0.05, 0.90)  # raised right wrist
    lms[23] = _lm(0.60, 0.72, 0.0, 0.90)
    lms[24] = _lm(0.40, 0.72, 0.0, 0.90)
    lms[25] = _lm(0.60, 0.95, 0.0, 0.90)
    lms[26] = _lm(0.40, 0.95, 0.0, 0.90)
    obs = extract_pose_observation(lms)
    assert obs is not None
    assert obs.body_facing == "front"
    assert obs.distance == "near"
    assert obs.posture == "standing"
    assert obs.gesture == "hand_raised"

    # Turned away (back to camera: shoulders flipped + nose invisible)
    lms_back = _base_landmarks()
    lms_back[0] = _lm(0.50, 0.30, 0.15, 0.1)
    lms_back[11] = _lm(0.40, 0.45, 0.0, 0.9)
    lms_back[12] = _lm(0.60, 0.45, 0.0, 0.9)
    obs_back = extract_pose_observation(lms_back)
    assert obs_back is not None
    assert obs_back.body_facing == "back"

    # Turned image-right (right shoulder closer => z smaller => l_sh.z - r_sh.z > 0)
    lms_right = _base_landmarks()
    lms_right[0] = _lm(0.30, 0.30, -0.05, 0.9)
    lms_right[11] = _lm(0.30, 0.45, 0.12, 0.9)
    lms_right[12] = _lm(0.24, 0.45, -0.12, 0.9)
    obs_right = extract_pose_observation(lms_right)
    assert obs_right is not None
    assert obs_right.body_facing == "right"
    assert obs_right.position == "left"


@pytest.mark.asyncio
async def test_orchestrator_passes_visual_scene_to_llm_without_hard_camera_gate(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        ai_gateway_api_key="",
        soniox_api_key="",
        claude_workspace_dir=str(tmp_path / "ws"),
    )
    orch = AmbientOrchestrator(settings, use_camera=False, use_mic=False)

    # Inject a phone visual scene with 1 silent/non-looking person -> must NOT be hard-dropped!
    orch.update_external_visual_scene(
        VisualScene.from_dict(
            {
                "source": "phone",
                "camera_active": True,
                "people": [
                    {
                        "id": "person_1",
                        "position": "center",
                        "distance": "mid",
                        "body_facing": "back",
                        "face_facing": "away",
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
    assert "背を向けている" in captured[0]

    # Turning phone camera off clears external visual scene
    orch.update_external_visual_scene(VisualScene(source="phone", camera_active=False))
    assert orch.get_status().camera_connected is False
