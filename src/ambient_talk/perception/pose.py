"""Lightweight local pose perception using MediaPipe Pose Landmarker Lite.

Extracts coarse body facing (front/left/right/back), distance, posture, and raised-hand
gestures for up to 3 people at low FPS (~3-4 fps) to enrich VisualScene context for the LLM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from .models import MODELS_DIR, ensure_pose_model
from .scene import classify_position


@dataclass(frozen=True)
class PoseObservation:
    x_norm: float
    position: str
    shoulder_width: float
    distance: str  # near | mid | far
    body_facing: str  # front | left | right | back | unknown
    posture: str  # sitting | standing | leaning_in | unknown
    gesture: str  # none | hand_raised


def _vis(lm: Any) -> float:
    return float(getattr(lm, "visibility", 1.0) or 0.0)


def extract_pose_observation(landmarks: Any) -> PoseObservation | None:
    """Derive coarse body orientation, distance, posture, and gesture from 33 pose landmarks."""
    if not landmarks or len(landmarks) < 25:
        return None
    l_sh = landmarks[11]
    r_sh = landmarks[12]
    if _vis(l_sh) < 0.35 and _vis(r_sh) < 0.35:
        return None

    cx = 0.5 * (float(l_sh.x) + float(r_sh.x))
    sh_dx = float(l_sh.x) - float(r_sh.x)  # positive when facing camera (right shoulder is image-left)
    sh_width = abs(sh_dx)
    sh_y = 0.5 * (float(l_sh.y) + float(r_sh.y))
    sh_z = 0.5 * (float(l_sh.z) + float(r_sh.z))
    sh_dz = float(l_sh.z) - float(r_sh.z)  # >0: right shoulder closer (turned image-right)

    # Distance estimate from apparent shoulder width
    if sh_width >= 0.27:
        distance = "near"
    elif sh_width >= 0.13:
        distance = "mid"
    else:
        distance = "far"

    # Body facing direction (camera coords: +x right, -z closer to camera)
    nose = landmarks[0]
    nose_vis = _vis(nose)
    nose_behind_shoulders = float(nose.z) > sh_z + 0.05
    if sh_dx < -0.04 and (nose_vis < 0.5 or nose_behind_shoulders):
        body_facing = "back"
    else:
        # Compare shoulder depth difference against apparent width to estimate yaw turn
        turn_ratio = sh_dz / (max(sh_width, 0.08))
        if turn_ratio >= 0.65:
            body_facing = "right"
        elif turn_ratio <= -0.65:
            body_facing = "left"
        elif sh_dx > 0.03:
            body_facing = "front"
        else:
            body_facing = "unknown"

    # Posture (only emit when clearly supported by landmarks)
    posture = "unknown"
    l_hip, r_hip = landmarks[23], landmarks[24]
    hips_visible = _vis(l_hip) >= 0.45 and _vis(r_hip) >= 0.45
    hip_y = 0.5 * (float(l_hip.y) + float(r_hip.y))
    torso_h = max(0.08, abs(hip_y - sh_y))
    if hips_visible and len(landmarks) >= 27:
        l_knee, r_knee = landmarks[25], landmarks[26]
        if _vis(l_knee) >= 0.45 or _vis(r_knee) >= 0.45:
            knee_ys = [float(k.y) for k in (l_knee, r_knee) if _vis(k) >= 0.45]
            knee_y = sum(knee_ys) / len(knee_ys)
            thigh_dy = knee_y - hip_y
            if thigh_dy >= torso_h * 0.65:
                posture = "standing"
            elif abs(thigh_dy) <= torso_h * 0.45:
                posture = "sitting"
    if posture == "unknown" and nose_vis >= 0.55 and (sh_z - float(nose.z)) >= 0.18 and distance == "near":
        posture = "leaning_in"

    # Raised hand / waving cue
    gesture = "none"
    for w_idx, e_idx in ((15, 13), (16, 14)):
        if len(landmarks) > max(w_idx, e_idx):
            wrist = landmarks[w_idx]
            if _vis(wrist) >= 0.55 and float(wrist.y) < sh_y - 0.08:
                # Ensure it's not a degenerate landmark right on the face center
                if math.hypot(float(wrist.x) - cx, float(wrist.y) - sh_y) >= 0.08:
                    gesture = "hand_raised"
                    break

    return PoseObservation(
        x_norm=max(0.0, min(1.0, cx)),
        position=classify_position(cx),
        shoulder_width=sh_width,
        distance=distance,
        body_facing=body_facing,
        posture=posture,
        gesture=gesture,
    )


class PosePerceptor:
    """Runs MediaPipe PoseLandmarker Lite in VIDEO mode for up to 3 people."""

    def __init__(self, *, models_dir: Path = MODELS_DIR, max_poses: int = 3) -> None:
        model_path = ensure_pose_model(models_dir)
        options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=max_poses,
            min_pose_detection_confidence=0.45,
            min_pose_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        self._last_ts_ms = 0

    def close(self) -> None:
        self._landmarker.close()

    def process_frame(self, bgr_frame: np.ndarray, *, timestamp_ms: int) -> list[PoseObservation]:
        ts_ms = max(timestamp_ms, self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect_for_video(mp_img, ts_ms)
        out: list[PoseObservation] = []
        for lm_list in res.pose_landmarks or []:
            obs = extract_pose_observation(lm_list)
            if obs is not None:
                out.append(obs)
        return out
