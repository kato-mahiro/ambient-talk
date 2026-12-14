"""Face perception pipeline: MediaPipe Face Landmarker (VIDEO tracking) + MobileFaceNet ONNX.

Optimized for low-latency, low-CPU continuous operation on Intel i7 CPU:
- Uses MediaPipe VIDEO running mode (tracks faces across frames instead of full re-detection)
- Caches per-track face identity embeddings and only re-runs MobileFaceNet every ~1.5s
- Combines head pose (yaw/pitch) + eye-gaze blendshapes for `looking_at_cam`
- Combines inner-lip MAR (Mouth Aspect Ratio) + jawOpen blendshape deltas for `mouth_moving`
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from .models import MODELS_DIR, ensure_face_models
from .registry import EmbeddingRegistry

# Standard ArcFace 5-point alignment destination on 112x112 crop
_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class FaceObservation:
    face_id: str
    is_owner_face: bool
    confidence: float
    looking_at_cam: bool
    mouth_moving: bool
    distance: str
    yaw_deg: float
    pitch_deg: float
    eye_gaze_dev: float
    mouth_score: float
    mouth_delta: float = 0.0
    asd_score: float | None = None
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    mouth_center: tuple[float, float] | None = None
    is_new: bool = False
    display_name: str | None = None
    track_id: int | None = None

    def to_fact_dict(self) -> dict[str, Any]:
        return {
            "face_id": self.face_id,
            "is_owner_face": self.is_owner_face,
            "confidence": self.confidence,
            "looking_at_cam": self.looking_at_cam,
            "mouth_moving": self.mouth_moving,
            "distance": self.distance,
        }


@dataclass(eq=False)
class _PendingFace:
    embedding: np.ndarray
    first_seen: float
    last_seen: float
    samples: list[np.ndarray]


@dataclass
class _FaceTrack:
    track_id: int
    cx: float
    cy: float
    face_id: str
    is_owner: bool
    confidence: float
    display_name: str | None
    last_embed_at: float
    last_seen_at: float
    mouth_hist: deque[float] = field(default_factory=lambda: deque(maxlen=6))
    id_votes: deque[tuple[str, bool, float, str | None]] = field(default_factory=lambda: deque(maxlen=5))
    unknown_streak: int = 0


def _extract_5_landmarks(landmarks: Any, width: int, height: int) -> np.ndarray:
    """Compute 5-point alignment landmarks (left eye, right eye, nose, left mouth, right mouth)."""

    def _pt(idx: int) -> tuple[float, float]:
        lm = landmarks[idx]
        return (lm.x * width, lm.y * height)

    le_x = (_pt(33)[0] + _pt(133)[0]) * 0.5
    le_y = (_pt(33)[1] + _pt(133)[1]) * 0.5
    re_x = (_pt(362)[0] + _pt(263)[0]) * 0.5
    re_y = (_pt(362)[1] + _pt(263)[1]) * 0.5
    nose = _pt(1)
    lmouth = _pt(61)
    rmouth = _pt(291)
    return np.array([[le_x, le_y], [re_x, re_y], nose, lmouth, rmouth], dtype=np.float32)


def _align_face_112(rgb_frame: np.ndarray, five_pts: np.ndarray) -> np.ndarray:
    matrix, _ = cv2.estimateAffinePartial2D(five_pts, _ARCFACE_DST, method=cv2.LMEDS)
    if matrix is None:
        return cv2.resize(rgb_frame, (112, 112))
    return cv2.warpAffine(rgb_frame, matrix, (112, 112), borderValue=0)


def _head_pose_deg(matrix: np.ndarray) -> tuple[float, float]:
    """Return (yaw_deg, pitch_deg) from MediaPipe 4x4 facial transformation matrix."""
    r = np.asarray(matrix, dtype=np.float64)[:3, :3]
    # Forward axis (+Z of face in camera coords): (0, 0, 1) when facing camera directly
    fx, fy, fz = r[0, 2], r[1, 2], r[2, 2]
    yaw = math.degrees(math.atan2(fx, abs(fz) + 1e-6))
    pitch = math.degrees(math.atan2(-fy, math.hypot(fx, fz) + 1e-6))
    return round(yaw, 1), round(pitch, 1)


def _mouth_aspect_ratio(landmarks: Any) -> float:
    """Compute inner-lip vertical opening normalized by mouth width (landmarks 13, 14, 61, 291)."""
    top = landmarks[13]
    bot = landmarks[14]
    left = landmarks[61]
    right = landmarks[291]
    v_dist = math.hypot(top.x - bot.x, top.y - bot.y)
    h_dist = math.hypot(left.x - right.x, left.y - right.y) + 1e-6
    return v_dist / h_dist


def _extract_blendshape_metrics(blendshapes: Any) -> tuple[float, float]:
    """Return (mouth_activity, eye_gaze_deviation) from MediaPipe 3D face blendshapes.

    Combines jawOpen + lip movement blendshapes (all 3D, immune to side-face 2D distortion)
    so natural Japanese speech (which relies heavily on lip motion) is reliably detected.
    """
    scores: dict[str, float] = {}
    for cat in blendshapes:
        scores[cat.category_name] = float(cat.score)

    jaw_open = scores.get("jawOpen", 0.0)
    lip_motion = (
        scores.get("mouthFunnel", 0.0)
        + scores.get("mouthPucker", 0.0)
        + 0.5 * (scores.get("mouthLowerDownLeft", 0.0) + scores.get("mouthLowerDownRight", 0.0))
        + 0.5 * (scores.get("mouthUpperUpLeft", 0.0) + scores.get("mouthUpperUpRight", 0.0))
    )
    mouth_activity = jaw_open + 0.5 * lip_motion

    # Horizontal & vertical eye look deviation (0 = looking straight, ~0.5+ = looking away)
    look_left = 0.5 * (scores.get("eyeLookOutLeft", 0.0) + scores.get("eyeLookInRight", 0.0))
    look_right = 0.5 * (scores.get("eyeLookInLeft", 0.0) + scores.get("eyeLookOutRight", 0.0))
    look_up = 0.5 * (scores.get("eyeLookUpLeft", 0.0) + scores.get("eyeLookUpRight", 0.0))
    look_down = 0.5 * (scores.get("eyeLookDownLeft", 0.0) + scores.get("eyeLookDownRight", 0.0))
    eye_dev = max(look_left, look_right, look_up, look_down)
    return mouth_activity, round(eye_dev, 2)


class FaceEmbedder:
    """MobileFaceNet (InsightFace w600k_mbf.onnx) wrapper using onnxruntime CPU."""

    def __init__(self, model_path: Path) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

    def embed(self, aligned_rgb_112: np.ndarray) -> np.ndarray:
        arr = (aligned_rgb_112.astype(np.float32) - 127.5) / 127.5
        arr = np.transpose(arr, (2, 0, 1))[None, ...]
        out = self._session.run(None, {self._input_name: arr})[0][0]
        norm = float(np.linalg.norm(out))
        return (out / norm).astype(np.float32) if norm > 1e-12 else out.astype(np.float32)


class FacePerceptor:
    """Combines MediaPipe Face Landmarker (VIDEO mode), MobileFaceNet ONNX, and EmbeddingRegistry."""

    def __init__(
        self,
        registry: EmbeddingRegistry,
        *,
        models_dir: Path = MODELS_DIR,
        max_faces: int = 5,
        auto_register_dwell_sec: float = 2.5,
        near_height_threshold: float = 0.15,
        reembed_interval_sec: float = 1.5,
        mouth_delta_threshold: float = 0.06,
    ) -> None:
        landmarker_path, embedder_path = ensure_face_models(models_dir=models_dir)
        base_options = mp_python.BaseOptions(
            model_asset_path=str(landmarker_path),
            delegate=mp_python.BaseOptions.Delegate.CPU,
        )
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=max_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._embedder = FaceEmbedder(embedder_path)
        self.registry = registry
        self.auto_register_dwell_sec = auto_register_dwell_sec
        self.near_height_threshold = near_height_threshold
        self.reembed_interval_sec = reembed_interval_sec
        self.mouth_delta_threshold = mouth_delta_threshold
        self._pending: list[_PendingFace] = []
        self._tracks: list[_FaceTrack] = []
        self._next_track_id: int = 1
        self._start_ts = time.monotonic()
        self._last_ts_ms = -1

    def close(self) -> None:
        self._landmarker.close()

    def _next_timestamp_ms(self) -> int:
        ts_ms = int((time.monotonic() - self._start_ts) * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        return ts_ms

    def extract_primary_embedding(
        self,
        bgr_frame: np.ndarray,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
        """Extract (embedding, bbox_xyxy) of the largest detected face (used for owner enrollment)."""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_img, self._next_timestamp_ms())
        if not result.face_landmarks:
            return None

        best_idx = max(
            range(len(result.face_landmarks)),
            key=lambda i: max(p.y for p in result.face_landmarks[i])
            - min(p.y for p in result.face_landmarks[i]),
        )
        lms = result.face_landmarks[best_idx]
        xs = [p.x * w for p in lms]
        ys = [p.y * h for p in lms]
        bbox = (
            max(0, int(min(xs))),
            max(0, int(min(ys))),
            min(w, int(max(xs))),
            min(h, int(max(ys))),
        )
        five_pts = _extract_5_landmarks(lms, w, h)
        aligned = _align_face_112(rgb, five_pts)
        return self._embedder.embed(aligned), bbox

    def _match_track(self, cx: float, cy: float) -> _FaceTrack | None:
        best: _FaceTrack | None = None
        best_dist = 0.14  # normalized image coordinate distance
        for tr in self._tracks:
            d = math.hypot(cx - tr.cx, cy - tr.cy)
            if d < best_dist:
                best_dist = d
                best = tr
        return best

    def analyze_frame(
        self,
        bgr_frame: np.ndarray,
        *,
        auto_register: bool = True,
    ) -> list[FaceObservation]:
        """Detect/track faces, extract gaze/mouth/distance, and resolve face IDs."""
        now = time.monotonic()
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_img, self._next_timestamp_ms())

        self._pending = [p for p in self._pending if now - p.last_seen < 3.0]
        self._tracks = [t for t in self._tracks if now - t.last_seen_at < 1.5]

        observations: list[FaceObservation] = []
        used_tracks: set[int] = set()

        for idx, landmarks in enumerate(result.face_landmarks):
            xs = [lm.x for lm in landmarks]
            ys = [lm.y for lm in landmarks]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            cx, cy = (min_x + max_x) * 0.5, (min_y + max_y) * 0.5

            bbox = (
                max(0, int(min_x * w)),
                max(0, int(min_y * h)),
                min(w, int(max_x * w)),
                min(h, int(max_y * h)),
            )
            face_height = max_y - min_y
            distance = "near" if face_height >= self.near_height_threshold else "far"

            # Head pose + Eye gaze
            if idx < len(result.facial_transformation_matrixes):
                yaw_deg, pitch_deg = _head_pose_deg(result.facial_transformation_matrixes[idx])
            else:
                yaw_deg, pitch_deg = 0.0, 0.0

            jaw_open, eye_dev = (
                _extract_blendshape_metrics(result.face_blendshapes[idx])
                if idx < len(result.face_blendshapes)
                else (0.0, 0.0)
            )
            # Combine head orientation + eye gaze deviation
            looking_at_cam = abs(yaw_deg) <= 22.0 and abs(pitch_deg) <= 20.0 and eye_dev <= 0.45

            # Use 3D jawOpen blendshape only (2D MAR inflates on angled/side faces)
            mouth_metric = round(jaw_open, 3)

            # Reuse spatial track if available; only re-run ONNX face embedder periodically
            track = self._match_track(cx, cy)
            if track is not None and id(track) in used_tracks:
                track = None

            unknown_reembed_sec = min(0.35, self.reembed_interval_sec)
            need_embed = (
                track is None
                or (
                    track.face_id in ("face_pending", "face_unknown")
                    and (now - track.last_embed_at) >= unknown_reembed_sec
                )
                or (now - track.last_embed_at) >= self.reembed_interval_sec
            )

            is_new = False
            if need_embed:
                five_pts = _extract_5_landmarks(landmarks, w, h)
                aligned = _align_face_112(rgb, five_pts)
                embedding = self._embedder.embed(aligned)

                match = self.registry.identify_or_register(embedding, allow_register=False)
                owner_rec = next((r for r in self.registry.records if r.is_owner), None)
                sim_to_owner = (
                    float(np.dot(embedding, np.asarray(owner_rec.embedding, dtype=np.float32)))
                    if owner_rec is not None
                    else -1.0
                )
                if match.entity_id is not None:
                    face_id = match.entity_id
                    is_owner = match.is_owner
                    confidence = match.confidence
                    display_name = match.display_name
                elif owner_rec is not None and sim_to_owner >= 0.24:
                    # Gray-zone angled/dim view of owner: avoid spawning duplicate face_00x IDs
                    face_id = owner_rec.entity_id
                    is_owner = True
                    confidence = round(sim_to_owner, 3)
                    display_name = owner_rec.display_name
                elif auto_register and distance == "near":
                    face_id, is_new = self._track_pending_and_maybe_register(embedding, now)
                    is_owner = False
                    confidence = 1.0 if is_new else match.confidence
                    display_name = None
                else:
                    face_id = "face_unknown"
                    is_owner = False
                    confidence = match.confidence
                    display_name = None

                if track is None:
                    track = _FaceTrack(
                        track_id=self._next_track_id,
                        cx=cx,
                        cy=cy,
                        face_id=face_id,
                        is_owner=is_owner,
                        confidence=confidence,
                        display_name=display_name,
                        last_embed_at=now,
                        last_seen_at=now,
                    )
                    self._next_track_id += 1
                    if face_id not in ("face_unknown", "face_pending"):
                        track.id_votes.append((face_id, is_owner, confidence, display_name))
                    self._tracks.append(track)
                else:
                    track.cx, track.cy = cx, cy
                    track.last_embed_at = now
                    track.last_seen_at = now
                    self._update_track_identity(track, face_id, is_owner, confidence, display_name)
            else:
                assert track is not None
                track.cx, track.cy = cx, cy
                track.last_seen_at = now

            used_tracks.add(id(track))
            track.mouth_hist.append(mouth_metric)
            mouth_delta = (
                round(max(track.mouth_hist) - min(track.mouth_hist), 3)
                if len(track.mouth_hist) >= 2
                else 0.0
            )
            # Trigger strictly on actual 3D mouth/lip motion delta (static half-open mouth has delta ~ 0)
            mouth_moving = mouth_delta >= self.mouth_delta_threshold

            lmouth = landmarks[61]
            rmouth = landmarks[291]
            mouth_center = (
                (lmouth.x + rmouth.x) * 0.5 * w,
                (lmouth.y + rmouth.y) * 0.5 * h,
            )

            observations.append(
                FaceObservation(
                    face_id=track.face_id,
                    is_owner_face=track.is_owner,
                    confidence=track.confidence,
                    looking_at_cam=looking_at_cam,
                    mouth_moving=mouth_moving,
                    distance=distance,
                    yaw_deg=yaw_deg,
                    pitch_deg=pitch_deg,
                    eye_gaze_dev=eye_dev,
                    mouth_score=mouth_metric,
                    mouth_delta=mouth_delta,
                    bbox=bbox,
                    mouth_center=mouth_center,
                    is_new=is_new,
                    display_name=track.display_name,
                    track_id=track.track_id,
                )
            )

        return observations

    @staticmethod
    def _update_track_identity(
        track: _FaceTrack,
        face_id: str,
        is_owner: bool,
        confidence: float,
        display_name: str | None,
    ) -> None:
        """Stabilize per-track face identity with hysteresis and recent vote majority."""
        new_is_known = face_id not in ("face_unknown", "face_pending")
        cur_is_known = track.face_id not in ("face_unknown", "face_pending")

        if not new_is_known:
            track.unknown_streak += 1
            if cur_is_known and track.unknown_streak < 3:
                # Hold prior known ID across brief angle/lighting glitches while gently lowering confidence
                track.confidence = round(max(0.1, track.confidence * 0.85), 3)
                return
            track.face_id = face_id
            track.is_owner = False
            track.confidence = round(float(confidence), 3)
            track.display_name = None
            track.id_votes.clear()
            return

        track.unknown_streak = 0
        track.id_votes.append((face_id, is_owner, float(confidence), display_name))

        if not cur_is_known:
            # Fast lock-on from unknown/pending to a recognized face
            track.face_id = face_id
            track.is_owner = is_owner
            track.confidence = round(float(confidence), 3)
            track.display_name = display_name
            return

        # Pick the majority-voted (confidence-weighted) known ID in recent re-embeds
        scores_by_id: dict[str, float] = {}
        meta_by_id: dict[str, tuple[bool, str | None, list[float]]] = {}
        for vid, v_owner, v_conf, v_disp in track.id_votes:
            scores_by_id[vid] = scores_by_id.get(vid, 0.0) + max(0.1, v_conf)
            if vid not in meta_by_id:
                meta_by_id[vid] = (v_owner, v_disp, [v_conf])
            else:
                prev_o, prev_d, confs = meta_by_id[vid]
                confs.append(v_conf)
                meta_by_id[vid] = (prev_o or v_owner, v_disp or prev_d, confs)

        best_id = max(scores_by_id, key=lambda k: scores_by_id[k])
        best_owner, best_disp, best_confs = meta_by_id[best_id]
        track.face_id = best_id
        track.is_owner = best_owner
        track.display_name = best_disp
        track.confidence = round(sum(best_confs) / len(best_confs), 3)

    def _track_pending_and_maybe_register(
        self,
        embedding: np.ndarray,
        now: float,
    ) -> tuple[str, bool]:
        """Require a near unknown face to stay visible for `auto_register_dwell_sec` before saving."""
        best_pending: _PendingFace | None = None
        best_sim = -1.0
        for p in self._pending:
            sim = float(np.dot(embedding, p.embedding))
            if sim > best_sim:
                best_sim = sim
                best_pending = p

        if best_pending is not None and best_sim >= self.registry.match_threshold:
            best_pending.last_seen = now
            best_pending.samples.append(embedding)
            mean_vec = np.mean(np.stack(best_pending.samples[-10:], axis=0), axis=0)
            norm = float(np.linalg.norm(mean_vec))
            if norm > 1e-12:
                best_pending.embedding = (mean_vec / norm).astype(np.float32)

            if now - best_pending.first_seen >= self.auto_register_dwell_sec:
                self._pending = [p for p in self._pending if p is not best_pending]
                reg = self.registry.identify_or_register(best_pending.embedding, allow_register=True)
                return reg.entity_id or "face_pending", reg.is_new
            return "face_pending", False

        self._pending.append(
            _PendingFace(embedding=embedding, first_seen=now, last_seen=now, samples=[embedding])
        )
        return "face_pending", False
