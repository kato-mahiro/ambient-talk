"""Background camera worker: MediaPipe face/gaze + MobileFaceNet ID + optional LR-ASD ONNX."""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from pathlib import Path
from statistics import median
from typing import Any

import cv2
import numpy as np

from .asd import LrAsdEngine, SpeakingHoldTracker, extract_mouth_crop_112
from .face import FaceObservation, FacePerceptor
from .models import MODELS_DIR
from .registry import EmbeddingRegistry
from .scene import (
    PersonVisualState,
    VisualScene,
    classify_face_facing,
    classify_position,
)


class CameraWorker:
    """Runs FacePerceptor (+ optional LR-ASD ONNX) in background threads for soft LLM visual context."""

    def __init__(
        self,
        *,
        camera_index: int = 0,
        fps: float = 12.0,
        data_dir: Path = Path("data"),
        models_dir: Path = MODELS_DIR,
        match_threshold: float = 0.38,
        asd_threshold: float = 0.0,
        asd_hold_sec: float = 1.0,
        asd_window_sec: float = 0.6,
        asd_eval_interval: float = 0.20,
        mouth_delta_threshold: float = 0.06,
        max_unpinned: int = 50,
        asd_enabled: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.fps = fps
        self._asd_window_sec = asd_window_sec
        self._asd_eval_interval = asd_eval_interval

        self.registry = EmbeddingRegistry(
            kind="face",
            storage_path=data_dir / "faces.json",
            match_threshold=match_threshold,
            max_unpinned=max_unpinned,
        )
        self._perceptor = FacePerceptor(
            self.registry,
            models_dir=models_dir,
            mouth_delta_threshold=mouth_delta_threshold,
        )
        self._asd = LrAsdEngine(models_dir=models_dir, intra_op_threads=2) if asd_enabled else None
        self._asd_tracker = SpeakingHoldTracker(
            threshold=asd_threshold,
            hold_sec=asd_hold_sec,
            hysteresis=0.3,
        )

        self._cap = cv2.VideoCapture(camera_index)
        if not self._cap.isOpened():
            self._perceptor.close()
            raise RuntimeError(f"カメラ /dev/video{camera_index} を開けませんでした。")
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._frame_width: int = 640
        self._latest_obs: list[FaceObservation] = []
        self._latest_infer_ms: float = 0.0
        self._latest_asd_ms: float = 0.0
        self._visible_fids: list[str] = []
        self._last_audio_ts: float = 0.0
        self._latest_audio_rms: float = 0.0
        self._last_person_seen_ts: float = 0.0
        self._history: deque[tuple[float, list[FaceObservation]]] = deque(maxlen=90)
        self._stop_event = threading.Event()
        self._capture_thread = threading.Thread(target=self._capture_loop, name="cam-cap", daemon=True)
        self._infer_thread = threading.Thread(target=self._infer_loop, name="cam-face", daemon=True)
        self._asd_thread = threading.Thread(target=self._asd_loop, name="cam-lrasd", daemon=True)

    def start(self) -> None:
        self._capture_thread.start()
        self._infer_thread.start()
        if self._asd is not None:
            self._asd_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._capture_thread.join(timeout=1.0)
        self._infer_thread.join(timeout=1.0)
        if self._asd is not None:
            self._asd_thread.join(timeout=1.5)
        self._cap.release()
        self._perceptor.close()

    def feed_audio_pcm(self, pcm_bytes: bytes, end_ts: float | None = None) -> None:
        """Feed 16 kHz mono int16 PCM bytes from the shared mic stream into LR-ASD."""
        if not pcm_bytes or self._asd is None:
            return
        ts = time.monotonic() if end_ts is None else end_ts
        pcm = np.frombuffer(pcm_bytes, dtype=np.int16)
        self._asd.append_audio(pcm, end_ts=ts)
        self._last_audio_ts = ts
        rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
        self._latest_audio_rms = max(rms, self._latest_audio_rms * 0.85)

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._latest_frame = frame
            else:
                time.sleep(0.01)

    def _infer_loop(self) -> None:
        interval = 1.0 / max(self.fps, 1.0)
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            with self._lock:
                frame = None if self._latest_frame is None else self._latest_frame.copy()
            if frame is None:
                time.sleep(0.02)
                continue

            now = time.monotonic()
            obs = self._perceptor.analyze_frame(frame, auto_register=True)
            infer_ms = (time.perf_counter() - t0) * 1000

            fids_now: list[str] = []
            has_audio = self._asd is not None and self._last_audio_ts > 0.0 and (now - self._last_audio_ts) <= 3.0
            for o in obs:
                if self._asd is not None:
                    crop = extract_mouth_crop_112(frame, o.bbox, o.mouth_center)
                    if crop is not None:
                        self._asd.append_face_frame(o.face_id, crop, timestamp=now)
                        fids_now.append(o.face_id)
                if has_audio:
                    is_spk, _, _, asd_score = self._asd_tracker.status(o.face_id, now=now)
                    o.mouth_moving = is_spk
                    o.asd_score = asd_score

            frame_w = int(frame.shape[1]) if frame.ndim >= 2 and frame.shape[1] > 0 else 640
            with self._lock:
                self._frame_width = frame_w
                self._latest_obs = obs
                self._latest_infer_ms = infer_ms
                self._visible_fids = fids_now
                self._history.append((now, obs))
                if obs:
                    self._last_person_seen_ts = now

            sleep_sec = interval - (time.perf_counter() - t0)
            if sleep_sec > 0:
                time.sleep(sleep_sec)

    def _asd_loop(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            now = time.monotonic()
            with self._lock:
                fids = list(self._visible_fids)
            has_recent_audio = self._last_audio_ts > 0.0 and (now - self._last_audio_ts) <= 1.5
            if fids and has_recent_audio and self._latest_audio_rms >= 0.003:
                ev = self._asd.evaluate_window(
                    window_sec=self._asd_window_sec,
                    face_ids=fids,
                )
                if ev.scores:
                    self._asd_tracker.update(ev.scores)
                self._latest_asd_ms = ev.infer_ms
            elif fids and has_recent_audio:
                self._asd_tracker.update({fid: -2.0 for fid in fids}, now=now)
            elapsed = time.perf_counter() - t0
            self._stop_event.wait(max(0.02, self._asd_eval_interval - elapsed))

    @property
    def asd_threshold(self) -> float:
        return self._asd_tracker.threshold

    def set_asd_threshold(self, value: float) -> float:
        clamped = round(max(-2.0, min(3.0, value)), 2)
        self._asd_tracker.threshold = clamped
        return clamped

    @property
    def asd_hold_sec(self) -> float:
        return self._asd_tracker.hold_sec

    def set_asd_hold_sec(self, value: float) -> float:
        clamped = round(max(0.0, min(3.0, value)), 1)
        self._asd_tracker.hold_sec = clamped
        return clamped

    @property
    def mouth_delta_threshold(self) -> float:
        return self._perceptor.mouth_delta_threshold

    def set_mouth_delta_threshold(self, value: float) -> float:
        clamped = round(max(0.01, min(0.50, value)), 3)
        self._perceptor.mouth_delta_threshold = clamped
        return clamped

    def get_latest_frame_and_obs(self) -> tuple[np.ndarray | None, list[FaceObservation], float]:
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            return frame, list(self._latest_obs), self._latest_infer_ms

    def get_visual_scene(
        self,
        window_sec: float = 2.5,
        *,
        live_speaking: bool = False,
    ) -> VisualScene:
        """Build a multi-frame smoothed face + mouth VisualScene with certainty scores."""
        now = time.monotonic()
        # Short presence window (<= 0.6s) decides who is currently in frame (no stale afterimages),
        # while smooth_window (<= 0.9s, ~8-11 frames at 12 FPS) averages pose/gaze/presence stability.
        presence_cutoff = now - min(0.6, max(0.25, window_sec))
        smooth_window = min(0.9, max(0.4, window_sec))
        smooth_cutoff = now - smooth_window
        mouth_cutoff = now - window_sec
        with self._lock:
            presence_frames = [obs_list for ts, obs_list in self._history if ts >= presence_cutoff]
            smooth_frames = [obs_list for ts, obs_list in self._history if ts >= smooth_cutoff]
            mouth_frames = [obs_list for ts, obs_list in self._history if ts >= mouth_cutoff]
            frame_w = max(1, self._frame_width)
            last_seen = self._last_person_seen_ts

        # Pick the latest non-empty frame inside the short presence window so moving faces
        # never split into duplicate entries.
        latest_present: list[FaceObservation] = []
        for obs_list in reversed(presence_frames):
            if obs_list:
                latest_present = obs_list
                break

        def _obs_x_norm(obs: FaceObservation) -> float:
            x1, _y1, x2, _y2 = obs.bbox
            bw = max(0, x2 - x1)
            return max(0.0, min(1.0, ((x1 + x2) * 0.5) / frame_w)) if bw > 0 else 0.5

        def _obs_key(obs: FaceObservation) -> str | None:
            if obs.track_id is not None:
                return f"t:{obs.track_id}"
            if obs.face_id not in ("face_unknown", "face_pending"):
                return f"id:{obs.face_id}"
            return None

        # Assign each currently present face a stable bucket so we can aggregate its recent frames
        ordered_present = sorted(latest_present, key=_obs_x_norm)
        buckets: list[tuple[str | None, float, FaceObservation]] = [
            (_obs_key(o), _obs_x_norm(o), o) for o in ordered_present
        ]

        def _collect_samples(frames: list[list[FaceObservation]]) -> list[list[FaceObservation]]:
            per_bucket: list[list[FaceObservation]] = [[] for _ in buckets]
            for obs_list in frames:
                used_idx: set[int] = set()
                for obs in obs_list:
                    okey = _obs_key(obs)
                    ox = _obs_x_norm(obs)
                    matched: int | None = None
                    if okey is not None:
                        for bi, (bkey, _bx, _bo) in enumerate(buckets):
                            if bi not in used_idx and bkey == okey:
                                matched = bi
                                break
                    if matched is None:
                        best_d = 0.14
                        for bi, (_bkey, bx, _bo) in enumerate(buckets):
                            if bi in used_idx:
                                continue
                            d = abs(ox - bx)
                            if d < best_d:
                                best_d = d
                                matched = bi
                    if matched is not None:
                        used_idx.add(matched)
                        per_bucket[matched].append(obs)
            return per_bucket

        smooth_samples_by_face = _collect_samples(smooth_frames)
        mouth_samples_by_face = _collect_samples(mouth_frames)
        total_smooth_frames = max(1, len(smooth_frames))

        use_asd = self._asd is not None and self._last_audio_ts > 0.0 and (now - self._last_audio_ts) <= 3.0
        people: list[PersonVisualState] = []
        anon_idx = 0
        for idx, (_bkey, _bx, latest_obs) in enumerate(buckets):
            samples = smooth_samples_by_face[idx] or [latest_obs]
            m_samples = mouth_samples_by_face[idx] or samples

            # Presence certainty: fraction of recent frames where this face was detected
            presence_conf = min(1.0, len(samples) / total_smooth_frames)

            # Identity majority vote over recent frames (preferring known IDs over pending/unknown)
            known_samples = [s for s in samples if s.face_id not in ("face_unknown", "face_pending")]
            if known_samples:
                fid = Counter(s.face_id for s in known_samples).most_common(1)[0][0]
                matched_id_samples = [s for s in known_samples if s.face_id == fid]
                is_owner = any(s.is_owner_face for s in matched_id_samples)
                display_name = next((s.display_name for s in reversed(matched_id_samples) if s.display_name), None)
                id_conf = sum(s.confidence for s in matched_id_samples) / len(matched_id_samples)
                person_id = fid
            else:
                fid = latest_obs.face_id
                is_owner = False
                display_name = None
                id_conf = latest_obs.confidence if latest_obs.confidence > 0 else None
                anon_idx += 1
                person_id = f"face_{anon_idx}"

            # Median smoothing for position & head angles (immune to 1-frame spikes)
            x_norm = float(median([_obs_x_norm(s) for s in samples]))
            yaw_deg = round(float(median([s.yaw_deg for s in samples])), 1)
            pitch_deg = round(float(median([s.pitch_deg for s in samples])), 1)
            distance = Counter(s.distance for s in samples).most_common(1)[0][0]

            # Smoothed gaze ratio (0..1)
            gaze_ratio = sum(1 for s in samples if s.looking_at_cam) / len(samples)
            looking_at_cam = gaze_ratio >= 0.5

            # Mouth motion ratio + LR-ASD averaged score
            mouth_ratio_samples = m_samples if not live_speaking else samples
            mouth_ratio = sum(1 for s in mouth_ratio_samples if s.mouth_moving) / max(1, len(mouth_ratio_samples))
            if use_asd:
                is_live_spk, _, _, tracker_asd = self._asd_tracker.status(fid, now=now)
                asd_vals = [s.asd_score for s in samples if s.asd_score is not None]
                if asd_vals:
                    asd_score: float | None = sum(asd_vals) / len(asd_vals)
                else:
                    asd_score = tracker_asd
                mouth_moving = (
                    is_live_spk
                    if live_speaking
                    else (is_live_spk or self._asd_tracker.was_speaking_within(fid, window_sec, now=now))
                )
            else:
                asd_score = None
                mouth_hits = sum(1 for s in mouth_ratio_samples if s.mouth_moving)
                mouth_moving = (
                    mouth_ratio_samples[-1].mouth_moving
                    if len(mouth_ratio_samples) == 1
                    else (mouth_hits >= 2 and mouth_ratio >= 0.35)
                )

            people.append(
                PersonVisualState(
                    id=person_id,
                    is_owner=is_owner,
                    display_name=display_name,
                    position=classify_position(x_norm),
                    x_norm=x_norm,
                    distance=distance,
                    face_facing=classify_face_facing(yaw_deg, pitch_deg),
                    looking_at_cam=looking_at_cam,
                    mouth_moving=mouth_moving,
                    asd_score=round(asd_score, 2) if asd_score is not None else None,
                    yaw_deg=yaw_deg,
                    pitch_deg=pitch_deg,
                    presence_conf=round(presence_conf, 2),
                    id_conf=round(id_conf, 2) if id_conf is not None else None,
                    gaze_ratio=round(gaze_ratio, 2),
                    mouth_ratio=round(mouth_ratio, 2),
                )
            )

        sec_since: float | None = None
        if people:
            sec_since = 0.0
        elif last_seen > 0.0:
            sec_since = max(0.0, now - last_seen)

        return VisualScene(
            source="local_camera",
            camera_active=True,
            person_count=len(people),
            seconds_since_last_person=sec_since,
            people=people,
            updated_at=now,
        ).finalize()

    def get_recent_faces_snapshot(
        self,
        window_sec: float = 2.5,
        *,
        live_speaking: bool = False,
    ) -> list[dict[str, Any]]:
        """Legacy list-of-dicts view over `get_visual_scene()` for TUI and compatibility."""
        return self.get_visual_scene(window_sec=window_sec, live_speaking=live_speaking).to_legacy_faces()
