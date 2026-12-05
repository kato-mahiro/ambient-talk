"""Background camera worker: MediaPipe face/gaze + MobileFaceNet ID + LR-ASD ONNX speaking detection."""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .asd import LrAsdEngine, SpeakingHoldTracker, extract_mouth_crop_112
from .face import FaceObservation, FacePerceptor
from .models import MODELS_DIR
from .registry import EmbeddingRegistry


class CameraWorker:
    """Runs FacePerceptor + LR-ASD ONNX in background threads and exposes face facts for Jev/TUI."""

    def __init__(
        self,
        *,
        camera_index: int = 0,
        fps: float = 15.0,
        data_dir: Path = Path("data"),
        models_dir: Path = MODELS_DIR,
        match_threshold: float = 0.38,
        asd_threshold: float = 0.0,
        asd_hold_sec: float = 1.0,
        asd_window_sec: float = 0.6,
        asd_eval_interval: float = 0.20,
        mouth_delta_threshold: float = 0.06,
        max_unpinned: int = 50,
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
        self._asd = LrAsdEngine(models_dir=models_dir, intra_op_threads=2)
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
        self._latest_obs: list[FaceObservation] = []
        self._latest_infer_ms: float = 0.0
        self._latest_asd_ms: float = 0.0
        self._visible_fids: list[str] = []
        self._last_audio_ts: float = 0.0
        self._latest_audio_rms: float = 0.0
        # Keep (monotonic_ts, list[FaceObservation]) for the last ~6 seconds
        self._history: deque[tuple[float, list[FaceObservation]]] = deque(maxlen=90)
        self._stop_event = threading.Event()
        self._capture_thread = threading.Thread(target=self._capture_loop, name="cam-cap", daemon=True)
        self._infer_thread = threading.Thread(target=self._infer_loop, name="cam-face", daemon=True)
        self._asd_thread = threading.Thread(target=self._asd_loop, name="cam-lrasd", daemon=True)

    def start(self) -> None:
        self._capture_thread.start()
        self._infer_thread.start()
        self._asd_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._capture_thread.join(timeout=1.0)
        self._infer_thread.join(timeout=1.0)
        self._asd_thread.join(timeout=1.5)
        self._cap.release()
        self._perceptor.close()

    def feed_audio_pcm(self, pcm_bytes: bytes, end_ts: float | None = None) -> None:
        """Feed 16 kHz mono int16 PCM bytes from the shared mic stream into LR-ASD."""
        if not pcm_bytes:
            return
        ts = time.monotonic() if end_ts is None else end_ts
        pcm = np.frombuffer(pcm_bytes, dtype=np.int16)
        self._asd.append_audio(pcm, end_ts=ts)
        self._last_audio_ts = ts
        rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
        # Exponentially smoothed RMS so brief word gaps don't prematurely gate LR-ASD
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
            has_audio = self._last_audio_ts > 0.0 and (now - self._last_audio_ts) <= 3.0
            for o in obs:
                crop = extract_mouth_crop_112(frame, o.bbox, o.mouth_center)
                if crop is not None:
                    self._asd.append_face_frame(o.face_id, crop, timestamp=now)
                    fids_now.append(o.face_id)
                if has_audio:
                    is_spk, _, _, asd_score = self._asd_tracker.status(o.face_id, now=now)
                    o.mouth_moving = is_spk
                    if asd_score is not None:
                        o.mouth_score = asd_score

            with self._lock:
                self._latest_obs = obs
                self._latest_infer_ms = infer_ms
                self._visible_fids = fids_now
                self._history.append((now, obs))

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
                # Dead silence: decay tracker without burning CPU on ONNX inference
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

    def get_recent_faces_snapshot(
        self,
        window_sec: float = 2.5,
        *,
        live_speaking: bool = False,
    ) -> list[dict[str, Any]]:
        """Aggregate face observations over the last `window_sec` seconds.

        Uses LR-ASD ONNX active speaker detection when live mic audio is flowing:
        - `live_speaking=True` (TUI panel): reflects current speaking + hold tail (`asd_hold_sec`).
        - `live_speaking=False` (Jev / EchoGuard at STT endpoint): checks whether LR-ASD detected
          this face actively speaking anywhere within the last `window_sec` seconds, so closing
          the mouth right before Soniox emits `<end>` never loses the active-speaker signal.
        """
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            recent = [obs_list for ts, obs_list in self._history if ts >= cutoff]

        if not recent:
            return []

        stats: dict[str, dict[str, Any]] = {}
        for obs_list in recent:
            for obs in obs_list:
                key = obs.face_id
                cur = stats.get(key)
                if cur is None:
                    stats[key] = {
                        "face_id": obs.face_id,
                        "is_owner_face": obs.is_owner_face,
                        "display_name": obs.display_name,
                        "frames": 1,
                        "cam_frames": 1 if obs.looking_at_cam else 0,
                        "mouth_frames": 1 if obs.mouth_moving else 0,
                        "distance": obs.distance,
                    }
                else:
                    cur["frames"] += 1
                    if obs.looking_at_cam:
                        cur["cam_frames"] += 1
                    if obs.mouth_moving:
                        cur["mouth_frames"] += 1
                    if obs.distance == "near":
                        cur["distance"] = "near"

        use_asd = self._last_audio_ts > 0.0 and (now - self._last_audio_ts) <= 3.0
        results: list[dict[str, Any]] = []
        for cur in stats.values():
            fid = cur["face_id"]
            frames = cur["frames"]
            cam_ratio = cur["cam_frames"] / frames

            if use_asd:
                is_live_spk, _, _, asd_score = self._asd_tracker.status(fid, now=now)
                mouth_moving = (
                    is_live_spk
                    if live_speaking
                    else (is_live_spk or self._asd_tracker.was_speaking_within(fid, window_sec, now=now))
                )
            else:
                asd_score = None
                mouth_moving = cur["mouth_frames"] >= 2

            item: dict[str, Any] = {
                "face_id": fid,
                "is_owner_face": cur["is_owner_face"],
                "looking_at_cam": cur["cam_frames"] >= 2 and cam_ratio >= 0.30,
                "mouth_moving": mouth_moving,
                "distance": cur["distance"],
            }
            if asd_score is not None:
                item["asd_score"] = round(asd_score, 2)
            if cur["display_name"] is not None:
                item["display_name"] = cur["display_name"]
            results.append(item)
        return results
