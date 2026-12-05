"""LR-ASD (IJCV 2025) ONNX Active Speaker Detection engine (CPU-only, pure NumPy MFCC).

Runs the 3-stage LR-ASD ONNX pipeline exported by DeepTalk-ASD (~3.2 MB total):
  1. audio_frontend.onnx  : (1, 4*T, 13) MFCC -> (1, T, 128) audio_embed
  2. visual_frontend.onnx : (1, T, 112, 112) grayscale mouth crops (0..255) -> (1, T, 128) visual_embed
  3. av_backend.onnx      : (audio_embed, visual_embed) -> (T,) speaking logit (>0 = speaking)

No PyTorch, SciPy, or python_speech_features dependencies are required.
"""

from __future__ import annotations

import bisect
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .models import MODELS_DIR, ensure_lrasd_models

# ---------------------------------------------------------------------------
# Pure-NumPy MFCC matching python_speech_features.mfcc defaults at 16 kHz:
#   winlen=0.025 (400 samples), winstep=0.010 (160 samples), nfft=512,
#   nfilt=26, numcep=13, preemph=0.97, ceplifter=22, rectangular window,
#   appendEnergy=True.
# ---------------------------------------------------------------------------
_SAMPLE_RATE = 16000
_FRAME_LEN = 400
_FRAME_STEP = 160
_NFFT = 512
_NFILT = 26
_NUMCEP = 13
_PREEMPH = 0.97
_CEPLIFTER = 22
_VIDEO_FPS = 25


def _build_mel_filterbank() -> np.ndarray:
    """Precompute (26, 257) mel filterbank matrix identical to python_speech_features."""
    low_mel = 0.0
    high_mel = 2595.0 * math.log10(1.0 + (_SAMPLE_RATE / 2.0) / 700.0)
    mel_points = np.linspace(low_mel, high_mel, _NFILT + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    bins = np.floor((_NFFT + 1) * hz_points / _SAMPLE_RATE).astype(np.int64)

    fbank = np.zeros((_NFILT, _NFFT // 2 + 1), dtype=np.float64)
    for j in range(_NFILT):
        lo, mid, hi = int(bins[j]), int(bins[j + 1]), int(bins[j + 2])
        if mid > lo:
            for k in range(lo, mid):
                fbank[j, k] = (k - lo) / (mid - lo)
        if hi > mid:
            for k in range(mid, hi):
                fbank[j, k] = (hi - k) / (hi - mid)
    return fbank


def _build_liftered_dct() -> np.ndarray:
    """Precompute liftered ortho DCT-II matrix of shape (13, 26) for cepstra 0..12."""
    k = np.arange(_NUMCEP, dtype=np.float64)[:, None]
    j = np.arange(_NFILT, dtype=np.float64)[None, :]
    dct = math.sqrt(2.0 / _NFILT) * np.cos(math.pi * (j + 0.5) * k / _NFILT)
    dct[0, :] *= math.sqrt(0.5)
    lifter = 1.0 + (_CEPLIFTER / 2.0) * np.sin(math.pi * k[:, 0] / _CEPLIFTER)
    return dct * lifter[:, None]


_MEL_FBANK = _build_mel_filterbank()  # (26, 257)
_DCT_LIFTERED = _build_liftered_dct()  # (13, 26)
_EPS = float(np.finfo(np.float64).eps)


def compute_mfcc_16k(
    pcm: np.ndarray,
    *,
    target_frames: int | None = None,
) -> np.ndarray:
    """Compute 13-dim MFCC features matching python_speech_features.mfcc at 16 kHz.

    Args:
        pcm: 1D audio array. If float dtype, assumed in [-1.0, 1.0] and scaled to int16 range;
             if integer dtype, used directly in int16 scale (-32768..32767).
        target_frames: Optional exact output frame count (wrap-pads or trims to match 4*T).

    Returns:
        float32 array of shape (num_frames, 13).
    """
    arr = np.asarray(pcm)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.size == 0:
        n = target_frames or 1
        return np.zeros((n, _NUMCEP), dtype=np.float32)

    if np.issubdtype(arr.dtype, np.floating):
        sig = np.clip(np.rint(arr * 32768.0), -32768.0, 32767.0).astype(np.float64)
    else:
        sig = arr.astype(np.float64)

    # Pre-emphasis: y[0] = x[0], y[n] = x[n] - 0.97 * x[n-1]
    pre = np.empty_like(sig)
    pre[0] = sig[0]
    if sig.size > 1:
        pre[1:] = sig[1:] - _PREEMPH * sig[:-1]

    # Framing (same rule as python_speech_features.sigproc.framesig)
    slen = pre.size
    if slen <= _FRAME_LEN:
        num_frames = 1
    else:
        num_frames = 1 + int(math.ceil((slen - _FRAME_LEN) / _FRAME_STEP))
    pad_len = (num_frames - 1) * _FRAME_STEP + _FRAME_LEN
    if pad_len > slen:
        pre = np.pad(pre, (0, pad_len - slen), mode="constant")

    # Strided frame view: (num_frames, 400)
    stride = pre.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        pre,
        shape=(num_frames, _FRAME_LEN),
        strides=(stride * _FRAME_STEP, stride),
    )

    # Power spectrum: (num_frames, 257)
    spec = np.fft.rfft(frames, n=_NFFT, axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag) / float(_NFFT)

    energy = np.sum(power, axis=1)
    energy = np.where(energy == 0.0, _EPS, energy)

    # Mel filterbank energies -> log -> liftered DCT-II
    mel_feat = power @ _MEL_FBANK.T  # (num_frames, 26)
    mel_feat = np.where(mel_feat == 0.0, _EPS, mel_feat)
    log_mel = np.log(mel_feat)

    mfcc = log_mel @ _DCT_LIFTERED.T  # (num_frames, 13)
    mfcc[:, 0] = np.log(energy)

    if target_frames is not None:
        if mfcc.shape[0] < target_frames:
            shortage = target_frames - mfcc.shape[0]
            mfcc = np.pad(mfcc, ((0, shortage), (0, 0)), mode="wrap")
        mfcc = mfcc[:target_frames, :]

    return mfcc.astype(np.float32)


def extract_mouth_crop_112(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    mouth_center: tuple[float, float] | None = None,
) -> np.ndarray | None:
    """Extract a 112x112 grayscale mouth-centered crop matching DeepTalk-ASD / LR-ASD.

    Steps:
      1. Crop face bbox from grayscale frame.
      2. Resize face crop to 224x224.
      3. Crop 112x112 centered on the mouth (clamped inside [0, 224]).
    """
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(w_img, int(x1)))
    y1 = max(0, min(h_img, int(y1)))
    x2 = max(0, min(w_img, int(x2)))
    y2 = max(0, min(h_img, int(y2)))
    fw = x2 - x1
    fh = y2 - y1
    if fw < 8 or fh < 8:
        return None

    roi = frame[y1:y2, x1:x2]
    if roi.ndim == 3:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi

    target_size = 224
    crop_size = 112
    face_224 = cv2.resize(gray, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    if mouth_center is not None:
        mcx = int((mouth_center[0] - x1) * (target_size / fw))
        mcy = int((mouth_center[1] - y1) * (target_size / fh))
    else:
        mcx = target_size // 2
        mcy = target_size // 2 + target_size // 4

    half = crop_size // 2
    cx1 = mcx - half
    cy1 = mcy - half
    cx2 = mcx + half
    cy2 = mcy + half

    if cx1 < 0:
        cx2 += -cx1
        cx1 = 0
    if cx2 > target_size:
        cx1 -= cx2 - target_size
        cx2 = target_size
    if cy1 < 0:
        cy2 += -cy1
        cy1 = 0
    if cy2 > target_size:
        cy1 -= cy2 - target_size
        cy2 = target_size

    cx1 = max(0, cx1)
    cy1 = max(0, cy1)
    cx2 = min(target_size, cx2)
    cy2 = min(target_size, cy2)

    crop = face_224[cy1:cy2, cx1:cx2]
    if crop.shape != (crop_size, crop_size):
        crop = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    return crop.astype(np.uint8, copy=False)


@dataclass
class AsdEvaluation:
    """Result of evaluating active speaker scores across visible faces."""

    scores: dict[str, float]  # 5-frame (200ms) peak moving-average logit per face
    mean_scores: dict[str, float]  # full-window mean logit per face
    frame_scores: dict[str, list[float]]
    infer_ms: float
    audio_rms: float
    num_frames: int


def _peak_moving_avg(arr: np.ndarray, k: int = 5) -> float:
    """Return max of k-frame (~200ms at 25fps) moving average to catch speech onset/short phrases."""
    if arr.size == 0:
        return -5.0
    if arr.size <= k:
        return float(np.mean(arr))
    kernel = np.ones(k, dtype=np.float32) / float(k)
    mov = np.convolve(arr, kernel, mode="valid")
    return float(np.max(mov))


class SpeakingHoldTracker:
    """Smooths LR-ASD detections across short pauses and speech endings (hangover/hold)."""

    def __init__(self, *, threshold: float = 0.0, hold_sec: float = 1.0, hysteresis: float = 0.3) -> None:
        self.threshold = threshold
        self.hold_sec = hold_sec
        self.hysteresis = hysteresis
        self._lock = threading.Lock()
        self._last_speaking_at: dict[str, float] = {}
        self._active_now: dict[str, bool] = {}
        self._last_score: dict[str, float] = {}

    def update(self, scores: dict[str, float], *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        with self._lock:
            for fid, score in scores.items():
                self._last_score[fid] = score
                was_active = self._active_now.get(fid, False)
                thresh = (self.threshold - self.hysteresis) if was_active else self.threshold
                if score > thresh:
                    self._last_speaking_at[fid] = ts
                    self._active_now[fid] = True
                else:
                    self._active_now[fid] = False

    def status(self, face_id: str, *, now: float | None = None) -> tuple[bool, bool, float, float | None]:
        """Return (is_speaking, is_active_now, hold_remaining_sec, last_score)."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            score = self._last_score.get(face_id)
            active_now = self._active_now.get(face_id, False)
            last_spk = self._last_speaking_at.get(face_id)
            if active_now:
                return True, True, self.hold_sec, score
            if last_spk is not None:
                rem = self.hold_sec - (ts - last_spk)
                if rem > 0.0:
                    return True, False, rem, score
            return False, False, 0.0, score

    def was_speaking_within(self, face_id: str, within_sec: float, *, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        with self._lock:
            last_spk = self._last_speaking_at.get(face_id)
            return last_spk is not None and (ts - last_spk) <= within_sec


class LrAsdEngine:
    """Thread-safe LR-ASD ONNX engine with synchronized audio/video ring buffers."""

    def __init__(
        self,
        *,
        models_dir: Path = MODELS_DIR,
        history_sec: float = 8.0,
        intra_op_threads: int = 2,
    ) -> None:
        audio_path, visual_path, backend_path = ensure_lrasd_models(models_dir=models_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]

        self._sess_audio = ort.InferenceSession(str(audio_path), sess_options=opts, providers=providers)
        self._sess_visual = ort.InferenceSession(str(visual_path), sess_options=opts, providers=providers)
        self._sess_backend = ort.InferenceSession(str(backend_path), sess_options=opts, providers=providers)

        self._history_sec = history_sec
        self._lock = threading.Lock()
        self._audio_chunks: deque[tuple[float, np.ndarray]] = deque()  # (start_ts, int16 samples)
        self._last_audio_end: float | None = None
        self._face_frames: dict[str, deque[tuple[float, np.ndarray]]] = {}

    def append_audio(self, pcm_int16: np.ndarray, end_ts: float | None = None) -> None:
        """Append a 16 kHz mono int16 PCM chunk ending at `end_ts` (time.monotonic())."""
        samples = np.asarray(pcm_int16, dtype=np.int16).reshape(-1)
        if samples.size == 0:
            return
        if end_ts is None:
            end_ts = time.monotonic()

        dur = samples.size / float(_SAMPLE_RATE)
        raw_start = end_ts - dur

        with self._lock:
            if self._last_audio_end is not None and abs(raw_start - self._last_audio_end) < 0.08:
                start_ts = self._last_audio_end
            else:
                start_ts = raw_start
            chunk_end = start_ts + dur
            self._audio_chunks.append((start_ts, samples.copy()))
            self._last_audio_end = chunk_end

            cutoff = chunk_end - self._history_sec
            while self._audio_chunks:
                c_start, c_samples = self._audio_chunks[0]
                if c_start + c_samples.size / float(_SAMPLE_RATE) < cutoff:
                    self._audio_chunks.popleft()
                else:
                    break

    def append_face_frame(
        self,
        face_id: str,
        mouth_crop_112: np.ndarray,
        timestamp: float | None = None,
    ) -> None:
        """Append a 112x112 grayscale mouth crop for `face_id` captured at `timestamp`."""
        if timestamp is None:
            timestamp = time.monotonic()
        crop = np.asarray(mouth_crop_112, dtype=np.uint8)
        if crop.shape != (112, 112):
            crop = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR).astype(np.uint8)

        with self._lock:
            buf = self._face_frames.get(face_id)
            if buf is None:
                buf = deque()
                self._face_frames[face_id] = buf
            buf.append((timestamp, crop))
            cutoff = timestamp - self._history_sec
            while buf and buf[0][0] < cutoff:
                buf.popleft()

            # Prune faces not seen within history_sec
            stale = [
                fid for fid, fbuf in self._face_frames.items()
                if not fbuf or fbuf[-1][0] < cutoff
            ]
            for fid in stale:
                del self._face_frames[fid]

    def score_raw(self, audio_mfcc: np.ndarray, video_frames: np.ndarray) -> np.ndarray:
        """Run 3-stage LR-ASD ONNX forward pass directly.

        Args:
            audio_mfcc: float32 (4*T, 13)
            video_frames: float32 (T, 112, 112), raw pixel range 0..255

        Returns:
            float32 (T,) speaking logits (>0 indicates speaking).
        """
        audio_in = np.asarray(audio_mfcc, dtype=np.float32)[None, ...]
        visual_in = np.asarray(video_frames, dtype=np.float32)[None, ...]
        audio_embed = self._sess_audio.run(None, {"audio_feature": audio_in})[0]
        visual_embed = self._sess_visual.run(None, {"visual_feature": visual_in})[0]
        scores = self._sess_backend.run(
            None, {"audio_embed": audio_embed, "visual_embed": visual_embed}
        )[0]
        return np.asarray(scores, dtype=np.float32).reshape(-1)

    def _slice_audio_locked(self, t_start: float, t_end: float) -> tuple[np.ndarray, float]:
        """Slice 16 kHz PCM for [t_start, t_end]; returns (pcm_int16, coverage_ratio)."""
        total_samples = max(1, int(round((t_end - t_start) * _SAMPLE_RATE)))
        out = np.zeros(total_samples, dtype=np.int16)
        covered = 0
        for c_start, c_samples in self._audio_chunks:
            c_len = c_samples.size
            c_end = c_start + c_len / float(_SAMPLE_RATE)
            if c_end <= t_start or c_start >= t_end:
                continue
            ov_start = max(t_start, c_start)
            ov_end = min(t_end, c_end)
            src_i0 = max(0, int(round((ov_start - c_start) * _SAMPLE_RATE)))
            dst_i0 = max(0, int(round((ov_start - t_start) * _SAMPLE_RATE)))
            n = min(
                int(round((ov_end - ov_start) * _SAMPLE_RATE)),
                c_len - src_i0,
                total_samples - dst_i0,
            )
            if n > 0:
                out[dst_i0 : dst_i0 + n] = c_samples[src_i0 : src_i0 + n]
                covered += n
        return out, min(1.0, covered / float(total_samples))

    def _align_video_locked(
        self,
        face_id: str,
        t_start: float,
        num_frames: int,
        *,
        max_frame_gap_sec: float = 0.20,
    ) -> np.ndarray | None:
        """Sample `num_frames` at 25 fps starting at `t_start` by nearest-neighbor timestamp."""
        buf = self._face_frames.get(face_id)
        if not buf or len(buf) < 3:
            return None

        timestamps = [ts for ts, _ in buf]
        frames_list = [img for _, img in buf]

        selected: list[np.ndarray] = []
        distinct_indices: set[int] = set()
        matched = 0

        for k in range(num_frames):
            target = t_start + k / float(_VIDEO_FPS)
            pos = bisect.bisect_left(timestamps, target)
            best_idx = -1
            best_diff = 1e9
            for cand in (pos - 1, pos):
                if 0 <= cand < len(timestamps):
                    diff = abs(timestamps[cand] - target)
                    if diff < best_diff:
                        best_diff = diff
                        best_idx = cand
            if best_idx < 0:
                return None
            if best_diff <= max_frame_gap_sec:
                matched += 1
            distinct_indices.add(best_idx)
            selected.append(frames_list[best_idx])

        if matched < int(math.ceil(num_frames * 0.75)) or len(distinct_indices) < 3:
            return None
        return np.stack(selected, axis=0).astype(np.float32)

    def evaluate_window(
        self,
        *,
        end_ts: float | None = None,
        window_sec: float = 0.8,
        face_ids: list[str] | None = None,
        min_audio_coverage: float = 0.7,
    ) -> AsdEvaluation:
        """Evaluate LR-ASD speaking score over `[end_ts - window_sec, end_ts]` for tracked faces.

        Runs `audio_frontend.onnx` once and shares the audio embedding across all faces.
        """
        t0 = time.perf_counter()
        num_frames = max(5, int(round(window_sec * _VIDEO_FPS)))
        actual_sec = num_frames / float(_VIDEO_FPS)

        with self._lock:
            if not self._audio_chunks:
                return AsdEvaluation({}, {}, {}, 0.0, 0.0, 0)
            if end_ts is None:
                end_ts = self._last_audio_end or time.monotonic()
            t_start = end_ts - actual_sec
            # Extra 25ms tail so MFCC yields >= 4 * num_frames cleanly without wrap-padding
            pcm, coverage = self._slice_audio_locked(t_start, end_ts + 0.025)
            if coverage < min_audio_coverage:
                return AsdEvaluation({}, {}, {}, 0.0, 0.0, 0)

            target_fids = list(face_ids) if face_ids is not None else list(self._face_frames.keys())
            aligned_videos: dict[str, np.ndarray] = {}
            for fid in target_fids:
                vid = self._align_video_locked(fid, t_start, num_frames)
                if vid is not None:
                    aligned_videos[fid] = vid

        audio_rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
        if not aligned_videos:
            return AsdEvaluation({}, {}, {}, (time.perf_counter() - t0) * 1000.0, audio_rms, 0)

        mfcc = compute_mfcc_16k(pcm, target_frames=num_frames * 4)
        audio_embed = self._sess_audio.run(None, {"audio_feature": mfcc[None, ...]})[0]

        scores: dict[str, float] = {}
        mean_scores: dict[str, float] = {}
        frame_scores: dict[str, list[float]] = {}
        for fid, vid in aligned_videos.items():
            visual_embed = self._sess_visual.run(None, {"visual_feature": vid[None, ...]})[0]
            raw = self._sess_backend.run(
                None, {"audio_embed": audio_embed, "visual_embed": visual_embed}
            )[0]
            arr = np.asarray(raw, dtype=np.float32).reshape(-1)
            frame_scores[fid] = [round(float(x), 3) for x in arr.tolist()]
            scores[fid] = round(_peak_moving_avg(arr, k=5), 3)
            mean_scores[fid] = round(float(np.mean(arr)), 3)

        infer_ms = (time.perf_counter() - t0) * 1000.0
        return AsdEvaluation(
            scores=scores,
            mean_scores=mean_scores,
            frame_scores=frame_scores,
            infer_ms=infer_ms,
            audio_rms=audio_rms,
            num_frames=num_frames,
        )

    def reset(self) -> None:
        with self._lock:
            self._audio_chunks.clear()
            self._last_audio_end = None
            self._face_frames.clear()
