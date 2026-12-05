"""Tests for LR-ASD pure-NumPy MFCC, mouth crop extraction, and ONNX alignment."""

from __future__ import annotations

import numpy as np

from ambient_talk.perception.asd import compute_mfcc_16k, extract_mouth_crop_112


def test_mfcc_matches_python_speech_features_reference() -> None:
    """Exact parity check against python_speech_features 0.6 (DeepTalk-ASD reference vector)."""
    idx = np.arange(1280, dtype=np.int64)
    samples = (((idx * 719) % 20011) - 10005).astype(np.float32) / 32768.0
    result = compute_mfcc_16k(samples, target_frames=8)

    expected_row0 = np.array(
        [
            21.709415,
            -26.432281,
            -16.588573,
            -15.808255,
            -16.078089,
            -19.367207,
            -13.579193,
            -4.104673,
            6.004080,
            15.807945,
            21.328661,
            12.845889,
            -12.624368,
        ],
        dtype=np.float32,
    )
    expected_row6 = np.array(
        [
            21.450592,
            -21.424530,
            -11.155614,
            -10.956262,
            -10.636580,
            -12.440152,
            -6.044776,
            2.001688,
            8.768882,
            13.962907,
            16.380264,
            9.013112,
            -11.588533,
        ],
        dtype=np.float32,
    )

    assert result.shape == (8, 13)
    assert np.allclose(result[0], expected_row0, atol=1e-4)
    assert np.allclose(result[6], expected_row6, atol=1e-4)
    # Row 7 is wrap-padded from row 0 (available = 7 frames for 1280 samples)
    assert np.allclose(result[7], result[0], atol=1e-6)


def test_mfcc_handles_silence_without_nan() -> None:
    silence = np.zeros(16000, dtype=np.int16)
    mfcc = compute_mfcc_16k(silence, target_frames=100)
    assert mfcc.shape == (100, 13)
    assert np.all(np.isfinite(mfcc))


def test_extract_mouth_crop_112_clamps_and_shapes() -> None:
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    crop = extract_mouth_crop_112(frame, (100, 80, 300, 320), mouth_center=(200.0, 295.0))
    assert crop is not None
    assert crop.shape == (112, 112)
    assert crop.dtype == np.uint8

    # Edge case: mouth near bottom corner of face bbox
    crop_edge = extract_mouth_crop_112(frame, (0, 0, 50, 50), mouth_center=(2.0, 49.0))
    assert crop_edge is not None
    assert crop_edge.shape == (112, 112)

    # Too-small bbox returns None
    assert extract_mouth_crop_112(frame, (10, 10, 14, 14)) is None


def test_lrasd_engine_evaluate_window_if_models_cached() -> None:
    from pathlib import Path

    from ambient_talk.perception.asd import LrAsdEngine

    lrasd_dir = Path("models/lrasd")
    if not (lrasd_dir / "audio_frontend.onnx").exists():
        return

    engine = LrAsdEngine(models_dir=Path("models"), intra_op_threads=2)
    t0 = 10.0
    rng = np.random.default_rng(42)
    for i in range(60):
        pcm = (rng.standard_normal(320) * 3000).astype(np.int16)
        engine.append_audio(pcm, end_ts=t0 + (i + 1) * 0.02)
    for i in range(30):
        crop = rng.integers(0, 255, size=(112, 112), dtype=np.uint8)
        engine.append_face_frame("face_owner", crop, timestamp=t0 + i * 0.04)

    ev = engine.evaluate_window(end_ts=t0 + 1.15, window_sec=0.6)
    assert "face_owner" in ev.scores
    assert "face_owner" in ev.mean_scores
    assert ev.num_frames == 15
    assert len(ev.frame_scores["face_owner"]) == 15
    assert np.isfinite(ev.scores["face_owner"])


def test_speaking_hold_tracker_onset_hysteresis_and_hold() -> None:
    from ambient_talk.perception.asd import SpeakingHoldTracker, _peak_moving_avg

    # 5-frame peak catches a short 200ms burst inside a 15-frame silent window
    frames = np.array([-2.0] * 10 + [1.5] * 5, dtype=np.float32)
    assert _peak_moving_avg(frames, k=5) > 1.0
    assert float(np.mean(frames)) < 0.0

    tracker = SpeakingHoldTracker(threshold=0.0, hold_sec=1.0, hysteresis=0.3)
    tracker.update({"face_owner": -1.2}, now=10.0)
    assert tracker.status("face_owner", now=10.0)[:2] == (False, False)

    # Trigger speaking
    tracker.update({"face_owner": 0.8}, now=11.0)
    assert tracker.status("face_owner", now=11.0)[:2] == (True, True)

    # Hysteresis keeps active at -0.2 (> 0.0 - 0.3)
    tracker.update({"face_owner": -0.2}, now=11.2)
    assert tracker.status("face_owner", now=11.2)[:2] == (True, True)

    # Drops below hysteresis -> enters hold for 1.0s
    tracker.update({"face_owner": -1.5}, now=11.5)
    is_spk, is_now, rem, _ = tracker.status("face_owner", now=11.9)
    assert is_spk is True and is_now is False and rem > 0.2

    # Expires after hold_sec
    assert tracker.status("face_owner", now=12.5)[:2] == (False, False)
    assert tracker.was_speaking_within("face_owner", 2.0, now=12.5) is True
