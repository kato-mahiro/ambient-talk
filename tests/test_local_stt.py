"""Unit tests for the shadow local STT worker (no sherpa/ONNX models required)."""

from types import SimpleNamespace

import numpy as np
import pytest

from ambient_talk.stt.local_shadow import TARGET_SAMPLE_RATE, LocalSttShadow
from ambient_talk.config import Settings


def _make(tmp_path, **kwargs):
    return LocalSttShadow(model_dir=tmp_path / "sense-voice", **kwargs)


def _pcm(values):
    return np.asarray(values, dtype=np.int16).tobytes()


class _FakeVad:
    def __init__(self, segments):
        self._segments = list(segments)

    def accept_waveform(self, frame):
        self.frame = np.asarray(frame)

    def empty(self):
        return not self._segments

    @property
    def front(self):
        return self._segments[0]

    def pop(self):
        return self._segments.pop(0)


class _FakeStream:
    def __init__(self, text):
        self.result = SimpleNamespace(text=text)

    def accept_waveform(self, rate, samples):
        self.rate = rate
        self.samples = samples


class _FakeRecognizer:
    def __init__(self, text):
        self.text = text
        self.streams = 0

    def create_stream(self):
        self.streams += 1
        return _FakeStream(self.text)

    def decode_stream(self, stream):
        pass


def _segment(seconds: float) -> SimpleNamespace:
    return SimpleNamespace(
        samples=np.zeros(int(TARGET_SAMPLE_RATE * seconds), dtype=np.float32)
    )


# -- feed_pcm ---------------------------------------------------------------


def test_feed_pcm_converts_to_float_and_queues(tmp_path):
    stt = _make(tmp_path)
    stt.feed_pcm(_pcm([0, 16384, -32768]))
    assert stt._queue.qsize() == 1
    samples = stt._queue.get_nowait()
    assert samples.dtype == np.float32
    assert samples[1] == pytest.approx(0.5, abs=1e-4)
    assert samples[2] == pytest.approx(-1.0, abs=1e-4)


def test_feed_pcm_ignores_empty_and_bad_bytes(tmp_path):
    stt = _make(tmp_path)
    stt.feed_pcm(b"")
    stt.feed_pcm(b"\x00")  # odd length is not int16-aligned
    assert stt._queue.qsize() == 0


def test_queue_overflow_drops_oldest(tmp_path):
    stt = _make(tmp_path, max_queue=2)
    for value in (1, 2, 3):
        stt.feed_pcm(_pcm([value]))
    assert stt._queue.qsize() == 2
    first = stt._queue.get_nowait()
    second = stt._queue.get_nowait()
    assert first[0] == pytest.approx(2 / 32768)
    assert second[0] == pytest.approx(3 / 32768)


def test_feed_pcm_is_noop_after_stop(tmp_path):
    stt = _make(tmp_path)
    stt._stop_event.set()
    stt.feed_pcm(_pcm([1]))
    assert stt._queue.qsize() == 0


# -- VAD / recognition ------------------------------------------------------


def test_feed_dispatches_vad_segments(tmp_path):
    stt = _make(tmp_path)
    stt._vad = _FakeVad([_segment(1.0)])
    seen = []
    stt._handle_segment = seen.append

    stt._feed(np.zeros(1280, dtype=np.float32))

    assert len(seen) == 1
    assert seen[0].dtype == np.float32
    assert seen[0].size == TARGET_SAMPLE_RATE


def test_short_and_long_segments_are_skipped(tmp_path):
    stt = _make(tmp_path, min_segment_sec=0.3, max_segment_sec=2.0)
    recognizer = _FakeRecognizer("こんにちは")
    stt._recognizer = recognizer

    stt._handle_segment(np.zeros(int(TARGET_SAMPLE_RATE * 0.1), dtype=np.float32))
    stt._handle_segment(np.zeros(int(TARGET_SAMPLE_RATE * 3), dtype=np.float32))

    assert recognizer.streams == 0


def test_long_segment_is_recognized_and_logged(tmp_path):
    logs = []
    stt = _make(tmp_path, log_fn=logs.append)
    stt._recognizer = _FakeRecognizer("こんにちは")

    stt._handle_segment(np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32))

    assert any("[LOCAL STT]" in line and "こんにちは" in line for line in logs)


def test_vad_error_counts_as_failure_without_raising(tmp_path):
    stt = _make(tmp_path, max_consecutive_failures=1)

    class _BrokenVad:
        def accept_waveform(self, frame):
            raise RuntimeError("vad boom")

    stt._vad = _BrokenVad()
    stt._feed(np.zeros(1280, dtype=np.float32))  # must not propagate
    assert stt._failed is True


# -- failure handling -------------------------------------------------------


def test_recognition_failure_auto_stops_after_limit(tmp_path):
    logs = []
    stt = _make(tmp_path, log_fn=logs.append, max_consecutive_failures=3)

    for _ in range(3):
        stt._record_failure("boom")

    assert stt._failed is True
    assert stt._stop_event.is_set()
    assert any("自動停止" in line for line in logs)


def test_success_resets_failure_counter(tmp_path):
    stt = _make(tmp_path, max_consecutive_failures=3)
    stt._record_failure("a")
    stt._record_failure("b")
    stt._recognizer = _FakeRecognizer("ok")

    stt._handle_segment(np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32))

    assert stt._consecutive_failures == 0
    stt._record_failure("c")
    assert stt._consecutive_failures == 1
    assert stt._failed is False


def test_start_refuses_when_failed(tmp_path):
    stt = _make(tmp_path)
    stt._failed = True
    assert stt.start() is False
    assert stt.running is False


# -- config -----------------------------------------------------------------


def test_settings_stt_defaults_and_overrides():
    defaults = Settings(_env_file=None)
    assert defaults.stt_soniox_enabled is True
    assert defaults.stt_local_enabled is True
    assert defaults.stt_local_as_primary is False
    assert defaults.local_stt_model_dir == ""
    assert defaults.local_stt_max_queue == 50

    off = Settings(_env_file=None, stt_soniox_enabled=False, stt_local_enabled=False)
    assert off.stt_soniox_enabled is False
    assert off.stt_local_enabled is False
