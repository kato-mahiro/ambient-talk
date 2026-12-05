import numpy as np

from ambient_talk.audio.tts_player import normalize_pcm
from ambient_talk.config import Settings


def _sine(amp, n=24000):
    return (amp * np.sin(np.linspace(0, 200, n))).astype(np.float32)


def _rms(x):
    return float(np.sqrt(np.mean(x**2)))


def test_quiet_boosted_within_limit():
    x = _sine(0.05)
    y = normalize_pcm(x)
    assert abs(_rms(y) / _rms(x) - 2.0) < 1e-3


def test_loud_attenuated_min_half():
    x = _sine(0.9)
    y = normalize_pcm(x)
    assert _rms(y) / _rms(x) >= 0.5 - 1e-3
    assert np.max(np.abs(y)) <= 0.98 + 1e-4


def test_peak_prevents_clipping():
    x = _sine(0.05)
    x[100] = 0.8
    y = normalize_pcm(x)
    assert np.max(np.abs(y)) <= 0.98 + 1e-4


def test_silence_and_short_untouched():
    s = _sine(0.0001)
    assert normalize_pcm(s) is s
    short = _sine(0.05, 500)
    assert normalize_pcm(short) is short


def test_setting_default_on():
    assert Settings().tts_normalize_enabled is True
