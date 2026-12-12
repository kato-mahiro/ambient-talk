"""Tests for macOS CoreAudio VoiceProcessingIO AEC bridge, Linux non-interference, and delayed EchoGuard (#14)."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from ambient_talk.config import Settings
from ambient_talk.runtime.orchestrator import AmbientOrchestrator
from ambient_talk.stt.macos_aec import (
    MacosAecUnavailableError,
    detect_platform_aec_summary,
    ensure_vpio_dylib,
    float32_to_pcm16_bytes,
    resample_float32_mono,
)
from ambient_talk.tts.echo_guard import EchoGuard
from ambient_talk.tts.player import TtsPlayer


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_detect_platform_aec_summary_respects_os(monkeypatch: pytest.MonkeyPatch) -> None:
    # macOS default -> VoiceProcessingIO
    key, desc = detect_platform_aec_summary(platform="darwin", macos_aec_enabled=True, mic_device=None)
    assert key == "macos:vpio"
    assert "VoiceProcessingIO" in desc

    # macOS explicitly disabled or explicit mic device -> disabled
    assert detect_platform_aec_summary(platform="darwin", macos_aec_enabled=False)[0] == "disabled"
    assert detect_platform_aec_summary(platform="darwin", macos_aec_enabled=True, mic_device=1)[0] == "disabled"

    # Linux with PipeWire AEC -> linux:pipewire (macOS AEC never interferes)
    monkeypatch.setenv("PULSE_SOURCE", "ambient_aec_source")
    key_l, desc_l = detect_platform_aec_summary(platform="linux", macos_aec_enabled=True)
    assert key_l == "linux:pipewire"
    assert "PipeWire" in desc_l

    monkeypatch.delenv("PULSE_SOURCE", raising=False)
    monkeypatch.setattr("os.path.exists", lambda _p: False)
    assert detect_platform_aec_summary(platform="linux")[0] == "none"


def test_resample_and_pcm16_helpers() -> None:
    # 48 kHz -> 16 kHz exact 3:1 decimation
    sig_48k = np.full(3840, 0.5, dtype=np.float32)
    down = resample_float32_mono(sig_48k, 48000, 16000)
    assert down.shape == (1280,)
    assert np.allclose(down, 0.5, atol=1e-5)

    # 24 kHz -> 48 kHz upsample
    sig_24k = np.linspace(-0.5, 0.5, 240, dtype=np.float32)
    up = resample_float32_mono(sig_24k, 24000, 48000)
    assert up.shape == (480,)

    # Clipping and int16 byte length
    pcm = float32_to_pcm16_bytes(np.array([-2.0, 0.0, 2.0], dtype=np.float32))
    assert len(pcm) == 6
    vals = np.frombuffer(pcm, dtype="<i2")
    assert vals.tolist() == [-32767, 0, 32767]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS CoreAudio build test")
def test_ensure_vpio_dylib_compiles_and_caches(tmp_path: Path) -> None:
    dylib1 = ensure_vpio_dylib(cache_dir=tmp_path)
    assert dylib1.is_file()
    mtime1 = dylib1.stat().st_mtime_ns
    # Second call reuses cache without rebuilding
    dylib2 = ensure_vpio_dylib(cache_dir=tmp_path)
    assert dylib2 == dylib1
    assert dylib2.stat().st_mtime_ns == mtime1


def test_tts_player_uses_external_audio_output_and_clears_on_stop() -> None:
    class _FakeOutput:
        def __init__(self) -> None:
            self.is_running = True
            self.played: list[tuple[int, int]] = []
            self.cleared = 0

        def play_blocking(self, samples, samplerate, *, gain_fn, stop_event, on_progress=None):
            assert gain_fn() == 1.0
            assert not stop_event.is_set()
            self.played.append((len(samples), samplerate))
            if on_progress:
                on_progress(1.0)

        def clear_speaker(self) -> None:
            self.cleared += 1

    fake_out = _FakeOutput()
    player = TtsPlayer(client=None, audio_output=fake_out)
    player._play_pcm_blocking(np.zeros(2400, dtype=np.float32), 24000)
    assert fake_out.played == [(2400, 24000)]

    player.stop()
    assert fake_out.cleared == 1


def test_echo_guard_catches_delayed_echo_after_endpoint_hold() -> None:
    guard = EchoGuard(memory_sec=15.0, tail_guard_sec=1.8)
    t0 = 100.0
    guard.record_ai_speech("調べものや作業は裏で進めるね。", now=t0)

    # 4.5s after TTS ended (outside 1.8s tail_guard_sec due to STT endpoint hold),
    # nobody visible is moving their mouth -> caught as delayed_text_match
    res = guard.check(
        raw_text="調べものや作業は裏で進めるね。",
        speaker_label="S1",
        ai_speaking=False,
        last_tts_ended_at=t0,
        faces=[{"face_id": "face_001", "mouth_moving": False}],
        now=t0 + 4.5,
    )
    assert res.is_echo is True
    assert res.reason.startswith("delayed_text_match")

    # If a human is visibly moving their mouth, do NOT falsely drop after tail_guard_sec
    res_human = guard.check(
        raw_text="調べものや作業は裏で進めるね。",
        speaker_label="S1",
        ai_speaking=False,
        last_tts_ended_at=t0,
        faces=[{"face_id": "face_owner", "mouth_moving": True}],
        now=t0 + 4.5,
    )
    assert res_human.is_echo is False

    # Unrelated human speech outside window still passes
    res_other = guard.check(
        raw_text="今日の天気を教えて",
        speaker_label="S1",
        ai_speaking=False,
        last_tts_ended_at=t0,
        faces=[{"face_id": "face_001", "mouth_moving": False}],
        now=t0 + 4.5,
    )
    assert res_other.is_echo is False


def test_orchestrator_init_platform_aec_linux_and_macos_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    proj = tmp_path / "proj"
    proj.mkdir()

    # 1) Linux: logs PipeWire AEC and never instantiates MacosAecDuplex
    logs_linux: list[str] = []
    monkeypatch.setattr(
        "ambient_talk.runtime.orchestrator.detect_platform_aec_summary",
        lambda **_kw: ("linux:pipewire", "Linux PipeWire WebRTC AEC (ambient_aec_source)"),
    )
    orch_l = AmbientOrchestrator(
        _settings(),
        use_camera=False,
        use_mic=True,
        workspace_dir=ws,
        work_dir=proj,
        on_log=logs_linux.append,
    )
    orch_l._init_platform_aec()
    assert orch_l.aec_backend == "linux:pipewire"
    assert orch_l.macos_aec is None
    assert any("[OK ] AEC: Linux PipeWire" in m for m in logs_linux)

    # 2) macOS failure -> clean fallback with clear warning log
    logs_mac: list[str] = []
    monkeypatch.setattr("ambient_talk.runtime.orchestrator.sys.platform", "darwin")
    monkeypatch.setattr(
        "ambient_talk.runtime.orchestrator.detect_platform_aec_summary",
        lambda **_kw: ("macos:vpio", "macOS CoreAudio VoiceProcessingIO"),
    )

    class _FailDuplex:
        def __init__(self, **_kw) -> None:
            pass

        def start(self) -> None:
            raise MacosAecUnavailableError("mock failure")

    monkeypatch.setattr("ambient_talk.runtime.orchestrator.MacosAecDuplex", _FailDuplex)
    orch_m = AmbientOrchestrator(
        _settings(),
        use_camera=False,
        use_mic=True,
        workspace_dir=ws,
        work_dir=proj,
        on_log=logs_mac.append,
    )
    orch_m._init_platform_aec()
    assert orch_m.aec_backend == "fallback"
    assert orch_m.macos_aec is None
    assert any("[WARN] AEC: macOS VoiceProcessingIO 起動失敗" in m for m in logs_mac)
    assert threading.active_count() >= 1
    assert time.monotonic() > 0
