"""Soniox Real-time WebSocket STT client, connectivity probe, and live mic streamer.

Supports real-time speaker diarization (`enable_speaker_diarization: True`), emitting
speaker-tagged segments alongside endpoint detection (`<end>`).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import sounddevice as sd
import websockets

TARGET_SAMPLE_RATE = 16000
AEC_SOURCE_DESCRIPTION = "Ambient Echo-Cancelled Mic"


def resolve_input_device(device: int | None) -> int | None:
    """Pick the PipeWire AEC mic when no device is given.

    PortAudio's default device is the ALSA ``default`` PCM (pipewire-alsa plugin),
    which ignores PULSE_SOURCE and records from the system default source (raw mic).
    When PULSE_SOURCE=ambient_aec_source is requested, select the AEC node explicitly
    by its description (exposed via the JACK host API).
    """
    if device is not None or os.environ.get("PULSE_SOURCE") != "ambient_aec_source":
        return device
    try:
        for idx, info in enumerate(sd.query_devices()):
            if info["max_input_channels"] > 0 and AEC_SOURCE_DESCRIPTION in str(info["name"]):
                return idx
    except Exception:
        pass
    print(f"[audio] '{AEC_SOURCE_DESCRIPTION}' not found; using default input", file=sys.stderr, flush=True)
    return None


@dataclass
class SpeakerSegment:
    speaker: str | None
    text: str


def list_input_devices() -> list[tuple[int, str, float]]:
    """Return available audio input devices as (index, name, default_samplerate)."""
    devices: list[tuple[int, str, float]] = []
    for idx, info in enumerate(sd.query_devices()):
        if info["max_input_channels"] > 0:
            devices.append((idx, str(info["name"]), float(info["default_samplerate"])))
    return devices


def _resample_to_16k_int16(chunk: np.ndarray, src_rate: int) -> bytes:
    mono = chunk[:, 0] if chunk.ndim > 1 else chunk
    if src_rate != TARGET_SAMPLE_RATE and len(mono) > 0:
        target_len = max(1, int(round(len(mono) * TARGET_SAMPLE_RATE / src_rate)))
        x_old = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        mono = np.interp(x_new, x_old, mono.astype(np.float32))
    clipped = np.clip(mono, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def group_tokens_by_speaker(tokens: list[tuple[str | None, str]]) -> list[SpeakerSegment]:
    """Merge consecutive (speaker, text) token pairs belonging to the same speaker."""
    segments: list[SpeakerSegment] = []
    for spk, txt in tokens:
        if not txt:
            continue
        if segments and segments[-1].speaker == spk:
            segments[-1].text += txt
        else:
            segments.append(SpeakerSegment(speaker=spk, text=txt))
    return [SpeakerSegment(speaker=s.speaker, text=s.text.strip()) for s in segments if s.text.strip()]


async def probe_soniox(
    api_key: str,
    ws_url: str = "wss://stt-rt.soniox.com/transcribe-websocket",
    model: str = "stt-rt-v4",
) -> dict[str, Any]:
    """Connect to Soniox WebSocket, send initial config + short silence, and verify handshake."""
    if not api_key:
        raise ValueError("SONIOX_API_KEY is not configured")

    config: dict[str, Any] = {
        "api_key": api_key,
        "model": model,
        "audio_format": "pcm_s16le",
        "sample_rate": TARGET_SAMPLE_RATE,
        "num_channels": 1,
        "language_hints": ["ja", "en"],
        "enable_endpoint_detection": True,
        "enable_speaker_diarization": True,
    }

    async with websockets.connect(
        ws_url,
        additional_headers={"Authorization": f"Bearer {api_key}"},
        open_timeout=20.0,
    ) as ws:
        await ws.send(json.dumps(config))
        await ws.send(bytes(TARGET_SAMPLE_RATE * 2 // 5))
        await ws.send("")

        messages: list[dict[str, Any]] = []
        try:
            async with asyncio.timeout(5.0):
                async for raw in ws:
                    if isinstance(raw, str):
                        msg = json.loads(raw)
                        messages.append(msg)
                        if msg.get("error_code") or msg.get("finished"):
                            break
        except TimeoutError:
            pass

        return {"connected": True, "model": model, "messages": messages}


async def stream_mic_to_soniox(
    api_key: str,
    *,
    ws_url: str = "wss://stt-rt.soniox.com/transcribe-websocket",
    model: str = "stt-rt-v4",
    device: int | None = None,
    enable_diarization: bool = True,
    on_partial: Callable[[list[SpeakerSegment], list[SpeakerSegment]], None] | None = None,
    on_endpoint: Callable[[list[SpeakerSegment]], None] | None = None,
    on_audio_pcm: Callable[[bytes, float], None] | None = None,
    aec_duplex: Any | None = None,
) -> None:
    """Stream live microphone audio to Soniox with optional real-time speaker diarization."""
    if not api_key:
        raise ValueError("SONIOX_API_KEY is not configured")

    loop = asyncio.get_running_loop()
    audio_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=100)
    use_aec_duplex = aec_duplex is not None and getattr(aec_duplex, "is_running", False)
    if not use_aec_duplex:
        device = resolve_input_device(device)

        try:
            sd.check_input_settings(device=device, channels=1, samplerate=TARGET_SAMPLE_RATE, dtype="float32")
            capture_rate = TARGET_SAMPLE_RATE
        except Exception:
            dev_info = sd.query_devices(device, kind="input")
            capture_rate = int(dev_info["default_samplerate"])

        blocksize = max(160, int(capture_rate * 0.08))
    else:
        capture_rate = TARGET_SAMPLE_RATE
        blocksize = 1280

    def _audio_callback(indata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
        if status:
            print(f"\n[audio] {status}", file=sys.stderr, flush=True)
        pcm = _resample_to_16k_int16(indata, capture_rate)
        if on_audio_pcm is not None:
            on_audio_pcm(pcm, time.monotonic())

        def _enqueue() -> None:
            if audio_queue.full():
                try:
                    audio_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            audio_queue.put_nowait(pcm)

        loop.call_soon_threadsafe(_enqueue)

    config: dict[str, Any] = {
        "api_key": api_key,
        "model": model,
        "audio_format": "pcm_s16le",
        "sample_rate": TARGET_SAMPLE_RATE,
        "num_channels": 1,
        "language_hints": ["ja", "en"],
        "enable_endpoint_detection": True,
        "enable_speaker_diarization": enable_diarization,
    }

    async with websockets.connect(
        ws_url,
        additional_headers={"Authorization": f"Bearer {api_key}"},
        open_timeout=20.0,
    ) as ws:
        await ws.send(json.dumps(config))

        async def _sender() -> None:
            while True:
                pcm = await audio_queue.get()
                await ws.send(pcm)

        async def _receiver() -> None:
            final_tokens: list[tuple[str | None, str]] = []
            async for raw in ws:
                if not isinstance(raw, str):
                    continue
                msg = json.loads(raw)
                if msg.get("error_code"):
                    raise RuntimeError(f"Soniox error {msg['error_code']}: {msg.get('error_message')}")

                provisional_tokens: list[tuple[str | None, str]] = []
                hit_endpoint = False

                for tok in msg.get("tokens", []):
                    text = tok.get("text", "")
                    if text == "<end>":
                        hit_endpoint = True
                        continue
                    raw_spk = tok.get("speaker")
                    spk = str(raw_spk) if raw_spk is not None else None
                    if tok.get("is_final"):
                        final_tokens.append((spk, text))
                    else:
                        provisional_tokens.append((spk, text))

                final_segs = group_tokens_by_speaker(final_tokens)
                prov_segs = group_tokens_by_speaker(provisional_tokens)

                if on_partial and (final_segs or prov_segs):
                    on_partial(final_segs, prov_segs)

                if hit_endpoint:
                    if final_segs and on_endpoint:
                        on_endpoint(final_segs)
                    final_tokens.clear()

        if use_aec_duplex:
            if hasattr(aec_duplex, "clear_mic"):
                aec_duplex.clear_mic()

            async def _duplex_sender() -> None:
                while getattr(aec_duplex, "is_running", False) and getattr(aec_duplex, "connected", True):
                    pcm = aec_duplex.read_mic_16k_pcm(80)
                    if not pcm:
                        await asyncio.sleep(0.015)
                        continue
                    if on_audio_pcm is not None:
                        on_audio_pcm(pcm, time.monotonic())
                    await ws.send(pcm)
                    await asyncio.sleep(0.01)

            sender_task = asyncio.create_task(_duplex_sender())
            receiver_task = asyncio.create_task(_receiver())
            try:
                done, pending = await asyncio.wait(
                    {sender_task, receiver_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                for task in done:
                    if exc := task.exception():
                        raise exc
            finally:
                sender_task.cancel()
                receiver_task.cancel()
                try:
                    await ws.send("")
                except Exception:
                    pass
            return

        with sd.InputStream(
            device=device,
            channels=1,
            samplerate=capture_rate,
            blocksize=blocksize,
            dtype="float32",
            callback=_audio_callback,
        ):
            sender_task = asyncio.create_task(_sender())
            receiver_task = asyncio.create_task(_receiver())
            try:
                done, pending = await asyncio.wait(
                    {sender_task, receiver_task},
                    return_when=asyncio.FIRST_EXCEPTION,
                )
                for task in pending:
                    task.cancel()
                for task in done:
                    if exc := task.exception():
                        raise exc
            finally:
                sender_task.cancel()
                receiver_task.cancel()
                try:
                    await ws.send("")
                except Exception:
                    pass
