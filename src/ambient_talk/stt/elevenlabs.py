"""ElevenLabs Scribe v2 Real-time WebSocket STT client and live mic streamer."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlencode

import numpy as np
import sounddevice as sd
import websockets

from .soniox import (
    TARGET_SAMPLE_RATE,
    SpeakerSegment,
    _resample_to_16k_int16,
    resolve_input_device,
)


async def stream_mic_to_elevenlabs(
    api_key: str,
    *,
    ws_url: str = "wss://api.elevenlabs.io/v1/speech-to-text/realtime",
    model: str = "scribe_v2_realtime",
    device: int | None = None,
    on_partial: Callable[[list[SpeakerSegment], list[SpeakerSegment]], None] | None = None,
    on_endpoint: Callable[[list[SpeakerSegment]], None] | None = None,
    on_audio_pcm: Callable[[bytes, float], None] | None = None,
    aec_duplex: Any | None = None,
) -> None:
    """Stream live microphone audio to ElevenLabs Scribe v2 Realtime WebSocket."""
    if not api_key:
        raise ValueError("ELEVENLABS_API_KEY is not configured")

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

    query = urlencode(
        {
            "model_id": model,
            "audio_format": "pcm_16000",
            "commit_strategy": "vad",
        }
    )
    full_url = f"{ws_url}?{query}"

    async with websockets.connect(
        full_url,
        additional_headers={"xi-api-key": api_key},
        open_timeout=20.0,
    ) as ws:
        session_ready = asyncio.Event()

        async def _sender() -> None:
            await session_ready.wait()
            while True:
                pcm = await audio_queue.get()
                payload = {
                    "message_type": "input_audio_chunk",
                    "audio_base_64": base64.b64encode(pcm).decode("ascii"),
                    "commit": False,
                    "sample_rate": TARGET_SAMPLE_RATE,
                }
                await ws.send(json.dumps(payload))

        async def _receiver() -> None:
            async for raw in ws:
                if not isinstance(raw, str):
                    continue
                msg = json.loads(raw)
                mtype = msg.get("message_type")
                if mtype == "session_started":
                    session_ready.set()
                    continue
                if mtype in ("error", "auth_error", "quota_exceeded", "input_error"):
                    raise RuntimeError(f"ElevenLabs STT error ({mtype}): {msg.get('error') or msg}")
                text = (msg.get("text") or "").strip()
                if not text:
                    continue
                if mtype == "partial_transcript":
                    if on_partial:
                        on_partial([], [SpeakerSegment(speaker=None, text=text)])
                elif mtype in ("committed_transcript", "committed_transcript_with_timestamps"):
                    if on_endpoint:
                        on_endpoint([SpeakerSegment(speaker=None, text=text)])

        if use_aec_duplex:
            if hasattr(aec_duplex, "clear_mic"):
                aec_duplex.clear_mic()

            async def _duplex_sender() -> None:
                await session_ready.wait()
                while getattr(aec_duplex, "is_running", False) and getattr(aec_duplex, "connected", True):
                    pcm = aec_duplex.read_mic_16k_pcm(80)
                    if not pcm:
                        await asyncio.sleep(0.015)
                        continue
                    if on_audio_pcm is not None:
                        on_audio_pcm(pcm, time.monotonic())
                    payload = {
                        "message_type": "input_audio_chunk",
                        "audio_base_64": base64.b64encode(pcm).decode("ascii"),
                        "commit": False,
                        "sample_rate": TARGET_SAMPLE_RATE,
                    }
                    await ws.send(json.dumps(payload))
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
