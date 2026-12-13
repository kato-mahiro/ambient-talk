"""Audio, STT, and TTS diagnostic commands (`stt-test`, `tts-test`)."""

from __future__ import annotations

import asyncio
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from ..config import Settings
from ..reading import to_hiragana_reading
from ..stt.soniox import SpeakerSegment, list_input_devices, stream_mic_to_soniox
from ..tts.gateway import GATEWAY_VOICE_PRESETS, GatewayTtsClient
from ..tts.kokoro import KokoroTtsClient
from ..tts.supertonic import SupertonicTtsClient


async def _run_stt_test(settings: Settings, *, device: int | None, list_devices: bool) -> None:
    if list_devices:
        print("Available audio input devices:")
        for idx, name, rate in list_input_devices():
            print(f"  [{idx}] {name} ({int(rate)} Hz)")
        return

    if not settings.soniox_api_key:
        print("Error: SONIOX_API_KEY is not set in .env", file=sys.stderr)
        sys.exit(1)

    print(f"=== Soniox Live STT + Speaker Diarization + Kana Test (model={settings.soniox_model}) ===")
    print("マイクに向かって話してください。話者ラベル([S1]/[S2]...)ごとに [RAW] と [KANA] を表示します。")
    print("終了するには Ctrl+C を押してください。\n")

    def _fmt_segs(segs: list[SpeakerSegment]) -> str:
        return " ".join(f"[S{s.speaker or '?'}] {s.text}" for s in segs)

    def _on_partial(final_segs: list[SpeakerSegment], prov_segs: list[SpeakerSegment]) -> None:
        cols = shutil.get_terminal_size((100, 24)).columns
        combined = " ".join(p for p in (_fmt_segs(final_segs), _fmt_segs(prov_segs)) if p)
        line = f"\r[LIVE] {combined}"
        if len(line) > cols - 2:
            line = line[: cols - 5] + "..."
        sys.stdout.write(f"\r\x1b[2K{line}")
        sys.stdout.flush()

    def _on_endpoint(final_segs: list[SpeakerSegment]) -> None:
        sys.stdout.write("\r\x1b[2K")
        for seg in final_segs:
            spk = f"S{seg.speaker}" if seg.speaker else "S?"
            kana = to_hiragana_reading(seg.text)
            print(f"[{spk} RAW ] {seg.text}")
            print(f"[{spk} KANA] {kana}")
        print("-" * 60)
        sys.stdout.flush()

    try:
        await stream_mic_to_soniox(
            settings.soniox_api_key,
            ws_url=settings.soniox_ws_url,
            model=settings.soniox_model,
            device=device,
            on_partial=_on_partial,
            on_endpoint=_on_endpoint,
        )
    except KeyboardInterrupt:
        print("\n終了しました。")


async def _run_tts_test(
    settings: Settings,
    *,
    text: str,
    backend: str | None,
    voice: str | None,
    speed: float | None,
    steps: int | None,
    play: bool,
    compare_voices: bool = False,
) -> None:
    import sounddevice as sd

    be = (backend or settings.tts_backend).lower()
    if compare_voices and be == "gateway":
        print("=== ElevenLabs Flash v2.5 日本語ボイス聴き比べ ===")
        for name, (vid, desc) in GATEWAY_VOICE_PRESETS.items():
            client = GatewayTtsClient(
                settings.ai_gateway_api_key,
                endpoint=settings.gateway_tts_url,
                model=settings.gateway_tts_model,
                voice=vid,
                output_format=settings.gateway_tts_format,
            )
            try:
                t0 = time.perf_counter()
                samples, sr = await client.synthesize_pcm(text)
                ms = (time.perf_counter() - t0) * 1000
                dur = samples.size / float(sr) if sr else 0.0
                print(f"[{name:8s}] ({desc})  synth={ms:.0f}ms  audio={dur:.2f}s", flush=True)
                if play and samples.size > 0:
                    sd.play(samples, samplerate=sr)
                    sd.wait()
                    await asyncio.sleep(0.35)
            finally:
                await client.close()
        return

    if be == "gateway":
        v = voice or settings.gateway_tts_voice
        client: Any = GatewayTtsClient(
            settings.ai_gateway_api_key,
            endpoint=settings.gateway_tts_url,
            model=settings.gateway_tts_model,
            voice=v,
            output_format=settings.gateway_tts_format,
        )
    elif be == "kokoro":
        v = voice or settings.kokoro_voice
        spd = speed if speed is not None else settings.kokoro_speed_scale
        client = KokoroTtsClient(models_dir=Path(settings.models_dir), voice=v, speed_scale=spd)
    else:
        v = voice or settings.supertonic_voice
        spd = speed if speed is not None else settings.supertonic_speed_scale
        st = steps if steps is not None else settings.supertonic_steps
        client = SupertonicTtsClient(
            models_dir=Path(settings.models_dir),
            voice=v,
            speed_scale=spd,
            total_steps=st,
        )

    try:
        t_load = time.perf_counter()
        ver = await client.version()
        print(f"[OK] Loaded {ver} in {(time.perf_counter() - t_load) * 1000:.0f}ms")

        # Warmup short phrase
        await client.synthesize_pcm("テスト。")

        t0 = time.perf_counter()
        samples, sr = await client.synthesize_pcm(text)
        synth_ms = (time.perf_counter() - t0) * 1000
        dur_sec = samples.size / float(sr) if sr else 0.0
        rtf = (synth_ms / 1000.0) / dur_sec if dur_sec > 0 else 0.0
        print(f"[TTS] synth={synth_ms:.0f}ms  audio={dur_sec:.2f}s  RTF={rtf:.2f}x  text={text}")
        if play and samples.size > 0:
            sd.play(samples, samplerate=sr)
            sd.wait()
    finally:
        await client.close()
