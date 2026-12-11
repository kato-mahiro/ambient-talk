"""Audio, STT, Jev, and TTS diagnostic commands (`stt-test`, `jev-test`, `tts-test`)."""

from __future__ import annotations

import asyncio
import shutil
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2

from ..agents.decision import decide_action
from ..agents.jev import JevClient
from ..config import Settings
from ..perception.camera_worker import CameraWorker
from ..reading import to_hiragana_reading
from ..stt.soniox import SpeakerSegment, list_input_devices, stream_mic_to_soniox
from ..tts.gateway import GATEWAY_VOICE_PRESETS, GatewayTtsClient
from ..tts.kokoro import KokoroTtsClient
from ..tts.supertonic import SupertonicTtsClient
from .diag_camera import _draw_face_overlay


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


def _format_faces_line(faces: list[dict[str, Any]]) -> str:
    if not faces:
        return "(none)"
    parts = []
    for f in faces:
        tag = f["face_id"]
        if f.get("display_name"):
            tag += f"({f['display_name']})"
        elif f.get("is_owner_face"):
            tag += "(OWNER)"
        gaze = "👀CAM" if f.get("looking_at_cam") else "🙈---"
        mouth = "🗣️TALK" if f.get("mouth_moving") else "🤐----"
        sc = f.get("asd_score")
        sc_str = f" asd={sc:+.2f}" if sc is not None else ""
        parts.append(f"{tag}[{gaze} {mouth}{sc_str} {f.get('distance', '?')}]")
    return ", ".join(parts)


def _score_bar(label: str, score: float, threshold: float) -> str:
    filled = max(0, min(10, int(round(score * 10))))
    bar = "█" * filled + "░" * (10 - filled)
    passed = score >= threshold
    mark = "\x1b[32m✓\x1b[0m" if passed else "\x1b[90m·\x1b[0m"
    pct = f"{int(round(score * 100)):>3d}%"
    th_pct = f"{int(round(threshold * 100)):>2d}%"
    bar_colored = f"\x1b[36m{bar}\x1b[0m" if passed else f"\x1b[90m{bar}\x1b[0m"
    return f"    {label} : {bar_colored} {pct} {mark} (基準 {th_pct})"


async def _run_jev_test(
    settings: Settings,
    *,
    device: int | None,
    camera: int,
    use_camera: bool,
    preview: bool,
    address_threshold: float | None,
    proactive_threshold: float | None,
) -> None:
    if not settings.soniox_api_key:
        print("Error: SONIOX_API_KEY is not set in .env", file=sys.stderr)
        sys.exit(1)
    if not settings.ai_gateway_api_key:
        print("Error: AI_GATEWAY_API_KEY is not set in .env", file=sys.stderr)
        sys.exit(1)

    addr_th = settings.address_threshold if address_threshold is None else address_threshold
    proact_th = settings.proactive_threshold if proactive_threshold is None else proactive_threshold

    cam_worker: CameraWorker | None = None
    if use_camera:
        try:
            cam_worker = CameraWorker(
                camera_index=camera,
                fps=settings.camera_fps,
                data_dir=Path(settings.data_dir),
                models_dir=Path(settings.models_dir),
                match_threshold=settings.face_match_threshold,
                asd_threshold=settings.asd_threshold,
                asd_hold_sec=settings.asd_hold_sec,
                asd_window_sec=settings.asd_window_sec,
                max_unpinned=settings.max_unpinned_identities,
            )
            cam_worker.start()
        except Exception as exc:
            print(f"[WARN] カメラ起動失敗のため音声のみで続行します: {exc}")
            cam_worker = None

    jev = JevClient(settings.ai_gateway_api_key, settings.jev_endpoint, settings.jev_model)
    recent_turns: deque[dict[str, str]] = deque(maxlen=6)
    # speaker_label -> (buffered_text, merge_count, updated_at)
    pending_by_speaker: dict[str, tuple[str, int, float]] = {}
    eval_queue: asyncio.Queue[list[SpeakerSegment]] = asyncio.Queue()

    action_badges = {
        "RESPOND": "\x1b[1;32m🗣️ 返事する (RESPOND)\x1b[0m",
        "WAIT_MORE": "\x1b[1;33m⏳ 続きを待つ・言いかけ (WAIT_MORE)\x1b[0m",
        "PROACTIVE": "\x1b[1;36m🕵️ 黙って裏タスク起動 (PROACTIVE)\x1b[0m",
        "LOG_ONLY": "\x1b[1;34m📝 黙って記録のみ (LOG_ONLY)\x1b[0m",
        "IGNORED": "\x1b[90m🚫 無視・記録しない (IGNORED)\x1b[0m",
    }

    print("=== Integrated Live Test: Camera + Soniox Diarization -> Jev ===")
    print(
        f"Camera: {'ON (/dev/video' + str(camera) + ')' if cam_worker else 'OFF'} | "
        f"address_threshold={addr_th:.2f} | proactive_threshold={proact_th:.2f}"
    )
    print("マイクに向かって話してください（1人独り言 / 2人会話 / カメラを見て質問 などを試せます）。Ctrl+C で終了。\n")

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
        eval_queue.put_nowait(final_segs)

    async def _preview_loop() -> None:
        if not (preview and cam_worker):
            return
        win_name = "ambient-talk jev-test cam"
        try:
            while True:
                frame, obs_list, infer_ms = cam_worker.get_latest_frame_and_obs()
                if frame is not None:
                    vis = _draw_face_overlay(frame, obs_list, infer_ms)
                    cv2.imshow(win_name, vis)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        raise KeyboardInterrupt
                await asyncio.sleep(0.08)
        except cv2.error:
            pass
        finally:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    async def _evaluator_loop() -> None:
        while True:
            segs = await eval_queue.get()
            faces = cam_worker.get_recent_faces_snapshot(window_sec=2.5) if cam_worker else []

            for seg in segs:
                spk = f"S{seg.speaker}" if seg.speaker else "S?"
                now_ts = time.monotonic()

                # Clear other speakers' stale incomplete buffers when conversation moves on
                for other_spk in list(pending_by_speaker):
                    if other_spk != spk:
                        pending_by_speaker.pop(other_spk, None)

                prev_text, merge_count, prev_ts = pending_by_speaker.pop(spk, ("", 0, 0.0))
                if prev_text and (now_ts - prev_ts) <= 8.0 and merge_count < 2:
                    merged_raw = f"{prev_text} {seg.text}".strip()
                    next_merge_count = merge_count + 1
                else:
                    merged_raw = seg.text.strip()
                    next_merge_count = 0

                kana = to_hiragana_reading(merged_raw)

                facts: dict[str, Any] = {
                    "context": {"location": "unknown"},
                    "faces": faces,
                    "audio": {
                        "speaker_label": spk,
                        "speaker_label_scope": "ephemeral_session_only",
                    },
                    "recent_turns": list(recent_turns),
                    "current_utterance": {
                        "raw": merged_raw,
                        "kana": kana,
                    },
                }

                t0 = time.perf_counter()
                try:
                    scores = await jev.evaluate(facts, ai_speaking=False)
                    jev_ms = (time.perf_counter() - t0) * 1000
                    action = decide_action(
                        scores,
                        settings,
                        address_threshold=addr_th,
                        proactive_threshold=proact_th,
                        force_complete=(next_merge_count >= 2),
                    )
                except Exception as exc:
                    sys.stdout.write("\r\x1b[2K")
                    print(f"[JEV ERROR] {exc}", flush=True)
                    continue

                ts = time.strftime("%H:%M:%S")
                sys.stdout.write("\r\x1b[2K")
                print(f"[{ts}] {action_badges[action]}  ({jev_ms:.0f}ms)")
                print(f"  発言 [{spk}]: {merged_raw}")
                print(f"  読み     : {kana}")
                print(f"  カメラ   : {_format_faces_line(faces)}")
                print(_score_bar("AI向け  ", scores.is_addressed, addr_th))
                print(_score_bar("他/独言 ", scores.is_other_or_self, 0.50))
                print(_score_bar("雑音/TV ", scores.is_noise_or_tv, 0.60))
                print(_score_bar("言い終り", scores.is_turn_complete, settings.turn_complete_threshold))
                print(_score_bar("裏タスク", scores.needs_proactive_action, proact_th))
                print("─" * 64, flush=True)

                if action == "WAIT_MORE":
                    pending_by_speaker[spk] = (merged_raw, next_merge_count, now_ts)
                elif action != "IGNORED":
                    recent_turns.append({"speaker_label": spk, "text": merged_raw})

    eval_task = asyncio.create_task(_evaluator_loop())
    preview_task = asyncio.create_task(_preview_loop())
    try:
        await stream_mic_to_soniox(
            settings.soniox_api_key,
            ws_url=settings.soniox_ws_url,
            model=settings.soniox_model,
            device=device,
            enable_diarization=True,
            on_partial=_on_partial,
            on_endpoint=_on_endpoint,
            on_audio_pcm=(cam_worker.feed_audio_pcm if cam_worker is not None else None),
        )
    except KeyboardInterrupt:
        print("\n終了しました。")
    finally:
        eval_task.cancel()
        preview_task.cancel()
        if cam_worker is not None:
            cam_worker.stop()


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
