"""CLI entrypoint for ambient-talk (run, check, stt-test, cam-test, jev-test)."""

from __future__ import annotations

import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
if os.path.exists(os.path.expanduser("~/.config/pipewire/pipewire.conf.d/60-ambient-echo-cancel.conf")):
    os.environ.setdefault("PULSE_SOURCE", "ambient_aec_source")

import argparse
import asyncio
import shutil
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import aiomysql
import cv2
import numpy as np

from .clients.claude import run_claude_probe
from .clients.gateway_tts import GATEWAY_VOICE_PRESETS, GatewayTtsClient
from .clients.jev import JevClient
from .clients.kokoro_tts import KokoroTtsClient
from .clients.soniox import SpeakerSegment, list_input_devices, probe_soniox, stream_mic_to_soniox
from .clients.supertonic_tts import SupertonicTtsClient
from .clients.voicevox import VoicevoxClient
from .config import Settings, load_settings
from .perception.asd import AsdEvaluation, LrAsdEngine, SpeakingHoldTracker, extract_mouth_crop_112
from .perception.camera_worker import CameraWorker
from .perception.face import FacePerceptor
from .perception.registry import EmbeddingRegistry
from .pipeline.decision import decide_action
from .reading import to_hiragana_reading
from .storage.mysql_store import MySQLStore
from .tui.app import AmbientDebugApp
from .tui.face import AmbientFaceApp


def _print_registry(registry: EmbeddingRegistry) -> None:
    print(f"=== Stored {registry.kind} identities ({registry.storage_path}) ===")
    if not registry.records:
        print("  (none)")
        return
    for rec in registry.records:
        flags = []
        if rec.is_owner:
            flags.append("OWNER")
        if rec.is_pinned:
            flags.append("PINNED")
        if rec.display_name:
            flags.append(f"name={rec.display_name}")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        print(
            f"  - {rec.entity_id}{flag_str}  samples={rec.sample_count}  last_seen={rec.last_seen_at}"
        )


async def _check_all(settings: Settings, *, skip_claude: bool = False) -> None:
    print("=== Ambient Talk Environment & Connectivity Check ===\n")

    # 1. Reading converter (local SudachiPy -> full hiragana pair)
    sample = "人気のない市場で大きい自信が来たら"
    t0 = time.perf_counter()
    kana = to_hiragana_reading(sample)
    ms = (time.perf_counter() - t0) * 1000
    print(f"[OK]   Reading (SudachiPy): {sample} / {kana} ({ms:.0f}ms)")

    # 2. Soniox Real-time WebSocket
    if not settings.soniox_api_key:
        print("[SKIP] Soniox: SONIOX_API_KEY is empty in .env")
    else:
        for candidate in (settings.soniox_model, "stt-rt-v4", "stt-rt-preview"):
            try:
                t0 = time.perf_counter()
                res = await probe_soniox(
                    settings.soniox_api_key,
                    ws_url=settings.soniox_ws_url,
                    model=candidate,
                )
                ms = (time.perf_counter() - t0) * 1000
                msgs = res.get("messages", [])
                err = next((m for m in msgs if m.get("error_code")), None)
                if err:
                    print(f"[WARN] Soniox ({candidate}): {err.get('error_code')} {err.get('error_message')}")
                    continue
                print(f"[OK]   Soniox ({candidate}): handshake & stream OK ({ms:.0f}ms, msgs={len(msgs)})")
                break
            except Exception as exc:
                print(f"[FAIL] Soniox ({candidate}): {exc}")
                break

    # 3. Jev (Vercel AI Gateway)
    if not settings.ai_gateway_api_key:
        print("[SKIP] Jev (Vercel AI Gateway): AI_GATEWAY_API_KEY is empty in .env")
    else:
        try:
            t0 = time.perf_counter()
            jev = JevClient(settings.ai_gateway_api_key, settings.jev_endpoint, settings.jev_model)
            scores = await jev.evaluate(
                {
                    "context": {"location": "home_desk", "snr_db": 25.0},
                    "faces": [{"face_id": "face_owner", "looking_at_cam": True, "mouth_moving": True}],
                    "audio": {
                        "speaker_label": "S1",
                        "speaker_label_scope": "ephemeral_session_only",
                    },
                    "recent_turns": [],
                    "current_utterance": {"raw": "今日の予定を教えて", "kana": "きょうのよていをおしえて"},
                }
            )
            ms = (time.perf_counter() - t0) * 1000
            print(
                f"[OK]   Jev: addressed={scores.is_addressed:.2f} complete={scores.is_turn_complete:.2f} "
                f"log={scores.is_meaningful_log:.2f} proactive={scores.needs_proactive_action:.2f} ({ms:.0f}ms)"
            )
        except Exception as exc:
            print(f"[FAIL] Jev: {exc}")

    # 4. TTS (Vercel AI Gateway Cloud TTS / Supertonic-3 / Kokoro / VOICEVOX)
    try:
        t0 = time.perf_counter()
        backend = settings.tts_backend.lower()
        if backend == "gateway" and settings.ai_gateway_api_key:
            gw = GatewayTtsClient(
                settings.ai_gateway_api_key,
                endpoint=settings.gateway_tts_url,
                model=settings.gateway_tts_model,
                voice=settings.gateway_tts_voice,
                output_format=settings.gateway_tts_format,
            )
            ver = await gw.version()
            await gw.close()
        elif backend == "voicevox":
            vv = VoicevoxClient(settings.voicevox_url, settings.voicevox_speaker_id)
            ver = await vv.version()
            await vv.close()
        elif backend == "kokoro":
            kk = KokoroTtsClient(models_dir=Path(settings.models_dir), voice=settings.kokoro_voice)
            ver = await kk.version()
        else:
            st = SupertonicTtsClient(
                models_dir=Path(settings.models_dir),
                voice=settings.supertonic_voice,
                total_steps=settings.supertonic_steps,
            )
            ver = await st.version()
        ms = (time.perf_counter() - t0) * 1000
        print(f"[OK]   TTS ({settings.tts_backend}): {ver} ({ms:.0f}ms)")
    except Exception as exc:
        print(f"[WARN] TTS ({settings.tts_backend}): not ready ({exc})")

    # 5. MySQL 8
    try:
        t0 = time.perf_counter()
        conn = await aiomysql.connect(
            host=settings.mysql_host,
            port=settings.mysql_port,
            user=settings.mysql_user,
            password=settings.mysql_password,
            db=settings.mysql_database,
            connect_timeout=3,
        )
        async with conn.cursor() as cur:
            await cur.execute("SHOW TABLES")
            tables = [row[0] for row in await cur.fetchall()]
        conn.close()
        ms = (time.perf_counter() - t0) * 1000
        print(f"[OK]   MySQL 8: connected, tables={tables} ({ms:.0f}ms)")
    except Exception as exc:
        print(f"[WARN] MySQL 8 ({settings.mysql_host}:{settings.mysql_port}): not reachable yet ({exc})")

    # 6. Claude Code CLI
    if skip_claude:
        print("[SKIP] Claude Code CLI: skipped by flag")
    else:
        try:
            t0 = time.perf_counter()
            res = await run_claude_probe(model=settings.claude_main_model)
            ms = (time.perf_counter() - t0) * 1000
            print(
                f"[OK]   Claude Code ({settings.claude_main_model}): "
                f"session={res.session_id} spoken={res.spoken_segments} ({ms:.0f}ms)"
            )
        except Exception as exc:
            print(f"[FAIL] Claude Code: {exc}")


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


class _LatestFrameCamera:
    """Continuously drains V4L2 camera buffer in a background thread so reads have ~0ms lag."""

    def __init__(self, index: int) -> None:
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"カメラ /dev/video{index} を開けませんでした。")
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._stopped = False
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stopped:
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.01)

    def read_latest(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def release(self) -> None:
        self._stopped = True
        self._thread.join(timeout=1.0)
        self._cap.release()


def _draw_badge(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    *,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.55,
) -> int:
    """Draw a filled status pill badge and return its right-edge x coordinate."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, 2)
    x, y = org
    pad_x, pad_y = 6, 4
    cv2.rectangle(img, (x, y - th - pad_y), (x + tw + pad_x * 2, y + baseline + pad_y), bg, -1)
    cv2.putText(img, text, (x + pad_x, y), font, scale, fg, 2, cv2.LINE_AA)
    return x + tw + pad_x * 2


def _draw_face_overlay(
    frame: np.ndarray,
    obs_list: list[Any],
    infer_ms: float,
    *,
    mouth_th: float = 0.06,
) -> np.ndarray:
    vis = frame.copy()
    cv2.putText(
        vis,
        f"faces={len(obs_list)}  {infer_ms:.0f}ms  mouth_th={mouth_th:.2f}  ([/]:th  q:quit)",
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    for obs in obs_list:
        x1, y1, x2, y2 = obs.bbox
        if obs.is_owner_face:
            color = (0, 220, 80)  # green for owner
        elif obs.face_id in ("face_pending", "face_unknown"):
            color = (0, 200, 255)  # yellow for pending/unknown
        else:
            color = (255, 160, 40)  # blue for registered visitor

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        tag = obs.face_id
        if obs.display_name:
            tag += f"({obs.display_name})"
        elif obs.is_owner_face:
            tag += "(OWNER)"

        # Top ID pill
        _draw_badge(
            vis,
            f"{tag} {obs.confidence:.2f} [{obs.distance}]",
            (x1, max(24, y1 - 8)),
            bg=color,
            fg=(15, 15, 15),
            scale=0.52,
        )

        # Bottom high-visibility EYE & TALK badges
        by = min(vis.shape[0] - 28, y2 + 24)
        eye_bg = (220, 180, 0) if obs.looking_at_cam else (70, 70, 70)
        eye_fg = (10, 10, 10) if obs.looking_at_cam else (190, 190, 190)
        eye_txt = "EYE: CAM" if obs.looking_at_cam else "EYE: away"
        next_x = _draw_badge(vis, eye_txt, (x1, by), bg=eye_bg, fg=eye_fg, scale=0.55)

        talk_bg = (40, 90, 255) if obs.mouth_moving else (70, 70, 70)
        talk_fg = (255, 255, 255) if obs.mouth_moving else (190, 190, 190)
        talk_txt = "TALK: ON" if obs.mouth_moving else "TALK: off"
        _draw_badge(vis, talk_txt, (next_x + 8, by), bg=talk_bg, fg=talk_fg, scale=0.55)

        # Small numeric debug line underneath
        cv2.putText(
            vis,
            f"yaw={obs.yaw_deg:+.0f} eye={obs.eye_gaze_dev:.2f} open={obs.mouth_score:.2f} move={obs.mouth_delta:.2f}",
            (x1, min(vis.shape[0] - 6, by + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
    return vis


def _run_cam_test(
    settings: Settings,
    *,
    camera: int,
    fps: float,
    enroll_owner: bool,
    list_ids: bool,
    pin: list[str] | None,
    preview: bool = True,
) -> None:
    registry = EmbeddingRegistry(
        kind="face",
        storage_path=Path(settings.data_dir) / "faces.json",
        match_threshold=settings.face_match_threshold,
        max_unpinned=settings.max_unpinned_identities,
    )
    if list_ids:
        _print_registry(registry)
        return
    if pin:
        rec = registry.pin(pin[0], pin[1])
        print(f"[PIN] {rec.entity_id} -> {rec.display_name} (saved to {registry.storage_path})")
        return

    perceptor = FacePerceptor(
        registry,
        models_dir=Path(settings.models_dir),
        mouth_delta_threshold=settings.mouth_delta_threshold,
    )
    try:
        cam = _LatestFrameCamera(camera)
    except RuntimeError as exc:
        perceptor.close()
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    win_name = "ambient-talk cam-test"
    show_gui = preview

    def _show_frame(img: np.ndarray) -> bool:
        nonlocal show_gui
        if not show_gui:
            return True
        try:
            cv2.imshow(win_name, img)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("]"), ord("+"), ord("=")):
                perceptor.mouth_delta_threshold = round(min(0.40, perceptor.mouth_delta_threshold + 0.01), 3)
            elif key in (ord("["), ord("-")):
                perceptor.mouth_delta_threshold = round(max(0.01, perceptor.mouth_delta_threshold - 0.01), 3)
            return key != ord("q") and key != 27
        except cv2.error:
            show_gui = False
            print("[WARN] プレビューウィンドウを開けないためターミナル表示のみで続行します。", flush=True)
            return True

    try:
        if enroll_owner:
            steps = [
                ("1/5 FRONT", "正面を見てください"),
                ("2/5 LEFT", "少し左を向いてください"),
                ("3/5 RIGHT", "少し右を向いてください"),
                ("4/5 UP", "少し上を見てください"),
                ("5/5 DOWN", "少し下を見てください"),
            ]
            countdown_sec = 3.0
            print("=== オーナー顔登録 (face_owner) ===")
            print("カメラプレビューを見ながら、5つの角度で3秒カウントダウンごとに撮影します（q または Ctrl+C で中止）。\n")

            samples: list[np.ndarray] = []
            for eng_label, jp_guide in steps:
                print(f"[{eng_label}] {jp_guide} ...", flush=True)
                start = time.monotonic()
                last_sec_printed = -1

                while True:
                    frame = cam.read_latest()
                    if frame is None:
                        time.sleep(0.02)
                        continue

                    found = perceptor.extract_primary_embedding(frame)
                    elapsed = time.monotonic() - start
                    remain = max(0.0, countdown_sec - elapsed)
                    remain_int = int(remain) + 1 if remain > 0 else 0

                    vis = frame.copy()
                    if found is not None:
                        _, (x1, y1, x2, y2) = found
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 80), 2)
                        status_txt = f"CAPTURE IN {remain_int}..." if remain_int > 0 else "CAPTURED!"
                        status_col = (0, 220, 80)
                    else:
                        status_txt = "NO FACE DETECTED - LOOK AT CAMERA"
                        status_col = (0, 80, 255)

                    cv2.putText(vis, f"ENROLL {eng_label}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                    cv2.putText(vis, status_txt, (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.85, status_col, 2)

                    if not _show_frame(vis):
                        print("\nキャンセルしました。")
                        return

                    if remain_int != last_sec_printed and remain_int > 0:
                        last_sec_printed = remain_int
                        sys.stdout.write(f"\r\x1b[2K  {remain_int}... {'(顔OK)' if found is not None else '(顔を探しています)'}")
                        sys.stdout.flush()

                    if elapsed >= countdown_sec and found is not None:
                        emb, _ = found
                        samples.append(emb)
                        sys.stdout.write(f"\r\x1b[2K  -> 撮影完了 ({len(samples)}/{len(steps)})\n")
                        sys.stdout.flush()
                        flash = vis.copy()
                        cv2.putText(flash, "OK!", (16, 126), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 120), 3)
                        _show_frame(flash)
                        time.sleep(0.5)
                        break

                    time.sleep(0.03)

            rec = registry.enroll_owner(samples)
            print(f"\n[OK] オーナー顔を登録しました: {rec.entity_id} ({len(samples)}角度平均) -> {registry.storage_path}")
            return

        print(f"=== Camera Face Perception Test (/dev/video{camera}, target={fps:.1f}fps) ===")
        print(f"Owner registered: {registry.has_owner} | Stored IDs: {len(registry.records)}")
        print("新しい顔が近距離で 2.5 秒以上映ると自動で face_001... を採番します。プレビューで q または Ctrl+C で終了。\n")

        interval = 1.0 / max(fps, 0.5)
        while True:
            t0 = time.perf_counter()
            frame = cam.read_latest()
            if frame is None:
                time.sleep(0.02)
                continue

            obs_list = perceptor.analyze_frame(frame, auto_register=True)
            infer_ms = (time.perf_counter() - t0) * 1000
            ts = time.strftime("%H:%M:%S")

            if show_gui:
                vis = _draw_face_overlay(
                    frame,
                    obs_list,
                    infer_ms,
                    mouth_th=perceptor.mouth_delta_threshold,
                )
                if not _show_frame(vis):
                    print("\n終了しました。")
                    break

            if not obs_list:
                sys.stdout.write(f"\r\x1b[2K[{ts}] faces=0 ({infer_ms:.0f}ms)")
                sys.stdout.flush()
            else:
                parts = []
                new_events = []
                for obs in obs_list:
                    tag = f"{obs.face_id}"
                    if obs.display_name:
                        tag += f"({obs.display_name})"
                    elif obs.is_owner_face:
                        tag += "(OWNER)"
                    gaze = "👀CAM" if obs.looking_at_cam else "🙈---"
                    mouth = "🗣️TALK" if obs.mouth_moving else "🤐----"
                    parts.append(
                        f"{tag}[{obs.confidence:.2f} {obs.distance} {gaze} {mouth} "
                        f"yaw={obs.yaw_deg:+.0f} eye={obs.eye_gaze_dev:.2f} open={obs.mouth_score:.2f} move={obs.mouth_delta:.2f}]"
                    )
                    if obs.is_new:
                        new_events.append(obs.face_id)

                if new_events:
                    sys.stdout.write("\r\x1b[2K")
                    print(f"[{ts}] [NEW] Auto-assigned face ID: {', '.join(new_events)}")
                sys.stdout.write(
                    f"\r\x1b[2K[{ts}] faces={len(obs_list)} ({infer_ms:.0f}ms) | " + " , ".join(parts)
                )
                sys.stdout.flush()

            sleep_sec = interval - (time.perf_counter() - t0)
            if sleep_sec > 0:
                time.sleep(sleep_sec)
    except KeyboardInterrupt:
        print("\n終了しました。")
    finally:
        cam.release()
        perceptor.close()
        if show_gui:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


def _draw_asd_overlay(
    frame: np.ndarray,
    obs_list: list[Any],
    asd_eval: AsdEvaluation | None,
    tracker: SpeakingHoldTracker,
    *,
    cam_ms: float,
    window_sec: float,
    mic_rms: float,
    mouth_preview: np.ndarray | None = None,
) -> np.ndarray:
    vis = frame.copy()
    asd_ms = asd_eval.infer_ms if asd_eval is not None else 0.0
    cv2.putText(
        vis,
        f"LR-ASD win={window_sec:.1f}s asd={asd_ms:.0f}ms th={tracker.threshold:+.1f} hold={tracker.hold_sec:.1f}s ([/]:th ,/.:hold q:quit)",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Live mic level meter bar
    bar_x, bar_y, bar_w, bar_h = 10, 34, 140, 10
    cv2.rectangle(vis, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    level = min(1.0, mic_rms * 12.0)
    bar_color = (0, 220, 80) if level > 0.15 else (130, 130, 130)
    cv2.rectangle(vis, (bar_x, bar_y), (bar_x + int(bar_w * level), bar_y + bar_h), bar_color, -1)
    cv2.putText(
        vis,
        f"mic={mic_rms:.3f}  cam={cam_ms:.0f}ms",
        (bar_x + bar_w + 8, bar_y + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    # Optional small 112x112 grayscale mouth crop inset in top-right corner
    if mouth_preview is not None and vis.shape[1] >= 130 and vis.shape[0] >= 130:
        inset = cv2.cvtColor(mouth_preview, cv2.COLOR_GRAY2BGR)
        h_v, w_v = vis.shape[:2]
        x0 = w_v - 112 - 10
        y0 = 10
        vis[y0 : y0 + 112, x0 : x0 + 112] = inset
        cv2.rectangle(vis, (x0, y0), (x0 + 112, y0 + 112), (200, 200, 200), 1)

    mean_scores = asd_eval.mean_scores if asd_eval is not None else {}
    now = time.monotonic()
    for obs in obs_list:
        x1, y1, x2, y2 = obs.bbox
        is_speaking, is_active_now, hold_rem, score = tracker.status(obs.face_id, now=now)
        mean_sc = mean_scores.get(obs.face_id)

        if is_speaking:
            box_color = (40, 230, 60) if is_active_now else (40, 200, 160)
        elif obs.is_owner_face:
            box_color = (180, 180, 180)
        else:
            box_color = (220, 140, 40)

        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 3 if is_speaking else 2)

        tag = obs.face_id
        if obs.display_name:
            tag += f"({obs.display_name})"
        elif obs.is_owner_face:
            tag += "(OWNER)"

        _draw_badge(
            vis,
            f"{tag} {obs.confidence:.2f} [{obs.distance}]",
            (x1, max(54, y1 - 8)),
            bg=box_color,
            fg=(15, 15, 15),
            scale=0.50,
        )

        by = min(vis.shape[0] - 28, y2 + 24)
        eye_bg = (220, 180, 0) if obs.looking_at_cam else (70, 70, 70)
        eye_fg = (10, 10, 10) if obs.looking_at_cam else (190, 190, 190)
        next_x = _draw_badge(
            vis,
            "EYE: CAM" if obs.looking_at_cam else "EYE: away",
            (x1, by),
            bg=eye_bg,
            fg=eye_fg,
            scale=0.52,
        )

        if score is None:
            asd_bg, asd_fg, asd_txt = (70, 70, 70), (200, 200, 200), "ASD: warmup..."
        elif is_active_now:
            asd_bg, asd_fg, asd_txt = (40, 90, 255), (255, 255, 255), f"SPEAKING {score:+.2f}"
        elif is_speaking:
            asd_bg, asd_fg, asd_txt = (30, 140, 220), (255, 255, 255), f"SPEAKING (hold {hold_rem:.1f}s)"
        else:
            asd_bg, asd_fg, asd_txt = (70, 70, 70), (190, 190, 190), f"silent {score:+.2f}"
        _draw_badge(vis, asd_txt, (next_x + 8, by), bg=asd_bg, fg=asd_fg, scale=0.52)

        mean_txt = f"mean={mean_sc:+.2f}" if mean_sc is not None else "mean=--"
        pk_txt = f"peak={score:+.2f}" if score is not None else "peak=--"
        cv2.putText(
            vis,
            f"{pk_txt} {mean_txt}  yaw={obs.yaw_deg:+.0f}  (mp={obs.mouth_delta:.2f})",
            (x1, min(vis.shape[0] - 6, by + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
    return vis


def _run_asd_test(
    settings: Settings,
    *,
    camera: int,
    device: int | None,
    window_sec: float = 0.6,
    eval_interval: float = 0.16,
    threshold: float = 0.0,
    hold_sec: float = 1.0,
    preview: bool = True,
) -> None:
    """Live Camera + Mic -> LR-ASD (IJCV 2025 ONNX) Active Speaker Detection test."""
    import sounddevice as sd

    registry = EmbeddingRegistry(
        kind="face",
        storage_path=Path(settings.data_dir) / "faces.json",
        match_threshold=settings.face_match_threshold,
        max_unpinned=settings.max_unpinned_identities,
    )
    perceptor = FacePerceptor(
        registry,
        models_dir=Path(settings.models_dir),
        mouth_delta_threshold=settings.mouth_delta_threshold,
    )
    asd_engine = LrAsdEngine(models_dir=Path(settings.models_dir), intra_op_threads=2)
    tracker = SpeakingHoldTracker(threshold=threshold, hold_sec=hold_sec)

    try:
        cam = _LatestFrameCamera(camera)
    except RuntimeError as exc:
        perceptor.close()
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    state_lock = threading.Lock()
    latest_eval: list[AsdEvaluation | None] = [None]
    latest_mic_rms: list[float] = [0.0]
    visible_fids: list[list[str]] = [[]]
    stop_event = threading.Event()

    def _audio_cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        del frames, time_info, status
        pcm = indata[:, 0]
        asd_engine.append_audio(pcm, time.monotonic())
        rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
        latest_mic_rms[0] = rms

    def _eval_loop() -> None:
        while not stop_event.is_set():
            t0 = time.perf_counter()
            with state_lock:
                fids = list(visible_fids[0])
            if fids:
                ev = asd_engine.evaluate_window(window_sec=window_sec, face_ids=fids)
                if ev.scores:
                    tracker.update(ev.scores)
                with state_lock:
                    latest_eval[0] = ev
            elapsed = time.perf_counter() - t0
            stop_event.wait(max(0.02, eval_interval - elapsed))

    stream = sd.InputStream(
        samplerate=16000,
        channels=1,
        dtype="int16",
        blocksize=320,
        device=device,
        callback=_audio_cb,
    )
    eval_thread = threading.Thread(target=_eval_loop, name="lrasd-eval", daemon=True)

    win_name = "ambient-talk asd-test (LR-ASD ONNX)"
    show_gui = preview

    def _show_frame(img: np.ndarray) -> bool:
        nonlocal show_gui
        if not show_gui:
            return True
        try:
            cv2.imshow(win_name, img)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("]"), ord("+"), ord("=")):
                tracker.threshold = round(min(3.0, tracker.threshold + 0.2), 2)
            elif key in (ord("["), ord("-")):
                tracker.threshold = round(max(-2.0, tracker.threshold - 0.2), 2)
            elif key == ord("."):
                tracker.hold_sec = round(min(3.0, tracker.hold_sec + 0.2), 1)
            elif key == ord(","):
                tracker.hold_sec = round(max(0.0, tracker.hold_sec - 0.2), 1)
            return key != ord("q") and key != 27
        except cv2.error:
            show_gui = False
            print("[WARN] プレビューウィンドウを開けないためターミナル表示のみで続行します。", flush=True)
            return True

    print(
        f"=== LR-ASD ONNX Active Speaker Test (/dev/video{camera}, mic={os.environ.get('PULSE_SOURCE', 'default')}, win={window_sec:.1f}s, hold={hold_sec:.1f}s) ==="
    )
    print("発話開始を200msピークで即検知し、発話後も hold 時間だけ SPEAKING を維持します。")
    print("プレビューで [ / ]: 閾値調整, , / .: ホールド時間調整, q または Ctrl+C で終了。\n")

    stream.start()
    eval_thread.start()
    target_interval = 1.0 / 25.0  # feed 25 fps to LR-ASD

    try:
        while True:
            t0 = time.perf_counter()
            frame = cam.read_latest()
            if frame is None:
                time.sleep(0.01)
                continue

            ts_mono = time.monotonic()
            obs_list = perceptor.analyze_frame(frame, auto_register=False)
            cam_ms = (time.perf_counter() - t0) * 1000.0

            mouth_preview: np.ndarray | None = None
            fids_now: list[str] = []
            for obs in obs_list:
                crop = extract_mouth_crop_112(frame, obs.bbox, obs.mouth_center)
                if crop is not None:
                    asd_engine.append_face_frame(obs.face_id, crop, ts_mono)
                    fids_now.append(obs.face_id)
                    if mouth_preview is None or obs.is_owner_face:
                        mouth_preview = crop

            with state_lock:
                visible_fids[0] = fids_now
                cur_eval = latest_eval[0]

            if show_gui:
                vis = _draw_asd_overlay(
                    frame,
                    obs_list,
                    cur_eval,
                    tracker,
                    cam_ms=cam_ms,
                    window_sec=window_sec,
                    mic_rms=latest_mic_rms[0],
                    mouth_preview=mouth_preview,
                )
                if not _show_frame(vis):
                    print("\n終了しました。")
                    break

            ts_str = time.strftime("%H:%M:%S")
            if not obs_list:
                sys.stdout.write(f"\r\x1b[2K[{ts_str}] faces=0  mic={latest_mic_rms[0]:.3f}")
            else:
                parts = []
                for obs in obs_list:
                    is_spk, is_now, hold_rem, sc = tracker.status(obs.face_id)
                    if sc is None:
                        s_str = "warmup"
                    elif is_now:
                        s_str = f"SPEAKING({sc:+.2f})"
                    elif is_spk:
                        s_str = f"HOLD({hold_rem:.1f}s,{sc:+.2f})"
                    else:
                        s_str = f"silent({sc:+.2f})"
                    parts.append(f"{obs.face_id}[{s_str}]")
                asd_ms = cur_eval.infer_ms if cur_eval is not None else 0.0
                sys.stdout.write(
                    f"\r\x1b[2K[{ts_str}] asd={asd_ms:.0f}ms th={tracker.threshold:+.1f} hold={tracker.hold_sec:.1f}s mic={latest_mic_rms[0]:.3f} | "
                    + " , ".join(parts)
                )
            sys.stdout.flush()

            sleep_sec = target_interval - (time.perf_counter() - t0)
            if sleep_sec > 0:
                time.sleep(sleep_sec)
    except KeyboardInterrupt:
        print("\n終了しました。")
    finally:
        stop_event.set()
        eval_thread.join(timeout=2.0)
        stream.stop()
        stream.close()
        cam.release()
        perceptor.close()
        if show_gui:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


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


async def _run_db_recent(settings: Settings, *, minutes: int, limit: int) -> None:
    store = MySQLStore(settings)
    if not await store.connect():
        print("Error: MySQL 8 に接続できません。", file=sys.stderr)
        sys.exit(1)
    try:
        rows = await store.recent_utterances(minutes=minutes, limit=limit)
        if not rows:
            print(f"(直近 {minutes} 分間の記録はありません)")
            return
        for row in rows:
            ts = str(row["timestamp"])[11:19]
            spk = row.get("speaker_label") or "?"
            dec = row.get("jev_decision") or ""
            print(f"[{ts}] [{spk}] ({dec}) {row['raw_text']}")
    finally:
        await store.close()


async def _run_db_search(settings: Settings, *, query: str, limit: int) -> None:
    store = MySQLStore(settings)
    if not await store.connect():
        print("Error: MySQL 8 に接続できません。", file=sys.stderr)
        sys.exit(1)
    try:
        rows = await store.search_utterances(query, limit=limit)
        if not rows:
            print(f"(「{query}」に一致する記録はありません)")
            return
        for row in rows:
            ts = str(row["timestamp"])[:19]
            spk = row.get("speaker_label") or "?"
            loc = row.get("location") or "unknown"
            print(f"[{ts}] [{spk}] ({loc}) {row['raw_text']}")
    finally:
        await store.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="ambient-talk")
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Launch Ambient Talk debug & monitoring TUI (MVP)")
    run_p.add_argument("--device", type=int, default=None, help="Audio input device index")
    run_p.add_argument("--camera", type=int, default=None, help="Camera index (default: 0)")
    run_p.add_argument("--no-camera", action="store_true", help="Disable camera perception")
    run_p.add_argument("--no-mic", action="store_true", help="Disable live mic / Soniox input")
    run_p.add_argument("--use-jev", action="store_true", help="Enable Jev pre-filter before Claude")
    run_p.add_argument("--no-jev", action="store_true", help="Direct Claude decision mode (default)")
    run_p.add_argument("--session", type=str, default=None, help="Fixed Claude session UUID or display name to resume")
    run_p.add_argument("--new-session", action="store_true", help="Reset saved persistent Claude session and start a new one")
    run_p.add_argument("--face", action="store_true", help="Conversation face view (big animated eyes + chat transcript) instead of the debug TUI")
    run_p.add_argument("--workspace", type=str, default=None, help="Dedicated Claude workspace folder (default: ~/.ambient-talk)")

    check_p = sub.add_parser("check", help="Run environment and API connectivity checks")
    check_p.add_argument("--skip-claude", action="store_true")

    stt_p = sub.add_parser("stt-test", help="Live mic -> Soniox transcription with diarization & RAW/KANA")
    stt_p.add_argument("--device", type=int, default=None, help="Audio input device index")
    stt_p.add_argument("--list-devices", action="store_true", help="List available input audio devices")

    cam_p = sub.add_parser("cam-test", help="Live camera -> face ID, gaze, mouth, distance test")
    cam_p.add_argument("--camera", type=int, default=None, help="Camera index (default: 0)")
    cam_p.add_argument("--fps", type=float, default=None, help="Target FPS (default: 8.0)")
    cam_p.add_argument("--enroll-owner", action="store_true", help="Register owner face (face_owner)")
    cam_p.add_argument("--no-preview", action="store_true", help="Disable OpenCV preview window")
    cam_p.add_argument("--list", action="store_true", dest="list_ids", help="List stored face IDs")
    cam_p.add_argument("--pin", nargs=2, metavar=("FACE_ID", "NAME"), help="Pin a face ID with a name")

    asd_p = sub.add_parser("asd-test", help="Live Camera + Mic -> LR-ASD ONNX active speaker test")
    asd_p.add_argument("--camera", type=int, default=None, help="Camera index (default: 0)")
    asd_p.add_argument("--device", type=int, default=None, help="Audio input device index")
    asd_p.add_argument("--window", type=float, default=0.6, help="AV window seconds (default: 0.6)")
    asd_p.add_argument("--threshold", type=float, default=0.0, help="Speaking logit threshold (default: 0.0)")
    asd_p.add_argument("--hold", type=float, default=1.0, help="Hold SPEAKING seconds after speech ends (default: 1.0)")
    asd_p.add_argument("--no-preview", action="store_true", help="Disable OpenCV preview window")

    jev_p = sub.add_parser("jev-test", help="Live Camera + Soniox diarization -> Jev decision test")
    jev_p.add_argument("--device", type=int, default=None, help="Audio input device index")
    jev_p.add_argument("--camera", type=int, default=None, help="Camera index (default: 0)")
    jev_p.add_argument("--no-camera", action="store_true", help="Run without camera input")
    jev_p.add_argument("--preview", action="store_true", help="Show OpenCV camera preview window")
    jev_p.add_argument("--address-threshold", type=float, default=None, help="Override address_threshold (default: 0.65)")
    jev_p.add_argument("--proactive-threshold", type=float, default=None, help="Override proactive_threshold (default: 0.70)")

    db_recent_p = sub.add_parser("db-recent", help="Fetch recent utterance logs from MySQL 8")
    db_recent_p.add_argument("--minutes", type=int, default=10, help="Lookback window in minutes (default: 10)")
    db_recent_p.add_argument("--limit", type=int, default=30, help="Max rows to return (default: 30)")

    db_search_p = sub.add_parser("db-search", help="Full-text search utterance logs in MySQL 8")
    db_search_p.add_argument("query", help="Search keyword (kanji or hiragana)")
    db_search_p.add_argument("--limit", type=int, default=15, help="Max rows to return (default: 15)")

    tts_p = sub.add_parser("tts-test", help="Benchmark and listen to TTS (Vercel AI Gateway ElevenLabs Flash / Supertonic / Kokoro)")
    tts_p.add_argument("text", nargs="?", default="はーい、ドリーだよ！子どもの教育にAIを使うのは、すごくいいテーマだね。", help="Japanese text to speak")
    tts_p.add_argument("--backend", choices=("gateway", "supertonic", "kokoro"), default=None, help="TTS backend (default: gateway)")
    tts_p.add_argument("--voice", type=str, default=None, help="Voice preset (yui, morioki, otani, chris, brian, alice, jessica, rachel) or raw ID")
    tts_p.add_argument("--compare", action="store_true", help="Play all gateway voice presets back-to-back")
    tts_p.add_argument("--speed", type=float, default=None, help="Speech speed scale (default: 1.08)")
    tts_p.add_argument("--steps", type=int, default=None, help="Supertonic synthesis steps (2..8, default: 4)")
    tts_p.add_argument("--no-play", action="store_true", help="Synthesize only without audio playback")

    args = parser.parse_args()
    settings = load_settings()

    if args.command == "run":
        use_jev_override: bool | None = True if args.use_jev else (False if args.no_jev else None)
        app_cls = AmbientFaceApp if args.face else AmbientDebugApp
        app = app_cls(
            settings,
            use_camera=not args.no_camera,
            use_mic=not args.no_mic,
            use_jev=use_jev_override,
            workspace_dir=args.workspace,
            claude_session_id=args.session,
            reset_session=args.new_session,
            mic_device=args.device,
            camera_index=args.camera,
        )
        app.run()
    elif args.command == "stt-test":
        try:
            asyncio.run(_run_stt_test(settings, device=args.device, list_devices=args.list_devices))
        except KeyboardInterrupt:
            print("\n終了しました。")
    elif args.command == "cam-test":
        _run_cam_test(
            settings,
            camera=settings.camera_index if args.camera is None else args.camera,
            fps=settings.camera_fps if args.fps is None else args.fps,
            enroll_owner=args.enroll_owner,
            list_ids=args.list_ids,
            pin=args.pin,
            preview=not args.no_preview,
        )
    elif args.command == "asd-test":
        _run_asd_test(
            settings,
            camera=settings.camera_index if args.camera is None else args.camera,
            device=args.device,
            window_sec=args.window,
            threshold=args.threshold,
            hold_sec=args.hold,
            preview=not args.no_preview,
        )
    elif args.command == "jev-test":
        try:
            asyncio.run(
                _run_jev_test(
                    settings,
                    device=args.device,
                    camera=settings.camera_index if args.camera is None else args.camera,
                    use_camera=not args.no_camera,
                    preview=args.preview,
                    address_threshold=args.address_threshold,
                    proactive_threshold=args.proactive_threshold,
                )
            )
        except KeyboardInterrupt:
            print("\n終了しました。")
    elif args.command == "db-recent":
        asyncio.run(_run_db_recent(settings, minutes=args.minutes, limit=args.limit))
    elif args.command == "db-search":
        asyncio.run(_run_db_search(settings, query=args.query, limit=args.limit))
    elif args.command == "tts-test":
        asyncio.run(
            _run_tts_test(
                settings,
                text=args.text,
                backend=args.backend,
                voice=args.voice,
                speed=args.speed,
                steps=args.steps,
                play=not args.no_play,
                compare_voices=args.compare,
            )
        )
    else:
        asyncio.run(_check_all(settings, skip_claude=getattr(args, "skip_claude", False)))
