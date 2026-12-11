"""Camera, face recognition, and LR-ASD diagnostic commands (`cam-test`, `asd-test`)."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import Settings
from ..perception.asd import AsdEvaluation, LrAsdEngine, SpeakingHoldTracker, extract_mouth_crop_112
from ..perception.face import FacePerceptor
from ..perception.registry import EmbeddingRegistry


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
