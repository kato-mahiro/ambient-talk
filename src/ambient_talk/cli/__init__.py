"""CLI entrypoint for ambient-talk (run, check, stt-test, cam-test, asd-test, tts-test)."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
if sys.platform == "linux":
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    if os.path.exists(os.path.expanduser("~/.config/pipewire/pipewire.conf.d/60-ambient-echo-cancel.conf")):
        os.environ.setdefault("PULSE_SOURCE", "ambient_aec_source")

import argparse
import asyncio
import json
from pathlib import Path

from ..agents.instructions import (
    ProjectConfig,
    ProjectConfigError,
    ResponseStyle,
    resolve_layered_settings,
)
from ..agents.presets import (
    AgentSelectionError,
    apply_agent_cli_overrides,
    list_agent_presets,
    validate_agent_executables,
)
from ..agents.workspace import WorkDirError, resolve_app_path, resolve_work_dir
from ..config import Settings, load_settings
from ..runtime.diagnostics import (
    export_replay_fixture,
    format_trace_summary,
    read_recent_traces,
)
from ..tui.app import AmbientDebugApp
from ..tui.face import AmbientFaceApp
from .check import _check_all
from .db_commands import _run_db_recent, _run_db_search
from .diag_audio import _run_stt_test, _run_tts_test
from .diag_camera import _run_asd_test, _run_cam_test


def _add_agent_args(parser: argparse.ArgumentParser) -> None:
    presets_txt = ", ".join(list_agent_presets())
    parser.add_argument(
        "--agent",
        type=str,
        default=None,
        metavar="AGENT",
        help=f'メイン・裏のエージェントを一括指定 ({presets_txt}、agents.toml 定義名、または "agy acp" 等の ACP コマンド)',
    )
    parser.add_argument(
        "--main-agent",
        type=str,
        default=None,
        metavar="AGENT",
        help=f"メイン窓口のエージェントを個別指定 ({presets_txt}、agents.toml 定義名、または ACP コマンド; --agent より優先)",
    )
    parser.add_argument(
        "--sub-agent",
        type=str,
        default=None,
        metavar="AGENT",
        help=f"裏サブエージェントを個別指定 ({presets_txt}、agents.toml 定義名、または ACP コマンド; --agent より優先)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        metavar="MODEL",
        help="メイン窓口のモデルを起動時に上書き",
    )
    parser.add_argument(
        "--sub-model",
        type=str,
        default=None,
        metavar="MODEL",
        help="裏サブエージェントのモデルを起動時に上書き",
    )
    parser.add_argument(
        "--trust-agent",
        action="store_true",
        help="未検証の汎用 ACP エージェント（agy acp / gemini --acp 等）の起動を明示許可する",
    )
    parser.add_argument(
        "-C",
        "--dir",
        "--project",
        dest="work_dir",
        type=str,
        default=None,
        metavar="DIR",
        help="作業対象フォルダ（省略時は現在のカレントディレクトリ）",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ambient-talk")
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Launch Ambient Talk debug & monitoring TUI (MVP)")
    _add_agent_args(run_p)
    run_p.add_argument("--device", type=int, default=None, help="Audio input device index")
    run_p.add_argument("--camera", type=int, default=None, help="Camera index (default: 0)")
    run_p.add_argument("--no-camera", action="store_true", help="Disable camera perception")
    run_p.add_argument("--no-mic", action="store_true", help="Disable live mic / Soniox input")
    run_p.add_argument("--session", type=str, default=None, help="Fixed Claude session UUID or display name to resume")
    run_p.add_argument("--new-session", action="store_true", help="Reset saved persistent Claude session and start a new one")
    run_p.add_argument("--face", action="store_true", help="Conversation face view (big animated eyes + chat transcript) instead of the debug TUI")
    run_p.add_argument("--duplex", action="store_true", help="Experimental 2-tier Full-Duplex mode (Gemini Live API front-end + background sub-agents)")
    run_p.add_argument("--duplex-model", type=str, default=None, metavar="MODEL", help="Override Gemini Live model ID for --duplex")
    run_p.add_argument("--duplex-voice", type=str, default=None, metavar="VOICE", help="Override Gemini Live prebuilt voice name (e.g. Aoede, Kore, Puck)")
    run_p.add_argument("--phone", action="store_true", help="Start Tailscale HTTPS + WebRTC phone bridge with QR code (uses phone mic/speaker + mobile Face UI)")
    run_p.add_argument("--phone-port", type=int, default=None, metavar="PORT", help="Optional Tailscale Serve HTTPS port for --phone (default: auto free port starting at 8443)")
    run_p.add_argument("--workspace", type=str, default=None, help="State/memory home folder (default: ~/.ambient-talk)")

    duplex_p = sub.add_parser(
        "duplex",
        help="Experimental 2-tier Full-Duplex mode (Gemini Live API + background sub-agents)",
    )
    _add_agent_args(duplex_p)
    duplex_p.add_argument("--device", type=int, default=None, help="Audio input device index")
    duplex_p.add_argument("--no-mic", action="store_true", help="Disable live mic input (manual text input only)")
    duplex_p.add_argument("--face", action="store_true", help="Conversation face view instead of the debug TUI")
    duplex_p.add_argument("--duplex-model", type=str, default=None, metavar="MODEL", help="Override Gemini Live model ID")
    duplex_p.add_argument("--duplex-voice", type=str, default=None, metavar="VOICE", help="Override Gemini Live prebuilt voice name (e.g. Aoede, Kore, Puck)")
    duplex_p.add_argument("--workspace", type=str, default=None, help="State/memory home folder (default: ~/.ambient-talk)")

    check_p = sub.add_parser("check", help="Run environment and API connectivity checks")
    _add_agent_args(check_p)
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

    db_recent_p = sub.add_parser("db-recent", help="Fetch recent utterance logs from MySQL 8")
    db_recent_p.add_argument("--minutes", type=int, default=10, help="Lookback window in minutes (default: 10)")
    db_recent_p.add_argument("--limit", type=int, default=30, help="Max rows to return (default: 30)")

    db_search_p = sub.add_parser("db-search", help="Full-text search utterance logs in MySQL 8")
    db_search_p.add_argument("query", help="Search keyword (kanji or hiragana)")
    db_search_p.add_argument("--limit", type=int, default=15, help="Max rows to return (default: 15)")

    diag_p = sub.add_parser(
        "diag-turns",
        help="Inspect structured turn/barge-in/TTS diagnostic traces (logs/turns.jsonl)",
    )
    diag_p.add_argument("--last", type=int, default=10, help="Number of latest records to show (default: 10)")
    diag_p.add_argument(
        "--type",
        dest="event_types",
        action="append",
        choices=("turn", "barge_in", "tts_synth"),
        default=None,
        help="Filter by event type (repeatable)",
    )
    diag_p.add_argument(
        "--outcome",
        type=str,
        default=None,
        help="Filter turn records by decision outcome (e.g. ECHO_DROP, AGENT_ERR, DIRECT_RESPOND)",
    )
    diag_p.add_argument(
        "--errors",
        action="store_true",
        help="Show only errors, warnings, echo drops, camera skips, and barge-ins",
    )
    diag_p.add_argument("--json", dest="as_json", action="store_true", help="Output raw JSON records")
    diag_p.add_argument(
        "--fixture",
        action="store_true",
        help="Export records as replay/regression test fixture JSON",
    )
    diag_p.add_argument("--trace-file", type=str, default=None, help="Override path to turns.jsonl")

    tts_p = sub.add_parser("tts-test", help="Benchmark and listen to TTS (Vercel AI Gateway ElevenLabs Flash / Supertonic / Kokoro)")
    tts_p.add_argument("text", nargs="?", default="こんにちは、音声テストです。自然な速さと音量で聞こえていますか？", help="Japanese text to speak")
    tts_p.add_argument("--backend", choices=("gateway", "supertonic", "kokoro"), default=None, help="TTS backend (default: gateway)")
    tts_p.add_argument("--voice", type=str, default=None, help="Voice preset (yui, morioki, otani, chris, brian, alice, jessica, rachel) or raw ID")
    tts_p.add_argument("--compare", action="store_true", help="Play all gateway voice presets back-to-back")
    tts_p.add_argument("--speed", type=float, default=None, help="Speech speed scale (default: 1.08)")
    tts_p.add_argument("--steps", type=int, default=None, help="Supertonic synthesis steps (2..8, default: 4)")
    tts_p.add_argument("--no-play", action="store_true", help="Synthesize only without audio playback")

    return parser


def resolve_cli_settings(
    settings: Settings,
    args: argparse.Namespace,
    *,
    validate_executables: bool = False,
) -> Settings:
    """Apply agent CLI flags to `settings` and optionally verify executables exist."""
    updated = apply_agent_cli_overrides(
        settings,
        agent=getattr(args, "agent", None),
        main_agent=getattr(args, "main_agent", None),
        sub_agent=getattr(args, "sub_agent", None),
        model=getattr(args, "model", None),
        sub_model=getattr(args, "sub_model", None),
        trust_agent=bool(getattr(args, "trust_agent", False)),
    )
    if validate_executables:
        validate_agent_executables(updated)
    return updated


def resolve_cli_work_dir(
    settings: Settings,
    args: argparse.Namespace,
    *,
    cwd: Path | None = None,
) -> Path:
    """Resolve the target working directory from CLI `--dir`, settings.work_dir, or cwd."""
    raw = getattr(args, "work_dir", None) or (settings.work_dir.strip() or None)
    default_cwd = (cwd or Path(os.getcwd())).resolve()
    return resolve_work_dir(raw, fallback=default_cwd)


def resolve_cli_runtime(
    settings: Settings,
    args: argparse.Namespace,
    *,
    cwd: Path | None = None,
    validate_executables: bool = False,
    check_main_executable: bool = True,
) -> tuple[Settings, Path, Path, ResponseStyle, ProjectConfig]:
    """Resolve work_dir, workspace_dir, response style, project config, and merged Settings."""
    work_dir = resolve_cli_work_dir(settings, args, cwd=cwd)
    ws_raw = getattr(args, "workspace", None) or settings.claude_workspace_dir
    workspace_dir = Path(os.path.abspath(os.path.expanduser(str(ws_raw))))
    eff_settings, response_style, project_cfg = resolve_layered_settings(
        settings,
        workspace_dir=workspace_dir,
        work_dir=work_dir,
        cli_agent=getattr(args, "agent", None),
        cli_main_agent=getattr(args, "main_agent", None),
        cli_sub_agent=getattr(args, "sub_agent", None),
        cli_model=getattr(args, "model", None),
        cli_sub_model=getattr(args, "sub_model", None),
        cli_trust_agent=bool(getattr(args, "trust_agent", False)),
    )
    if validate_executables:
        validate_agent_executables(eff_settings, check_main=check_main_executable)
    return eff_settings, workspace_dir, work_dir, response_style, project_cfg


def _run_duplex_tui(settings: Settings, args: argparse.Namespace) -> None:
    try:
        settings, workspace_dir, resolved_work_dir, response_style, project_cfg = (
            resolve_cli_runtime(
                settings,
                args,
                validate_executables=True,
                check_main_executable=False,
            )
        )
    except (AgentSelectionError, WorkDirError, ProjectConfigError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

    api_key = (
        settings.gemini_api_key.strip()
        or os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )
    if not api_key:
        print(
            "エラー: GEMINI_API_KEY が設定されていません。"
            ".env に GEMINI_API_KEY=... を追加するか、環境変数で指定してください。",
            file=sys.stderr,
        )
        raise SystemExit(2)

    from ..duplex import DuplexOrchestrator

    orchestrator = DuplexOrchestrator(
        settings,
        use_mic=not args.no_mic,
        workspace_dir=workspace_dir,
        work_dir=resolved_work_dir,
        response_style=response_style,
        project_config=project_cfg,
        mic_device=args.device,
        gemini_model=getattr(args, "duplex_model", None),
        gemini_voice=getattr(args, "duplex_voice", None),
    )
    app_cls = AmbientFaceApp if args.face else AmbientDebugApp
    app = app_cls(
        settings,
        use_camera=False,
        use_mic=not args.no_mic,
        workspace_dir=workspace_dir,
        work_dir=resolved_work_dir,
        response_style=response_style,
        project_config=project_cfg,
        mic_device=args.device,
        orchestrator=orchestrator,
    )
    app.run()


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings()

    if args.command == "duplex":
        _run_duplex_tui(settings, args)
        return

    if args.command == "run":
        if getattr(args, "duplex", False):
            _run_duplex_tui(settings, args)
            return
        try:
            settings, workspace_dir, resolved_work_dir, response_style, project_cfg = (
                resolve_cli_runtime(settings, args, validate_executables=True)
            )
        except (AgentSelectionError, WorkDirError, ProjectConfigError) as exc:
            print(f"エラー: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        if getattr(args, "phone", False):
            from ..phone import TailscaleError, run_phone_bridge

            try:
                asyncio.run(
                    run_phone_bridge(
                        settings,
                        use_mic=not args.no_mic,
                        workspace_dir=workspace_dir,
                        work_dir=resolved_work_dir,
                        response_style=response_style,
                        project_config=project_cfg,
                        claude_session_id=args.session,
                        reset_session=args.new_session,
                        phone_port=args.phone_port,
                    )
                )
            except TailscaleError as exc:
                print(f"エラー: {exc}", file=sys.stderr)
                raise SystemExit(2) from None
            except KeyboardInterrupt:
                print("\n終了しました。")
            return
        app_cls = AmbientFaceApp if args.face else AmbientDebugApp
        app = app_cls(
            settings,
            use_camera=not args.no_camera,
            use_mic=not args.no_mic,
            workspace_dir=workspace_dir,
            work_dir=resolved_work_dir,
            response_style=response_style,
            project_config=project_cfg,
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
    elif args.command == "db-recent":
        asyncio.run(_run_db_recent(settings, minutes=args.minutes, limit=args.limit))
    elif args.command == "db-search":
        asyncio.run(_run_db_search(settings, query=args.query, limit=args.limit))
    elif args.command == "diag-turns":
        trace_path = (
            Path(os.path.abspath(os.path.expanduser(args.trace_file)))
            if args.trace_file
            else resolve_app_path(settings.turn_trace_path)
        )
        records = read_recent_traces(
            trace_path,
            last=args.last,
            event_types=set(args.event_types) if args.event_types else None,
            outcome=args.outcome,
            errors_only=bool(args.errors),
        )
        if args.fixture:
            fixtures = [export_replay_fixture(r) for r in records]
            print(json.dumps(fixtures, ensure_ascii=False, indent=2))
        elif args.as_json:
            print(json.dumps(records, ensure_ascii=False, indent=2))
        else:
            print(format_trace_summary(records))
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
        try:
            settings, _workspace_dir, resolved_work_dir, response_style, project_cfg = (
                resolve_cli_runtime(settings, args, validate_executables=False)
            )
        except (AgentSelectionError, WorkDirError, ProjectConfigError) as exc:
            print(f"エラー: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        asyncio.run(
            _check_all(
                settings,
                skip_claude=getattr(args, "skip_claude", False),
                work_dir=resolved_work_dir,
                response_style=response_style,
                project_config=project_cfg,
            )
        )
