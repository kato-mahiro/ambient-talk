"""Headless CLI runner for ``ambient-talk run --phone``."""

from __future__ import annotations

import asyncio
import signal
import sys
from pathlib import Path

from ..agents.instructions import ProjectConfig, ResponseStyle
from ..agents.workspace import resolve_app_path
from ..config import Settings
from ..runtime.orchestrator import AmbientOrchestrator
from .audio import PhoneDuplex
from .server import PhoneBridgeServer
from .tailscale import TailscaleServeHandle, render_qr_terminal


async def run_phone_bridge(
    settings: Settings,
    *,
    use_mic: bool = True,
    workspace_dir: Path | None = None,
    work_dir: Path | None = None,
    response_style: ResponseStyle | None = None,
    project_config: ProjectConfig | None = None,
    claude_session_id: str | None = None,
    reset_session: bool = False,
    phone_port: int | None = None,
) -> None:
    """Start the Tailscale HTTPS phone bridge, print a QR code, and run the orchestrator."""

    def _print_log(line: str) -> None:
        print(line, flush=True)

    duplex = PhoneDuplex()
    server = PhoneBridgeServer(
        duplex=duplex,
        models_dir=resolve_app_path(settings.models_dir),
        on_log=_print_log,
    )
    ts_handle = TailscaleServeHandle()
    orch: AmbientOrchestrator | None = None

    try:
        local_port = await server.start(host="127.0.0.1", port=0)
        base_url = await ts_handle.start(local_port=local_port, https_port=phone_port)
        connect_url = f"{base_url}/?token={server.token}"

        qr = render_qr_terminal(connect_url)
        print("", flush=True)
        print("============================================================", flush=True)
        print("  ambient-talk phone bridge (Tailscale HTTPS + WebRTC)", flush=True)
        print("============================================================", flush=True)
        print(qr, flush=True)
        print("", flush=True)
        print(f"  URL  : {connect_url}", flush=True)
        print(f"  PORT : https={ts_handle.https_port} -> 127.0.0.1:{local_port}", flush=True)
        print("  スマホで QR コードを読み取り、「通話をつなぐ」をタップしてください。", flush=True)
        print("  終了: Ctrl+C (Tailscale Serve の一時ポートも自動解除されます)", flush=True)
        print("============================================================", flush=True)
        print("", flush=True)

        orch = AmbientOrchestrator(
            settings,
            use_camera=False,
            use_mic=use_mic,
            workspace_dir=workspace_dir,
            work_dir=work_dir,
            response_style=response_style,
            project_config=project_config,
            claude_session_id=claude_session_id,
            reset_session=reset_session,
            external_duplex=duplex,
            on_log=_print_log,
            on_live_stt=server.push_live_stt,
            on_chat=server.push_chat,
        )
        server.attach_orchestrator(orch)
        await orch.start()

        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except NotImplementedError:
                pass

        await stop_event.wait()
        print("\n[PHONE] 終了シグナルを受信しました。停止処理中...", flush=True)
    finally:
        if orch is not None:
            try:
                await orch.stop()
            except Exception as exc:
                print(f"[WARN] orchestrator 停止中にエラー: {exc}", file=sys.stderr, flush=True)
        try:
            await server.stop()
        except Exception as exc:
            print(f"[WARN] phone server 停止中にエラー: {exc}", file=sys.stderr, flush=True)
        try:
            await ts_handle.stop()
        except Exception as exc:
            print(f"[WARN] tailscale serve 停止中にエラー: {exc}", file=sys.stderr, flush=True)
        print("[PHONE] クリーンに終了しました。", flush=True)
