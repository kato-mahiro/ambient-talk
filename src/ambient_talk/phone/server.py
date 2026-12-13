"""HTTP / WebSocket / WebRTC signaling server for the mobile Face bridge."""

from __future__ import annotations

import asyncio
import hmac
import json
import secrets
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from aiohttp import WSMsgType, web
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from ..perception.models import MODELS_DIR, PHONE_VISION_ASSETS, ensure_phone_vision_asset
from ..perception.scene import VisualScene
from ..tui.face_art import (
    STATE_COLORS,
    STATE_LABELS,
    ChatMessage,
    append_chat,
    state_from_snapshot,
)
from .audio import PhoneDuplex, consume_remote_audio_track

STATIC_DIR = Path(__file__).resolve().parent / "static"
LISTEN_STALE_SEC = 8.0
AUTH_COOKIE_NAME = "at_phone_token"


class PhoneBridgeServer:
    """Serves the mobile Face UI, WebSocket control channel, and WebRTC audio endpoint.

    Enforces a per-launch random token and single-active-client semantics (a newly connecting
    client cleanly supersedes the previous one so page reloads / reconnects just work).
    """

    def __init__(
        self,
        *,
        duplex: PhoneDuplex,
        orchestrator: Any | None = None,
        token: str | None = None,
        models_dir: Path | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.duplex = duplex
        self.orchestrator = orchestrator
        self.token = token or secrets.token_urlsafe(24)
        self._models_dir = models_dir or MODELS_DIR
        self._on_log = on_log

        self._app = web.Application()
        self._app.router.add_get("/", self._handle_index)
        self._app.router.add_get("/ws", self._handle_ws)
        self._app.router.add_post("/api/offer", self._handle_offer)
        self._app.router.add_get("/vision-assets/{asset:.*}", self._handle_vision_asset)
        self._app.router.add_get("/healthz", self._handle_healthz)

        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self.local_port: int = 0

        self._loop: asyncio.AbstractEventLoop | None = None
        self._active_ws: web.WebSocketResponse | None = None
        self._active_pc: RTCPeerConnection | None = None
        self._remote_audio_task: asyncio.Task[None] | None = None
        self._state_task: asyncio.Task[None] | None = None

        self._chat: list[ChatMessage] = []
        self._live_stt: str = ""
        self._live_stt_ts: float = 0.0
        self._last_state_json: str = ""
        self._phone_camera_active: bool = False

    def attach_orchestrator(self, orchestrator: Any) -> None:
        self.orchestrator = orchestrator

    def _log(self, msg: str) -> None:
        if self._on_log is not None:
            try:
                self._on_log(msg)
            except Exception:
                pass

    def _is_authorized(self, request: web.Request) -> bool:
        candidate = (
            request.query.get("token")
            or request.headers.get("X-Phone-Token")
            or request.cookies.get(AUTH_COOKIE_NAME)
            or ""
        )
        return bool(candidate) and hmac.compare_digest(candidate, self.token)

    async def start(self, *, host: str = "127.0.0.1", port: int = 0) -> int:
        self._loop = asyncio.get_running_loop()
        self.duplex.bind_loop(self._loop)
        self._runner = web.AppRunner(self._app, access_log=None)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, host=host, port=port)
        await self._site.start()
        sockets = self._site._server.sockets if self._site._server else ()  # type: ignore[union-attr]
        if sockets:
            self.local_port = int(sockets[0].getsockname()[1])
        else:
            self.local_port = port
        self._state_task = asyncio.create_task(self._state_poll_loop())
        return self.local_port

    async def stop(self) -> None:
        if self._state_task is not None:
            self._state_task.cancel()
            try:
                await self._state_task
            except asyncio.CancelledError:
                pass
            self._state_task = None
        await self._close_peer()
        if self._active_ws is not None and not self._active_ws.closed:
            await self._active_ws.close()
        self._active_ws = None
        self.duplex.stop()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None

    async def _close_peer(self) -> None:
        task = self._remote_audio_task
        self._remote_audio_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        pc = self._active_pc
        self._active_pc = None
        self.duplex.set_connected(False)
        if pc is not None:
            try:
                await pc.close()
            except Exception:
                pass

    # ---- Orchestrator hooks (thread-safe) --------------------------------------------------

    def push_chat(self, role: str, speaker: str, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            append_chat(self._chat, role, speaker, cleaned, max_messages=60)
            return

        def _apply() -> None:
            append_chat(self._chat, role, speaker, cleaned, max_messages=60)
            asyncio.create_task(self._send_ws({"type": "chat_sync", "messages": self._serialize_chat()}))

        loop.call_soon_threadsafe(_apply)

    def push_live_stt(self, text: str) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            self._live_stt = text
            self._live_stt_ts = time.monotonic() if text else 0.0
            return

        def _apply() -> None:
            self._live_stt = text
            self._live_stt_ts = time.monotonic() if text else 0.0
            asyncio.create_task(self._send_ws({"type": "live_stt", "text": text}))

        loop.call_soon_threadsafe(_apply)

    def _serialize_chat(self) -> list[dict[str, Any]]:
        return [
            {
                "role": m.role,
                "speaker": m.speaker,
                "text": m.text,
                "ts": time.strftime("%H:%M", time.localtime(m.ts)),
            }
            for m in self._chat[-60:]
        ]

    def _build_state_payload(self) -> dict[str, Any]:
        now = time.monotonic()
        live = self._live_stt if (self._live_stt and (now - self._live_stt_ts) <= LISTEN_STALE_SEC) else ""
        orch = self.orchestrator
        if orch is None:
            face_state = "idle"
            return {
                "type": "state",
                "face_state": face_state,
                "label": STATE_LABELS[state_from_snapshot(_DummySnapshot(), listening=False)],
                "colors": list(STATE_COLORS[state_from_snapshot(_DummySnapshot(), listening=False)]),
                "mode": "ACTIVE",
                "soniox_connected": False,
                "tts_speaking": False,
                "busy": False,
                "running_tasks": [],
                "pending_permission": None,
                "live_stt": live,
                "muted": self.duplex.muted,
                "phone_connected": self.duplex.connected,
                "camera_active": self._phone_camera_active,
                "visual_summary": "",
                "work_dir_name": "",
                "main_agent_label": "",
            }
        st = orch.get_status()
        get_scene = getattr(orch, "get_visual_scene", None)
        v_scene = get_scene(window_sec=2.5) if callable(get_scene) else None
        fs = state_from_snapshot(st, listening=bool(live) and not st.tts_speaking)
        border_c, pupil_c = STATE_COLORS[fs]
        perm = st.pending_permission
        perm_payload = None
        if perm is not None:
            perm_payload = {
                "id": getattr(perm, "request_id", ""),
                "tool_name": getattr(perm, "tool_name", ""),
                "summary": getattr(perm, "summary", "") or getattr(perm, "detail", ""),
                "task_goal": getattr(perm, "task_goal", ""),
            }
        running_tasks = [
            {
                "id": getattr(t, "task_id", ""),
                "goal": getattr(t, "goal", ""),
                "phase": getattr(t, "phase", ""),
            }
            for t in getattr(st, "tasks", [])
            if getattr(t, "status", "") == "running"
        ]
        return {
            "type": "state",
            "face_state": fs.value,
            "label": STATE_LABELS[fs],
            "colors": [border_c, pupil_c],
            "mode": st.mode,
            "soniox_connected": bool(st.soniox_connected),
            "tts_speaking": bool(st.tts_speaking),
            "busy": bool(st.claude_main_busy),
            "running_tasks": running_tasks,
            "pending_permission": perm_payload,
            "live_stt": live,
            "muted": self.duplex.muted,
            "phone_connected": self.duplex.connected,
            "camera_active": bool(v_scene.camera_active) if v_scene is not None else self._phone_camera_active,
            "visual_summary": v_scene.summary if (v_scene is not None and v_scene.camera_active) else "",
            "work_dir_name": st.work_dir_name,
            "main_agent_label": st.main_agent_label,
        }

    async def _send_ws(self, payload: dict[str, Any]) -> None:
        ws = self._active_ws
        if ws is None or ws.closed:
            return
        try:
            await ws.send_json(payload)
        except Exception:
            pass

    async def _state_poll_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(0.2)
                if self._active_ws is None or self._active_ws.closed:
                    continue
                payload = self._build_state_payload()
                encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
                if encoded != self._last_state_json:
                    self._last_state_json = encoded
                    await self._send_ws(payload)
        except asyncio.CancelledError:
            return

    # ---- HTTP / WebSocket handlers ---------------------------------------------------------

    async def _handle_healthz(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "phone_connected": self.duplex.connected})

    async def _handle_vision_asset(self, request: web.Request) -> web.StreamResponse:
        if not self._is_authorized(request):
            return web.Response(status=403, text="Forbidden")
        asset = str(request.match_info.get("asset") or "").lstrip("/")
        if asset not in PHONE_VISION_ASSETS:
            return web.Response(status=404, text="Not found")
        try:
            path = await asyncio.to_thread(
                ensure_phone_vision_asset,
                asset,
                models_dir=self._models_dir,
            )
        except Exception as exc:
            self._log(f"[PHONE CAM WARN] ビジョンモデル取得失敗 ({asset}): {exc}")
            return web.Response(status=502, text=f"Failed to fetch asset: {exc}")

        if asset.endswith((".mjs", ".js")):
            ctype = "application/javascript"
        elif asset.endswith(".wasm"):
            ctype = "application/wasm"
        else:
            ctype = "application/octet-stream"
        resp = web.FileResponse(path=path, headers={"Cache-Control": "public, max-age=31536000, immutable"})
        resp.content_type = ctype
        return resp

    async def _handle_index(self, request: web.Request) -> web.Response:
        if not self._is_authorized(request):
            return web.Response(status=403, text="Forbidden: valid token required")
        html_path = STATIC_DIR / "index.html"
        html = html_path.read_text(encoding="utf-8")
        resp = web.Response(text=html, content_type="text/html")
        resp.set_cookie(
            AUTH_COOKIE_NAME,
            self.token,
            httponly=True,
            samesite="Strict",
            secure=(request.scheme == "https" or request.headers.get("X-Forwarded-Proto") == "https"),
        )
        return resp

    async def _handle_offer(self, request: web.Request) -> web.Response:
        if not self._is_authorized(request):
            return web.Response(status=403, text="Forbidden")
        try:
            body = await request.json()
            sdp = str(body["sdp"])
            sdp_type = str(body["type"])
        except Exception:
            return web.json_response({"error": "invalid offer payload"}, status=400)

        await self._close_peer()

        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        self._active_pc = pc
        pc.addTrack(self.duplex.create_output_track())

        @pc.on("track")
        def _on_track(track: Any) -> None:
            if getattr(track, "kind", "") != "audio":
                return
            self._log("[PHONE] スマホマイク音声トラックを受信しました")
            if self._remote_audio_task is not None and not self._remote_audio_task.done():
                self._remote_audio_task.cancel()
            self._remote_audio_task = asyncio.create_task(
                consume_remote_audio_track(track, self.duplex, on_log=self._log)
            )

        @pc.on("connectionstatechange")
        async def _on_conn_state() -> None:
            state = pc.connectionState
            self._log(f"[PHONE] WebRTC 状態: {state}")
            if state == "connected":
                self.duplex.set_connected(True)
                self._last_state_json = ""
            elif state in ("failed", "closed"):
                if self._active_pc is pc:
                    self.duplex.set_connected(False)
                    self._last_state_json = ""

        @pc.on("iceconnectionstatechange")
        async def _on_ice_state() -> None:
            if pc.iceConnectionState == "disconnected" and self._active_pc is pc:
                # Give transient mobile handoffs a moment before dropping audio.
                await asyncio.sleep(3.0)
                if self._active_pc is pc and pc.iceConnectionState in ("disconnected", "failed", "closed"):
                    self.duplex.set_connected(False)
                    self._last_state_json = ""

        try:
            await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=sdp_type))
            answer = await pc.createAnswer()
            await pc.setLocalDescription(answer)
            # Wait briefly for host ICE candidates (including Tailscale 100.x.y.z) to finish gathering.
            gather_deadline = asyncio.get_running_loop().time() + 2.0
            while pc.iceGatheringState != "complete" and asyncio.get_running_loop().time() < gather_deadline:
                await asyncio.sleep(0.05)
        except Exception as exc:
            self._log(f"[PHONE WARN] WebRTC offer 処理失敗: {exc}")
            await self._close_peer()
            return web.json_response({"error": str(exc)}, status=500)

        assert pc.localDescription is not None
        return web.json_response(
            {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}
        )

    async def _handle_ws(self, request: web.Request) -> web.StreamResponse:
        if not self._is_authorized(request):
            return web.Response(status=403, text="Forbidden")

        ws = web.WebSocketResponse(heartbeat=20.0)
        await ws.prepare(request)

        prev_ws = self._active_ws
        self._active_ws = ws
        if prev_ws is not None and not prev_ws.closed:
            await prev_ws.close(code=4000, message=b"superseded by newer client")

        self._log("[PHONE] スマホ画面 (WebSocket) が接続しました")
        self._last_state_json = ""
        await self._send_ws(
            {
                "type": "init",
                "state": self._build_state_payload(),
                "messages": self._serialize_chat(),
            }
        )

        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    await self._handle_ws_command(msg.data)
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            if self._active_ws is ws:
                self._active_ws = None
                if self._phone_camera_active:
                    self._phone_camera_active = False
                    if self.orchestrator is not None and hasattr(self.orchestrator, "update_external_visual_scene"):
                        self.orchestrator.update_external_visual_scene(None)
                self._log("[PHONE] スマホ画面 (WebSocket) が切断しました")
        return ws

    async def _handle_ws_command(self, raw: str) -> None:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return
        if not isinstance(data, dict):
            return
        cmd = str(data.get("type") or "")
        orch = self.orchestrator

        if cmd == "ping":
            await self._send_ws({"type": "pong"})
            return
        if cmd == "mute":
            muted = bool(data.get("muted", False))
            self.duplex.set_muted(muted)
            self._last_state_json = ""
            self._log(f"[PHONE] マイクミュート: {'ON' if muted else 'OFF'}")
            return
        if cmd == "hangup":
            await self._close_peer()
            self._last_state_json = ""
            return
        if cmd == "visual_scene":
            raw_scene = data.get("scene")
            if isinstance(raw_scene, dict):
                scene = VisualScene.from_dict(raw_scene, default_source="phone")
                prev_active = self._phone_camera_active
                self._phone_camera_active = bool(scene.camera_active)
                if prev_active != self._phone_camera_active:
                    self._log(
                        f"[PHONE CAM] スマホローカル視覚認識: {'ON' if self._phone_camera_active else 'OFF'}"
                    )
                if orch is not None and hasattr(orch, "update_external_visual_scene"):
                    orch.update_external_visual_scene(scene if scene.camera_active else None)
                self._last_state_json = ""
            return
        if orch is None:
            return
        if cmd == "text":
            text = str(data.get("text") or "").strip()
            if text:
                await orch.submit_manual_text(text)
        elif cmd == "stop_tts":
            await orch.barge_in_stop()
        elif cmd == "toggle_mode":
            await orch.toggle_mode()
            self._last_state_json = ""
        elif cmd == "approve":
            allow = bool(data.get("allow", False))
            if getattr(orch, "active_permission", None) is None and getattr(orch, "_pending_subagent_confirm", None) is not None:
                await orch._resolve_subagent_confirm(allow, source="phone")
            else:
                await orch.resolve_permission(allow, source="phone", speak_ack=True)
            self._last_state_json = ""


class _DummySnapshot:
    mode = "ACTIVE"
    tts_speaking = False
    claude_main_busy = False
    pending_permission = None
    tasks: list[Any] = []
