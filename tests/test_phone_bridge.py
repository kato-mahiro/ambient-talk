"""Unit tests for the Tailscale HTTPS + WebRTC phone bridge."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import av
import numpy as np
import pytest
from aiortc import RTCConfiguration, RTCPeerConnection

from ambient_talk.cli import build_parser
from ambient_talk.phone.audio import (
    OUT_FRAME_SAMPLES,
    OUT_SAMPLE_RATE,
    PhoneDuplex,
    consume_remote_audio_track,
)
from ambient_talk.phone.server import PhoneBridgeServer
from ambient_talk.phone.tailscale import (
    TailscaleError,
    parse_tailscale_status,
    parse_used_serve_ports,
    pick_serve_port,
    render_qr_terminal,
)
from ambient_talk.tts.sound_cues import SoundCuePlayer


def test_tailscale_status_port_picking_and_qr() -> None:
    status = {
        "BackendState": "Running",
        "TailscaleIPs": ["100.64.0.10"],
        "Self": {"DNSName": "demo-host.tail1234.ts.net."},
        "CertDomains": ["demo-host.tail1234.ts.net"],
    }
    info = parse_tailscale_status(status)
    assert info.dns_name == "demo-host.tail1234.ts.net"
    assert info.tailscale_ips == ["100.64.0.10"]
    assert info.cert_domains == ["demo-host.tail1234.ts.net"]

    serve_json = {
        "TCP": {"443": {"HTTPS": True}, "9443": {"HTTPS": True}},
        "Web": {"demo-host.tail1234.ts.net:443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:8787"}}}},
    }
    used = parse_used_serve_ports(serve_json)
    assert used == {443, 9443}
    assert pick_serve_port(None, used) == 8443
    assert pick_serve_port(None, used | {8443}) == 8444
    assert pick_serve_port(8500, used) == 8500
    with pytest.raises(TailscaleError):
        pick_serve_port(9443, used)

    qr = render_qr_terminal("https://demo-host.tail1234.ts.net:8443/?token=abc123")
    assert len(qr.splitlines()) >= 10


def test_phone_duplex_mic_mute_and_sound_cue() -> None:
    duplex = PhoneDuplex()
    duplex.set_connected(True)

    raw = (np.arange(640, dtype=np.int16) * 5).tobytes()
    duplex.push_mic_16k_pcm(raw)
    got = duplex.read_mic_16k_pcm(80)
    assert got == raw

    # Muted mic still feeds silence of matching length (keeps STT stream alive without leaking audio).
    duplex.set_muted(True)
    duplex.push_mic_16k_pcm(raw)
    muted_got = duplex.read_mic_16k_pcm(80)
    assert len(muted_got) == len(raw)
    assert muted_got == bytes(len(raw))

    # SoundCuePlayer routed into PhoneDuplex mixes into the outgoing speaker frame.
    cues = SoundCuePlayer(enabled=True, volume=0.3, on_samples=duplex.enqueue_cue)
    assert cues.play("heard") is True
    frame = duplex.pull_speaker_frame(OUT_FRAME_SAMPLES)
    assert frame.shape == (OUT_FRAME_SAMPLES,)
    assert float(np.max(np.abs(frame))) > 0.01

    duplex.set_connected(False)
    assert duplex.read_mic_16k_pcm(80) == b""


def test_phone_duplex_play_blocking_progress_and_barge_in() -> None:
    duplex = PhoneDuplex()
    duplex.set_connected(True)

    # 120 ms of 24 kHz sine wave -> should play out via pull_speaker_frame and hit progress 1.0
    t = np.linspace(0.0, 0.12, int(24000 * 0.12), endpoint=False, dtype=np.float32)
    wave_in = 0.5 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    progress_vals: list[float] = []

    def _consumer() -> None:
        for _ in range(15):
            duplex.pull_speaker_frame(OUT_FRAME_SAMPLES)
            time.sleep(0.005)

    consumer = threading.Thread(target=_consumer, daemon=True)
    consumer.start()
    duplex.play_blocking(wave_in, 24000, on_progress=progress_vals.append)
    consumer.join(timeout=2.0)
    assert progress_vals and progress_vals[-1] >= 0.99

    # Barge-in stop_event halts immediately and zeroes the next pulled speaker frame
    long_wave = np.full(48000, 0.4, dtype=np.float32)
    stop_ev = threading.Event()
    started = time.monotonic()

    def _stop_soon() -> None:
        time.sleep(0.03)
        stop_ev.set()

    threading.Thread(target=_stop_soon, daemon=True).start()
    duplex.play_blocking(long_wave, 48000, stop_event=stop_ev)
    assert (time.monotonic() - started) < 0.4
    after = duplex.pull_speaker_frame(OUT_FRAME_SAMPLES)
    assert float(np.max(np.abs(after))) == 0.0


@pytest.mark.asyncio
async def test_webrtc_tracks_roundtrip_resampling() -> None:
    duplex = PhoneDuplex()
    duplex.set_connected(True)
    out_track = duplex.create_output_track()
    frame = await out_track.recv()
    assert frame.sample_rate == OUT_SAMPLE_RATE
    assert frame.samples == OUT_FRAME_SAMPLES

    # Feed two 48 kHz mono s16 frames through consume_remote_audio_track -> 16 kHz int16 PCM in duplex
    class _FakeRemoteTrack:
        def __init__(self) -> None:
            self._left = 2

        async def recv(self) -> av.AudioFrame:
            if self._left <= 0:
                raise EOFError("done")
            self._left -= 1
            data = np.full((1, 960), 1000, dtype=np.int16)
            f = av.AudioFrame.from_ndarray(data, format="s16", layout="mono")
            f.sample_rate = 48000
            return f

    await consume_remote_audio_track(_FakeRemoteTrack(), duplex)
    pcm16 = duplex.read_mic_16k_pcm(80)
    assert len(pcm16) >= 640
    samples = np.frombuffer(pcm16, dtype=np.int16)
    assert int(np.mean(samples)) > 500


@pytest.mark.asyncio
async def test_phone_bridge_server_auth_ws_and_webrtc_offer() -> None:
    duplex = PhoneDuplex()
    orch = SimpleNamespace(
        active_permission=None,
        _pending_subagent_confirm=None,
        submit_manual_text=AsyncMock(),
        barge_in_stop=AsyncMock(),
        toggle_mode=AsyncMock(),
        resolve_permission=AsyncMock(),
        get_status=lambda: SimpleNamespace(
            mode="ACTIVE",
            soniox_connected=True,
            tts_speaking=False,
            claude_main_busy=False,
            tasks=[],
            pending_permission=None,
            work_dir_name="demo-repo",
            main_agent_label="claude",
        ),
    )
    server = PhoneBridgeServer(duplex=duplex, orchestrator=orch, token="secret-token")
    port = await server.start(host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{port}"

    try:
        async with aiohttp.ClientSession() as client:
            # Unauthorized requests must be rejected with 403
            async with client.get(f"{base}/") as r:
                assert r.status == 403
            async with client.post(f"{base}/api/offer", json={"sdp": "", "type": "offer"}) as r:
                assert r.status == 403

            # Authorized HTML page succeeds and sets cookie
            async with client.get(f"{base}/?token=secret-token") as r:
                assert r.status == 200
                text = await r.text()
                assert "face-canvas" in text

            # WebSocket receives init + dispatches commands to orchestrator
            server.push_chat("ai", "AI", "こんにちは")
            async with client.ws_connect(f"ws://127.0.0.1:{port}/ws?token=secret-token") as ws:
                init_msg = await ws.receive_json(timeout=2.0)
                assert init_msg["type"] == "init"
                assert init_msg["state"]["work_dir_name"] == "demo-repo"
                assert any("こんにちは" in m["text"] for m in init_msg["messages"])

                await ws.send_json({"type": "text", "text": "テスト発話"})
                await ws.send_json({"type": "stop_tts"})
                await ws.send_json({"type": "toggle_mode"})
                await ws.send_json({"type": "approve", "allow": True})
                await ws.send_json({"type": "mute", "muted": True})
                await ws.send_json({"type": "ping"})
                pong = await ws.receive_json(timeout=2.0)
                while pong.get("type") != "pong":
                    pong = await ws.receive_json(timeout=2.0)

            orch.submit_manual_text.assert_awaited_once_with("テスト発話")
            orch.barge_in_stop.assert_awaited_once()
            orch.toggle_mode.assert_awaited_once()
            orch.resolve_permission.assert_awaited_once_with(True, source="phone", speak_ack=True)
            assert duplex.muted is True

            # Real WebRTC SDP offer/answer exchange via /api/offer
            client_pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
            client_pc.addTransceiver("audio", direction="sendrecv")
            offer = await client_pc.createOffer()
            await client_pc.setLocalDescription(offer)
            try:
                async with client.post(
                    f"{base}/api/offer",
                    headers={"X-Phone-Token": "secret-token"},
                    json={"sdp": client_pc.localDescription.sdp, "type": client_pc.localDescription.type},
                ) as r:
                    assert r.status == 200
                    ans = await r.json()
                    assert ans["type"] == "answer"
                    assert "m=audio" in ans["sdp"]
            finally:
                await client_pc.close()
    finally:
        await server.stop()


def test_cli_parses_phone_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(["run", "--phone", "--phone-port", "8445"])
    assert args.command == "run"
    assert args.phone is True
    assert args.phone_port == 8445


@pytest.mark.asyncio
async def test_phone_bridge_vision_assets_and_visual_scene_ws(tmp_path: Path) -> None:
    duplex = PhoneDuplex()
    update_visual = MagicMock()
    orch = SimpleNamespace(
        active_permission=None,
        _pending_subagent_confirm=None,
        submit_manual_text=AsyncMock(),
        barge_in_stop=AsyncMock(),
        toggle_mode=AsyncMock(),
        resolve_permission=AsyncMock(),
        update_external_visual_scene=update_visual,
        get_status=lambda: SimpleNamespace(
            mode="ACTIVE",
            soniox_connected=True,
            tts_speaking=False,
            claude_main_busy=False,
            tasks=[],
            pending_permission=None,
            work_dir_name="demo-repo",
            main_agent_label="claude",
        ),
    )
    # Pre-populate a fake cached JS asset to verify same-origin serving without hitting network.
    cached = tmp_path / "web" / "mediapipe" / "vision_bundle.mjs"
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text("export const ok = true;\n", encoding="utf-8")

    server = PhoneBridgeServer(
        duplex=duplex,
        orchestrator=orch,
        token="secret-token",
        models_dir=tmp_path,
    )
    port = await server.start(host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{port}"
    try:
        async with aiohttp.ClientSession() as client:
            # Unauthorized asset fetch -> 403
            async with client.get(f"{base}/vision-assets/vision_bundle.mjs") as r:
                assert r.status == 403
            # Disallowed path / traversal -> 404
            async with client.get(f"{base}/vision-assets/../secret.txt?token=secret-token") as r:
                assert r.status == 404
            # Allowed cached asset -> 200 with JS content-type and long cache header
            async with client.get(f"{base}/vision-assets/vision_bundle.mjs?token=secret-token") as r:
                assert r.status == 200
                assert "javascript" in r.headers.get("Content-Type", "")
                assert "immutable" in r.headers.get("Cache-Control", "")
                assert "export const ok" in await r.text()

            # WebSocket visual_scene message forwards structured VisualScene and clears on disconnect
            async with client.ws_connect(f"ws://127.0.0.1:{port}/ws?token=secret-token") as ws:
                _init = await ws.receive_json(timeout=2.0)
                await ws.send_json(
                    {
                        "type": "visual_scene",
                        "scene": {
                            "source": "phone",
                            "camera_active": True,
                            "people": [
                                {"id": "person_1", "x_norm": 0.22, "yaw_deg": 30.0, "body_facing": "right"},
                                {"id": "person_2", "x_norm": 0.78, "yaw_deg": -30.0, "body_facing": "left"},
                            ],
                        },
                    }
                )
                await ws.send_json({"type": "ping"})
                pong = await ws.receive_json(timeout=2.0)
                while pong.get("type") != "pong":
                    pong = await ws.receive_json(timeout=2.0)

            # First call received the parsed VisualScene with inferred facing_each_other relation
            assert update_visual.call_count >= 2
            first_scene = update_visual.call_args_list[0].args[0]
            assert first_scene is not None
            assert "facing_each_other" in first_scene.relations
            # Disconnect cleared the external visual scene with None
            assert update_visual.call_args_list[-1].args[0] is None
    finally:
        await server.stop()
