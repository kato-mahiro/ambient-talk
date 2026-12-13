"""Environment and API connectivity checks (`ambient-talk check`)."""

from __future__ import annotations

import time
from pathlib import Path

import aiomysql

from ..agents.acp_transport import AcpUnsafeConfigError, build_agent_launch
from ..agents.claude_session import run_claude_probe
from ..agents.instructions import ProjectConfig, ResponseStyle
from ..agents.jev import JevClient
from ..agents.presets import (
    AgentSelectionError,
    describe_configured_agents,
    effective_acp_main_command,
    effective_acp_sub_command,
    validate_agent_executables,
)
from ..agents.workspace import resolve_app_path
from ..config import Settings
from ..reading import to_hiragana_reading
from ..stt.macos_aec import (
    MacosAecUnavailableError,
    detect_platform_aec_summary,
    ensure_vpio_dylib,
)
from ..stt.soniox import probe_soniox
from ..tts.gateway import GatewayTtsClient
from ..tts.kokoro import KokoroTtsClient
from ..tts.supertonic import SupertonicTtsClient
from ..tts.voicevox import VoicevoxClient


async def _check_all(
    settings: Settings,
    *,
    skip_claude: bool = False,
    work_dir: Path | None = None,
    response_style: ResponseStyle | None = None,
    project_config: ProjectConfig | None = None,
) -> None:
    print("=== Ambient Talk Environment & Connectivity Check ===\n")
    if work_dir is not None:
        print(f"[INFO] Target directory: {work_dir}")
    if response_style is not None:
        scope = "project override" if response_style.is_project_override else "default"
        print(f"[INFO] Response style ({scope}): {response_style.source}")
    if project_config is not None:
        sources = ", ".join(project_config.sources) if project_config.sources else "none"
        print(f"[INFO] Project policy/config: {sources}")

    aec_key, aec_desc = detect_platform_aec_summary(
        macos_aec_enabled=bool(getattr(settings, "macos_aec_enabled", True))
    )
    if aec_key == "macos:vpio":
        try:
            dylib = ensure_vpio_dylib()
            print(f"[OK]   AEC: {aec_desc} (bridge={dylib.name})")
        except MacosAecUnavailableError as exc:
            print(f"[WARN] AEC: {aec_desc} not ready ({exc})")
    elif aec_key == "linux:pipewire":
        print(f"[OK]   AEC: {aec_desc}")
    else:
        print(f"[INFO] AEC: {aec_desc}")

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
            kk = KokoroTtsClient(models_dir=resolve_app_path(settings.models_dir), voice=settings.kokoro_voice)
            ver = await kk.version()
        else:
            st = SupertonicTtsClient(
                models_dir=resolve_app_path(settings.models_dir),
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

    # 6. Configured Agents & CLI check
    main_label, sub_label = describe_configured_agents(settings)
    print(f"[INFO] Agents: main={main_label} / sub={sub_label}")
    try:
        validate_agent_executables(settings)
        print(f"[OK]   Agent executables: ready (main={main_label}, sub={sub_label})")
    except AgentSelectionError as exc:
        print(f"[FAIL] Agent executables: {exc}")

    for role_name, backend_name, acp_cmd in (
        ("main", settings.main_backend, effective_acp_main_command(settings)),
        ("sub", settings.sub_backend, effective_acp_sub_command(settings)),
    ):
        if (backend_name or "").strip().lower() == "acp":
            try:
                build_agent_launch(
                    acp_cmd,
                    force_ask=settings.acp_force_ask,
                    trust_unverified=settings.acp_trust_unverified_agent,
                )
                print(f"[OK]   ACP launch ({role_name}): {acp_cmd}")
            except AcpUnsafeConfigError as exc:
                print(f"[WARN] ACP launch ({role_name}): {exc}")

    if skip_claude:
        print("[SKIP] Claude Code CLI: skipped by flag")
    elif settings.main_backend.strip().lower() != "claude":
        print(f"[SKIP] Claude Code CLI probe: main backend is {main_label}")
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
