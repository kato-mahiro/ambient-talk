"""Mechanical debug & monitoring TUI built with Textual.

Focuses on clear operational visibility:
- Braille spinners showing live liveness, Main agent, and Background tasks
- Live interim STT transcript bar + full scrollable log of transcripts and <speak> outputs
- Side panels for camera face/gaze/mouth state and background Opus task progress
- Bottom text input bar to inject simulated utterances for fast debugging
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Input, RichLog, Static

from ..agents.instructions import ProjectConfig, ResponseStyle
from ..config import Settings
from ..runtime.orchestrator import AmbientOrchestrator, StatusSnapshot

_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


class AmbientDebugApp(App[None]):
    TITLE = "ambient-talk [debug]"
    CSS = """
    Screen {
        layout: vertical;
        background: #0d1117;
        color: #e6edf3;
    }
    #status-bar {
        height: 3;
        padding: 0 1;
        background: #161b22;
        border-bottom: solid #30363d;
        content-align: left middle;
    }
    #approval-bar {
        display: none;
        height: auto;
        min-height: 3;
        padding: 0 1;
        background: #4a2c00;
        color: #ffd33d;
        border-bottom: solid #d29922;
        text-style: bold;
        content-align: left middle;
    }
    #approval-bar.visible {
        display: block;
    }
    #main-body {
        height: 1fr;
        layout: horizontal;
    }
    #left-pane {
        width: 7fr;
        height: 1fr;
        layout: vertical;
        border-right: solid #30363d;
    }
    #live-stt {
        height: 3;
        padding: 0 1;
        background: #11161d;
        border-bottom: solid #30363d;
        color: #79c0ff;
        content-align: left middle;
    }
    #event-log {
        height: 1fr;
        padding: 0 1;
        background: #0d1117;
    }
    #right-pane {
        width: 3fr;
        height: 1fr;
        layout: vertical;
        padding: 0 1;
        background: #0f141b;
    }
    .panel-title {
        height: 1;
        margin-top: 1;
        color: #8b949e;
        text-style: bold;
    }
    #faces-panel {
        height: auto;
        min-height: 6;
        padding: 0 1;
        border: solid #30363d;
        background: #161b22;
    }
    #tasks-panel {
        height: 1fr;
        padding: 0 1;
        border: solid #30363d;
        background: #161b22;
    }
    #manual-input {
        height: 3;
        dock: bottom;
        border-top: solid #30363d;
        background: #161b22;
    }
    """

    BINDINGS = [
        Binding("ctrl+m", "toggle_mode", "SLEEP/ACTIVE"),
        Binding("ctrl+s", "barge_in", "TTS停止"),
        Binding("ctrl+y", "approve_perm", "承認"),
        Binding("ctrl+n", "deny_perm", "拒否"),
        Binding("ctrl+right", "raise_asd", "ASD閾値+"),
        Binding("ctrl+left", "lower_asd", "ASD閾値-"),
        Binding("ctrl+q", "quit", "終了"),
    ]

    def __init__(
        self,
        settings: Settings,
        *,
        use_camera: bool = True,
        use_mic: bool = True,
        workspace_dir: str | Path | None = None,
        work_dir: str | Path | None = None,
        response_style: ResponseStyle | None = None,
        project_config: ProjectConfig | None = None,
        claude_session_id: str | None = None,
        reset_session: bool = False,
        mic_device: int | None = None,
        camera_index: int | None = None,
        orchestrator: Any | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings
        self._tick = 0
        if orchestrator is not None:
            self.orchestrator = orchestrator
            attach = getattr(orchestrator, "attach_ui_callbacks", None)
            if callable(attach):
                attach(
                    on_log=self._append_log_safe,
                    on_live_stt=self._update_live_stt_safe,
                    on_chat=self._on_chat_safe,
                )
        else:
            self.orchestrator = AmbientOrchestrator(
                settings,
                use_camera=use_camera,
                use_mic=use_mic,
                workspace_dir=workspace_dir,
                work_dir=work_dir,
                response_style=response_style,
                project_config=project_config,
                claude_session_id=claude_session_id,
                reset_session=reset_session,
                mic_device=mic_device,
                camera_index=camera_index,
                on_log=self._append_log_safe,
                on_live_stt=self._update_live_stt_safe,
                on_chat=self._on_chat_safe,
            )

    def compose(self) -> ComposeResult:
        yield Static("starting...", id="status-bar")
        yield Static("", id="approval-bar")
        with Horizontal(id="main-body"):
            with Vertical(id="left-pane"):
                yield Static("[LIVE STT] 待機中...", id="live-stt")
                yield RichLog(id="event-log", wrap=True, highlight=False, markup=False)
            with Vertical(id="right-pane"):
                yield Static("CAMERA / FACES", classes="panel-title")
                yield Static("(起動中...)", id="faces-panel")
                yield Static("CLAUDE / OPUS TASKS", classes="panel-title")
                yield Static("(待機中)", id="tasks-panel")
        yield Input(
            placeholder="疑似発話を手入力して Enter (Ctrl+M: SLEEP/ACTIVE, Ctrl+S: 音声停止, Ctrl+Q: 終了)",
            id="manual-input",
        )
        yield Footer()

    async def on_mount(self) -> None:
        self.set_interval(0.15, self._refresh_ui)
        self.run_worker(self.orchestrator.start(), exclusive=False)

    async def on_unmount(self) -> None:
        await self.orchestrator.stop()

    def _append_log_safe(self, text: str) -> None:
        try:
            log = self.query_one("#event-log", RichLog)
            log.write(text)
        except Exception:
            pass

    def _on_chat_safe(self, role: str, speaker: str, text: str) -> None:
        """Structured transcript hook (unused by the debug view; the face view overrides it)."""

    def _update_live_stt_safe(self, text: str) -> None:
        try:
            widget = self.query_one("#live-stt", Static)
            widget.update(f"[LIVE STT] {text}" if text else "[LIVE STT] (音声待機中...)")
        except Exception:
            pass

    def _refresh_ui(self) -> None:
        if not self.is_mounted:
            return
        self._tick = (self._tick + 1) % len(_SPINNER)
        spin = _SPINNER[self._tick]
        st = self.orchestrator.get_status()
        try:
            self._render_status_bar(st, spin)
            self._render_approval_bar(st)
            self._render_faces_panel(st)
            self._render_tasks_panel(st, spin)
        except Exception:
            pass

    def _render_approval_bar(self, st: StatusSnapshot) -> None:
        bar = self.query_one("#approval-bar", Static)
        req = st.pending_permission
        if req is None:
            bar.remove_class("visible")
            bar.update("")
            return
        bar.add_class("visible")
        bar.update(
            f"⚠️ 承認待ち [{req.task_id} / {req.reason}]: {req.detail}\n"
            "  声で「いいよ / だめ」 または Ctrl+Y(許可) / Ctrl+N(拒否)"
        )

    def _render_status_bar(self, st: StatusSnapshot, spin: str) -> None:
        if st.mode == "ACTIVE":
            mm, ss = divmod(st.active_remaining_sec, 60)
            mode_str = f"● ACTIVE ({mm:02d}:{ss:02d})"
        else:
            mode_str = "○ SLEEP"

        running_sub = sum(1 for t in st.tasks if t.status == "running")
        if st.pending_permission is not None:
            activity = f"{spin} ⚠️承認待ち"
        elif st.claude_main_busy:
            main_lbl = st.main_agent_label or self.orchestrator.main_model_label
            activity = f"{spin} MAIN:{main_lbl}生成中"
        elif st.tts_speaking:
            spk_lbl = "LIVE" if getattr(self.orchestrator, "is_duplex", False) else "TTS"
            activity = f"{spin} {spk_lbl}:発話中"
        elif running_sub > 0:
            activity = f"{spin} OPUS裏稼働x{running_sub}"
        else:
            activity = f"{spin} 待機中"

        def _dot(ok: bool, name: str) -> str:
            return f"{'🟢' if ok else '⚪'}{name}"

        if getattr(self.orchestrator, "is_duplex", False):
            conns = " ".join(
                [
                    _dot(st.soniox_connected, "LIVE"),
                    _dot(st.camera_connected, "CAM"),
                ]
            )
        else:
            conns = " ".join(
                [
                    _dot(st.soniox_connected, "STT"),
                    _dot(st.camera_connected, "CAM"),
                    _dot(st.tts_connected, "TTS"),
                    _dot(st.mysql_connected, "DB"),
                ]
            )
        dir_lbl = st.work_dir_name or getattr(self.orchestrator, "work_dir_name", "")
        dir_part = f"  |  📁 {dir_lbl}" if dir_lbl else ""
        bar = f"{mode_str}  |  {activity}  |  {conns}{dir_part}"
        self.query_one("#status-bar", Static).update(bar)

    def _render_faces_panel(self, st: StatusSnapshot) -> None:
        get_scene = getattr(self.orchestrator, "get_visual_scene", None)
        scene = get_scene(window_sec=1.5, live_speaking=True) if callable(get_scene) else None
        if scene is None or not scene.camera_active:
            if not st.camera_connected:
                self.query_one("#faces-panel", Static).update("(カメラ OFF)")
                return
            if not st.faces:
                self.query_one("#faces-panel", Static).update("検出なし (faces=0)")
                return
            lines: list[str] = [f"ASD閾値: {st.asd_threshold:+.1f} (Ctrl+←/→)"]
            for f in st.faces:
                tag = f["face_id"]
                if f.get("display_name"):
                    tag += f"({f['display_name']})"
                elif f.get("is_owner_face"):
                    tag += "(OWNER)"
                gaze = "👀CAM" if f.get("looking_at_cam") else "🙈---"
                mouth = "🗣️TALK" if f.get("mouth_moving") else "🤐----"
                asd_sc = f.get("asd_score")
                sc_txt = f"asd={asd_sc:+.2f}" if asd_sc is not None else "asd=--"
                lines.append(f"{tag}\n  {gaze} {mouth} [{f.get('distance', '?')}]\n  {sc_txt}")
            self.query_one("#faces-panel", Static).update("\n".join(lines))
            return

        lines = [
            f"👁️ {scene.summary}",
            f"ASD閾値: {st.asd_threshold:+.1f} (Ctrl+←/→)",
        ]
        if not scene.people:
            self.query_one("#faces-panel", Static).update("\n".join(lines))
            return
        for p in scene.people:
            tag = p.id
            if p.display_name:
                tag += f"({p.display_name})"
            elif p.is_owner:
                tag += "(OWNER)"
            g_pct = f"{round(p.gaze_ratio * 100)}%" if p.gaze_ratio is not None else ""
            gaze = f"👀CAM{g_pct}" if p.looking_at_cam else f"🙈---{g_pct}"
            mouth = "🗣️TALK" if p.mouth_moving else "🤐----"
            yaw_s = f"yaw={p.yaw_deg:+.0f}°" if p.yaw_deg is not None else p.face_facing
            asd_s = f"asd={p.asd_score:+.2f}" if p.asd_score is not None else "asd=--"
            stab_s = f" 安定={round(p.presence_conf * 100)}%" if p.presence_conf is not None else ""
            lines.append(
                f"{tag}\n  {gaze} {mouth} [{p.distance}/{p.position}]\n  {yaw_s} {asd_s}{stab_s}"
            )
        self.query_one("#faces-panel", Static).update("\n".join(lines))

    def _render_tasks_panel(self, st: StatusSnapshot, spin: str) -> None:
        main_state = f"{spin} 思考中..." if st.claude_main_busy else "idle"
        sid_short = st.claude_session_id[:12] if st.claude_session_id else "auto"
        main_lbl = st.main_agent_label or self.orchestrator.main_model_label
        sub_lbl = st.sub_agent_label or getattr(self.orchestrator, "sub_agent_label", "")
        dir_lbl = st.work_dir_name or getattr(self.orchestrator, "work_dir_name", "")
        aec_lbl = st.aec_backend or getattr(self.orchestrator, "aec_backend", "none")
        lines = [
            f"DIR  ({dir_lbl or '-'})",
            f"AEC  ({aec_lbl})",
            f"MAIN ({main_lbl}): {main_state}",
            f"SUB  ({sub_lbl or '-'})",
            f"SESSION: {sid_short}",
            f"未報告キュー: {st.pending_reports} 件",
            "────────────────────",
        ]
        if not st.tasks:
            lines.append("(裏タスクなし)")
        else:
            for t in reversed(st.tasks[-8:]):
                elapsed = int((t.finished_at or time.monotonic()) - t.started_at)
                prefix = {
                    "running": spin,
                    "completed": "✅",
                    "failed": "❌",
                    "aborted": "⏹",
                }.get(t.status, "·")
                kind = "先回り" if t.proactive else "依頼"
                lineage = f"<-{t.parent_task_id}" if t.parent_task_id else ""
                lines.append(f"{prefix} {t.task_id}{lineage} [{t.model}/{kind}] ({elapsed}s)")
                lines.append(f"  {t.goal[:30]}")
                lines.append(f"  -> {t.current_step[:32]}")
        self.query_one("#tasks-panel", Static).update("\n".join(lines))

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if text:
            await self.orchestrator.submit_manual_text(text)

    async def action_toggle_mode(self) -> None:
        await self.orchestrator.toggle_mode()

    async def action_barge_in(self) -> None:
        await self.orchestrator.barge_in_stop()

    async def action_approve_perm(self) -> None:
        if self.orchestrator.active_permission is None and self.orchestrator._pending_subagent_confirm is not None:
            await self.orchestrator._resolve_subagent_confirm(True, source="key:ctrl+y")
            return
        await self.orchestrator.resolve_permission(True, source="key:ctrl+y", speak_ack=True)

    async def action_deny_perm(self) -> None:
        if self.orchestrator.active_permission is None and self.orchestrator._pending_subagent_confirm is not None:
            await self.orchestrator._resolve_subagent_confirm(False, source="key:ctrl+n")
            return
        await self.orchestrator.resolve_permission(False, source="key:ctrl+n", speak_ack=True)

    def action_raise_asd(self) -> None:
        self.orchestrator.adjust_asd_threshold(+0.2)

    def action_lower_asd(self) -> None:
        self.orchestrator.adjust_asd_threshold(-0.2)
