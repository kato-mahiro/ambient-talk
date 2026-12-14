"""Conversation-oriented "face" TUI (`ambient-talk run --face`).

Reuses AmbientDebugApp's orchestrator wiring, key bindings and actions; only the screen layout and
rendering differ. Big pixel-art eyes in the center react to the orchestrator's StatusSnapshot, and a
chat-style transcript shows STT (owner / other speakers) and Dorothy's spoken TTS lines.
"""

from __future__ import annotations

import time

from rich.markup import escape
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Footer, Input, Static

from .app import AmbientDebugApp
from .face_art import (
    SIZE_PROFILES,
    STATE_COLORS,
    ChatMessage,
    FaceState,
    SizeProfile,
    append_chat,
    face_frame,
    format_face_vision_bar,
    format_face_vision_lines,
    owner_eye_contact,
    select_size_profile,
    speaker_color,
    spinner,
    state_from_snapshot,
    subagent_orbit,
)

# Partial STT text older than this is treated as stale (e.g. stream stalled without an endpoint).
LISTEN_STALE_SEC = 8.0


class AmbientFaceApp(AmbientDebugApp):
    TITLE = "ambient-talk"
    CSS = """
    Screen {
        layout: vertical;
        background: #0b0e14;
        color: #e6edf3;
    }
    #face-status {
        height: 1;
        padding: 0 1;
        background: #11151c;
        color: #8b949e;
    }
    #approval-bar {
        display: none;
        height: auto;
        min-height: 3;
        padding: 0 1;
        background: #4a2c00;
        color: #ffd33d;
        border: heavy #d29922;
        text-style: bold;
    }
    #approval-bar.visible {
        display: block;
    }
    #face-row {
        height: 17;
        background: #0b0e14;
    }
    #face-left, #face-right {
        width: 30;
        height: 100%;
        padding: 1 1;
        color: #8b949e;
    }
    #face {
        width: 1fr;
        height: 100%;
        content-align: center middle;
        text-align: center;
        border: round #1f3b3a;
        background: #0a1214;
    }
    #live-stt {
        height: 1;
        padding: 0 2;
        color: #39c5cf;
        background: #0b0e14;
    }
    #vision-bar {
        display: none;
        height: 1;
        padding: 0 2;
        color: #8b949e;
        background: #11151c;
    }
    #chat {
        height: 1fr;
        padding: 0 2;
        border-top: solid #21262d;
        background: #0d1117;
        scrollbar-size-vertical: 1;
    }
    /* ---- size profiles (class set on Screen by _apply_size_profile) ---- */
    .size-medium #face-row { height: 12; }
    .size-medium #face-left, .size-medium #face-right { display: none; }
    .size-medium #vision-bar { display: block; }
    .size-small #face-row, .size-tiny #face-row { height: 6; }
    .size-tiny #face-row { height: 5; }
    .size-small #face-left, .size-small #face-right,
    .size-tiny #face-left, .size-tiny #face-right { display: none; }
    .size-small #vision-bar, .size-tiny #vision-bar { display: block; padding: 0 1; }
    .size-small #face, .size-tiny #face { border: none; }
    .size-small #live-stt, .size-tiny #live-stt { display: none; }
    .size-small #chat, .size-tiny #chat { padding: 0 1; border-top: none; }
    .size-small #manual-input, .size-tiny #manual-input { height: 1; border-top: none; padding: 0; }
    .size-small #face-status, .size-tiny #face-status { padding: 0; }
    .size-tiny Footer { display: none; }
    .size-tiny #face-status { display: none; }
    #chat-body {
        height: auto;
    }
    #manual-input {
        height: 3;
        dock: bottom;
        border-top: solid #30363d;
        background: #11151c;
    }
    """

    def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self._chat: list[ChatMessage] = []
        self._chat_dirty = False
        self._live_text = ""
        self._live_ts = 0.0
        self._profile: SizeProfile = SIZE_PROFILES["large"]

    def _apply_size_profile(self, width: int, height: int) -> None:
        prof = select_size_profile(width, height)
        if prof.name != self._profile.name or not self.screen.has_class(f"size-{prof.name}"):
            for name in SIZE_PROFILES:
                self.screen.set_class(name == prof.name, f"size-{name}")
            self._profile = prof
            self._chat_dirty = True  # re-render chat for the new density

    def on_resize(self, event) -> None:  # type: ignore[no-untyped-def]
        try:
            self._apply_size_profile(event.size.width, event.size.height)
        except Exception:
            pass

    def compose(self) -> ComposeResult:
        yield Static("", id="face-status")
        yield Static("", id="approval-bar")
        with Horizontal(id="face-row"):
            yield Static("", id="face-left")
            yield Static("", id="face")
            yield Static("", id="face-right")
        yield Static("", id="vision-bar")
        yield Static("", id="live-stt")
        with VerticalScroll(id="chat"):
            yield Static("[#6e7681](会話はここに表示されます)[/]", id="chat-body")
        yield Input(placeholder="話しかける内容を入力して Enter（Ctrl+M: SLEEP/ACTIVE, Ctrl+S: 音声停止, Ctrl+Q: 終了）", id="manual-input")
        yield Footer()

    # ---- orchestrator callbacks ------------------------------------------------------------
    def _append_log_safe(self, text: str) -> None:
        # Debug log lines are not shown in the face view (still written to logs/ambient-talk.log).
        return

    def _update_live_stt_safe(self, text: str) -> None:
        self._live_text = text
        self._live_ts = time.monotonic()

    def _on_chat_safe(self, role: str, speaker: str, text: str) -> None:
        append_chat(self._chat, role, speaker, text)
        self._chat_dirty = True

    # ---- rendering -------------------------------------------------------------------------
    def _is_listening(self) -> bool:
        return bool(self._live_text) and (time.monotonic() - self._live_ts) < LISTEN_STALE_SEC

    def _refresh_ui(self) -> None:
        if not self.is_mounted:
            return
        self._tick += 1
        tick = self._tick
        try:
            self._apply_size_profile(self.size.width, self.size.height)
        except Exception:
            pass
        st = self.orchestrator.get_status()
        try:
            state = state_from_snapshot(st, listening=self._is_listening())
            running = [t for t in st.tasks if t.status == "running"]
            contact = owner_eye_contact(st.faces)
            self._render_face(state, tick, contact, len(running))
            self._render_side_panels(st, state, tick, contact, running)
            self._render_vision_bar(st)
            self._render_face_status(st, state)
            self._render_approval_bar(st)
            self._render_live_stt(state)
            if self._chat_dirty:
                self._chat_dirty = False
                self._render_chat()
        except Exception:
            pass

    def _render_face(self, state: FaceState, tick: int, contact: bool, n_running: int) -> None:
        prof = self._profile
        frame = face_frame(state, tick, eye_contact=contact, profile=prof)
        accent = STATE_COLORS[state][0]
        label = f"[bold {accent}]{frame.label}[/]"
        if state != FaceState.SUBAGENT and n_running:
            label += f"  [#3fb950]· 裏タスク ×{n_running}[/]" if prof.name != "tiny" else f" [#3fb950]×{n_running}[/]"
        elif state == FaceState.SUBAGENT:
            label = f"[bold {accent}]{frame.label} ×{n_running}[/]"
        if prof.name in ("large", "medium"):
            orbit = subagent_orbit(n_running, tick, width=40 if prof.name == "large" else 24)
            top = f"[#3fb950]{orbit}[/]" if orbit else ""
            body = [top, *frame.lines, f"[{accent}]{escape(frame.deco)}[/]", label]
        else:
            # compact: eyes + mouth, then a single caption line (deco merged into the label)
            deco = f"[{accent}]{escape(frame.deco)}[/] " if frame.deco and prof.name == "small" else ""
            body = [*frame.lines, f"{deco}{label}"]
        self.query_one("#face", Static).update("\n".join(body))

    def _render_side_panels(self, st, state: FaceState, tick: int, contact: bool, running) -> None:  # type: ignore[no-untyped-def]
        if not self._profile.side_panels:
            return
        left = format_face_vision_lines(
            st.faces,
            camera_connected=st.camera_connected,
            escape_fn=escape,
        )
        self.query_one("#face-left", Static).update("\n".join(left))

        right: list[str] = []
        if running:
            right.append(f"[bold #3fb950]裏タスク稼働中 ×{len(running)}[/]")
            for i, t in enumerate(running[:5]):
                elapsed = int(time.monotonic() - t.started_at)
                right.append(f"[#3fb950]{spinner(tick, i * 3)}[/] {escape(t.goal[:20])}")
                right.append(f"  [#6e7681]{escape(t.model)} {elapsed}s · {escape(t.current_step[:16])}[/]")
        elif st.pending_reports:
            right.append(f"[#d2a8ff]📨 未報告 {st.pending_reports} 件[/]")
        self.query_one("#face-right", Static).update("\n".join(right))

    def _render_vision_bar(self, st) -> None:  # type: ignore[no-untyped-def]
        if self._profile.side_panels:
            return
        bar = format_face_vision_bar(
            st.faces,
            camera_connected=st.camera_connected,
            escape_fn=escape,
        )
        self.query_one("#vision-bar", Static).update(bar)

    def _render_face_status(self, st, state: FaceState) -> None:  # type: ignore[no-untyped-def]
        if st.mode == "ACTIVE":
            mm, ss = divmod(st.active_remaining_sec, 60)
            mode = f"[#3fb950]● ACTIVE {mm:02d}:{ss:02d}[/]"
        else:
            mode = "[#6e7681]○ SLEEP[/]"

        def dot(ok: bool, name: str) -> str:
            return f"[{'#3fb950' if ok else '#484f58'}]●[/]{name}"

        is_duplex = bool(getattr(self.orchestrator, "is_duplex", False))
        if is_duplex:
            conns = " ".join([dot(st.soniox_connected, "LIVE"), dot(st.camera_connected, "CAM")])
            io_label = "MODE:duplex"
        else:
            conns = " ".join(
                [
                    dot(st.soniox_connected, "MIC"),
                    dot(st.camera_connected, "CAM"),
                    dot(st.tts_connected, "TTS"),
                    dot(st.mysql_connected, "DB"),
                ]
            )
            stt_prov = (getattr(self.orchestrator.settings, "stt_provider", "soniox") or "soniox").strip().lower()
            io_label = f"STT:{stt_prov}"
        from .. import __version__

        main_lbl = (
            st.main_agent_label
            or getattr(self.orchestrator, "main_agent_label", "")
            or self.orchestrator.main_model_label
        )
        sub_lbl = st.sub_agent_label or getattr(self.orchestrator, "sub_agent_label", "")
        agent_info = (
            f"AGENT:{main_lbl}"
            if not sub_lbl or sub_lbl == main_lbl
            else f"MAIN:{main_lbl} SUB:{sub_lbl}"
        )
        dir_lbl = st.work_dir_name or getattr(self.orchestrator, "work_dir_name", "")
        dir_part = f"   DIR:{escape(dir_lbl)}" if dir_lbl else ""
        agent_title = self.orchestrator.settings.agent_name.strip() or "ambient-talk"
        self.query_one("#face-status", Static).update(
            f"{escape(agent_title)} v{__version__}  {mode}   {conns}   {io_label}   {escape(agent_info)}{dir_part}"
        )

    def _render_live_stt(self, state: FaceState) -> None:
        w = self.query_one("#live-stt", Static)
        if self._is_listening():
            w.update(f"🎙 [italic]{escape(self._live_text)}[/] [#6e7681]…[/]")
        else:
            w.update("")

    def _render_chat(self) -> None:
        prof = self._profile
        lines: list[str] = []
        for m in self._chat[-prof.chat_messages :]:
            color = speaker_color(m.role, m.speaker)
            hhmm = time.strftime("%H:%M", time.localtime(m.ts))
            if m.role == "ai":
                ai_label = (
                    self.orchestrator.settings.wake_word.strip()
                    or self.orchestrator.settings.agent_name.strip()
                    or m.speaker
                    or "AI"
                )
                badge = f"[bold #0b0e14 on {color}] {escape(ai_label)} [/]"
                text = f"[{color}]{escape(m.text)}[/]"
            else:
                label = "手入力" if m.speaker == "MANUAL" else m.speaker
                badge = f"[bold #0b0e14 on {color}] {escape(label)} [/]"
                text = escape(m.text)
            if prof.chat_compact:
                lines.append(f"{badge} {text}")
            else:
                lines.append(f"[#484f58]{hhmm}[/] {badge} {text}")
                lines.append("")
        self.query_one("#chat-body", Static).update("\n".join(lines).rstrip())
        self.query_one("#chat", VerticalScroll).scroll_end(animate=False)
