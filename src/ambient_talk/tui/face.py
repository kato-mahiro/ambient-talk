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
    STATE_COLORS,
    ChatMessage,
    FaceState,
    append_chat,
    face_frame,
    owner_eye_contact,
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
    #chat {
        height: 1fr;
        padding: 0 2;
        border-top: solid #21262d;
        background: #0d1117;
        scrollbar-size-vertical: 1;
    }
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

    def compose(self) -> ComposeResult:
        yield Static("", id="face-status")
        yield Static("", id="approval-bar")
        with Horizontal(id="face-row"):
            yield Static("", id="face-left")
            yield Static("", id="face")
            yield Static("", id="face-right")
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
        st = self.orchestrator.get_status()
        try:
            state = state_from_snapshot(st, listening=self._is_listening())
            running = [t for t in st.tasks if t.status == "running"]
            contact = owner_eye_contact(st.faces)
            self._render_face(state, tick, contact, len(running))
            self._render_side_panels(st, state, tick, contact, running)
            self._render_face_status(st, state)
            self._render_approval_bar(st)
            self._render_live_stt(state)
            if self._chat_dirty:
                self._chat_dirty = False
                self._render_chat()
        except Exception:
            pass

    def _render_face(self, state: FaceState, tick: int, contact: bool, n_running: int) -> None:
        frame = face_frame(state, tick, eye_contact=contact)
        accent = STATE_COLORS[state][0]
        orbit = subagent_orbit(n_running, tick, width=40)
        top = f"[#3fb950]{orbit}[/]" if orbit else ""
        label = f"[bold {accent}]{frame.label}[/]"
        if state != FaceState.SUBAGENT and n_running:
            label += f"  [#3fb950]· 裏タスク ×{n_running}[/]"
        elif state == FaceState.SUBAGENT:
            label = f"[bold {accent}]{frame.label} ×{n_running}[/]"
        body = [top, *frame.lines, f"[{accent}]{escape(frame.deco)}[/]", label]
        self.query_one("#face", Static).update("\n".join(body))

    def _render_side_panels(self, st, state: FaceState, tick: int, contact: bool, running) -> None:  # type: ignore[no-untyped-def]
        left: list[str] = []
        if st.camera_connected:
            if not st.faces:
                left.append("[#6e7681]👤 だれもいない[/]")
            for f in st.faces[:4]:
                name = f.get("display_name") or ("オーナー" if f.get("is_owner_face") else f["face_id"])
                gaze = "[#39c5cf]👀 目が合ってる[/]" if f.get("looking_at_cam") else "[#6e7681]· よそ見[/]"
                talk = " [#ff7eb6]🗣[/]" if f.get("mouth_moving") else ""
                left.append(f"{escape(str(name))}{talk}\n  {gaze}")
        else:
            left.append("[#6e7681]📷 カメラ OFF[/]")
        if contact and state not in (FaceState.SLEEP,):
            left.append("\n[#39c5cf]あなたを見てるよ[/]")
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

    def _render_face_status(self, st, state: FaceState) -> None:  # type: ignore[no-untyped-def]
        if st.mode == "ACTIVE":
            mm, ss = divmod(st.active_remaining_sec, 60)
            mode = f"[#3fb950]● ACTIVE {mm:02d}:{ss:02d}[/]"
        else:
            mode = "[#6e7681]○ SLEEP[/]"

        def dot(ok: bool, name: str) -> str:
            return f"[{'#3fb950' if ok else '#484f58'}]●[/]{name}"

        conns = " ".join(
            [dot(st.soniox_connected, "MIC"), dot(st.camera_connected, "CAM"), dot(st.tts_connected, "TTS"), dot(st.mysql_connected, "DB")]
        )
        self.query_one("#face-status", Static).update(f"ドロシー  {mode}   {conns}")

    def _render_live_stt(self, state: FaceState) -> None:
        w = self.query_one("#live-stt", Static)
        if self._is_listening():
            w.update(f"🎙 [italic]{escape(self._live_text)}[/] [#6e7681]…[/]")
        else:
            w.update("")

    def _render_chat(self) -> None:
        lines: list[str] = []
        for m in self._chat[-60:]:
            color = speaker_color(m.role, m.speaker)
            hhmm = time.strftime("%H:%M", time.localtime(m.ts))
            if m.role == "ai":
                badge = f"[bold #0b0e14 on {color}] ドリー [/]"
                text = f"[{color}]{escape(m.text)}[/]"
            else:
                label = "手入力" if m.speaker == "MANUAL" else m.speaker
                badge = f"[bold #0b0e14 on {color}] {escape(label)} [/]"
                text = escape(m.text)
            lines.append(f"[#484f58]{hhmm}[/] {badge} {text}")
            lines.append("")
        self.query_one("#chat-body", Static).update("\n".join(lines).rstrip())
        self.query_one("#chat", VerticalScroll).scroll_end(animate=False)
