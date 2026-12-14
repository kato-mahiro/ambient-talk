"""Pure (Textual-free) logic for the conversation "face" view.

Everything here is deterministic given (snapshot-like inputs, tick) so it can be unit tested:
- `resolve_face_state`  : StatusSnapshot-ish values -> FaceState
- `eye_params`          : (state, tick, eye_contact) -> EyeParams (openness, pupil offset, ...)
- `render_eye`          : EyeParams -> grid of cell codes (pixel-art eye)
- `face_frame`          : (state, tick, ...) -> FaceFrame (Rich markup lines for both eyes + mouth + deco)
- `subagent_orbit`      : running count + tick -> small moving indicator line
- `append_chat`         : merge streaming TTS segments / STT finals into chat messages
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FaceState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    SUBAGENT = "subagent"
    APPROVAL = "approval"
    SLEEP = "sleep"


STATE_LABELS: dict[FaceState, str] = {
    FaceState.IDLE: "待機中",
    FaceState.LISTENING: "きいてるよ…",
    FaceState.THINKING: "かんがえ中",
    FaceState.SPEAKING: "おしゃべり中",
    FaceState.SUBAGENT: "裏で作業中",
    FaceState.APPROVAL: "確認させて！",
    FaceState.SLEEP: "おやすみ中…",
}

# (border/accent color, pupil color)
STATE_COLORS: dict[FaceState, tuple[str, str]] = {
    FaceState.IDLE: ("#5fd4c4", "#12595a"),
    FaceState.LISTENING: ("#6fdcf0", "#0e5f78"),
    FaceState.THINKING: ("#b9a2ff", "#4b3a99"),
    FaceState.SPEAKING: ("#ff9ec8", "#8a2f5c"),
    FaceState.SUBAGENT: ("#7fe08f", "#1f6b35"),
    FaceState.APPROVAL: ("#ffd866", "#8a6410"),
    FaceState.SLEEP: ("#6e8a8a", "#3d4f50"),
}

# soft phosphor-glow fill of the monitor "eye" (retro CRT-face feel, not a human white sclera)
SCLERA_COLOR = "#d8f6ee"
SHINE_COLOR = "#ffffff"


def resolve_face_state(
    *,
    mode: str,
    tts_speaking: bool,
    claude_main_busy: bool,
    listening: bool = False,
    pending_permission: bool = False,
    running_subagents: int = 0,
) -> FaceState:
    """Pick the single dominant face state. Priority: approval > speaking > thinking > listening > sleep > subagent > idle."""
    if pending_permission:
        return FaceState.APPROVAL
    if tts_speaking:
        return FaceState.SPEAKING
    if claude_main_busy:
        return FaceState.THINKING
    if listening and mode == "ACTIVE":
        return FaceState.LISTENING
    if mode == "SLEEP":
        return FaceState.SLEEP
    if running_subagents > 0:
        return FaceState.SUBAGENT
    return FaceState.IDLE


def state_from_snapshot(st: Any, *, listening: bool) -> FaceState:
    """Adapter for orchestrator.StatusSnapshot (duck-typed to keep this module import-light)."""
    running = sum(1 for t in getattr(st, "tasks", []) if getattr(t, "status", "") == "running")
    return resolve_face_state(
        mode=st.mode,
        tts_speaking=st.tts_speaking,
        claude_main_busy=st.claude_main_busy,
        listening=listening,
        pending_permission=st.pending_permission is not None,
        running_subagents=running,
    )


def owner_eye_contact(faces: list[dict[str, Any]]) -> bool:
    """True when someone (preferably the owner) is looking at the camera -> keep pupils centered on them."""
    return any(f.get("looking_at_cam") for f in faces)


_FACE_FACING_SHORT = {
    "front": "正面",
    "left": "左",
    "right": "右",
    "up": "上",
    "down": "下",
}


def _face_id_label(face: dict[str, Any]) -> str:
    fid = str(face.get("face_id") or face.get("id") or "face")
    disp = face.get("display_name")
    if disp:
        return f"{fid}({disp})"
    if face.get("is_owner_face") or face.get("is_owner"):
        return f"{fid}(OWNER)"
    return fid


def format_face_vision_lines(
    faces: list[dict[str, Any]],
    *,
    camera_connected: bool,
    escape_fn: Any = None,
) -> list[str]:
    """Rich-markup multi-line summary of detected faces (ID, gaze, mouth motion) for `--face` side panel."""
    esc = escape_fn if callable(escape_fn) else (lambda s: s)
    if not camera_connected:
        return ["[#6e7681]📷 カメラ OFF[/]"]
    if not faces:
        return ["[#6e7681]👁 顔なし (0人)[/]"]

    lines: list[str] = [f"[#8b949e]👁 顔検出 {len(faces)}人[/]"]
    for f in faces[:4]:
        label = esc(_face_id_label(f))
        facing_raw = str(f.get("face_facing") or "")
        facing_ja = _FACE_FACING_SHORT.get(facing_raw, "")
        facing_tag = f"({facing_ja})" if facing_ja else ""
        g_ratio = f.get("gaze_ratio")
        g_pct = f"{round(float(g_ratio) * 100)}%" if g_ratio is not None else ""
        gaze = (
            f"[#39c5cf]👀注視{g_pct}{facing_tag}[/]"
            if f.get("looking_at_cam")
            else f"[#8b949e]·よそ見{g_pct}{facing_tag}[/]"
        )
        m_ratio = f.get("mouth_ratio")
        m_pct = f"({round(float(m_ratio) * 100)}%)" if (m_ratio is not None and f.get("mouth_moving")) else ""
        mouth = f"[#ff7eb6]🗣口:動{m_pct}[/]" if f.get("mouth_moving") else "[#6e7681]🤐口:静[/]"
        meta_parts: list[str] = []
        if f.get("presence_conf") is not None:
            meta_parts.append(f"安定{round(float(f['presence_conf']) * 100)}%")
        if f.get("yaw_deg") is not None:
            meta_parts.append(f"yaw={float(f['yaw_deg']):+.0f}°")
        if f.get("asd_score") is not None:
            meta_parts.append(f"asd={float(f['asd_score']):+.2f}")
        if f.get("distance"):
            meta_parts.append(str(f["distance"]))
        lines.append(f"[#e6edf3]{label}[/]")
        lines.append(f"  {gaze} {mouth}")
        if meta_parts:
            lines.append(f"  [#6e7681]{esc(' '.join(meta_parts))}[/]")
    return lines


def format_face_vision_bar(
    faces: list[dict[str, Any]],
    *,
    camera_connected: bool,
    escape_fn: Any = None,
) -> str:
    """Single-line Rich-markup bar of detected faces (ID, gaze, mouth motion) for compact `--face` layouts."""
    esc = escape_fn if callable(escape_fn) else (lambda s: s)
    if not camera_connected:
        return "[#6e7681]📷 カメラ OFF[/]"
    if not faces:
        return "[#6e7681]👁 顔なし (0人)[/]"

    chunks: list[str] = []
    for f in faces[:3]:
        label = esc(_face_id_label(f))
        facing_ja = _FACE_FACING_SHORT.get(str(f.get("face_facing") or ""), "")
        facing_tag = f"({facing_ja})" if facing_ja else ""
        g_ratio = f.get("gaze_ratio")
        g_pct = f"{round(float(g_ratio) * 100)}%" if g_ratio is not None else ""
        gaze = (
            f"[#39c5cf]👀注視{g_pct}{facing_tag}[/]"
            if f.get("looking_at_cam")
            else f"[#8b949e]·よそ見{g_pct}{facing_tag}[/]"
        )
        mouth = "[#ff7eb6]🗣口:動[/]" if f.get("mouth_moving") else "[#6e7681]🤐口:静[/]"
        stab_s = (
            f" [#6e7681]安定{round(float(f['presence_conf']) * 100)}%[/]"
            if f.get("presence_conf") is not None
            else ""
        )
        asd_s = f" [#6e7681]asd={float(f['asd_score']):+.2f}[/]" if f.get("asd_score") is not None else ""
        chunks.append(f"[#e6edf3]{label}[/] {gaze} {mouth}{stab_s}{asd_s}")
    if len(faces) > 3:
        chunks.append(f"[#6e7681]+{len(faces) - 3}[/]")
    return "👁 " + "  [#30363d]|[/]  ".join(chunks)


# --------------------------------------------------------------------------------------------
# Eye geometry
# --------------------------------------------------------------------------------------------

EYE_W = 17
EYE_H = 9


@dataclass(frozen=True)
class EyeParams:
    openness: float = 1.0  # 0 = closed line, 1 = fully open
    pupil_dx: float = 0.0
    pupil_dy: float = 0.0
    pupil_scale: float = 1.0
    happy: bool = False  # ^ ^ shaped closed eyes


def _blink_openness(tick: int, period: int) -> float:
    """Blink cycle: closed for 1 tick, half for 1 tick on each side."""
    phase = tick % period
    if phase == 0:
        return 0.0
    if phase in (1, period - 1):
        return 0.5
    return 1.0


THINK_STEPS = 12


def eye_params(state: FaceState, tick: int, *, eye_contact: bool = False) -> EyeParams:
    if state == FaceState.SLEEP:
        return EyeParams(openness=0.0)
    if state == FaceState.APPROVAL:
        # wide-eyed, small pupils, occasional quick double-take
        dx = (-1.5, 1.5)[(tick // 3) % 2] if tick % 24 < 6 else 0.0
        return EyeParams(openness=1.0, pupil_dx=dx, pupil_scale=0.7)
    if state == FaceState.THINKING:
        ang = 2 * math.pi * (tick % THINK_STEPS) / THINK_STEPS
        return EyeParams(openness=0.85, pupil_dx=3.0 * math.cos(ang), pupil_dy=1.4 * math.sin(ang), pupil_scale=0.9)
    if state == FaceState.SPEAKING:
        if tick % 40 in range(20, 24):
            return EyeParams(happy=True, openness=0.0)
        return EyeParams(openness=_blink_openness(tick, 31), pupil_scale=1.05)
    if state == FaceState.LISTENING:
        return EyeParams(openness=max(0.5, _blink_openness(tick, 47)), pupil_scale=1.2, pupil_dy=-0.3)
    if state == FaceState.SUBAGENT:
        # glance at the side indicator, then back at the owner
        phase = tick % 36
        dx = 3.0 if 10 <= phase < 24 else 0.0
        dy = 0.8 if 10 <= phase < 24 else 0.0
        return EyeParams(openness=_blink_openness(tick, 36), pupil_dx=dx, pupil_dy=dy)
    # IDLE
    dx = 0.0
    if not eye_contact:
        phase = tick % 80
        if 25 <= phase < 35:
            dx = -3.0
        elif 50 <= phase < 58:
            dx = 3.0
    openness = _blink_openness(tick, 28)
    if tick % 84 == 3:  # occasional double blink
        openness = 0.0
    return EyeParams(openness=openness, pupil_dx=dx)


# Cell codes: " " outside, "B" soft glow ring, "W" glow fill, "P" round dark pupil, "S" shine, "L" line
def render_eye(p: EyeParams, *, mirror: bool = False, w: int = EYE_W, h: int = EYE_H) -> list[str]:
    """Round, friendly monitor-style eye: glowing disc + big round dark pupil + two sparkles.

    `w`/`h` select the pixel size (see `SIZE_PROFILES`); all proportions scale with them.
    """
    w, h = max(3, int(w)), max(3, int(h))
    cx, cy = (w - 1) / 2, (h - 1) / 2
    rx, ry = w / 2, h / 2
    sx_k, sy_k = w / EYE_W, h / EYE_H
    grid = [[" "] * w for _ in range(h)]
    margin = 2 if w >= 11 else (1 if w >= 5 else 0)

    def put(x: int, y: int, c: str) -> None:
        if 0 <= y < h and 0 <= x < w:
            grid[y][x] = c

    if p.happy:
        # gentle ^ arch (thick, rounded)
        for x in range(margin, w - margin):
            off = abs(x - cx) / rx
            y = int(round(cy - 1 * sy_k + (off**2) * 3 * sy_k))
            put(x, y, "L")
            if h >= 5 and off < 0.8:
                put(x, y + 1, "L")
        return ["".join(r) for r in grid]

    if p.openness <= 0.15:
        # relaxed closed eye: soft downward smile curve (u shape), never a hard slit
        for x in range(margin, w - margin):
            off = abs(x - cx) / rx
            put(x, int(round(cy - 1 * sy_k + (1 - off**2) * 1.6 * sy_k)), "L")
        return ["".join(r) for r in grid]

    # keep eyes round: never squash below ~55% so half-blinks look sleepy-cute, not glaring
    ry_eff = max(1.5, ry * max(0.55, p.openness))

    def inside(x: int, y: int) -> bool:
        return ((x - cx) / rx) ** 2 + ((y - cy) / ry_eff) ** 2 <= 1.0

    ring = h >= 5 and w >= 9  # tiny eyes have no room for a separate glow ring
    px = cx + p.pupil_dx * 0.8 * sx_k
    py = cy + p.pupil_dy * sy_k
    prx, pry = max(1.0, 4.6 * sx_k) * p.pupil_scale, max(0.8, 2.5 * sy_k) * p.pupil_scale
    for y in range(h):
        for x in range(w):
            if not inside(x, y):
                continue
            border = ring and not all(
                inside(nx, ny) for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
            )
            if border:
                grid[y][x] = "B"
            elif ((x - px) / prx) ** 2 + ((y - py) / pry) ** 2 <= 1.0:
                grid[y][x] = "P"
            else:
                grid[y][x] = "W"
    # sparkles: big one upper-left, small one lower-right of the pupil (only when there is room)
    if h >= 5:
        for sx, sy in ((int(round(px - prx / 2)), int(round(py - pry / 2))), (int(round(px + prx / 2)), int(round(py + pry / 2)))):
            if 0 <= sy < h and 0 <= sx < w and grid[sy][sx] == "P":
                grid[sy][sx] = "S"
    return ["".join(r) for r in grid]


# --------------------------------------------------------------------------------------------
# Terminal-size responsive layout
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SizeProfile:
    name: str
    eye_w: int
    eye_h: int
    gap: int  # columns between the two eyes
    mouth_rows: int  # 0, 1 or 2 mouth rows kept (bottom rows win)
    side_panels: bool  # camera / subagent side columns
    orbit: bool  # subagent orbit line above the eyes
    face_height: int  # CSS height of the whole face row (including border)
    bordered: bool  # monitor frame around the face
    live_stt: bool
    chat_compact: bool  # no blank separator lines / timestamps in chat
    chat_messages: int  # how many recent messages to render


SIZE_PROFILES: dict[str, SizeProfile] = {
    "large": SizeProfile("large", EYE_W, EYE_H, 6, 2, True, True, 17, True, True, False, 60),
    "medium": SizeProfile("medium", 11, 5, 4, 2, False, True, 12, True, True, False, 30),
    "small": SizeProfile("small", 7, 3, 2, 1, False, False, 6, False, False, True, 12),
    "tiny": SizeProfile("tiny", 5, 3, 1, 0, False, False, 5, False, False, True, 6),
}


def select_size_profile(width: int, height: int) -> SizeProfile:
    """Pick a layout profile for the terminal size. Never raises; non-positive sizes -> tiny."""
    try:
        width, height = int(width), int(height)
    except (TypeError, ValueError):
        return SIZE_PROFILES["tiny"]
    if width >= 100 and height >= 32:
        return SIZE_PROFILES["large"]
    if width >= 44 and height >= 24:
        return SIZE_PROFILES["medium"]
    if width >= 24 and height >= 14:
        return SIZE_PROFILES["small"]
    return SIZE_PROFILES["tiny"]


MOUTH_FRAMES: dict[str, list[list[str]]] = {
    "smile": [["         ", "  ╰───╯  "]],
    "flat": [["         ", "  ─────  "]],
    "speak": [
        ["  ▄▄▄▄▄  ", " ▀█████▀ "],
        ["  ▄▄▄▄▄  ", "  ▀▀▀▀▀  "],
        ["         ", " ▀▀▀▀▀▀▀ "],
        ["   ▄▄▄   ", "  ▀███▀  "],
    ],
    "oh": [["   ▄█▄   ", "   ▀█▀   "]],
    "sleep": [["         ", "   ───   "]],
}


def mouth_frame(state: FaceState, tick: int) -> list[str]:
    if state == FaceState.SPEAKING:
        frames = MOUTH_FRAMES["speak"]
        # irregular-looking lip sync from a fixed pattern
        pattern = (0, 1, 3, 2, 0, 3, 1, 2, 0, 2)
        return frames[pattern[tick % len(pattern)]]
    if state == FaceState.APPROVAL:
        return MOUTH_FRAMES["oh"][0]
    if state == FaceState.THINKING:
        return MOUTH_FRAMES["flat"][0]
    if state == FaceState.SLEEP:
        return MOUTH_FRAMES["sleep"][0]
    return MOUTH_FRAMES["smile"][0]


def deco_line(state: FaceState, tick: int) -> str:
    """Small animated caption line under the face (plain text)."""
    if state == FaceState.THINKING:
        n = tick % 4
        return " ".join("●" if i < n else "○" for i in range(3))
    if state == FaceState.SLEEP:
        return ("z", "z Z", "z Z z", "  Z z", "    z", "")[tick // 2 % 6]
    if state == FaceState.LISTENING:
        bars = "▁▂▃▅▇▅▃▂"
        return "".join(bars[(tick + i) % len(bars)] for i in range(7))
    if state == FaceState.APPROVAL:
        return "!! 承認待ち !!" if tick % 4 < 2 else "   承認待ち   "
    if state == FaceState.SPEAKING:
        return ("♪", " ♪ ♫", "  ♫ ♪", "   ♪")[tick // 2 % 4]
    return ""


def subagent_orbit(running: int, tick: int, *, width: int = 21) -> str:
    """A track of `running` bright dots moving around (phase-shifted), e.g. '·●···●···'. Empty when 0."""
    if running <= 0:
        return ""
    cells = ["·"] * width
    for i in range(min(running, width)):
        pos = (tick + i * (width // max(1, min(running, width)))) % width
        cells[pos] = "◆"
    return "".join(cells)


_SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def spinner(tick: int, offset: int = 0) -> str:
    return _SPIN[(tick + offset) % len(_SPIN)]


@dataclass
class FaceFrame:
    state: FaceState
    lines: list[str]  # Rich markup lines (eyes + mouth)
    deco: str
    label: str


def _colorize(row: str, accent: str, pupil: str) -> str:
    out: list[str] = []
    for ch in row:
        if ch == " ":
            out.append(" ")
        elif ch in ("B", "L"):
            out.append(f"[{accent}]▓[/]" if ch == "B" else f"[{accent}]█[/]")
        elif ch == "W":
            out.append(f"[{SCLERA_COLOR}]█[/]")
        elif ch == "P":
            out.append(f"[{pupil}]█[/]")
        elif ch == "S":
            out.append(f"[{SHINE_COLOR}]▀[/]")
    return "".join(out)


def face_frame(
    state: FaceState,
    tick: int,
    *,
    eye_contact: bool = False,
    gap: int | None = None,
    profile: SizeProfile | None = None,
) -> FaceFrame:
    prof = profile or SIZE_PROFILES["large"]
    gap = prof.gap if gap is None else gap
    accent, pupil = STATE_COLORS[state]
    if state == FaceState.APPROVAL and tick % 4 >= 2:
        accent = "#f85149"  # flash red/yellow
    params = eye_params(state, tick, eye_contact=eye_contact)
    left = render_eye(params, w=prof.eye_w, h=prof.eye_h)
    right = render_eye(params, mirror=True, w=prof.eye_w, h=prof.eye_h)
    lines = [_colorize(left_row, accent, pupil) + " " * gap + _colorize(right_row, accent, pupil) for left_row, right_row in zip(left, right)]
    total_w = prof.eye_w * 2 + gap
    mouth = mouth_frame(state, tick)
    mouth = mouth[len(mouth) - prof.mouth_rows :] if prof.mouth_rows else []
    for m in mouth:
        pad = max(0, (total_w - len(m)) // 2)
        lines.append(" " * pad + f"[{accent}]{m}[/]" + " " * pad)
    return FaceFrame(state=state, lines=lines, deco=deco_line(state, tick), label=STATE_LABELS[state])


# --------------------------------------------------------------------------------------------
# Chat transcript model
# --------------------------------------------------------------------------------------------


@dataclass
class ChatMessage:
    role: str  # "user" | "ai"
    speaker: str
    text: str
    ts: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.monotonic)


def append_chat(
    messages: list[ChatMessage],
    role: str,
    speaker: str,
    text: str,
    *,
    now: float | None = None,
    merge_window: float = 6.0,
    max_messages: int = 200,
) -> list[ChatMessage]:
    """Append a transcript line, merging consecutive segments from the same speaker within `merge_window` seconds.

    TTS arrives sentence by sentence and STT finals per endpoint, so merging keeps bubbles readable.
    """
    text = text.strip()
    if not text:
        return messages
    mono = time.monotonic() if now is None else now
    if messages:
        last = messages[-1]
        if last.role == role and last.speaker == speaker and (mono - last.updated) <= merge_window:
            sep = "" if role == "ai" or last.text.endswith(("。", "、", "！", "？")) else " "
            last.text = f"{last.text}{sep}{text}"
            last.updated = mono
            return messages
    messages.append(ChatMessage(role=role, speaker=speaker, text=text, updated=mono))
    if len(messages) > max_messages:
        del messages[: len(messages) - max_messages]
    return messages


SPEAKER_PALETTE = ("#79c0ff", "#7ee787", "#ffa657", "#d2a8ff", "#a5d6ff", "#f2cc60")
AI_COLOR = "#ff7eb6"
MANUAL_COLOR = "#e3b341"


def speaker_color(role: str, speaker: str) -> str:
    if role == "ai":
        return AI_COLOR
    if speaker == "MANUAL":
        return MANUAL_COLOR
    digits = "".join(ch for ch in speaker if ch.isdigit())
    idx = int(digits) if digits else sum(map(ord, speaker))
    return SPEAKER_PALETTE[(idx - 1) % len(SPEAKER_PALETTE)] if digits else SPEAKER_PALETTE[idx % len(SPEAKER_PALETTE)]
