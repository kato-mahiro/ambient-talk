"""Structured per-turn JSONL trace logger, rotation, query, and replay fixture export (#4)."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _compact_faces(faces: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for f in faces or []:
        if not isinstance(f, dict):
            continue
        item: dict[str, Any] = {
            "face_id": f.get("face_id", ""),
            "is_owner_face": bool(f.get("is_owner_face")),
            "looking_at_cam": bool(f.get("looking_at_cam")),
            "mouth_moving": bool(f.get("mouth_moving")),
        }
        if f.get("asd_score") is not None:
            try:
                item["asd_score"] = round(float(f["asd_score"]), 3)
            except (TypeError, ValueError):
                pass
        if f.get("display_name"):
            item["display_name"] = str(f["display_name"])
        out.append(item)
    return out


class TurnTraceLogger:
    """Thread-safe size-rotating JSONL logger for turn, barge-in, and TTS diagnostics."""

    def __init__(
        self,
        path: Path,
        *,
        enabled: bool = True,
        max_bytes: int = 5 * 1024 * 1024,
        backup_count: int = 5,
    ) -> None:
        self.path = path
        self.enabled = enabled
        self.max_bytes = max(1024, int(max_bytes))
        self.backup_count = max(1, int(backup_count))
        self._lock = threading.Lock()
        self._seq = 0

    def _rotate_if_needed(self, next_bytes: int) -> None:
        if not self.path.exists():
            return
        try:
            cur_size = self.path.stat().st_size
        except OSError:
            return
        if cur_size + next_bytes <= self.max_bytes:
            return

        # Shift older backups: .<N-1> -> .<N>, ..., .1 -> .2, base -> .1
        for idx in range(self.backup_count - 1, 0, -1):
            src = Path(f"{self.path}.{idx}")
            dst = Path(f"{self.path}.{idx + 1}")
            if src.exists():
                try:
                    src.replace(dst)
                except OSError:
                    pass
        try:
            self.path.replace(Path(f"{self.path}.1"))
        except OSError:
            pass

    def write_event(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Serialize and append one JSONL event (never raises on disk errors)."""
        with self._lock:
            self._seq += 1
            record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "seq": self._seq,
                "ts": _now_iso(),
                "ts_mono": round(time.monotonic(), 3),
                "event_type": event_type,
                **payload,
            }
            if not self.enabled:
                return record
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            encoded = line.encode("utf-8")
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._rotate_if_needed(len(encoded))
                with self.path.open("ab") as fh:
                    fh.write(encoded)
            except OSError:
                pass
            return record

    def record_turn(
        self,
        *,
        session_id: str,
        work_dir: str,
        main_agent: str,
        speaker: str,
        raw_text: str,
        kana_text: str,
        is_manual: bool,
        ai_speaking: bool,
        sec_since_ai: float | None,
        faces: list[dict[str, Any]] | None,
        route: str,
        outcome: str,
        reason: str = "",
        partials: list[str] | None = None,
        echo_checked: bool = False,
        echo_is_echo: bool = False,
        echo_reason: str = "",
        echo_similarity: float | None = None,
        has_callout: bool | None = None,
        engaged_recently: bool | None = None,
        backchannel_input: bool | None = None,
        agent_latency_ms: float | None = None,
        spoken_segments: list[str] | None = None,
        dispatched_count: int = 0,
        aborted_count: int = 0,
        is_silent: bool = False,
        is_wait: bool = False,
        stop_tts: bool = False,
        cancelled: bool = False,
        error: str = "",
        raw_reply_snippet: str = "",
        queue_wait_ms: float | None = None,
        total_ms: float | None = None,
        effective_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        compact_faces = _compact_faces(faces)
        owner_visible = any(f["is_owner_face"] or f["face_id"] == "face_owner" for f in compact_faces)
        owner_mouth = any(
            (f["is_owner_face"] or f["face_id"] == "face_owner") and f["mouth_moving"]
            for f in compact_faces
        )
        payload: dict[str, Any] = {
            "session_id": session_id,
            "work_dir": work_dir,
            "main_agent": main_agent,
            "input": {
                "speaker": speaker,
                "raw": raw_text,
                "kana": kana_text,
                "is_manual": is_manual,
                "ai_speaking": ai_speaking,
                "sec_since_ai": sec_since_ai,
                "partials": list(partials or []),
            },
            "perception": {
                "faces": compact_faces,
                "owner_visible": owner_visible,
                "owner_mouth_moving": owner_mouth,
            },
            "echo_guard": {
                "checked": echo_checked,
                "is_echo": echo_is_echo,
                "reason": echo_reason,
                "similarity": round(echo_similarity, 3) if echo_similarity is not None else None,
            },
            "decision": {
                "route": route,
                "outcome": outcome,
                "reason": reason,
                "has_callout": has_callout,
                "engaged_recently": engaged_recently,
                "backchannel_input": backchannel_input,
            },
            "agent": {
                "latency_ms": round(agent_latency_ms, 1) if agent_latency_ms is not None else None,
                "spoken": list(spoken_segments or []),
                "dispatched_tasks": dispatched_count,
                "aborted_tasks": aborted_count,
                "is_silent": is_silent,
                "is_wait": is_wait,
                "stop_tts": stop_tts,
                "cancelled": cancelled,
                "error": error[:400] if error else "",
                "raw_snippet": raw_reply_snippet[:300] if raw_reply_snippet else "",
            },
            "timing": {
                "queue_wait_ms": round(queue_wait_ms, 1) if queue_wait_ms is not None else None,
                "total_ms": round(total_ms, 1) if total_ms is not None else None,
            },
            "effective_config": dict(effective_config or {}),
        }
        return self.write_event("turn", payload)

    def record_barge_in(
        self,
        *,
        session_id: str,
        source: str,
        reason: str = "",
        partial_text: str = "",
        faces: list[dict[str, Any]] | None = None,
        spoken_before_stop: str = "",
        remaining_unspoken: str = "",
        main_cancelled: bool | None = None,
        effective_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.write_event(
            "barge_in",
            {
                "session_id": session_id,
                "source": source,
                "reason": reason,
                "partial_text": partial_text[:200],
                "perception": {"faces": _compact_faces(faces)},
                "interruption": {
                    "spoken": spoken_before_stop[:300],
                    "remaining": remaining_unspoken[:300],
                },
                "main_cancelled": main_cancelled,
                "effective_config": dict(effective_config or {}),
            },
        )

    def record_tts_synth(
        self,
        *,
        session_id: str,
        backend: str,
        sentence: str,
        synth_ms: float,
        audio_sec: float,
    ) -> dict[str, Any]:
        return self.write_event(
            "tts_synth",
            {
                "session_id": session_id,
                "backend": backend,
                "sentence": sentence[:200],
                "synth_ms": round(synth_ms, 1),
                "audio_sec": round(audio_sec, 3),
            },
        )


def _iter_trace_files_oldest_first(base_path: Path, *, max_backups: int = 10) -> list[Path]:
    files: list[Path] = []
    for idx in range(max_backups, 0, -1):
        cand = Path(f"{base_path}.{idx}")
        if cand.is_file():
            files.append(cand)
    if base_path.is_file():
        files.append(base_path)
    return files


def read_recent_traces(
    base_path: Path,
    *,
    last: int = 10,
    event_types: set[str] | None = None,
    outcome: str | None = None,
    errors_only: bool = False,
) -> list[dict[str, Any]]:
    """Read the latest matching trace records (chronological order, spanning rotated backups)."""
    want_outcome = (outcome or "").strip().upper()
    matched: list[dict[str, Any]] = []

    for fpath in _iter_trace_files_oldest_first(base_path):
        try:
            lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            ev = str(rec.get("event_type") or "")
            if event_types and ev not in event_types:
                continue
            if want_outcome:
                rec_out = str((rec.get("decision") or {}).get("outcome") or "").upper()
                if rec_out != want_outcome:
                    continue
            if errors_only:
                dec_out = str((rec.get("decision") or {}).get("outcome") or "").upper()
                err_txt = str((rec.get("agent") or {}).get("error") or "")
                is_issue = (
                    bool(err_txt)
                    or "ERR" in dec_out
                    or "WARN" in dec_out
                    or dec_out in ("ECHO_DROP", "LOCAL_NO_MOUTH")
                    or ev == "barge_in"
                )
                if not is_issue:
                    continue
            matched.append(rec)

    if last > 0:
        return matched[-last:]
    return matched


def export_replay_fixture(record: dict[str, Any]) -> dict[str, Any]:
    """Convert a trace record into a self-contained regression/replay test fixture."""
    ev = str(record.get("event_type") or "")
    if ev == "turn":
        inp = record.get("input") or {}
        perc = record.get("perception") or {}
        echo = record.get("echo_guard") or {}
        dec = record.get("decision") or {}
        agent = record.get("agent") or {}
        return {
            "fixture_kind": "turn_replay",
            "ts": record.get("ts", ""),
            "input": {
                "speaker": inp.get("speaker", "S1"),
                "raw": inp.get("raw", ""),
                "kana": inp.get("kana", ""),
                "is_manual": bool(inp.get("is_manual")),
                "ai_speaking": bool(inp.get("ai_speaking")),
                "sec_since_ai": inp.get("sec_since_ai"),
                "partials": list(inp.get("partials") or []),
            },
            "faces": list(perc.get("faces") or []),
            "effective_config": dict(record.get("effective_config") or {}),
            "observed": {
                "echo_is_echo": bool(echo.get("is_echo")),
                "echo_reason": echo.get("reason", ""),
                "outcome": dec.get("outcome", ""),
                "reason": dec.get("reason", ""),
                "spoken": list(agent.get("spoken") or []),
                "error": agent.get("error", ""),
            },
        }
    if ev == "barge_in":
        perc = record.get("perception") or {}
        return {
            "fixture_kind": "barge_in_replay",
            "ts": record.get("ts", ""),
            "partial_text": record.get("partial_text", ""),
            "faces": list(perc.get("faces") or []),
            "effective_config": dict(record.get("effective_config") or {}),
            "observed": {
                "source": record.get("source", ""),
                "reason": record.get("reason", ""),
                "interruption": dict(record.get("interruption") or {}),
            },
        }
    return {"fixture_kind": ev or "event", "record": record}


def format_trace_summary(records: list[dict[str, Any]]) -> str:
    """Format trace records into a compact human- and agent-readable diagnostic report."""
    if not records:
        return "(該当するターンログがありません)"

    lines: list[str] = []
    for rec in records:
        ts = str(rec.get("ts") or "")
        hhmmss = ts[11:19] if len(ts) >= 19 else ts
        ev = str(rec.get("event_type") or "")
        if ev == "turn":
            inp = rec.get("input") or {}
            dec = rec.get("decision") or {}
            echo = rec.get("echo_guard") or {}
            agent = rec.get("agent") or {}
            timing = rec.get("timing") or {}
            perc = rec.get("perception") or {}
            faces = perc.get("faces") or []

            out = str(dec.get("outcome") or "?")
            spk = str(inp.get("speaker") or "?")
            raw = str(inp.get("raw") or "")
            lat_parts: list[str] = []
            if timing.get("queue_wait_ms") is not None:
                lat_parts.append(f"q={timing['queue_wait_ms']:.0f}ms")
            if agent.get("latency_ms") is not None:
                lat_parts.append(f"llm={agent['latency_ms']:.0f}ms")
            if timing.get("total_ms") is not None:
                lat_parts.append(f"total={timing['total_ms']:.0f}ms")
            lat_str = f" ({', '.join(lat_parts)})" if lat_parts else ""

            face_desc = (
                ",".join(
                    f"{f.get('face_id')}{'(talk)' if f.get('mouth_moving') else ''}"
                    for f in faces
                )
                or "none"
            )
            lines.append(f"[{hhmmss}] TURN {out}{lat_str} | [{spk}] {raw} | faces={face_desc}")

            detail_bits: list[str] = []
            if echo.get("is_echo"):
                sim = echo.get("similarity")
                sim_s = f" sim={sim:.2f}" if isinstance(sim, (int, float)) else ""
                detail_bits.append(f"echo={echo.get('reason')}{sim_s}")
            if dec.get("reason"):
                detail_bits.append(f"reason={dec['reason']}")
            if agent.get("spoken"):
                detail_bits.append(f"speak={' / '.join(agent['spoken'])[:100]}")
            if agent.get("error"):
                detail_bits.append(f"ERROR={agent['error'][:140]}")
            elif out == "DIRECT_PROTOCOL_WARN" and agent.get("raw_snippet"):
                detail_bits.append(f"raw={agent['raw_snippet'][:120]}")
            if detail_bits:
                lines.append("    " + " | ".join(detail_bits))
        elif ev == "barge_in":
            src = rec.get("source", "")
            reason = rec.get("reason", "")
            partial = rec.get("partial_text", "")
            inter = rec.get("interruption") or {}
            lines.append(
                f"[{hhmmss}] BARGE-IN src={src} reason={reason or '-'} | partial='{partial[:60]}'"
            )
            if inter.get("spoken") or inter.get("remaining"):
                lines.append(
                    f"    spoken='{str(inter.get('spoken', ''))[:60]}' | remaining='{str(inter.get('remaining', ''))[:60]}'"
                )
        elif ev == "tts_synth":
            lines.append(
                f"[{hhmmss}] TTS ({rec.get('backend', '')}) synth={rec.get('synth_ms', 0):.0f}ms "
                f"audio={rec.get('audio_sec', 0):.2f}s | {str(rec.get('sentence', ''))[:80]}"
            )
        else:
            lines.append(f"[{hhmmss}] {ev}: {json.dumps(rec, ensure_ascii=False)[:140]}")
    return "\n".join(lines)
