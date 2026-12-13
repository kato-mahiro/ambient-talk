"""Short, quiet electronic sound cues (generated with wave + math; no external assets)."""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import tempfile
import wave
from collections.abc import Callable
from pathlib import Path

SAMPLE_RATE = 24000

# cue name -> list of (frequency Hz, duration sec); short & distinct
CUES: dict[str, list[tuple[float, float]]] = {
    "heard": [(1320.0, 0.06)],  # utterance accepted
    "task_start": [(880.0, 0.06), (1175.0, 0.07)],  # rising
    "task_done": [(1175.0, 0.06), (880.0, 0.07)],  # falling
    "approval": [(988.0, 0.07), (988.0, 0.07), (1319.0, 0.09)],  # attention
    "notice": [(1568.0, 0.05), (2093.0, 0.05)],  # discovery / read
}


def synth_cue(name: str, volume: float = 0.15) -> list[float]:
    """Return mono float samples (-1..1) for a cue. Unknown name -> empty list."""
    notes = CUES.get(name)
    if not notes:
        return []
    vol = max(0.0, min(1.0, volume))
    out: list[float] = []
    gap = [0.0] * int(SAMPLE_RATE * 0.015)
    for freq, dur in notes:
        n = int(SAMPLE_RATE * dur)
        fade = max(1, int(SAMPLE_RATE * 0.008))
        for i in range(n):
            env = min(1.0, i / fade, (n - i) / fade)
            out.append(vol * env * math.sin(2 * math.pi * freq * i / SAMPLE_RATE))
        out.extend(gap)
    return out


def write_cue_wav(path: Path, name: str, volume: float = 0.15) -> bool:
    samples = synth_cue(name, volume)
    if not samples:
        return False
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b"".join(struct.pack("<h", int(s * 32767)) for s in samples))
    return True


class SoundCuePlayer:
    """Fire-and-forget cue playback via pw-play / paplay (Linux) or afplay (macOS). Never raises."""

    def __init__(
        self,
        enabled: bool = True,
        volume: float = 0.15,
        cache_dir: Path | None = None,
        on_samples: Callable[[list[float], int], None] | None = None,
    ) -> None:
        self.enabled = enabled
        self.volume = volume
        self._dir = cache_dir or Path(tempfile.gettempdir()) / "ambient-talk-cues"
        self._player = shutil.which("pw-play") or shutil.which("paplay") or shutil.which("afplay")
        self._on_samples = on_samples

    def _wav(self, name: str) -> Path | None:
        path = self._dir / f"{name}_{int(self.volume * 1000)}.wav"
        if not path.exists():
            self._dir.mkdir(parents=True, exist_ok=True)
            if not write_cue_wav(path, name, self.volume):
                return None
        return path

    def play(self, name: str) -> bool:
        """Start playback asynchronously. Returns True if a player was spawned."""
        if not self.enabled:
            return False
        if self._on_samples is not None:
            try:
                samples = synth_cue(name, self.volume)
                if not samples:
                    return False
                self._on_samples(samples, SAMPLE_RATE)
                return True
            except Exception:  # noqa: BLE001 - cues must never break the app
                return False
        if not self._player:
            return False
        try:
            wav = self._wav(name)
            if wav is None:
                return False
            subprocess.Popen(
                [self._player, str(wav)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True
        except Exception:  # noqa: BLE001 - cues must never break the app
            return False
