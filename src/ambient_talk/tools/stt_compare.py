"""Soniox とローカル SenseVoice の文字起こしを左右に並べて比較する CLI ツール.

    .venv/bin/python -m ambient_talk.tools.stt_compare

マイク（既定は PipeWire AEC ソース ``ambient_aec_source``）を 1 本の
``sounddevice.InputStream`` で開き、同じ 16 kHz mono int16 PCM チャンクを
両方の認識器へ流す:

* Soniox（WebSocket、逐次結果。``<end>`` で 1 発話が確定）
* ローカル SenseVoice（Silero VAD 区切り、発話終了後にのみ結果が出る）

画面は左に Soniox、右にローカル（SenseVoice）の確定テキストを時系列で並べ、
各行に確定時刻と遅延（最後に声を検出した音声チャンクからテキスト確定までの ms）
を出す。``Ctrl+C`` で終了すると簡易サマリを表示する。比較・調整用の独立ツールで、
アプリ本体（``ambient-talk run``）からは import されない。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import sounddevice as sd
import websockets

from ..audio.local_stt import LocalSttShadow
from ..clients.soniox import (
    TARGET_SAMPLE_RATE,
    _resample_to_16k_int16,
    group_tokens_by_speaker,
    resolve_input_device,
)
from ..config import Settings

ECHO_CANCEL_CONF = "~/.config/pipewire/pipewire.conf.d/60-ambient-echo-cancel.conf"
# これを超える RMS のチャンクを「声」とみなし、遅延計測の基準時刻を更新する。
VOICE_RMS_THRESHOLD = 0.01


def _ensure_pulse_source() -> None:
    """cli.py と同じく、AEC ソースを既定の録音元にする（無ければ何もしない）。"""
    if "PULSE_SOURCE" not in os.environ and os.path.exists(
        os.path.expanduser(ECHO_CANCEL_CONF)
    ):
        os.environ["PULSE_SOURCE"] = "ambient_aec_source"


def _models_root(settings: Settings) -> Path:
    """``models/`` をプロジェクト直下から解決する（cwd が違っても動くように）。"""
    root = Path(settings.models_dir)
    if root.is_dir():
        return root
    return Path(__file__).resolve().parents[3] / "models"


def _rich_available() -> bool:
    try:
        import rich.live
        import rich.table
    except Exception:  # rich is optional
        return False
    return rich.live.Live is not None and rich.table.Table is not None


def _latency_style(ms: float) -> str:
    if ms < 500:
        return "green"
    if ms < 1500:
        return "yellow"
    return "red"


@dataclass
class CompareRow:
    """1 件の確定テキスト。"""

    source: str  # "soniox" | "local"
    time_str: str
    text: str
    latency_ms: float
    speaker: str | None = None
    duration_sec: float | None = None


# -- 表示 -------------------------------------------------------------------


class PlainView:
    """狭い端末・rich 無し向け。1 行ずつ [SONIOX]/[LOCAL] を時系列に出す。"""

    def __init__(self) -> None:
        self._status: dict[str, str] = {}

    def start(self) -> None:
        print(
            "STT 比較: Soniox（逐次） vs ローカル SenseVoice（発話終了後）  Ctrl+C で終了",
            flush=True,
        )

    def add_row(self, row: CompareRow) -> None:
        label = "SONIOX" if row.source == "soniox" else "LOCAL "
        note = " [発話終了後]" if row.source == "local" else ""
        spk = f" S{row.speaker}" if row.speaker else ""
        print(
            f"[{label} {row.time_str} +{row.latency_ms:.0f}ms{spk}]{note} {row.text}",
            flush=True,
        )

    def set_partial(self, text: str) -> None:
        """狭い端末では途中結果を出さない（画面が流れるため）。"""

    def set_status(self, key: str, value: str) -> None:
        if self._status.get(key) != value:
            self._status[key] = value
            print(f"[status] {key}: {value}", flush=True)

    def notice(self, message: str) -> None:
        print(f"[notice] {message}", flush=True)

    def refresh(self) -> None:
        pass

    def stop(self) -> None:
        pass


class RichView:
    """rich の 2 列 Live 表示（左 Soniox / 右 ローカル）。"""

    _TITLES: ClassVar[dict[str, tuple[str, str]]] = {
        "soniox": ("Soniox（クラウド・逐次）", "cyan"),
        "local": ("ローカル SenseVoice（発話終了後）", "magenta"),
    }

    def __init__(self, max_lines: int) -> None:
        self._rows: dict[str, deque[CompareRow]] = {
            "soniox": deque(maxlen=max_lines),
            "local": deque(maxlen=max_lines),
        }
        self._status: dict[str, str] = {
            "Soniox": "準備中",
            "Local": "準備中",
            "device": "-",
        }
        self._partial = ""
        self._notes: deque[str] = deque(maxlen=2)
        self._t0 = time.monotonic()
        self._console: Any = None
        self._live: Any = None

    def start(self) -> None:
        from rich.console import Console
        from rich.live import Live

        self._console = Console()
        self._t0 = time.monotonic()
        self._live = Live(
            self._render(),
            console=self._console,
            refresh_per_second=8,
            screen=True,
        )
        self._live.start()

    def add_row(self, row: CompareRow) -> None:
        self._rows[row.source].append(row)

    def set_partial(self, text: str) -> None:
        self._partial = text

    def set_status(self, key: str, value: str) -> None:
        self._status[key] = value

    def notice(self, message: str) -> None:
        self._notes.append(message)

    def refresh(self) -> None:
        if self._live is not None:
            self._live.update(self._render())

    def stop(self) -> None:
        if self._live is not None:
            try:
                self._live.stop()
            finally:
                self._live = None

    # -- rendering ---------------------------------------------------------

    def _render(self) -> Any:
        from rich.console import Group
        from rich.table import Table
        from rich.text import Text

        grid = Table.grid(expand=True)
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)
        grid.add_row(self._panel("soniox"), self._panel("local"))

        elapsed = time.monotonic() - self._t0
        header = Text.assemble(
            ("STT 比較", "bold"),
            ("  ", ""),
            (time.strftime("%M:%S", time.gmtime(elapsed)), "bold cyan"),
            (f"  device={self._status['device']}", "dim"),
            (f"  Soniox: {self._status['Soniox']}", "cyan"),
            (f"  Local: {self._status['Local']}", "magenta"),
        )

        footer_parts = [Text("Ctrl+C で終了 / 遅延 = 最後の声の音声チャンクから確定まで", style="dim")]
        if self._partial:
            footer_parts.append(Text(f"SONIOX partial: {self._partial}", style="dim italic"))
        for note in self._notes:
            footer_parts.append(Text(note, style="yellow"))
        return Group(header, grid, *footer_parts)

    def _panel(self, source: str) -> Any:
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        title, color = self._TITLES[source]
        table = Table.grid(padding=(0, 1))
        table.add_column(width=8, no_wrap=True)
        table.add_column(width=8, no_wrap=True)
        table.add_column(ratio=1, overflow="fold")
        for row in self._rows[source]:
            spk = f" S{row.speaker}" if row.speaker else ""
            table.add_row(
                Text(f"{row.time_str}{spk}", style="dim"),
                Text(f"+{row.latency_ms:.0f}ms", style=_latency_style(row.latency_ms)),
                Text(row.text),
            )
        if not self._rows[source]:
            table.add_row(
                Text("--:--:--", style="dim"),
                Text(""),
                Text("（まだ結果なし）", style="dim"),
            )
        return Panel(table, title=title, border_style=color, title_align="left")


# -- 比較本体 ---------------------------------------------------------------


class SttCompare:
    """1 本のマイク入力を Soniox とローカル SenseVoice の両方へ流す比較ツール。"""

    def __init__(
        self,
        *,
        api_key: str,
        ws_url: str,
        model: str,
        device: int | None,
        models_root: Path,
        max_lines: int = 12,
        plain: bool = False,
        partials: bool = True,
        duration: float | None = None,
        use_local: bool = True,
    ) -> None:
        self.api_key = api_key
        self.ws_url = ws_url
        self.model = model
        self.device = device
        self.models_root = Path(models_root)
        self.partials = partials
        self.duration = duration
        self.use_local = use_local

        self.view: Any = PlainView() if plain else RichView(max_lines)
        self.rows: list[CompareRow] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._audio_q: asyncio.Queue[bytes] | None = None
        self._local: LocalSttShadow | None = None
        self._last_voiced = time.monotonic()
        self._closed = False
        self._status_notice_ts = 0.0
        self._status_notice_count = 0

    # -- lifecycle ---------------------------------------------------------

    def run(self) -> int:
        try:
            asyncio.run(self._main())
        except KeyboardInterrupt:
            pass
        finally:
            self._shutdown()
        self._print_summary()
        return 0

    async def _main(self) -> None:
        loop = asyncio.get_running_loop()
        self._loop = loop
        self._stop = asyncio.Event()
        self._audio_q = asyncio.Queue(maxsize=100)
        self._last_voiced = time.monotonic()

        self.view.start()
        if self.use_local:
            self.view.set_status("Local", "モデル読込中")
            self._local = LocalSttShadow(
                on_result=self._on_local_result,
                model_dir=self.models_root / "sense-voice",
                vad_model_path=self.models_root / "silero_vad.onnx",
            )
            if not self._local.start():
                self._local = None
                self.view.set_status("Local", "起動失敗")

        device = resolve_input_device(self.device)
        try:
            sd.check_input_settings(
                device=device, channels=1, samplerate=TARGET_SAMPLE_RATE, dtype="float32"
            )
            capture_rate = TARGET_SAMPLE_RATE
        except Exception:
            info = sd.query_devices(device, kind="input")
            capture_rate = int(info["default_samplerate"])
        blocksize = max(160, int(capture_rate * 0.08))
        self.view.set_status("device", f"{device} @ {capture_rate}Hz")

        def _callback(
            indata: np.ndarray, frames: int, _time_info: Any, status: sd.CallbackFlags
        ) -> None:
            if status:
                # overflow/underflow は毎チャンク出るので数秒に 1 回だけ知らせる。
                self._status_notice_count += 1
                now = time.monotonic()
                if now - self._status_notice_ts > 5.0:
                    self._status_notice_ts = now
                    self.view.notice(
                        f"audio: {status} ({self._status_notice_count} 回目)"
                    )
            pcm = _resample_to_16k_int16(indata, capture_rate)
            mono = np.frombuffer(pcm, dtype=np.int16)
            if mono.size:
                rms = float(np.sqrt(np.mean((mono.astype(np.float32) / 32768.0) ** 2)))
                if rms > VOICE_RMS_THRESHOLD:
                    self._last_voiced = time.monotonic()
            local = self._local
            if local is not None:
                local.feed_pcm(pcm)
            try:
                loop.call_soon_threadsafe(self._enqueue_audio, pcm)
            except RuntimeError:  # ループ終了直後
                pass

        tasks: list[asyncio.Task[Any]] = []
        try:
            with sd.InputStream(
                device=device,
                channels=1,
                samplerate=capture_rate,
                blocksize=blocksize,
                dtype="float32",
                callback=_callback,
            ):
                tasks.append(asyncio.create_task(self._ui_loop()))
                if self.api_key:
                    tasks.append(asyncio.create_task(self._soniox_worker()))
                else:
                    self.view.set_status("Soniox", "APIキーなし")
                if self.duration:
                    tasks.append(asyncio.create_task(self._auto_stop(self.duration)))
                try:
                    await self._stop.wait()
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            self._stop_local()
            self.view.stop()

    def _shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_local()
        self.view.stop()

    def _stop_local(self) -> None:
        local, self._local = self._local, None
        if local is not None:
            try:
                local.stop()
            except Exception:  # noqa: BLE001 - shutdown must not raise
                pass

    async def _auto_stop(self, seconds: float) -> None:
        await asyncio.sleep(seconds)
        self._stop_now()

    def _stop_now(self) -> None:
        stop = self._stop
        if stop is not None:
            stop.set()

    # -- audio / events ----------------------------------------------------

    def _enqueue_audio(self, pcm: bytes) -> None:
        queue = self._audio_q
        if queue is None:
            return
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        queue.put_nowait(pcm)

    def _emit(
        self,
        source: str,
        text: str,
        *,
        speaker: str | None = None,
        duration_sec: float | None = None,
    ) -> None:
        text = text.strip()
        if not text:
            return
        now = time.monotonic()
        row = CompareRow(
            source=source,
            time_str=time.strftime("%H:%M:%S"),
            text=text,
            latency_ms=max(0.0, (now - self._last_voiced) * 1000.0),
            speaker=speaker,
            duration_sec=duration_sec,
        )
        self.rows.append(row)
        self.view.add_row(row)
        if source == "soniox":
            self.view.set_partial("")

    def _on_local_result(self, text: str, duration_sec: float) -> None:
        """LocalSttShadow のワーカースレッドから呼ばれる。"""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(
                self._emit, "local", text, duration_sec=duration_sec
            )
        except RuntimeError:
            pass

    async def _ui_loop(self) -> None:
        while not self._stop.is_set():  # type: ignore[union-attr]
            local = self._local
            if local is not None:
                if local.available:
                    self.view.set_status("Local", "準備完了")
                elif local.failed:
                    self.view.set_status("Local", "準備失敗")
            self.view.refresh()
            await asyncio.sleep(0.1)

    # -- Soniox ------------------------------------------------------------

    def _soniox_config(self) -> dict[str, Any]:
        return {
            "api_key": self.api_key,
            "model": self.model,
            "audio_format": "pcm_s16le",
            "sample_rate": TARGET_SAMPLE_RATE,
            "num_channels": 1,
            "language_hints": ["ja", "en"],
            "enable_endpoint_detection": True,
            "enable_speaker_diarization": True,
        }

    async def _soniox_worker(self) -> None:
        try:
            async with websockets.connect(
                self.ws_url,
                additional_headers={"Authorization": f"Bearer {self.api_key}"},
                open_timeout=20.0,
            ) as ws:
                await ws.send(json.dumps(self._soniox_config()))
                self.view.set_status("Soniox", f"接続OK ({self.model})")
                sender = asyncio.create_task(self._pump_audio(ws))
                try:
                    await self._receive(ws)
                finally:
                    sender.cancel()
                    try:
                        await ws.send("")
                    except Exception:  # noqa: BLE001 - best effort flush
                        pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - ローカル側は動かし続ける
            self.view.set_status("Soniox", f"エラー: {exc}")
            self.view.notice(f"Soniox エラー: {exc}")

    async def _pump_audio(self, ws: Any) -> None:
        queue = self._audio_q
        assert queue is not None
        while True:
            pcm = await queue.get()
            await ws.send(pcm)

    async def _receive(self, ws: Any) -> None:
        final_tokens: list[tuple[str | None, str]] = []
        async for raw in ws:
            if not isinstance(raw, str):
                continue
            msg = json.loads(raw)
            if msg.get("error_code"):
                raise RuntimeError(f"{msg['error_code']}: {msg.get('error_message')}")

            provisional: list[tuple[str | None, str]] = []
            hit_endpoint = False
            for tok in msg.get("tokens", []):
                text = tok.get("text", "")
                if text == "<end>":
                    hit_endpoint = True
                    continue
                spk_raw = tok.get("speaker")
                spk = str(spk_raw) if spk_raw is not None else None
                (final_tokens if tok.get("is_final") else provisional).append((spk, text))

            if self.partials:
                preview = "".join(t for _, t in final_tokens) + "".join(
                    t for _, t in provisional
                )
                self.view.set_partial(preview.strip())

            if hit_endpoint:
                if final_tokens:
                    segments = group_tokens_by_speaker(final_tokens)
                    text = " ".join(s.text for s in segments)
                    speakers = {s.speaker for s in segments if s.speaker}
                    self._emit(
                        "soniox",
                        text,
                        speaker=",".join(sorted(speakers)) or None,
                    )
                final_tokens.clear()
                self.view.set_partial("")

    # -- summary -----------------------------------------------------------

    def _print_summary(self) -> None:
        lines = []
        for source, label in (("soniox", "Soniox  "), ("local", "ローカル ")):
            rows = [r for r in self.rows if r.source == source]
            if not rows:
                lines.append(f"{label}: 結果なし")
                continue
            avg = sum(r.latency_ms for r in rows) / len(rows)
            chars = sum(len(r.text) for r in rows)
            extra = ""
            if source == "local":
                speech = sum(r.duration_sec or 0.0 for r in rows)
                extra = f" / 音声合計 {speech:.1f}s"
            lines.append(
                f"{label}: {len(rows)} 発話 / 平均遅延 {avg:.0f}ms / {chars} 文字{extra}"
            )

        print(flush=True)
        print("=== STT 比較サマリ ===", flush=True)
        for line in lines:
            print(line, flush=True)


# -- CLI --------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stt-compare",
        description="Soniox とローカル SenseVoice の文字起こしを左右に並べて比較する",
    )
    parser.add_argument(
        "--device", type=int, default=None,
        help="入力デバイス番号（既定: AEC ソース → sd.default.device）",
    )
    parser.add_argument("--models-dir", default=None, help="モデル置き場（既定: models/）")
    parser.add_argument("--model", default=None, help="Soniox モデル（既定: .env の設定）")
    parser.add_argument(
        "--duration", type=float, default=None, help="この秒数で自動終了（動作確認用）"
    )
    parser.add_argument("--max-lines", type=int, default=12, help="各列に残す履歴行数")
    parser.add_argument(
        "--plain", action="store_true", help="2 列画面を使わず 1 行ずつの表示にする"
    )
    parser.add_argument(
        "--no-partials", action="store_true", help="Soniox の途中結果を表示しない"
    )
    parser.add_argument("--no-local", action="store_true", help="ローカル SenseVoice を動かさない")
    args = parser.parse_args(argv)

    _ensure_pulse_source()
    settings = Settings()
    models_root = Path(args.models_dir) if args.models_dir else _models_root(settings)
    plain = (
        args.plain
        or not _rich_available()
        or not sys.stdout.isatty()
        or shutil.get_terminal_size().columns < 80
    )

    app = SttCompare(
        api_key=settings.soniox_api_key,
        ws_url=settings.soniox_ws_url,
        model=args.model or settings.soniox_model,
        device=args.device,
        models_root=models_root,
        max_lines=max(3, args.max_lines),
        plain=plain,
        partials=not args.no_partials,
        duration=args.duration,
        use_local=not args.no_local,
    )
    if not app.api_key:
        print(
            "[warn] SONIOX_API_KEY が .env に無いため、Soniox 側は動きません",
            file=sys.stderr,
            flush=True,
        )
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
