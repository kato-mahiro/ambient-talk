"""Tailscale Serve lifecycle management and terminal QR code rendering.

Uses foreground ``tailscale serve --https=<port> http://127.0.0.1:<local_port>`` so the
temporary route is automatically removed on exit without touching any pre-existing serve
routes (e.g. 443 / 9443).
"""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import signal
import subprocess
from dataclasses import dataclass
from typing import Any

import segno

DEFAULT_PHONE_HTTPS_PORTS: tuple[int, ...] = (8443, 8444, 8445, 8446, 8447, 10000, 10001, 10002)


class TailscaleError(RuntimeError):
    """Raised when Tailscale CLI is missing, disconnected, or serve fails."""


@dataclass(frozen=True)
class TailscaleInfo:
    dns_name: str
    tailscale_ips: list[str]
    cert_domains: list[str]
    backend_state: str


def _find_tailscale_bin() -> str:
    path = shutil.which("tailscale")
    if not path:
        raise TailscaleError(
            "tailscale コマンドが見つかりません。Tailscale をインストールしてログインしてください。"
        )
    return path


def parse_tailscale_status(data: dict[str, Any]) -> TailscaleInfo:
    """Parse ``tailscale status --self --json`` output into a structured summary."""
    backend_state = str(data.get("BackendState") or "")
    self_node = data.get("Self") or {}
    raw_dns = str(self_node.get("DNSName") or "").strip().rstrip(".")
    cert_domains = [str(d).strip().rstrip(".") for d in (data.get("CertDomains") or []) if str(d).strip()]
    ips = [str(ip).strip() for ip in (data.get("TailscaleIPs") or self_node.get("TailscaleIPs") or []) if str(ip).strip()]
    dns_name = raw_dns or (cert_domains[0] if cert_domains else "")
    return TailscaleInfo(
        dns_name=dns_name,
        tailscale_ips=ips,
        cert_domains=cert_domains,
        backend_state=backend_state,
    )


def parse_used_serve_ports(data: dict[str, Any]) -> set[int]:
    """Extract currently bound Tailscale Serve TCP/HTTPS ports from ``serve status --json``."""
    ports: set[int] = set()
    tcp = data.get("TCP")
    if isinstance(tcp, dict):
        for key in tcp:
            try:
                ports.add(int(str(key)))
            except ValueError:
                pass
    web = data.get("Web")
    if isinstance(web, dict):
        for host_port in web:
            if ":" in str(host_port):
                try:
                    ports.add(int(str(host_port).rsplit(":", 1)[1]))
                except ValueError:
                    pass
    return ports


def pick_serve_port(preferred: int | None, used_ports: set[int]) -> int:
    """Choose a free HTTPS port for Tailscale Serve without clobbering existing routes."""
    if preferred is not None:
        if preferred <= 0 or preferred > 65535:
            raise TailscaleError(f"不正なポート番号です: {preferred}")
        if preferred in used_ports:
            raise TailscaleError(
                f"Tailscale Serve のポート {preferred} はすでに使用中です。別の --phone-port を指定してください。"
            )
        return preferred
    for candidate in DEFAULT_PHONE_HTTPS_PORTS:
        if candidate not in used_ports:
            return candidate
    for candidate in range(10003, 10100):
        if candidate not in used_ports:
            return candidate
    raise TailscaleError("Tailscale Serve に使える空き HTTPS ポートが見つかりませんでした。")


def get_tailscale_info(*, tailscale_bin: str | None = None) -> TailscaleInfo:
    exe = tailscale_bin or _find_tailscale_bin()
    proc = subprocess.run(
        [exe, "status", "--self", "--json"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
        raise TailscaleError(f"tailscale status の取得に失敗しました: {detail}")
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise TailscaleError(f"tailscale status の JSON 解析に失敗しました: {exc}") from exc
    info = parse_tailscale_status(data)
    if info.backend_state and info.backend_state != "Running":
        raise TailscaleError(f"Tailscale が稼働していません (state={info.backend_state})。")
    if not info.dns_name:
        raise TailscaleError("Tailscale MagicDNS ホスト名を取得できませんでした。MagicDNS と HTTPS を有効にしてください。")
    if not info.cert_domains:
        raise TailscaleError(
            "Tailscale の HTTPS 証明書 (CertDomains) が有効になっていません。Tailscale 管理画面で HTTPS Certificates を有効にしてください。"
        )
    return info


def get_used_serve_ports(*, tailscale_bin: str | None = None) -> set[int]:
    exe = tailscale_bin or _find_tailscale_bin()
    proc = subprocess.run(
        [exe, "serve", "status", "--json"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return set()
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return set()
    return parse_used_serve_ports(data)


def render_qr_terminal(url: str) -> str:
    """Render a compact Unicode QR code suitable for dark/light terminal emulators."""
    qr = segno.make(url, error="l")
    buf = io.StringIO()
    qr.terminal(out=buf, compact=True, border=1)
    return buf.getvalue().rstrip("\n")


class TailscaleServeHandle:
    """Runs ``tailscale serve`` in the foreground for a single temporary HTTPS port."""

    def __init__(self, *, tailscale_bin: str | None = None) -> None:
        self._bin = tailscale_bin
        self._proc: asyncio.subprocess.Process | None = None
        self.https_port: int | None = None
        self.base_url: str = ""
        self.info: TailscaleInfo | None = None

    async def start(self, *, local_port: int, https_port: int | None = None) -> str:
        exe = self._bin or _find_tailscale_bin()
        info = await asyncio.to_thread(get_tailscale_info, tailscale_bin=exe)
        used = await asyncio.to_thread(get_used_serve_ports, tailscale_bin=exe)
        chosen = pick_serve_port(https_port, used)
        target = f"http://127.0.0.1:{local_port}"

        self._proc = await asyncio.create_subprocess_exec(
            exe,
            "serve",
            "--yes",
            f"--https={chosen}",
            target,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self.info = info
        self.https_port = chosen
        self.base_url = (
            f"https://{info.dns_name}"
            if chosen == 443
            else f"https://{info.dns_name}:{chosen}"
        )

        # Wait briefly until the route appears in `tailscale serve status --json` or process exits.
        deadline = asyncio.get_running_loop().time() + 6.0
        while asyncio.get_running_loop().time() < deadline:
            if self._proc.returncode is not None:
                out_b, err_b = await self._proc.communicate()
                msg = (err_b or out_b).decode("utf-8", errors="replace").strip()
                self._proc = None
                raise TailscaleError(f"tailscale serve の起動に失敗しました: {msg or 'unknown error'}")
            current_ports = await asyncio.to_thread(get_used_serve_ports, tailscale_bin=exe)
            if chosen in current_ports:
                return self.base_url
            await asyncio.sleep(0.25)

        if self._proc.returncode is not None:
            out_b, err_b = await self._proc.communicate()
            msg = (err_b or out_b).decode("utf-8", errors="replace").strip()
            self._proc = None
            raise TailscaleError(f"tailscale serve が終了しました: {msg}")
        return self.base_url

    async def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None or proc.returncode is not None:
            return
        try:
            proc.send_signal(signal.SIGINT)
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=4.0)
        except asyncio.TimeoutError:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
