"""Zero-config LAN shard auto-discovery for SoftOS Ring 1 Trusted Pods.

Uses a lightweight, zero-dependency UDP probe/offer protocol (default port 7479)
so spare Macs and PCs running `softos shard` are immediately discoverable on the
local Wi-Fi or Thunderbolt LAN without manual IP hunting.

Security invariant: discovery frames announce ONLY non-sensitive hardware metadata
and endpoint URLs — pairing tokens are NEVER transmitted over UDP.
"""

from __future__ import annotations

import json
import secrets
import socket
import threading
import time
from typing import Any

SOFTOS_DISCOVERY_PORT = 7479
SOFTOS_DISCOVERY_PROBE_MAGIC = "SOFTOS_SHARD_DISCOVER_V1"
SOFTOS_DISCOVERY_OFFER_MAGIC = "SOFTOS_SHARD_OFFER_V1"


class ShardDiscoveryBeacon:
    """Background UDP responder started automatically by `softos shard`."""

    def __init__(
        self,
        *,
        node_id: str,
        hostname: str,
        chip: str,
        total_ram_gb: float,
        ai_memory_gb: float,
        shard_port: int,
        advertise_host: str,
        requires_token: bool = True,
        version: str = "0.1.0",
        discovery_port: int = SOFTOS_DISCOVERY_PORT,
        bind_host: str = "0.0.0.0",
    ) -> None:
        self.node_id = str(node_id)
        self.hostname = str(hostname)
        self.chip = str(chip)
        self.total_ram_gb = round(float(total_ram_gb), 2)
        self.ai_memory_gb = round(float(ai_memory_gb), 2)
        self.shard_port = int(shard_port)
        self.advertise_host = str(advertise_host or "127.0.0.1")
        self.requires_token = bool(requires_token)
        self.version = str(version)
        self.discovery_port = int(discovery_port)
        self.bind_host = str(bind_host)

        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self.bound_port: int = self.discovery_port

    def _offer_payload(self, nonce: str, peer_ip: str) -> bytes:
        # Prefer loopback URL if queried from loopback and bound locally; otherwise LAN IP.
        adv_host = self.advertise_host
        if peer_ip == "127.0.0.1" and adv_host in ("0.0.0.0", ""):
            adv_host = "127.0.0.1"
        body = {
            "magic": SOFTOS_DISCOVERY_OFFER_MAGIC,
            "nonce": nonce,
            "node_id": self.node_id,
            "hostname": self.hostname,
            "chip": self.chip,
            "total_ram_gb": self.total_ram_gb,
            "ai_memory_gb": self.ai_memory_gb,
            "port": self.shard_port,
            "host": adv_host,
            "url": f"http://{adv_host}:{self.shard_port}",
            "requires_token": self.requires_token,
            "version": self.version,
        }
        return json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    def start(self) -> bool:
        """Start the UDP beacon listener thread. Returns False cleanly if port cannot bind."""
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop_event.clear()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass
            sock.bind((self.bind_host, self.discovery_port))
            sock.settimeout(0.25)
            self.bound_port = int(sock.getsockname()[1])
        except OSError:
            sock.close()
            return False

        self._sock = sock
        self._thread = threading.Thread(
            target=self._serve_loop,
            name=f"softos-beacon-{self.node_id[:8]}",
            daemon=True,
        )
        self._thread.start()
        return True

    def _serve_loop(self) -> None:
        sock = self._sock
        if sock is None:
            return
        while not self._stop_event.is_set():
            try:
                raw, addr = sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                msg = json.loads(raw.decode("utf-8", errors="ignore"))
            except Exception:
                continue
            if not isinstance(msg, dict) or msg.get("magic") != SOFTOS_DISCOVERY_PROBE_MAGIC:
                continue
            nonce = str(msg.get("nonce", "") or "")[:64]
            if not nonce:
                continue
            try:
                reply = self._offer_payload(nonce, peer_ip=str(addr[0]))
                sock.sendto(reply, addr)
            except OSError:
                continue

    def stop(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


def discover_lan_shards(
    *,
    timeout_s: float = 0.9,
    discovery_port: int = SOFTOS_DISCOVERY_PORT,
    include_loopback: bool = True,
) -> list[dict[str, Any]]:
    """Broadcast a Ring 1 LAN discovery probe and return all responding SoftOS shards."""
    timeout_clamped = max(0.15, min(float(timeout_s), 5.0))
    nonce = secrets.token_hex(12)
    probe = json.dumps(
        {"magic": SOFTOS_DISCOVERY_PROBE_MAGIC, "nonce": nonce},
        separators=(",", ":"),
    ).encode("utf-8")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    discovered: dict[str, dict[str, Any]] = {}
    t_start = time.perf_counter()
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(0.15)
        targets: list[tuple[str, int]] = [("255.255.255.255", int(discovery_port))]
        if include_loopback:
            targets.append(("127.0.0.1", int(discovery_port)))

        for target in targets:
            try:
                sock.sendto(probe, target)
            except OSError:
                continue

        deadline = t_start + timeout_clamped
        while time.perf_counter() < deadline:
            remaining = max(0.02, deadline - time.perf_counter())
            sock.settimeout(min(0.15, remaining))
            try:
                raw, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            rtt_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            try:
                data = json.loads(raw.decode("utf-8", errors="ignore"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            if data.get("magic") != SOFTOS_DISCOVERY_OFFER_MAGIC:
                continue
            if str(data.get("nonce", "")) != nonce:
                continue

            port = int(data.get("port", 7476))
            adv_host = str(data.get("host") or addr[0])
            source_ip = str(addr[0])
            # If the advertised host is non-routable (0.0.0.0), fall back to packet source IP.
            resolved_host = source_ip if adv_host in ("0.0.0.0", "") else adv_host
            url = f"http://{resolved_host}:{port}"
            node_id = str(data.get("node_id") or f"shard-{resolved_host}-{port}")
            key = f"{node_id}@{url}"
            if key in discovered:
                continue
            discovered[key] = {
                "node_id": node_id,
                "hostname": str(data.get("hostname") or resolved_host),
                "chip": str(data.get("chip") or "Unknown Silicon"),
                "total_ram_gb": float(data.get("total_ram_gb") or 0.0),
                "ai_memory_gb": float(data.get("ai_memory_gb") or 0.0),
                "host": resolved_host,
                "port": port,
                "url": url,
                "source_ip": source_ip,
                "requires_token": bool(data.get("requires_token", True)),
                "version": str(data.get("version") or "0.1.0"),
                "rtt_ms": rtt_ms,
            }
    finally:
        sock.close()

    results = list(discovered.values())
    results.sort(key=lambda item: (-item["total_ram_gb"], item["rtt_ms"]))
    return results
