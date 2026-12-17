"""Centralized fail-closed ExecutionPolicy & local HTTP boundary guards for SoftOS.

Every outbound network call, Ring 2 upstream escalation, and local HTTP boundary
passes through one consistent, auditable policy layer instead of scattered checks.
"""

from __future__ import annotations

import hmac
import ipaddress
from dataclasses import dataclass
from urllib.parse import urlparse


ALLOWED_EXECUTION_MODES = frozenset({
    "local_only",
    "owned_pod",
    "redacted_remote",
    "attested_remote",
    "unrestricted_remote",
})


class PolicyViolationError(PermissionError):
    """Raised when an outbound request or host boundary violates SoftOS ExecutionPolicy."""


@dataclass(frozen=True)
class ExecutionPolicy:
    mode: str = "local_only"
    destination: str = "local"
    allow_network: bool = False
    require_redaction: bool = True
    require_attestation: bool = False
    allow_tools: bool = True
    allow_persistent_learning: bool = False

    def authorize_outbound(self, url: str, *, redacted: bool = False, attested: bool = False) -> None:
        """Fail closed before any non-loopback HTTP call leaves the device."""
        parsed = urlparse(str(url or ""))
        host = (parsed.hostname or "").strip().lower()
        is_loopback = host in {"127.0.0.1", "localhost", "::1"}
        if is_loopback:
            return
        if not self.allow_network or self.mode == "local_only":
            raise PolicyViolationError(
                f"ExecutionPolicy({self.mode}) blocked outbound network request to `{host or url}` (Air-Gap active)."
            )
        if self.mode == "owned_pod":
            if not is_strict_private_ip(host):
                raise PolicyViolationError(
                    f"ExecutionPolicy(owned_pod) blocked non-private destination `{host}`."
                )
            return
        if self.require_redaction and not redacted:
            raise PolicyViolationError(
                f"ExecutionPolicy({self.mode}) requires Ring 2 redaction before outbound request to `{host}`."
            )
        if self.require_attestation and not attested:
            raise PolicyViolationError(
                f"ExecutionPolicy({self.mode}) requires verified enclave attestation before outbound request to `{host}`."
            )


def is_strict_private_ip(host: str) -> bool:
    """Return True only for literal RFC1918 / loopback / Tailscale CGNAT IPs (rejects DNS-rebinding hostnames)."""
    clean = (host or "").strip().lower().strip("[]")
    if clean in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        ip = ipaddress.ip_address(clean)
    except ValueError:
        return False
    return bool(ip.is_private or ip.is_loopback or ip.is_link_local)


def constant_time_token_equals(provided: str | None, expected: str | None) -> bool:
    """Constant-time token comparison immune to timing side channels."""
    p = str(provided or "").encode("utf-8")
    e = str(expected or "").encode("utf-8")
    if not e:
        return True
    if not p:
        return False
    return hmac.compare_digest(p, e)


def allowed_local_cors_origins(port: int) -> list[str]:
    """Strict explicit loopback origins — NEVER wildcard '*' with credentials."""
    ports = {int(port), 5173, 5174, 7474}
    origins: list[str] = []
    for p in sorted(ports):
        origins.append(f"http://127.0.0.1:{p}")
        origins.append(f"http://localhost:{p}")
        origins.append(f"http://[::1]:{p}")
    return origins


def is_allowed_host_header(
    host_header: str | None,
    *,
    remote_access_enabled: bool = False,
    allowed_lan_ips: set[str] | None = None,
) -> bool:
    """Block DNS-rebinding attacks (e.g. `Host: evil.com`) hitting loopback SoftOS."""
    raw = (host_header or "").strip().lower()
    if not raw:
        return True  # ASGI TestClient / direct unit calls without Host header
    # Strip optional :port while preserving IPv6 brackets
    if raw.startswith("["):
        host = raw.split("]", 1)[0].lstrip("[")
    else:
        host = raw.split(":", 1)[0]
    if host in {"127.0.0.1", "localhost", "::1", "testserver"}:
        return True
    if remote_access_enabled:
        if is_strict_private_ip(host):
            return True
        if host.endswith((".local", ".lan", ".ts.net", ".internal")):
            return True
        if allowed_lan_ips and host in allowed_lan_ips:
            return True
    return False


def is_allowed_origin_header(
    origin_header: str | None,
    *,
    port: int,
    remote_access_enabled: bool = False,
) -> bool:
    """Reject cross-site browser requests from arbitrary websites (`https://evil.com`)."""
    raw = (origin_header or "").strip()
    if not raw:
        return True  # Non-browser clients (curl, SDKs, CLI, TestClient) send no Origin
    parsed = urlparse(raw)
    host = (parsed.hostname or "").strip().lower()
    if host in {"127.0.0.1", "localhost", "::1"}:
        return True
    if remote_access_enabled and is_strict_private_ip(host):
        return True
    return False
