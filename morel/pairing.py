"""Zero-Cloud 1-Command LAN Laptop Pairing & Bootstrap for SoftOS Ring 1 Pods.

Lets a user pair a second Mac/Linux laptop on the same home Wi-Fi or Tailscale network
in one command without pushing source code to GitHub or manually copying SSH keys:

1. Host Mac creates a single-use, short-lived (default 10 min) 256-bit pairing token.
2. Second laptop runs the printed 1-line `curl -fsSL http://<LAN_IP>:<PORT>/api/pod/bootstrap?token=... | bash`.
3. Second laptop downloads a clean source tarball over local Wi-Fi, installs `.venv` + SoftOS,
   generates its own Ed25519 device identity, and completes mutual key exchange via
   `POST /api/pod/pair/complete` (which atomically consumes the one-time token).
4. Both laptops immediately pin each other's Ed25519 public keys, share the 256-bit AES-256-GCM
   Pod key, link their Ring 1 Silicon Shards, and run their first bidirectional P2P Flashdrive sync.
"""

from __future__ import annotations

import io
import secrets
import tarfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from morel.flashdrive import FlashdriveStore
from morel.policy import constant_time_token_equals, is_strict_private_ip
from morel.qr import render_qr_ascii

_EXCLUDE_DIR_NAMES = frozenset({
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "site",
    "dist",
    "build",
    "hyperframes_launch",
    "video",
    ".next",
})

_EXCLUDE_SUFFIXES = frozenset({
    ".pyc",
    ".pyo",
    ".db",
    ".db-wal",
    ".db-shm",
    ".sqlite",
    ".safetensors",
    ".mp4",
    ".mov",
    ".wav",
    ".png",
    ".jpg",
    ".jpeg",
    ".zip",
})


@dataclass
class PairInvite:
    token: str
    pair_code: str
    host_url: str
    created_at: float
    expires_at: float
    consumed: bool = False
    consumed_by_device_id: str = ""
    consumed_at: float = 0.0

    def is_valid(self, now: float | None = None) -> tuple[bool, str]:
        ts = time.time() if now is None else now
        if self.consumed:
            return False, "invite_already_consumed"
        if ts > self.expires_at:
            return False, "invite_expired"
        return True, "ok"


class PodPairingManager:
    """In-memory single-use LAN pairing invite manager and source archive builder."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent
        self._lock = threading.RLock()
        self._invites: dict[str, PairInvite] = {}

    def create_invite(
        self,
        *,
        host_url: str,
        ttl_seconds: int = 600,
    ) -> dict[str, Any]:
        clean_url = str(host_url or "").strip().rstrip("/")
        token = secrets.token_urlsafe(32)
        code_raw = secrets.token_hex(3).upper()
        pair_code = f"{code_raw[:3]}-{code_raw[3:]}"
        now = time.time()
        ttl = max(30, min(int(ttl_seconds), 3600))
        invite = PairInvite(
            token=token,
            pair_code=pair_code,
            host_url=clean_url,
            created_at=now,
            expires_at=now + ttl,
        )
        with self._lock:
            # Prune expired invites
            self._invites = {
                k: v for k, v in self._invites.items() if not v.consumed and v.expires_at > now
            }
            self._invites[token] = invite

        bootstrap_url = f"{clean_url}/api/pod/bootstrap?token={token}"
        bootstrap_cmd = f'curl -fsSL "{bootstrap_url}" | bash'
        return {
            "token": token,
            "pair_code": pair_code,
            "host_url": clean_url,
            "bootstrap_url": bootstrap_url,
            "bootstrap_cmd": bootstrap_cmd,
            "expires_in_seconds": ttl,
            "expires_at": invite.expires_at,
            "qr_ascii": render_qr_ascii(bootstrap_url),
        }

    def validate_token(self, token: str) -> tuple[PairInvite | None, str]:
        provided = str(token or "").strip()
        if not provided:
            return None, "missing_pair_token"
        with self._lock:
            matched: PairInvite | None = None
            for stored_tok, inv in self._invites.items():
                if constant_time_token_equals(provided, stored_tok):
                    matched = inv
                    break
            if matched is None:
                return None, "unknown_pair_token"
            ok, reason = matched.is_valid()
            if not ok:
                return None, reason
            return matched, "ok"

    def complete_pairing(
        self,
        *,
        token: str,
        flashdrive: FlashdriveStore,
        peer_device_id: str,
        peer_device_name: str,
        peer_ed25519_public_key_hex: str,
        peer_url: str = "",
        shard_url: str = "",
        chip: str = "",
        total_ram_gb: float = 0.0,
        cluster_token: str = "",
        host_device_url: str = "",
    ) -> tuple[bool, int, dict[str, Any]]:
        """Atomically consume the single-use invite and mutually pair both devices."""
        with self._lock:
            matched: PairInvite | None = None
            for stored_tok, inv in self._invites.items():
                if constant_time_token_equals(token, stored_tok):
                    matched = inv
                    break
            if matched is None:
                return False, 401, {"error": "unknown_pair_token"}
            ok, reason = matched.is_valid()
            if not ok:
                status_code = 410 if reason == "invite_already_consumed" else 401
                return False, status_code, {"error": reason}

            # Register the joining laptop in host's trusted_peers (validates Ed25519 key format)
            try:
                peer_rec = flashdrive.add_trusted_peer(
                    device_id=peer_device_id,
                    device_name=peer_device_name,
                    ed25519_public_key_hex=peer_ed25519_public_key_hex,
                    peer_url=peer_url,
                    shard_url=shard_url,
                    chip=chip,
                    total_ram_gb=total_ram_gb,
                )
            except Exception as exc:
                return False, 400, {"error": f"invalid_peer_key:{exc}"}

            matched.consumed = True
            matched.consumed_by_device_id = peer_device_id
            matched.consumed_at = time.time()

        return (
            True,
            200,
            {
                "paired": True,
                "pod_id": flashdrive.identity.pod_id,
                "pod_key_hex": flashdrive.identity.pod_key_hex,
                "host_device_id": flashdrive.identity.device_id,
                "host_device_name": flashdrive.identity.device_name,
                "host_ed25519_public_key_hex": flashdrive.identity.ed25519_public_key_hex,
                "host_peer_url": host_device_url or matched.host_url,
                "cluster_token": cluster_token,
                "registered_peer": peer_rec,
            },
        )

    def build_source_archive(self) -> bytes:
        """Create a lightweight in-memory .tar.gz of SoftOS source (excluding venv/git/media/db)."""
        buf = io.BytesIO()
        root = self.repo_root
        with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
            for path in sorted(root.rglob("*")):
                rel = path.relative_to(root)
                if any(part in _EXCLUDE_DIR_NAMES for part in rel.parts):
                    continue
                if path.is_dir():
                    continue
                if path.suffix.lower() in _EXCLUDE_SUFFIXES:
                    continue
                if path.name.startswith(".DS_Store") or path.name.endswith(".egg-info"):
                    continue
                try:
                    if path.stat().st_size > 4 * 1024 * 1024:
                        continue
                    tf.add(str(path), arcname=str(rel))
                except OSError:
                    continue
        return buf.getvalue()

    def build_lan_bootstrap_script(self, invite: PairInvite, *, host_name: str, pod_id: str) -> str:
        """Generate a clean, auditable bash bootstrapper for a second laptop on the same LAN."""
        host_url = invite.host_url.rstrip("/")
        token = invite.token
        return f"""#!/usr/bin/env bash
set -euo pipefail

HOST_URL="{host_url}"
PAIR_TOKEN="{token}"
INSTALL_DIR="${{SOFTOS_DIR:-$HOME/softos}}"
LOCAL_PORT="${{SOFTOS_PORT:-7474}}"
SHARD_PORT="${{SOFTOS_SHARD_PORT:-7476}}"

echo ""
echo "=========================================================="
echo "  SoftOS Ring 1 Pod Pairing -> {host_name} ({pod_id})"
echo "=========================================================="
echo "  Install dir : $INSTALL_DIR"
echo "  Host node   : $HOST_URL"
echo ""

mkdir -p "$INSTALL_DIR"
TMP_TAR="$(mktemp /tmp/softos-bundle-XXXXXX.tar.gz)"
trap 'rm -f "$TMP_TAR"' EXIT

echo "[1/5] Downloading SoftOS directly over local LAN..."
curl -fsSL "$HOST_URL/api/pod/bundle.tar.gz?token=$PAIR_TOKEN" -o "$TMP_TAR"
tar -xzf "$TMP_TAR" -C "$INSTALL_DIR"

echo "[2/5] Setting up Python environment..."
PY_BIN=""
for cand in python3.12 python3.13 python3.11 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    VER="$("$cand" -c 'import sys; print(f"{{sys.version_info.major}}.{{sys.version_info.minor}}")' 2>/dev/null || echo "0.0")"
    MAJ="${{VER%%.*}}"
    MIN="${{VER##*.}}"
    if [ "$MAJ" -ge 3 ] && [ "$MIN" -ge 11 ]; then
      PY_BIN="$cand"
      break
    fi
  fi
done
if [ -z "$PY_BIN" ]; then
  echo "ERROR: Python 3.11+ is required (install via: brew install python@3.12)" >&2
  exit 1
fi

cd "$INSTALL_DIR"
if [ ! -d ".venv" ]; then
  "$PY_BIN" -m venv .venv
fi
.venv/bin/pip install --upgrade pip >/dev/null
.venv/bin/pip install -e . >/dev/null

if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
  echo "[3/5] Apple Silicon detected — ensuring MLX backend is ready..."
  .venv/bin/pip install mlx mlx-lm >/dev/null || true
else
  echo "[3/5] Non-Apple-Silicon host detected — running in cross-platform SoftOS mode."
fi

echo "[4/5] Completing mutual Ed25519 + AES-256-GCM Ring 1 Pod pairing..."
.venv/bin/python - <<PYEOF
import json, os, socket, httpx
from morel.flashdrive import FlashdriveStore
from morel.hardware import profile_hardware
from morel.store import MorelStore

hw = profile_hardware()
store = MorelStore()
fd = FlashdriveStore(store.home_dir, device_name=socket.gethostname())
lan_ip = hw.lan_ip or "127.0.0.1"
peer_url = f"http://{{lan_ip}}:$LOCAL_PORT"
shard_url = f"http://{{lan_ip}}:$SHARD_PORT"

resp = httpx.post(
    "$HOST_URL/api/pod/pair/complete",
    json={{
        "token": "$PAIR_TOKEN",
        "device_id": fd.identity.device_id,
        "device_name": fd.identity.device_name,
        "ed25519_public_key_hex": fd.identity.ed25519_public_key_hex,
        "peer_url": peer_url,
        "shard_url": shard_url,
        "chip": hw.accelerator_name,
        "total_ram_gb": hw.total_ram_gb,
    }},
    timeout=15.0,
)
resp.raise_for_status()
data = resp.json()
fd.identity.adopt_pod_key(data["pod_key_hex"])
fd.add_trusted_peer(
    device_id=data["host_device_id"],
    device_name=data["host_device_name"],
    ed25519_public_key_hex=data["host_ed25519_public_key_hex"],
    peer_url=data["host_peer_url"],
)
if data.get("cluster_token"):
    store.set_setting("cluster_token", data["cluster_token"])
store.set_setting("remote_access_enabled", True)

ingested = fd.ingest_local_agent_threads(limit_per_platform=25)
sync_res = fd.sync_with_peer(data["host_peer_url"])
print(f"  Paired Pod ID   : {{fd.identity.pod_id}}")
print(f"  This Device ID  : {{fd.identity.device_id}} ({{fd.identity.device_name}})")
print(f"  Local threads   : {{ingested}}")
print(f"  Initial P2P sync: pulled={{sync_res['pulled_ops']}} ops / {{sync_res['pulled_blobs']}} blobs, pushed={{sync_res['pushed_ops']}} ops")
fd.close()
store.close()
PYEOF

echo ""
echo "[5/5] Paired! Starting SoftOS node & Ring 1 Shard helper commands:"
echo "  Start SoftOS Console + P2P Flashdrive:  cd $INSTALL_DIR && .venv/bin/softos up --lan --port $LOCAL_PORT"
echo "  Start Ring 1 Silicon Shard (GPU pool):  cd $INSTALL_DIR && .venv/bin/softos shard --port $SHARD_PORT"
echo "  Sync P2P Flashdrive anytime          :  cd $INSTALL_DIR && .venv/bin/softos flashdrive sync"
echo "  MCP Server for Antigravity/Codex/CC  :  $INSTALL_DIR/.venv/bin/softos mcp serve"
echo ""
"""
