"""SoftOS Ring 1 Peer-to-Peer Encrypted Flashdrive & Sovereign Thread Mesh.

Replaces centralized plaintext cloud databases (e.g. Cloudflare D1) for cross-agent
threads, versioned factual memory, deletion tombstones, tasks, and binary artifacts
(transcripts, screenshots, LoRA adapters) with a local-first, peer-to-peer encrypted
drive shared directly between devices you own.

Cryptographic & CRDT guarantees:
1. Per-device RFC-8032 Ed25519 identity keypair + 256-bit pod symmetric AES-256-GCM key.
2. Every replicated op and binary blob is sealed with AES-256-GCM (fresh 96-bit nonce,
   AAD bound to pod_id + op_type + entity_key) and signed by the author's Ed25519 key.
3. Fail-closed verification on receive: unknown devices, bad Ed25519 signatures,
   tampered hashes, or wrong pod keys are rejected before any state is mutated.
4. Deterministic CRDT convergence:
   - Threads, tasks, and versioned facts use (ts_ms, author_device_id) LWW.
   - Turns and inter-agent messages are append-only and idempotent by ID.
   - Fact deletions emit signed Tombstones that win forever across all peers and
     propagate adapter invalidation to each peer's VersionedMemoryLedger.
5. Optional Blind Zero-Knowledge Dead-Drop: exports/imports ONLY opaque AES-256-GCM
   + Ed25519-signed envelopes so a dumb cloud bucket (R2/S3) or USB drive can bridge
   offline laptops without ever seeing plaintext.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import socket
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

from morel.memory_lineage import VersionedMemoryLedger
from morel.policy import ExecutionPolicy
from morel.shield import SemanticPrivacyCompiler
from morel.store import new_id, now_ts

_MAX_AUTH_SKEW_SECONDS = 120
_SECRET_PLACEHOLDER_RX = re.compile(r"<SECRET_\d+(?:_[0-9a-f]{4})?>")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _strip_secrets_for_sync(text: str) -> tuple[str, int]:
    """Scrub detected credentials/secrets irreversibly before saving into P2P thread sync."""
    if not text:
        return "", 0
    compiler = SemanticPrivacyCompiler()
    sess = compiler.compile(text, strict_audit=False)
    restored, _ = compiler.rehydrate(sess, sess.compiled_text)
    cleaned, count = _SECRET_PLACEHOLDER_RX.subn("[REDACTED]", restored)
    return cleaned, count


@dataclass
class PodIdentity:
    """Device Ed25519 keypair + shared Ring 1 Pod AES-256-GCM key."""

    device_id: str
    device_name: str
    ed25519_private_key_hex: str
    ed25519_public_key_hex: str
    pod_key_hex: str
    pod_id: str
    identity_path: Path

    @classmethod
    def load_or_create(cls, home_dir: Path, *, device_name: str | None = None) -> "PodIdentity":
        identity_path = Path(home_dir) / "pod_identity.json"
        identity_path.parent.mkdir(parents=True, exist_ok=True)
        if identity_path.is_file():
            raw = json.loads(identity_path.read_text(encoding="utf-8"))
            pod_key_hex = str(raw["pod_key_hex"])
            pub_hex = str(raw["ed25519_public_key_hex"])
            return cls(
                device_id=str(raw.get("device_id") or f"dev-{pub_hex[:12]}"),
                device_name=str(raw.get("device_name") or device_name or socket.gethostname()),
                ed25519_private_key_hex=str(raw["ed25519_private_key_hex"]),
                ed25519_public_key_hex=pub_hex,
                pod_key_hex=pod_key_hex,
                pod_id=str(raw.get("pod_id") or cls.derive_pod_id(pod_key_hex)),
                identity_path=identity_path,
            )

        priv = Ed25519PrivateKey.generate()
        priv_hex = priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()).hex()
        pub_hex = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
        pod_key_hex = secrets.token_hex(32)
        ident = cls(
            device_id=f"dev-{pub_hex[:12]}",
            device_name=str(device_name or socket.gethostname()),
            ed25519_private_key_hex=priv_hex,
            ed25519_public_key_hex=pub_hex,
            pod_key_hex=pod_key_hex,
            pod_id=cls.derive_pod_id(pod_key_hex),
            identity_path=identity_path,
        )
        ident.save()
        return ident

    @staticmethod
    def derive_pod_id(pod_key_hex: str) -> str:
        raw = bytes.fromhex(pod_key_hex)
        return "pod-" + hashlib.sha256(b"softos-pod-id-v1:" + raw).hexdigest()[:16]

    def save(self) -> None:
        payload = {
            "device_id": self.device_id,
            "device_name": self.device_name,
            "ed25519_private_key_hex": self.ed25519_private_key_hex,
            "ed25519_public_key_hex": self.ed25519_public_key_hex,
            "pod_key_hex": self.pod_key_hex,
            "pod_id": self.pod_id,
        }
        tmp = self.identity_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, self.identity_path)
        try:
            os.chmod(self.identity_path, 0o600)
        except OSError:
            pass

    def adopt_pod_key(self, pod_key_hex: str) -> None:
        raw = bytes.fromhex(pod_key_hex)
        if len(raw) != 32:
            raise ValueError("pod_key_hex must be exactly 32 bytes (64 hex chars).")
        self.pod_key_hex = pod_key_hex.lower()
        self.pod_id = self.derive_pod_id(self.pod_key_hex)
        self.save()

    def _private_key(self) -> Ed25519PrivateKey:
        return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(self.ed25519_private_key_hex))

    def _aead(self) -> AESGCM:
        return AESGCM(bytes.fromhex(self.pod_key_hex))

    def sign(self, message: bytes) -> str:
        return self._private_key().sign(message).hex()

    @staticmethod
    def verify_signature(public_key_hex: str, message: bytes, signature_hex: str) -> bool:
        try:
            pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))
            pub.verify(bytes.fromhex(signature_hex), message)
            return True
        except (ValueError, InvalidSignature):
            return False

    def seal_bytes(self, plaintext: bytes, *, aad: bytes) -> tuple[str, bytes]:
        nonce = os.urandom(12)
        ciphertext = self._aead().encrypt(nonce, plaintext, aad)
        return nonce.hex(), ciphertext

    def open_bytes(self, nonce_hex: str, ciphertext: bytes, *, aad: bytes) -> bytes:
        try:
            return self._aead().decrypt(bytes.fromhex(nonce_hex), ciphertext, aad)
        except (ValueError, InvalidTag) as exc:
            raise ValueError(f"AES-256-GCM decryption/authentication failed: {exc}") from exc

    def sign_http_request(self, method: str, path: str, body: bytes = b"") -> dict[str, str]:
        ts = str(int(time.time()))
        body_hash = _sha256_hex(body)
        signing_payload = f"softos-p2p-v1|{self.pod_id}|{self.device_id}|{ts}|{method.upper()}|{path}|{body_hash}".encode(
            "utf-8"
        )
        return {
            "X-SoftOS-Pod-Id": self.pod_id,
            "X-SoftOS-Device-Id": self.device_id,
            "X-SoftOS-Timestamp": ts,
            "X-SoftOS-Body-Sha256": body_hash,
            "X-SoftOS-Signature": self.sign(signing_payload),
        }

    def public_summary(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "device_name": self.device_name,
            "pod_id": self.pod_id,
            "ed25519_public_key_hex": self.ed25519_public_key_hex,
        }


class FlashdriveStore:
    """Encrypted peer-to-peer drive for agent threads, versioned facts, tasks, and blobs."""

    def __init__(
        self,
        home_dir: Path | str,
        *,
        ledger: VersionedMemoryLedger | None = None,
        device_name: str | None = None,
    ) -> None:
        self.home_dir = Path(home_dir)
        self.flash_dir = self.home_dir / "flashdrive"
        self.blobs_dir = self.flash_dir / "blobs"
        self.flash_dir.mkdir(parents=True, exist_ok=True)
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.identity = PodIdentity.load_or_create(self.home_dir, device_name=device_name)
        self.ledger = ledger or VersionedMemoryLedger(self.home_dir / "memory_lineage.db")
        self._owns_ledger = ledger is None
        self.db_path = self.flash_dir / "flashdrive.db"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS trusted_peers (
                    device_id TEXT PRIMARY KEY,
                    device_name TEXT NOT NULL,
                    ed25519_public_key_hex TEXT NOT NULL,
                    peer_url TEXT NOT NULL DEFAULT '',
                    shard_url TEXT NOT NULL DEFAULT '',
                    chip TEXT NOT NULL DEFAULT '',
                    total_ram_gb REAL NOT NULL DEFAULT 0.0,
                    paired_at REAL NOT NULL,
                    last_sync_at REAL
                );

                CREATE TABLE IF NOT EXISTS sync_ops (
                    op_id TEXT PRIMARY KEY,
                    pod_id TEXT NOT NULL,
                    op_type TEXT NOT NULL,
                    entity_key TEXT NOT NULL,
                    ts_ms INTEGER NOT NULL,
                    author_device_id TEXT NOT NULL,
                    author_pubkey_hex TEXT NOT NULL,
                    nonce_hex TEXT NOT NULL,
                    ciphertext_b64 TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    signature_hex TEXT NOT NULL,
                    received_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sync_ops_ts ON sync_ops(ts_ms ASC);

                CREATE TABLE IF NOT EXISTS p2p_threads (
                    id TEXT PRIMARY KEY,
                    platform TEXT NOT NULL,
                    native_id TEXT NOT NULL,
                    machine TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    current_task TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    workspace_path TEXT NOT NULL DEFAULT '',
                    project_slug TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL DEFAULT '',
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    last_user_prompt TEXT NOT NULL DEFAULT '',
                    last_assistant_reply TEXT NOT NULL DEFAULT '',
                    updated_ts_ms INTEGER NOT NULL,
                    author_device_id TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_p2p_threads_updated ON p2p_threads(updated_ts_ms DESC);

                CREATE TABLE IF NOT EXISTS p2p_turns (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_ts_ms INTEGER NOT NULL,
                    author_device_id TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_p2p_turns_thread ON p2p_turns(thread_id, turn_index ASC);

                CREATE TABLE IF NOT EXISTS p2p_tasks (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL DEFAULT '',
                    project_slug TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    details TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'in_progress',
                    files_json TEXT NOT NULL DEFAULT '[]',
                    updated_ts_ms INTEGER NOT NULL,
                    author_device_id TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS p2p_messages (
                    id TEXT PRIMARY KEY,
                    from_device_id TEXT NOT NULL,
                    from_thread_id TEXT NOT NULL DEFAULT '',
                    to_thread_id TEXT NOT NULL DEFAULT '',
                    project_slug TEXT NOT NULL DEFAULT '',
                    subject TEXT NOT NULL DEFAULT '',
                    body TEXT NOT NULL,
                    created_ts_ms INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS p2p_facts (
                    fact_id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    value TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    updated_ts_ms INTEGER NOT NULL,
                    author_device_id TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS p2p_tombstones (
                    entity_id TEXT PRIMARY KEY,
                    entity_kind TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    deleted_ts_ms INTEGER NOT NULL,
                    author_device_id TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS p2p_blobs (
                    blob_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'file',
                    mime_type TEXT NOT NULL DEFAULT 'application/octet-stream',
                    size_bytes INTEGER NOT NULL,
                    plaintext_sha256 TEXT NOT NULL,
                    nonce_hex TEXT NOT NULL,
                    ciphertext_sha256 TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    author_device_id TEXT NOT NULL,
                    created_ts_ms INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ingest_fingerprints (
                    source_key TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL,
                    synced_at REAL NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
        if self._owns_ledger:
            self.ledger.close()

    # ------------------------------------------------------------------
    # Trusted Peer Management & Signed P2P HTTP Auth
    # ------------------------------------------------------------------
    def add_trusted_peer(
        self,
        *,
        device_id: str,
        device_name: str,
        ed25519_public_key_hex: str,
        peer_url: str = "",
        shard_url: str = "",
        chip: str = "",
        total_ram_gb: float = 0.0,
    ) -> dict[str, Any]:
        # Validate Ed25519 public key format up front
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(ed25519_public_key_hex))
        ts = now_ts()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO trusted_peers (
                    device_id, device_name, ed25519_public_key_hex, peer_url,
                    shard_url, chip, total_ram_gb, paired_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(device_id) DO UPDATE SET
                    device_name = excluded.device_name,
                    ed25519_public_key_hex = excluded.ed25519_public_key_hex,
                    peer_url = CASE WHEN excluded.peer_url != '' THEN excluded.peer_url ELSE trusted_peers.peer_url END,
                    shard_url = CASE WHEN excluded.shard_url != '' THEN excluded.shard_url ELSE trusted_peers.shard_url END,
                    chip = CASE WHEN excluded.chip != '' THEN excluded.chip ELSE trusted_peers.chip END,
                    total_ram_gb = CASE WHEN excluded.total_ram_gb > 0 THEN excluded.total_ram_gb ELSE trusted_peers.total_ram_gb END
                """,
                (
                    device_id,
                    device_name,
                    ed25519_public_key_hex.lower(),
                    peer_url.rstrip("/"),
                    shard_url.rstrip("/"),
                    chip,
                    float(total_ram_gb or 0.0),
                    ts,
                ),
            )
            self._conn.commit()
        return self.get_trusted_peer(device_id) or {}

    def get_trusted_peer(self, device_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM trusted_peers WHERE device_id = ?", (device_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_trusted_peers(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM trusted_peers ORDER BY paired_at DESC").fetchall()
            return [dict(r) for r in rows]

    def verify_peer_http_headers(
        self,
        headers: dict[str, str],
        *,
        method: str,
        path: str,
        body: bytes = b"",
    ) -> tuple[bool, str, str]:
        """Verify Ed25519 signed P2P request headers. Returns (ok, device_id, reason)."""
        lower = {str(k).lower(): str(v) for k, v in headers.items()}
        pod_id = lower.get("x-softos-pod-id", "").strip()
        device_id = lower.get("x-softos-device-id", "").strip()
        ts_raw = lower.get("x-softos-timestamp", "").strip()
        body_sha = lower.get("x-softos-body-sha256", "").strip().lower()
        sig_hex = lower.get("x-softos-signature", "").strip().lower()

        if not pod_id or not device_id or not ts_raw or not sig_hex:
            return False, device_id, "missing_p2p_auth_headers"
        if pod_id != self.identity.pod_id:
            return False, device_id, "pod_id_mismatch"
        try:
            ts_int = int(ts_raw)
        except ValueError:
            return False, device_id, "invalid_timestamp"
        if abs(int(time.time()) - ts_int) > _MAX_AUTH_SKEW_SECONDS:
            return False, device_id, "timestamp_out_of_window"
        actual_body_sha = _sha256_hex(body)
        if body_sha != actual_body_sha:
            return False, device_id, "body_digest_mismatch"

        if device_id == self.identity.device_id:
            pub_hex = self.identity.ed25519_public_key_hex
        else:
            peer = self.get_trusted_peer(device_id)
            if not peer:
                return False, device_id, "untrusted_peer_device"
            pub_hex = str(peer["ed25519_public_key_hex"])

        signing_payload = (
            f"softos-p2p-v1|{pod_id}|{device_id}|{ts_raw}|{method.upper()}|{path}|{actual_body_sha}"
        ).encode("utf-8")
        if not PodIdentity.verify_signature(pub_hex, signing_payload, sig_hex):
            return False, device_id, "invalid_ed25519_signature"
        return True, device_id, "ok"

    # ------------------------------------------------------------------
    # Cryptographic Op Creation & Verification
    # ------------------------------------------------------------------
    @staticmethod
    def _op_aad(pod_id: str, op_id: str, op_type: str, entity_key: str) -> bytes:
        return f"softos-op-v1|{pod_id}|{op_id}|{op_type}|{entity_key}".encode("utf-8")

    @staticmethod
    def _op_signing_message(
        pod_id: str,
        op_id: str,
        op_type: str,
        entity_key: str,
        ts_ms: int,
        author_device_id: str,
        nonce_hex: str,
        payload_sha256: str,
    ) -> bytes:
        return (
            f"softos-op-sig-v1|{pod_id}|{op_id}|{op_type}|{entity_key}|"
            f"{ts_ms}|{author_device_id}|{nonce_hex}|{payload_sha256}"
        ).encode("utf-8")

    def _record_local_op(
        self,
        *,
        op_type: str,
        entity_key: str,
        payload: dict[str, Any],
        ts_ms: int | None = None,
    ) -> dict[str, Any]:
        ts_val = int(_now_ms() if ts_ms is None else ts_ms)
        op_id = f"op-{ts_val}-{secrets.token_hex(6)}"
        aad = self._op_aad(self.identity.pod_id, op_id, op_type, entity_key)
        nonce_hex, ct = self.identity.seal_bytes(_canonical_json(payload), aad=aad)
        payload_sha = _sha256_hex(ct)
        sig_msg = self._op_signing_message(
            self.identity.pod_id,
            op_id,
            op_type,
            entity_key,
            ts_val,
            self.identity.device_id,
            nonce_hex,
            payload_sha,
        )
        sig_hex = self.identity.sign(sig_msg)
        envelope = {
            "op_id": op_id,
            "pod_id": self.identity.pod_id,
            "op_type": op_type,
            "entity_key": entity_key,
            "ts_ms": ts_val,
            "author_device_id": self.identity.device_id,
            "author_pubkey_hex": self.identity.ed25519_public_key_hex,
            "nonce_hex": nonce_hex,
            "ciphertext_b64": base64.b64encode(ct).decode("ascii"),
            "payload_sha256": payload_sha,
            "signature_hex": sig_hex,
        }
        applied = self.apply_signed_op(envelope, allow_self=True)
        if not applied["accepted"]:
            raise RuntimeError(f"Failed applying local op: {applied}")
        return envelope

    def apply_signed_op(self, op: dict[str, Any], *, allow_self: bool = False) -> dict[str, Any]:
        """Fail-closed verification, decryption, and deterministic CRDT materialization of a signed op."""
        op_id = str(op.get("op_id") or "")
        pod_id = str(op.get("pod_id") or "")
        op_type = str(op.get("op_type") or "")
        entity_key = str(op.get("entity_key") or "")
        ts_ms = int(op.get("ts_ms") or 0)
        author_device_id = str(op.get("author_device_id") or "")
        author_pubkey_hex = str(op.get("author_pubkey_hex") or "").lower()
        nonce_hex = str(op.get("nonce_hex") or "").lower()
        ct_b64 = str(op.get("ciphertext_b64") or "")
        payload_sha = str(op.get("payload_sha256") or "").lower()
        sig_hex = str(op.get("signature_hex") or "").lower()

        if not op_id or not op_type or not entity_key or not ct_b64 or not sig_hex:
            return {"accepted": False, "op_id": op_id, "reason": "malformed_op"}
        if pod_id != self.identity.pod_id:
            return {"accepted": False, "op_id": op_id, "reason": "pod_id_mismatch"}

        with self._lock:
            existing = self._conn.execute(
                "SELECT op_id FROM sync_ops WHERE op_id = ?", (op_id,)
            ).fetchone()
            if existing:
                return {"accepted": True, "duplicate": True, "op_id": op_id, "reason": "already_applied"}

        if author_device_id == self.identity.device_id:
            if not allow_self and author_pubkey_hex != self.identity.ed25519_public_key_hex:
                return {"accepted": False, "op_id": op_id, "reason": "self_pubkey_mismatch"}
            pinned_pub = self.identity.ed25519_public_key_hex
        else:
            peer = self.get_trusted_peer(author_device_id)
            if not peer:
                return {"accepted": False, "op_id": op_id, "reason": "untrusted_author_device"}
            pinned_pub = str(peer["ed25519_public_key_hex"]).lower()
            if author_pubkey_hex and author_pubkey_hex != pinned_pub:
                return {"accepted": False, "op_id": op_id, "reason": "author_pubkey_mismatch"}

        try:
            ct = base64.b64decode(ct_b64.encode("ascii"))
        except Exception:
            return {"accepted": False, "op_id": op_id, "reason": "invalid_base64"}

        if _sha256_hex(ct) != payload_sha:
            return {"accepted": False, "op_id": op_id, "reason": "ciphertext_digest_mismatch"}

        sig_msg = self._op_signing_message(
            pod_id, op_id, op_type, entity_key, ts_ms, author_device_id, nonce_hex, payload_sha
        )
        if not PodIdentity.verify_signature(pinned_pub, sig_msg, sig_hex):
            return {"accepted": False, "op_id": op_id, "reason": "invalid_ed25519_signature"}

        aad = self._op_aad(pod_id, op_id, op_type, entity_key)
        try:
            pt = self.identity.open_bytes(nonce_hex, ct, aad=aad)
            payload = json.loads(pt.decode("utf-8"))
        except Exception as exc:
            return {"accepted": False, "op_id": op_id, "reason": f"decrypt_failed:{exc}"}

        with self._lock:
            self._materialize_op_locked(
                op_type=op_type,
                entity_key=entity_key,
                payload=payload,
                ts_ms=ts_ms,
                author_device_id=author_device_id,
            )
            self._conn.execute(
                """
                INSERT OR IGNORE INTO sync_ops (
                    op_id, pod_id, op_type, entity_key, ts_ms,
                    author_device_id, author_pubkey_hex, nonce_hex,
                    ciphertext_b64, payload_sha256, signature_hex, received_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    op_id,
                    pod_id,
                    op_type,
                    entity_key,
                    ts_ms,
                    author_device_id,
                    pinned_pub,
                    nonce_hex,
                    ct_b64,
                    payload_sha,
                    sig_hex,
                    now_ts(),
                ),
            )
            self._conn.commit()
        return {"accepted": True, "duplicate": False, "op_id": op_id, "op_type": op_type}

    def _materialize_op_locked(
        self,
        *,
        op_type: str,
        entity_key: str,
        payload: dict[str, Any],
        ts_ms: int,
        author_device_id: str,
    ) -> None:
        if op_type == "thread_upsert":
            tid = str(payload["id"])
            cur = self._conn.execute(
                "SELECT updated_ts_ms, author_device_id FROM p2p_threads WHERE id = ?", (tid,)
            ).fetchone()
            if cur and (int(cur["updated_ts_ms"]), str(cur["author_device_id"])) > (ts_ms, author_device_id):
                return
            self._conn.execute(
                """
                INSERT INTO p2p_threads (
                    id, platform, native_id, machine, title, summary, current_task,
                    status, workspace_path, project_slug, model, turn_count,
                    last_user_prompt, last_assistant_reply, updated_ts_ms, author_device_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    platform = excluded.platform,
                    native_id = excluded.native_id,
                    machine = excluded.machine,
                    title = excluded.title,
                    summary = excluded.summary,
                    current_task = excluded.current_task,
                    status = excluded.status,
                    workspace_path = excluded.workspace_path,
                    project_slug = excluded.project_slug,
                    model = excluded.model,
                    turn_count = MAX(p2p_threads.turn_count, excluded.turn_count),
                    last_user_prompt = excluded.last_user_prompt,
                    last_assistant_reply = excluded.last_assistant_reply,
                    updated_ts_ms = excluded.updated_ts_ms,
                    author_device_id = excluded.author_device_id
                """,
                (
                    tid,
                    str(payload.get("platform") or "softos"),
                    str(payload.get("native_id") or tid),
                    str(payload.get("machine") or author_device_id),
                    str(payload.get("title") or ""),
                    str(payload.get("summary") or ""),
                    str(payload.get("current_task") or ""),
                    str(payload.get("status") or "active"),
                    str(payload.get("workspace_path") or ""),
                    str(payload.get("project_slug") or ""),
                    str(payload.get("model") or ""),
                    int(payload.get("turn_count") or 0),
                    str(payload.get("last_user_prompt") or ""),
                    str(payload.get("last_assistant_reply") or ""),
                    ts_ms,
                    author_device_id,
                ),
            )
        elif op_type == "turn_append":
            self._conn.execute(
                """
                INSERT OR IGNORE INTO p2p_turns (
                    id, thread_id, turn_index, role, content, created_ts_ms, author_device_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(payload["id"]),
                    str(payload["thread_id"]),
                    int(payload.get("turn_index") or 0),
                    str(payload.get("role") or "user"),
                    str(payload.get("content") or ""),
                    int(payload.get("created_ts_ms") or ts_ms),
                    author_device_id,
                ),
            )
        elif op_type == "task_upsert":
            task_id = str(payload["id"])
            cur = self._conn.execute(
                "SELECT updated_ts_ms, author_device_id FROM p2p_tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if cur and (int(cur["updated_ts_ms"]), str(cur["author_device_id"])) > (ts_ms, author_device_id):
                return
            self._conn.execute(
                """
                INSERT INTO p2p_tasks (
                    id, thread_id, project_slug, title, details, status,
                    files_json, updated_ts_ms, author_device_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    thread_id = excluded.thread_id,
                    project_slug = excluded.project_slug,
                    title = excluded.title,
                    details = excluded.details,
                    status = excluded.status,
                    files_json = excluded.files_json,
                    updated_ts_ms = excluded.updated_ts_ms,
                    author_device_id = excluded.author_device_id
                """,
                (
                    task_id,
                    str(payload.get("thread_id") or ""),
                    str(payload.get("project_slug") or ""),
                    str(payload.get("title") or ""),
                    str(payload.get("details") or ""),
                    str(payload.get("status") or "in_progress"),
                    json.dumps(list(payload.get("files") or [])),
                    ts_ms,
                    author_device_id,
                ),
            )
        elif op_type == "message_send":
            self._conn.execute(
                """
                INSERT OR IGNORE INTO p2p_messages (
                    id, from_device_id, from_thread_id, to_thread_id,
                    project_slug, subject, body, created_ts_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(payload["id"]),
                    author_device_id,
                    str(payload.get("from_thread_id") or ""),
                    str(payload.get("to_thread_id") or ""),
                    str(payload.get("project_slug") or ""),
                    str(payload.get("subject") or ""),
                    str(payload.get("body") or ""),
                    int(payload.get("created_ts_ms") or ts_ms),
                ),
            )
        elif op_type == "fact_upsert":
            fid = str(payload["fact_id"])
            # Tombstone-wins-forever: never resurrect a cryptographically deleted fact
            tomb = self._conn.execute(
                "SELECT entity_id FROM p2p_tombstones WHERE entity_id = ?", (fid,)
            ).fetchone()
            if tomb:
                return
            cur = self._conn.execute(
                "SELECT updated_ts_ms, author_device_id, deleted FROM p2p_facts WHERE fact_id = ?",
                (fid,),
            ).fetchone()
            if cur and (int(cur["deleted"]) == 1 or (int(cur["updated_ts_ms"]), str(cur["author_device_id"])) > (ts_ms, author_device_id)):
                return
            self._conn.execute(
                """
                INSERT INTO p2p_facts (
                    fact_id, subject, predicate, value, source_id,
                    updated_ts_ms, author_device_id, deleted
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(fact_id) DO UPDATE SET
                    subject = excluded.subject,
                    predicate = excluded.predicate,
                    value = excluded.value,
                    source_id = excluded.source_id,
                    updated_ts_ms = excluded.updated_ts_ms,
                    author_device_id = excluded.author_device_id
                """,
                (
                    fid,
                    str(payload["subject"]),
                    str(payload["predicate"]),
                    str(payload["value"]),
                    str(payload.get("source_id") or f"peer:{author_device_id}"),
                    ts_ms,
                    author_device_id,
                ),
            )
            # Mirror authoritative fact into local VersionedMemoryLedger if coming from another peer
            if author_device_id != self.identity.device_id:
                try:
                    self.ledger.upsert_fact(
                        subject=str(payload["subject"]),
                        predicate=str(payload["predicate"]),
                        value=str(payload["value"]),
                        source_id=str(payload.get("source_id") or f"p2p:{author_device_id}"),
                        training_consent=False,
                        timestamp=ts_ms / 1000.0,
                    )
                except Exception:
                    pass
        elif op_type == "fact_tombstone":
            fid = str(payload["fact_id"])
            source_id = str(payload.get("source_id") or "")
            reason = str(payload.get("reason") or "p2p_tombstone")
            self._conn.execute(
                """
                INSERT OR IGNORE INTO p2p_tombstones (
                    entity_id, entity_kind, reason, deleted_ts_ms, author_device_id
                ) VALUES (?, 'fact', ?, ?, ?)
                """,
                (fid, reason, ts_ms, author_device_id),
            )
            self._conn.execute("UPDATE p2p_facts SET deleted = 1 WHERE fact_id = ?", (fid,))
            # Propagate deletion + adapter contamination to local VersionedMemoryLedger!
            try:
                self.ledger.delete_fact_with_lineage(
                    fact_id=fid if not source_id else None,
                    source_id=source_id or None,
                )
            except Exception:
                pass
        elif op_type == "blob_announce":
            self._conn.execute(
                """
                INSERT OR IGNORE INTO p2p_blobs (
                    blob_id, name, kind, mime_type, size_bytes,
                    plaintext_sha256, nonce_hex, ciphertext_sha256,
                    metadata_json, author_device_id, created_ts_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(payload["blob_id"]),
                    str(payload["name"]),
                    str(payload.get("kind") or "file"),
                    str(payload.get("mime_type") or "application/octet-stream"),
                    int(payload["size_bytes"]),
                    str(payload["plaintext_sha256"]),
                    str(payload["nonce_hex"]),
                    str(payload["ciphertext_sha256"]),
                    json.dumps(payload.get("metadata") or {}),
                    author_device_id,
                    int(payload.get("created_ts_ms") or ts_ms),
                ),
            )

    # ------------------------------------------------------------------
    # Public High-Level Write APIs (Threads, Turns, Facts, Tasks, Blobs)
    # ------------------------------------------------------------------
    def upsert_thread(
        self,
        *,
        thread_id: str,
        platform: str = "softos",
        native_id: str = "",
        title: str = "",
        summary: str = "",
        current_task: str = "",
        status: str = "active",
        workspace_path: str = "",
        project_slug: str = "",
        model: str = "",
        turn_count: int = 0,
        last_user_prompt: str = "",
        last_assistant_reply: str = "",
        machine: str | None = None,
        ts_ms: int | None = None,
    ) -> dict[str, Any]:
        clean_title, _ = _strip_secrets_for_sync(title)
        clean_summary, _ = _strip_secrets_for_sync(summary)
        clean_prompt, _ = _strip_secrets_for_sync(last_user_prompt)
        clean_reply, _ = _strip_secrets_for_sync(last_assistant_reply)
        payload = {
            "id": thread_id,
            "platform": platform,
            "native_id": native_id or thread_id,
            "machine": machine or self.identity.device_name,
            "title": clean_title[:240],
            "summary": clean_summary[:1200],
            "current_task": current_task[:400],
            "status": status,
            "workspace_path": workspace_path,
            "project_slug": project_slug,
            "model": model,
            "turn_count": int(turn_count or 0),
            "last_user_prompt": clean_prompt[:1500],
            "last_assistant_reply": clean_reply[:2500],
        }
        return self._record_local_op(
            op_type="thread_upsert", entity_key=thread_id, payload=payload, ts_ms=ts_ms
        )

    def append_turn(
        self,
        *,
        thread_id: str,
        turn_index: int,
        role: str,
        content: str,
        turn_id: str | None = None,
        ts_ms: int | None = None,
    ) -> dict[str, Any]:
        clean_content, _ = _strip_secrets_for_sync(content)
        tid = turn_id or f"{thread_id}:t{turn_index}:{_sha256_hex(clean_content.encode('utf-8'))[:8]}"
        ts_val = int(_now_ms() if ts_ms is None else ts_ms)
        payload = {
            "id": tid,
            "thread_id": thread_id,
            "turn_index": int(turn_index),
            "role": str(role or "user"),
            "content": clean_content[:12000],
            "created_ts_ms": ts_val,
        }
        return self._record_local_op(op_type="turn_append", entity_key=tid, payload=payload, ts_ms=ts_val)

    def upsert_task(
        self,
        *,
        title: str,
        thread_id: str = "",
        project_slug: str = "",
        details: str = "",
        status: str = "in_progress",
        files: list[str] | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        tid = task_id or new_id("task")
        clean_details, _ = _strip_secrets_for_sync(details)
        payload = {
            "id": tid,
            "thread_id": thread_id,
            "project_slug": project_slug,
            "title": title[:240],
            "details": clean_details[:2000],
            "status": status,
            "files": list(files or []),
        }
        return self._record_local_op(op_type="task_upsert", entity_key=tid, payload=payload)

    def publish_fact(
        self,
        *,
        subject: str,
        predicate: str,
        value: str,
        source_id: str = "user-direct",
    ) -> dict[str, Any]:
        clean_val, _ = _strip_secrets_for_sync(value)
        fact = self.ledger.upsert_fact(
            subject=subject,
            predicate=predicate,
            value=clean_val,
            source_id=source_id,
            training_consent=False,
        )
        op = self._record_local_op(
            op_type="fact_upsert",
            entity_key=fact["id"],
            payload={
                "fact_id": fact["id"],
                "subject": fact["subject_key"],
                "predicate": fact["predicate"],
                "value": fact["value"],
                "source_id": fact["source_id"],
            },
        )
        return {"fact": fact, "op_id": op["op_id"]}

    def publish_fact_tombstone(
        self,
        *,
        fact_id: str,
        source_id: str = "",
        reason: str = "user_requested_deletion",
    ) -> dict[str, Any]:
        report = self.ledger.delete_fact_with_lineage(
            fact_id=fact_id if not source_id else None,
            source_id=source_id or None,
        )
        op = self._record_local_op(
            op_type="fact_tombstone",
            entity_key=fact_id,
            payload={"fact_id": fact_id, "source_id": source_id, "reason": reason},
        )
        return {"report": report, "op_id": op["op_id"]}

    def put_blob(
        self,
        name: str,
        data: bytes,
        *,
        kind: str = "file",
        mime_type: str = "application/octet-stream",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Encrypt and store a binary artifact (file, transcript, LoRA adapter) in the P2P Flashdrive."""
        plaintext_sha = _sha256_hex(data)
        blob_id = f"blob-{plaintext_sha[:24]}"
        aad = f"softos-blob-v1|{self.identity.pod_id}|{blob_id}|{plaintext_sha}".encode("utf-8")
        nonce_hex, ct = self.identity.seal_bytes(data, aad=aad)
        ct_sha = _sha256_hex(ct)
        blob_path = self.blobs_dir / f"{blob_id}.enc"
        blob_path.write_bytes(ct)
        ts_val = _now_ms()
        payload = {
            "blob_id": blob_id,
            "name": Path(name).name,
            "kind": kind,
            "mime_type": mime_type,
            "size_bytes": len(data),
            "plaintext_sha256": plaintext_sha,
            "nonce_hex": nonce_hex,
            "ciphertext_sha256": ct_sha,
            "metadata": metadata or {},
            "created_ts_ms": ts_val,
        }
        self._record_local_op(op_type="blob_announce", entity_key=blob_id, payload=payload, ts_ms=ts_val)
        return payload

    def get_blob(self, blob_id: str) -> tuple[dict[str, Any], bytes]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM p2p_blobs WHERE blob_id = ?", (blob_id,)).fetchone()
        if not row:
            raise FileNotFoundError(f"Blob `{blob_id}` not found in Flashdrive index.")
        meta = dict(row)
        blob_path = self.blobs_dir / f"{blob_id}.enc"
        if not blob_path.is_file():
            raise FileNotFoundError(f"Encrypted blob file `{blob_id}.enc` not present locally yet.")
        ct = blob_path.read_bytes()
        if _sha256_hex(ct) != str(meta["ciphertext_sha256"]):
            raise ValueError(f"Encrypted blob `{blob_id}` failed ciphertext SHA-256 integrity check.")
        aad = f"softos-blob-v1|{self.identity.pod_id}|{blob_id}|{meta['plaintext_sha256']}".encode("utf-8")
        pt = self.identity.open_bytes(str(meta["nonce_hex"]), ct, aad=aad)
        if _sha256_hex(pt) != str(meta["plaintext_sha256"]):
            raise ValueError(f"Decrypted blob `{blob_id}` failed plaintext SHA-256 verification.")
        return meta, pt

    def store_encrypted_blob_from_peer(self, blob_id: str, ciphertext: bytes) -> bool:
        """Verify incoming ciphertext matches the signed blob_announce digest before persisting."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM p2p_blobs WHERE blob_id = ?", (blob_id,)).fetchone()
        if not row:
            return False
        meta = dict(row)
        if _sha256_hex(ciphertext) != str(meta["ciphertext_sha256"]):
            return False
        # Authenticate tag with pod_key before accepting onto disk
        aad = f"softos-blob-v1|{self.identity.pod_id}|{blob_id}|{meta['plaintext_sha256']}".encode("utf-8")
        pt = self.identity.open_bytes(str(meta["nonce_hex"]), ciphertext, aad=aad)
        if _sha256_hex(pt) != str(meta["plaintext_sha256"]):
            return False
        (self.blobs_dir / f"{blob_id}.enc").write_bytes(ciphertext)
        return True

    # ------------------------------------------------------------------
    # Query & Search APIs (Drop-in Sovereign Replacement for D1 Mesh)
    # ------------------------------------------------------------------
    def list_threads(
        self,
        *,
        limit: int = 30,
        platform: str | None = None,
        project_slug: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if platform and platform != "all":
            clauses.append("platform = ?")
            params.append(platform)
        if project_slug:
            clauses.append("project_slug = ?")
            params.append(project_slug)
        params.append(max(1, min(int(limit), 200)))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM p2p_threads WHERE {' AND '.join(clauses)} ORDER BY updated_ts_ms DESC LIMIT ?",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def read_thread(self, thread_id: str, *, turn_limit: int = 40) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM p2p_threads WHERE id = ?", (thread_id,)).fetchone()
            if not row:
                return None
            turns = self._conn.execute(
                "SELECT * FROM p2p_turns WHERE thread_id = ? ORDER BY turn_index DESC LIMIT ?",
                (thread_id, max(1, min(int(turn_limit), 200))),
            ).fetchall()
            tasks = self._conn.execute(
                "SELECT * FROM p2p_tasks WHERE thread_id = ? ORDER BY updated_ts_ms DESC",
                (thread_id,),
            ).fetchall()
        thread_dict = dict(row)
        thread_dict["turns"] = [dict(t) for t in reversed(turns)]
        thread_dict["tasks"] = [dict(tk) for tk in tasks]
        return thread_dict

    def search(self, query: str, *, limit: int = 15) -> dict[str, Any]:
        q = f"%{str(query or '').strip().lower()}%"
        lim = max(1, min(int(limit), 50))
        with self._lock:
            threads = self._conn.execute(
                """
                SELECT * FROM p2p_threads
                WHERE lower(title) LIKE ? OR lower(summary) LIKE ? OR lower(project_slug) LIKE ?
                   OR lower(last_user_prompt) LIKE ? OR lower(last_assistant_reply) LIKE ?
                ORDER BY updated_ts_ms DESC LIMIT ?
                """,
                (q, q, q, q, q, lim),
            ).fetchall()
            turns = self._conn.execute(
                "SELECT * FROM p2p_turns WHERE lower(content) LIKE ? ORDER BY created_ts_ms DESC LIMIT ?",
                (q, lim),
            ).fetchall()
            blobs = self._conn.execute(
                "SELECT * FROM p2p_blobs WHERE lower(name) LIKE ? OR lower(kind) LIKE ? ORDER BY created_ts_ms DESC LIMIT ?",
                (q, q, lim),
            ).fetchall()
        return {
            "query": query,
            "threads": [dict(r) for r in threads],
            "turns": [dict(r) for r in turns],
            "blobs": [dict(r) for r in blobs],
        }

    def list_blobs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM p2p_blobs ORDER BY created_ts_ms DESC LIMIT ?",
                (max(1, min(int(limit), 200)),),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["present_locally"] = (self.blobs_dir / f"{d['blob_id']}.enc").is_file()
            out.append(d)
        return out

    def status(self) -> dict[str, Any]:
        with self._lock:
            threads_n = int(self._conn.execute("SELECT COUNT(*) FROM p2p_threads").fetchone()[0])
            turns_n = int(self._conn.execute("SELECT COUNT(*) FROM p2p_turns").fetchone()[0])
            tasks_n = int(self._conn.execute("SELECT COUNT(*) FROM p2p_tasks").fetchone()[0])
            facts_n = int(self._conn.execute("SELECT COUNT(*) FROM p2p_facts WHERE deleted = 0").fetchone()[0])
            tombs_n = int(self._conn.execute("SELECT COUNT(*) FROM p2p_tombstones").fetchone()[0])
            blobs_n = int(self._conn.execute("SELECT COUNT(*) FROM p2p_blobs").fetchone()[0])
            ops_n = int(self._conn.execute("SELECT COUNT(*) FROM sync_ops").fetchone()[0])
            peers = self.list_trusted_peers()
        local_blob_bytes = sum(p.stat().st_size for p in self.blobs_dir.glob("*.enc") if p.is_file())
        return {
            "identity": self.identity.public_summary(),
            "encryption": "AES-256-GCM + Ed25519",
            "storage_model": "local_first_p2p_flashdrive",
            "counts": {
                "threads": threads_n,
                "turns": turns_n,
                "tasks": tasks_n,
                "facts": facts_n,
                "tombstones": tombs_n,
                "blobs": blobs_n,
                "signed_ops": ops_n,
                "trusted_peers": len(peers),
            },
            "encrypted_blob_bytes": local_blob_bytes,
            "trusted_peers": peers,
            "flashdrive_dir": str(self.flash_dir),
        }

    # ------------------------------------------------------------------
    # Native Local Agent Thread Ingestor (Antigravity + Codex + Claude)
    # ------------------------------------------------------------------
    @staticmethod
    def _read_tail_lines(file_path: Path, max_bytes: int = 262144) -> list[str]:
        """Safely read ONLY the tail of large JSONL logs (e.g. 1 GB Codex rollouts) in <5ms."""
        try:
            st = file_path.stat()
            if st.st_size <= max_bytes:
                return file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            with file_path.open("rb") as fh:
                fh.seek(st.st_size - max_bytes)
                raw = fh.read(max_bytes).decode("utf-8", errors="ignore")
            nl = raw.find("\n")
            return (raw[nl + 1 :] if nl >= 0 else raw).splitlines()
        except OSError:
            return []

    @classmethod
    def _extract_antigravity_turns(cls, user_home: Path, cid: str, max_turns: int = 6) -> list[tuple[str, str]]:
        tpath = user_home / ".gemini" / "antigravity" / "brain" / cid / ".system_generated" / "logs" / "transcript.jsonl"
        if not tpath.is_file():
            return []
        turns: list[tuple[str, str]] = []
        for line in cls._read_tail_lines(tpath, max_bytes=262144)[-120:]:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            ev_type = str(obj.get("type") or "")
            raw_content = str(obj.get("content") or "").strip()
            if not raw_content:
                continue
            if ev_type == "USER_INPUT":
                m = re.search(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", raw_content, re.DOTALL)
                clean = (m.group(1) if m else raw_content).strip()
                if clean and not clean.startswith("<SYSTEM_MESSAGE>"):
                    turns.append(("user", clean[:4000]))
            elif ev_type == "PLANNER_RESPONSE":
                if not raw_content.startswith("<"):
                    turns.append(("assistant", raw_content[:4000]))
        return turns[-max_turns:]

    @classmethod
    def _extract_codex_turns(cls, rollout_path: str, max_turns: int = 6) -> list[tuple[str, str]]:
        if not rollout_path:
            return []
        rpath = Path(rollout_path)
        if not rpath.is_file():
            return []
        turns: list[tuple[str, str]] = []
        for line in cls._read_tail_lines(rpath, max_bytes=262144)[-120:]:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else obj
            ptype = str(payload.get("type") or obj.get("type") or "")
            if ptype == "user_message" and isinstance(payload.get("message"), str):
                txt = payload["message"].strip()
                if txt:
                    turns.append(("user", txt[:4000]))
            elif ptype == "agent_message" and isinstance(payload.get("message"), str):
                txt = payload["message"].strip()
                if txt:
                    turns.append(("assistant", txt[:4000]))
            elif ptype == "message" and payload.get("role") in {"user", "assistant"}:
                parts = payload.get("content")
                if isinstance(parts, str) and parts.strip():
                    turns.append((str(payload["role"]), parts.strip()[:4000]))
                elif isinstance(parts, list):
                    joined = " ".join(
                        str(p.get("text") or "") for p in parts if isinstance(p, dict) and p.get("text")
                    ).strip()
                    if joined:
                        turns.append((str(payload["role"]), joined[:4000]))
        return turns[-max_turns:]

    def ingest_local_agent_threads(
        self,
        *,
        home_override: Path | None = None,
        limit_per_platform: int = 25,
    ) -> dict[str, Any]:
        """Read local Antigravity, Codex, and Claude thread stores into the encrypted P2P Flashdrive."""
        user_home = Path(home_override) if home_override else Path.home()
        imported = {"antigravity": 0, "codex": 0, "claude": 0, "turns": 0, "skipped_unchanged": 0}
        lim = max(1, min(int(limit_per_platform), 200))

        # 1. Antigravity (~/.gemini/antigravity/conversation_summaries.db + transcript.jsonl tail)
        agy_db = user_home / ".gemini" / "antigravity" / "conversation_summaries.db"
        if agy_db.is_file():
            try:
                conn = sqlite3.connect(f"file:{agy_db}?mode=ro", uri=True)
                conn.row_factory = sqlite3.Row
                tables = {
                    r[0]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                tbl = "conversation_summaries" if "conversation_summaries" in tables else (
                    "conversations" if "conversations" in tables else None
                )
                if tbl:
                    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
                    id_col = "conversation_id" if "conversation_id" in cols else ("id" if "id" in cols else None)
                    title_col = "title" if "title" in cols else ("summary" if "summary" in cols else None)
                    upd_col = (
                        "last_modified_time"
                        if "last_modified_time" in cols
                        else ("updated_at" if "updated_at" in cols else None)
                    )
                    if id_col:
                        order_sql = f"ORDER BY {upd_col} DESC" if upd_col else ""
                        where_sql = "WHERE (parent_conversation_id IS NULL OR parent_conversation_id = '')" if "parent_conversation_id" in cols else ""
                        rows = conn.execute(f"SELECT * FROM {tbl} {where_sql} {order_sql} LIMIT ?", (lim,)).fetchall()
                        for r in rows:
                            rd = dict(r)
                            cid = str(rd.get(id_col) or "")
                            if not cid:
                                continue
                            ws_raw = str(rd.get("workspace_path") or "")
                            if not ws_raw and rd.get("workspace_uris"):
                                try:
                                    uris = json.loads(str(rd["workspace_uris"]))
                                    if isinstance(uris, list) and uris:
                                        ws_raw = str(uris[0]).replace("file://", "")
                                except Exception:
                                    ws_raw = str(rd.get("workspace_uris") or "")
                            if "/var/folders/" in ws_raw or "/private/var/folders/" in ws_raw:
                                continue
                            tid = f"antigravity:{cid}"
                            title = str(rd.get(title_col) or cid)[:200] if title_col else cid
                            summary_txt = str(rd.get("preview") or rd.get("summary") or title)[:800]
                            fp = _sha256_hex(f"v2|{tid}|{title}|{rd.get(upd_col, '')}|{rd.get('step_count', 0)}".encode("utf-8"))[:24]
                            if self._is_unchanged(tid, fp):
                                imported["skipped_unchanged"] += 1
                                continue
                            agy_turns = self._extract_antigravity_turns(user_home, cid, max_turns=6)
                            last_u = next((t for role, t in reversed(agy_turns) if role == "user"), "")
                            last_a = next((t for role, t in reversed(agy_turns) if role == "assistant"), "")
                            self.upsert_thread(
                                thread_id=tid,
                                platform="antigravity",
                                native_id=cid,
                                title=title,
                                summary=summary_txt,
                                workspace_path=ws_raw,
                                project_slug=Path(ws_raw).name if ws_raw else "",
                                turn_count=int(rd.get("step_count") or len(agy_turns)),
                                last_user_prompt=last_u[:1200],
                                last_assistant_reply=last_a[:1800],
                            )
                            for idx, (role, txt) in enumerate(agy_turns):
                                self.append_turn(thread_id=tid, turn_index=idx, role=role, content=txt)
                                imported["turns"] += 1
                            self._mark_ingested(tid, fp)
                            imported["antigravity"] += 1
                conn.close()
            except Exception:
                pass

        # 2. Codex (~/.codex/state_5.sqlite + bounded rollout tail)
        codex_db = user_home / ".codex" / "state_5.sqlite"
        if codex_db.is_file():
            try:
                conn = sqlite3.connect(f"file:{codex_db}?mode=ro", uri=True)
                conn.row_factory = sqlite3.Row
                tables = {
                    r[0]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "threads" in tables:
                    rows = conn.execute(
                        "SELECT * FROM threads ORDER BY updated_at DESC LIMIT ?", (lim,)
                    ).fetchall()
                    for r in rows:
                        rd = dict(r)
                        cid = str(rd.get("id") or "")
                        if not cid:
                            continue
                        cwd = str(rd.get("cwd") or "")
                        if "/var/folders/" in cwd or "/private/var/folders/" in cwd:
                            continue
                        tid = f"codex:{cid}"
                        title = str(rd.get("title") or rd.get("name") or cid)[:200]
                        preview = str(rd.get("preview") or rd.get("first_user_message") or title)[:800]
                        fp = _sha256_hex(f"v2|{tid}|{title}|{rd.get('updated_at', '')}".encode("utf-8"))[:24]
                        if self._is_unchanged(tid, fp):
                            imported["skipped_unchanged"] += 1
                            continue
                        cdx_turns = self._extract_codex_turns(str(rd.get("rollout_path") or ""), max_turns=6)
                        last_u = next(
                            (t for role, t in reversed(cdx_turns) if role == "user"),
                            str(rd.get("first_user_message") or ""),
                        )
                        last_a = next((t for role, t in reversed(cdx_turns) if role == "assistant"), "")
                        self.upsert_thread(
                            thread_id=tid,
                            platform="codex",
                            native_id=cid,
                            title=title,
                            summary=preview,
                            workspace_path=cwd,
                            project_slug=Path(cwd).name if cwd else "",
                            model=str(rd.get("model") or ""),
                            turn_count=len(cdx_turns),
                            last_user_prompt=last_u[:1200],
                            last_assistant_reply=last_a[:1800],
                        )
                        for idx, (role, txt) in enumerate(cdx_turns):
                            self.append_turn(thread_id=tid, turn_index=idx, role=role, content=txt)
                            imported["turns"] += 1
                        self._mark_ingested(tid, fp)
                        imported["codex"] += 1
                conn.close()
            except Exception:
                pass

        # 3. Claude (~/.claude/projects/**/*.jsonl)
        claude_dir = user_home / ".claude" / "projects"
        if claude_dir.is_dir():
            jsonl_files = sorted(
                claude_dir.rglob("*.jsonl"),
                key=lambda p: p.stat().st_mtime if p.is_file() else 0.0,
                reverse=True,
            )[:lim]
            for jf in jsonl_files:
                try:
                    stat = jf.stat()
                    cid = jf.stem
                    tid = f"claude:{cid}"
                    fp = _sha256_hex(f"{tid}|{stat.st_size}|{int(stat.st_mtime)}".encode("utf-8"))[:24]
                    if self._is_unchanged(tid, fp):
                        imported["skipped_unchanged"] += 1
                        continue
                    lines = jf.read_text(encoding="utf-8", errors="ignore").splitlines()[-40:]
                    turns_extracted: list[tuple[str, str]] = []
                    for line in lines:
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        role = str(obj.get("type") or obj.get("role") or "")
                        if role not in {"user", "assistant"}:
                            continue
                        msg = obj.get("message")
                        text = ""
                        if isinstance(msg, dict):
                            c = msg.get("content")
                            if isinstance(c, str):
                                text = c
                            elif isinstance(c, list):
                                text = " ".join(
                                    str(p.get("text") or "") for p in c if isinstance(p, dict)
                                )
                        elif isinstance(obj.get("content"), str):
                            text = obj["content"]
                        text = text.strip()
                        if text:
                            turns_extracted.append((role, text))
                    if not turns_extracted:
                        continue
                    first_user = next((t for r, t in turns_extracted if r == "user"), turns_extracted[0][1])
                    last_asst = next((t for r, t in reversed(turns_extracted) if r == "assistant"), "")
                    self.upsert_thread(
                        thread_id=tid,
                        platform="claude",
                        native_id=cid,
                        title=first_user[:140],
                        summary=first_user[:500],
                        project_slug=jf.parent.name,
                        turn_count=len(turns_extracted),
                        last_user_prompt=first_user[:1200],
                        last_assistant_reply=last_asst[:1800],
                    )
                    for idx, (r, txt) in enumerate(turns_extracted[-6:]):
                        self.append_turn(thread_id=tid, turn_index=idx, role=r, content=txt)
                        imported["turns"] += 1
                    self._mark_ingested(tid, fp)
                    imported["claude"] += 1
                except Exception:
                    continue

        return imported

    def _is_unchanged(self, source_key: str, fingerprint: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT fingerprint FROM ingest_fingerprints WHERE source_key = ?", (source_key,)
            ).fetchone()
            return bool(row and str(row["fingerprint"]) == fingerprint)

    def _mark_ingested(self, source_key: str, fingerprint: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO ingest_fingerprints (source_key, fingerprint, synced_at)
                VALUES (?, ?, ?)
                ON CONFLICT(source_key) DO UPDATE SET
                    fingerprint = excluded.fingerprint,
                    synced_at = excluded.synced_at
                """,
                (source_key, fingerprint, now_ts()),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # P2P Sync Protocol (Manifest, Pull, Push, Bidirectional Sync)
    # ------------------------------------------------------------------
    def get_manifest(self) -> dict[str, Any]:
        with self._lock:
            op_ids = [r[0] for r in self._conn.execute("SELECT op_id FROM sync_ops ORDER BY ts_ms ASC").fetchall()]
            blob_rows = self._conn.execute("SELECT blob_id FROM p2p_blobs").fetchall()
        present_blobs = [
            str(r[0]) for r in blob_rows if (self.blobs_dir / f"{r[0]}.enc").is_file()
        ]
        return {
            "pod_id": self.identity.pod_id,
            "device_id": self.identity.device_id,
            "device_name": self.identity.device_name,
            "op_ids": op_ids,
            "blob_ids": present_blobs,
            "merkle_digest": _sha256_hex(",".join(sorted(op_ids + present_blobs)).encode("utf-8"))[:24],
        }

    def export_ops(self, op_ids: list[str]) -> list[dict[str, Any]]:
        if not op_ids:
            return []
        placeholders = ",".join("?" for _ in op_ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM sync_ops WHERE op_id IN ({placeholders}) ORDER BY ts_ms ASC",
                list(op_ids),
            ).fetchall()
        return [
            {
                "op_id": str(r["op_id"]),
                "pod_id": str(r["pod_id"]),
                "op_type": str(r["op_type"]),
                "entity_key": str(r["entity_key"]),
                "ts_ms": int(r["ts_ms"]),
                "author_device_id": str(r["author_device_id"]),
                "author_pubkey_hex": str(r["author_pubkey_hex"]),
                "nonce_hex": str(r["nonce_hex"]),
                "ciphertext_b64": str(r["ciphertext_b64"]),
                "payload_sha256": str(r["payload_sha256"]),
                "signature_hex": str(r["signature_hex"]),
            }
            for r in rows
        ]

    def export_encrypted_blobs(self, blob_ids: list[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        for bid in blob_ids:
            p = self.blobs_dir / f"{bid}.enc"
            if p.is_file():
                out[bid] = base64.b64encode(p.read_bytes()).decode("ascii")
        return out

    def sync_with_peer(
        self,
        peer_url: str,
        *,
        timeout_s: float = 15.0,
        client: httpx.Client | None = None,
    ) -> dict[str, Any]:
        """Run bidirectional authenticated Ed25519 + AES-256-GCM P2P sync with a paired Ring 1 peer."""
        clean_url = str(peer_url or "").strip().rstrip("/")
        # Enforce Ring 1 owned_pod policy: direct P2P sync only hits loopback / LAN / Tailscale IPs
        ExecutionPolicy(mode="owned_pod", allow_network=True).authorize_outbound(clean_url)

        local_manifest = self.get_manifest()
        local_ops = set(local_manifest["op_ids"])
        local_blobs = set(local_manifest["blob_ids"])

        owns_client = client is None
        http = client or httpx.Client(timeout=timeout_s)
        pulled_ops = 0
        pulled_blobs = 0
        pushed_ops = 0
        pushed_blobs = 0
        rejected_ops = 0
        remote_device_id = ""
        try:
            # 1. Fetch remote manifest
            m_path = "/api/flashdrive/p2p/manifest"
            m_headers = self.identity.sign_http_request("GET", m_path, b"")
            r_man = http.get(f"{clean_url}{m_path}", headers=m_headers)
            r_man.raise_for_status()
            remote_manifest = r_man.json()
            remote_device_id = str(remote_manifest.get("device_id") or "")
            remote_ops = set(remote_manifest.get("op_ids") or [])
            remote_blobs = set(remote_manifest.get("blob_ids") or [])

            # 2. Pull missing ops & encrypted blobs from peer
            need_ops = sorted(remote_ops - local_ops)
            need_blobs = sorted(remote_blobs - local_blobs)
            if need_ops or need_blobs:
                pull_path = "/api/flashdrive/p2p/pull"
                pull_body = _canonical_json({"op_ids": need_ops, "blob_ids": need_blobs})
                pull_headers = {
                    **self.identity.sign_http_request("POST", pull_path, pull_body),
                    "Content-Type": "application/json",
                }
                r_pull = http.post(f"{clean_url}{pull_path}", content=pull_body, headers=pull_headers)
                r_pull.raise_for_status()
                bundle = r_pull.json()
                for op in bundle.get("ops") or []:
                    res = self.apply_signed_op(op)
                    if res.get("accepted") and not res.get("duplicate"):
                        pulled_ops += 1
                    elif not res.get("accepted"):
                        rejected_ops += 1
                for bid, ct_b64 in (bundle.get("blobs") or {}).items():
                    try:
                        if self.store_encrypted_blob_from_peer(bid, base64.b64decode(ct_b64.encode("ascii"))):
                            pulled_blobs += 1
                    except Exception:
                        pass

            # 3. Push missing local ops & encrypted blobs to peer
            send_ops = sorted(local_ops - remote_ops)
            send_blobs = sorted(local_blobs - remote_blobs)
            if send_ops or send_blobs:
                push_path = "/api/flashdrive/p2p/push"
                push_body = _canonical_json({
                    "ops": self.export_ops(send_ops),
                    "blobs": self.export_encrypted_blobs(send_blobs),
                })
                push_headers = {
                    **self.identity.sign_http_request("POST", push_path, push_body),
                    "Content-Type": "application/json",
                }
                r_push = http.post(f"{clean_url}{push_path}", content=push_body, headers=push_headers)
                r_push.raise_for_status()
                push_res = r_push.json()
                pushed_ops = int(push_res.get("accepted_ops") or 0)
                pushed_blobs = int(push_res.get("accepted_blobs") or 0)

            if remote_device_id:
                with self._lock:
                    self._conn.execute(
                        "UPDATE trusted_peers SET last_sync_at = ? WHERE device_id = ?",
                        (now_ts(), remote_device_id),
                    )
                    self._conn.commit()
        finally:
            if owns_client:
                http.close()

        return {
            "synced": True,
            "peer_url": clean_url,
            "remote_device_id": remote_device_id,
            "pulled_ops": pulled_ops,
            "pulled_blobs": pulled_blobs,
            "pushed_ops": pushed_ops,
            "pushed_blobs": pushed_blobs,
            "rejected_ops": rejected_ops,
            "local_merkle_digest": self.get_manifest()["merkle_digest"],
        }

    # ------------------------------------------------------------------
    # Blind Zero-Knowledge Encrypted Dead-Drop (Offline R2/S3/USB Bridge)
    # ------------------------------------------------------------------
    def export_blind_drop(self, dest_path: Path | str) -> dict[str, Any]:
        """Export pure AES-256-GCM + Ed25519 ciphertext pack (zero plaintext) for offline R2/S3/USB sync."""
        man = self.get_manifest()
        pack = {
            "format": "softos-blind-drop-v1",
            "encryption": "AES-256-GCM + Ed25519",
            "pod_id": self.identity.pod_id,
            "exported_by_device_id": self.identity.device_id,
            "exported_at": now_ts(),
            "ops": self.export_ops(man["op_ids"]),
            "blobs": self.export_encrypted_blobs(man["blob_ids"]),
        }
        out_path = Path(dest_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        raw = _canonical_json(pack)
        out_path.write_bytes(raw)
        return {
            "path": str(out_path),
            "bytes": len(raw),
            "ops_exported": len(pack["ops"]),
            "blobs_exported": len(pack["blobs"]),
            "contains_plaintext": False,
        }

    def import_blind_drop(self, src_path: Path | str) -> dict[str, Any]:
        """Import and cryptographically verify an encrypted blind drop pack from an offline peer."""
        pack = json.loads(Path(src_path).read_bytes().decode("utf-8"))
        if pack.get("format") != "softos-blind-drop-v1":
            raise ValueError("Unsupported blind drop format.")
        accepted_ops = 0
        rejected_ops = 0
        accepted_blobs = 0
        for op in pack.get("ops") or []:
            res = self.apply_signed_op(op)
            if res.get("accepted") and not res.get("duplicate"):
                accepted_ops += 1
            elif not res.get("accepted"):
                rejected_ops += 1
        for bid, ct_b64 in (pack.get("blobs") or {}).items():
            try:
                if self.store_encrypted_blob_from_peer(bid, base64.b64decode(ct_b64.encode("ascii"))):
                    accepted_blobs += 1
            except Exception:
                pass
        return {
            "imported": True,
            "accepted_ops": accepted_ops,
            "rejected_ops": rejected_ops,
            "accepted_blobs": accepted_blobs,
            "merkle_digest": self.get_manifest()["merkle_digest"],
        }

    def sync_blind_drop_dir(self, drop_dir: Path | str) -> dict[str, Any]:
        """Two-way Zero-Knowledge Blind Dead-Drop sync via any folder (iCloud Drive, R2/S3 mount, USB).

        Imports every peer `*.softos-drop.json` file (verifying Ed25519 + AES-256-GCM) and atomically
        writes this device's encrypted ciphertext drop pack (`<pod_id>-<device_id>.softos-drop.json`).
        """
        root = Path(drop_dir).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        own_name = f"{self.identity.pod_id}-{self.identity.device_id}.softos-drop.json"
        imported_files = 0
        total_accepted_ops = 0
        total_accepted_blobs = 0
        total_rejected_ops = 0

        for pack_file in sorted(root.glob(f"{self.identity.pod_id}-*.softos-drop.json")):
            if pack_file.name == own_name:
                continue
            try:
                res = self.import_blind_drop(pack_file)
                imported_files += 1
                total_accepted_ops += int(res.get("accepted_ops") or 0)
                total_accepted_blobs += int(res.get("accepted_blobs") or 0)
                total_rejected_ops += int(res.get("rejected_ops") or 0)
            except Exception:
                continue

        tmp_out = root / f".{own_name}.tmp"
        final_out = root / own_name
        exp = self.export_blind_drop(tmp_out)
        os.replace(tmp_out, final_out)
        return {
            "drop_dir": str(root),
            "own_pack": str(final_out),
            "peer_packs_checked": imported_files,
            "accepted_ops": total_accepted_ops,
            "accepted_blobs": total_accepted_blobs,
            "rejected_ops": total_rejected_ops,
            "exported_ops": exp["ops_exported"],
            "exported_blobs": exp["blobs_exported"],
            "contains_plaintext": False,
            "merkle_digest": self.get_manifest()["merkle_digest"],
        }


class FlashdriveSyncLoop:
    """Background Ring 1 daemon loop: incremental local thread ingest + LAN/Tailscale P2P + blind drop."""

    def __init__(
        self,
        flashdrive: FlashdriveStore,
        *,
        interval_seconds: int = 60,
        blind_drop_dir_getter: Any = None,
    ) -> None:
        self.flashdrive = flashdrive
        self.interval_seconds = max(15, int(interval_seconds))
        self._blind_drop_dir_getter = blind_drop_dir_getter
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.runs = 0
        self.last_run_at: float | None = None
        self.last_summary: dict[str, Any] = {}

    def tick_once(self) -> dict[str, Any]:
        ingested = self.flashdrive.ingest_local_agent_threads(limit_per_platform=25)
        peer_results = []
        for peer in self.flashdrive.list_trusted_peers():
            url = str(peer.get("peer_url") or "").strip()
            if not url:
                continue
            try:
                peer_results.append(self.flashdrive.sync_with_peer(url, timeout_s=8.0))
            except Exception as exc:
                peer_results.append({"synced": False, "peer_url": url, "error": str(exc)})
        drop_res = None
        drop_dir = self._blind_drop_dir_getter() if callable(self._blind_drop_dir_getter) else ""
        if drop_dir:
            try:
                drop_res = self.flashdrive.sync_blind_drop_dir(drop_dir)
            except Exception as exc:
                drop_res = {"error": str(exc)}
        self.runs += 1
        self.last_run_at = now_ts()
        self.last_summary = {
            "runs": self.runs,
            "last_run_at": self.last_run_at,
            "ingested": ingested,
            "peer_syncs": peer_results,
            "blind_drop": drop_res,
        }
        return self.last_summary

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()

        def _loop() -> None:
            # Short startup delay so HTTP boot stays instant
            if self._stop.wait(3.0):
                return
            while not self._stop.is_set():
                try:
                    self.tick_once()
                except Exception:
                    pass
                if self._stop.wait(self.interval_seconds):
                    break

        self._thread = threading.Thread(target=_loop, name="softos-flashdrive-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
