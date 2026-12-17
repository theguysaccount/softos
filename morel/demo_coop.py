"""Ring 3 Cooperative Training — Native Apple Silicon MLX `DeMo` (Decoupled Momentum Optimization).

Implements Nous Research's DeMo / DisTrO frequency-domain sparse momentum algorithm
(Peng, Quesnelle & Kingma) natively on Apple Silicon Metal (`mlx.core`) plus a live
HTTP Cooperative Sync Coordinator with Psyche-style Witness Verification and
Reciprocal Sleep-Credit settlement:

1. Exact Orthonormal 2D DCT-II / IDCT-II (`dct2d_mlx` / `idct2d_mlx`):
   - Precomputed orthonormal basis matrices C in R^{b x b} (C @ C.T = I_b).
   - Chunks arbitrary trainable LoRA tensors into (N, b, b) blocks and transforms via
     fast Metal batched matrix multiplication: F = C @ X @ C.T, X = C.T @ F @ C.

2. DeMo Sparse Top-k Extraction + Error Feedback (`DeMoMLXOptimizer`):
   - Local decoupled momentum: m_t = beta * m_{t-1} + g_t
   - 2D DCT -> extract ONLY top-k largest-magnitude frequency coefficients per chunk
     (e.g., k=4 out of 64x64=4096 elements -> ~1,024x theoretical / ~500x-1,000x real
     compressed wire bandwidth).
   - Residual error feedback: subtract reconstructed sparse update q_hat from local
     momentum buffer (m_t <- m_t - q_hat) so zero slow-moving gradient energy is lost.
   - Sign-normalized / RMS-bounded step across averaged peer packets:
     W_{t+1} = W_t * (1 - lr * wd) - lr * sign(q_bar) (naturally bounded against
     magnitude-inflation poisoning).

3. Live HTTP Cooperative Coordinator + Psyche-Style Witness Verification:
   - Workers train on disjoint local datasets and POST ONLY tiny binary DeMo packets
     (`uint16` indices + `float16` values + SHA-256 checksum, zlib-compressed) to
     `/internal/coop/sync`.
   - Witness gate detects NaN/Inf/magnitude-explosion or held-out validation regression,
     rejects poisoned peer updates, quarantines/slashes bad peers in `ReciprocalExchange`,
     and mints verified Reciprocal Sleep Credits for honest contributors.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import struct
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable

try:
    import mlx.core as mx  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - allows non-Mac/Linux/Windows CLI & MCP boot
    mx = None  # type: ignore[assignment]
import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from fastapi import FastAPI, HTTPException, Request, Response

from morel.exchange import ReciprocalExchange

_DCT_CACHE: dict[int, mx.array] = {}
_PACKET_MAGIC = b"DEMO"
_PACKET_VERSION = 1


def build_dct_matrix(block_size: int) -> mx.array:
    """Build exact orthonormal DCT-II basis matrix C in R^{b x b} (C @ C.T == I_b)."""
    b = int(block_size)
    if b <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    cached = _DCT_CACHE.get(b)
    if cached is not None:
        return cached
    k = np.arange(b, dtype=np.float64)[:, None]
    n = np.arange(b, dtype=np.float64)[None, :]
    c = np.cos(math.pi * (2.0 * n + 1.0) * k / (2.0 * b))
    c[0, :] *= math.sqrt(1.0 / b)
    c[1:, :] *= math.sqrt(2.0 / b)
    arr = mx.array(c.astype(np.float32))
    mx.eval(arr)
    _DCT_CACHE[b] = arr
    return arr


def chunk_to_2d_blocks(tensor: mx.array, block_size: int) -> tuple[mx.array, tuple[int, ...], int]:
    """Flatten & zero-pad any MLX tensor into exact (num_blocks, b, b) float32 chunks."""
    orig_shape = tuple(int(d) for d in tensor.shape)
    flat = tensor.astype(mx.float32).reshape(-1)
    numel = int(flat.shape[0])
    area = block_size * block_size
    rem = numel % area
    pad = (area - rem) % area
    if pad > 0:
        flat = mx.concatenate([flat, mx.zeros((pad,), dtype=mx.float32)], axis=0)
    num_blocks = int(flat.shape[0]) // area
    return flat.reshape(num_blocks, block_size, block_size), orig_shape, numel


def unchunk_from_2d_blocks(blocks: mx.array, orig_shape: tuple[int, ...], numel: int) -> mx.array:
    """Inverse of `chunk_to_2d_blocks` restoring exact original shape."""
    return blocks.reshape(-1)[:numel].reshape(orig_shape)


def dct2d_mlx(blocks: mx.array, block_size: int) -> mx.array:
    """Compute exact IEEE-754 2D orthonormal DCT-II over (N, b, b) blocks (zero-copy unified memory)."""
    c = build_dct_matrix(block_size)
    # Run on Apple Silicon AMX/CPU stream to guarantee ~5e-7 exact FP32 orthonormality (avoids GPU BF16 rounding in residual feedback).
    return mx.matmul(mx.matmul(c, blocks, stream=mx.cpu), c.T, stream=mx.cpu)


def idct2d_mlx(freq_blocks: mx.array, block_size: int) -> mx.array:
    """Compute exact IEEE-754 2D orthonormal inverse DCT (DCT-III) over (N, b, b) blocks."""
    c = build_dct_matrix(block_size)
    return mx.matmul(mx.matmul(c.T, freq_blocks, stream=mx.cpu), c, stream=mx.cpu)


@dataclass
class SparseTensorDelta:
    """Compact Top-k frequency-domain representation of one parameter's momentum update."""

    name: str
    orig_shape: tuple[int, ...]
    numel: int
    block_size: int
    top_k: int
    num_blocks: int
    indices: np.ndarray  # shape (num_blocks, top_k), uint16
    values: np.ndarray  # shape (num_blocks, top_k), float16

    @property
    def raw_fp32_bytes(self) -> int:
        return int(self.numel) * 4

    @property
    def raw_bf16_bytes(self) -> int:
        return int(self.numel) * 2

    @property
    def payload_bytes(self) -> int:
        return int(self.indices.nbytes + self.values.nbytes)


@dataclass
class DeMoPacket:
    """Full step update packet transmitted over HTTP across cooperative DeMo peers."""

    peer_id: str
    step: int
    block_size: int
    top_k: int
    local_loss: float
    tokens_processed: int
    deltas: list[SparseTensorDelta] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    model_digest: str = ""
    signature_hex: str = ""

    @property
    def raw_fp32_bytes(self) -> int:
        return sum(d.raw_fp32_bytes for d in self.deltas)

    @property
    def raw_bf16_bytes(self) -> int:
        return sum(d.raw_bf16_bytes for d in self.deltas)

    def canonical_signing_bytes(self) -> bytes:
        h = hashlib.sha256()
        h.update(
            json.dumps(
                {
                    "peer_id": self.peer_id,
                    "step": int(self.step),
                    "block_size": int(self.block_size),
                    "top_k": int(self.top_k),
                    "local_loss": round(float(self.local_loss), 6),
                    "tokens_processed": int(self.tokens_processed),
                    "model_digest": str(self.model_digest or ""),
                    "created_at": round(float(self.created_at), 3),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        for d in self.deltas:
            h.update(d.name.encode("utf-8"))
            h.update(np.ascontiguousarray(d.indices, dtype=np.uint16).tobytes())
            h.update(np.ascontiguousarray(d.values, dtype=np.float16).tobytes())
        return h.digest()


def sign_demo_packet_ed25519(packet: DeMoPacket, private_key: Ed25519PrivateKey) -> DeMoPacket:
    """Attach an RFC-8032 Ed25519 peer signature authenticating `peer_id` and all delta tensors."""
    packet.signature_hex = private_key.sign(packet.canonical_signing_bytes()).hex()
    return packet


def verify_demo_packet_ed25519(packet: DeMoPacket, public_key_hex: str) -> bool:
    """Verify a peer's RFC-8032 Ed25519 signature on a `DeMoPacket`."""
    if not packet.signature_hex or not public_key_hex:
        return False
    try:
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))
        pub.verify(bytes.fromhex(packet.signature_hex), packet.canonical_signing_bytes())
        return True
    except (InvalidSignature, ValueError):
        return False


def pack_demo_packet(
    packet: DeMoPacket,
    *,
    compress: bool = True,
    private_key: Ed25519PrivateKey | None = None,
) -> bytes:
    """Serialize a `DeMoPacket` into a compact, SHA-256 (and optional Ed25519) authenticated binary frame.

    Wire format:
      [4B magic 'DEMO'][1B version][1B flags (bit0=zlib)][compressed-or-raw ([4B meta_len][meta_json][payload])][32B sha256]
    """
    if private_key is not None:
        sign_demo_packet_ed25519(packet, private_key)
    meta_tensors: list[dict[str, Any]] = []
    payload_parts: list[bytes] = []
    for d in packet.deltas:
        idx_u16 = np.ascontiguousarray(d.indices, dtype=np.uint16)
        val_f16 = np.ascontiguousarray(d.values, dtype=np.float16)
        meta_tensors.append({
            "n": d.name,
            "s": list(d.orig_shape),
            "m": int(d.numel),
            "b": int(d.block_size),
            "k": int(d.top_k),
            "nb": int(d.num_blocks),
        })
        payload_parts.append(idx_u16.tobytes())
        payload_parts.append(val_f16.tobytes())

    meta_obj: dict[str, Any] = {
        "peer_id": packet.peer_id,
        "step": int(packet.step),
        "block_size": int(packet.block_size),
        "top_k": int(packet.top_k),
        "local_loss": round(float(packet.local_loss), 6),
        "tokens_processed": int(packet.tokens_processed),
        "created_at": round(float(packet.created_at), 3),
        "t": meta_tensors,
    }
    if packet.model_digest:
        meta_obj["md"] = packet.model_digest
    if packet.signature_hex:
        meta_obj["sig"] = packet.signature_hex
    meta_bytes = json.dumps(meta_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    inner = struct.pack(">I", len(meta_bytes)) + meta_bytes + b"".join(payload_parts)
    flags = 0
    if compress:
        comp = zlib.compress(inner, level=6)
        if len(comp) < len(inner):
            inner = comp
            flags |= 1

    header = _PACKET_MAGIC + struct.pack(">BB", _PACKET_VERSION, flags)
    body = header + inner
    digest = hashlib.sha256(body).digest()
    return body + digest


def unpack_demo_packet(frame: bytes) -> DeMoPacket:
    """Authenticate and decode a binary `DeMoPacket` wire frame."""
    if len(frame) < 42 or frame[:4] != _PACKET_MAGIC:
        raise ValueError("Invalid DeMo packet magic or truncated frame.")
    body, digest = frame[:-32], frame[-32:]
    if hashlib.sha256(body).digest() != digest:
        raise ValueError("DeMo packet SHA-256 integrity check failed.")

    version, flags = struct.unpack(">BB", body[4:6])
    if version != _PACKET_VERSION:
        raise ValueError(f"Unsupported DeMo packet version: {version}")
    inner = body[6:]
    if flags & 1:
        inner = zlib.decompress(inner)

    (meta_len,) = struct.unpack(">I", inner[:4])
    meta_bytes = inner[4 : 4 + meta_len]
    payload = inner[4 + meta_len :]

    meta = json.loads(meta_bytes.decode("utf-8"))
    deltas: list[SparseTensorDelta] = []
    offset = 0
    for td in meta["t"]:
        nb = int(td["nb"])
        k = int(td["k"])
        idx_len = nb * k * 2
        val_len = nb * k * 2
        idx = np.frombuffer(payload[offset : offset + idx_len], dtype=np.uint16).reshape(nb, k).copy()
        offset += idx_len
        val = np.frombuffer(payload[offset : offset + val_len], dtype=np.float16).reshape(nb, k).copy()
        offset += val_len
        deltas.append(
            SparseTensorDelta(
                name=str(td["n"]),
                orig_shape=tuple(int(x) for x in td["s"]),
                numel=int(td["m"]),
                block_size=int(td["b"]),
                top_k=k,
                num_blocks=nb,
                indices=idx,
                values=val,
            )
        )

    return DeMoPacket(
        peer_id=str(meta["peer_id"]),
        step=int(meta["step"]),
        block_size=int(meta["block_size"]),
        top_k=int(meta["top_k"]),
        local_loss=float(meta["local_loss"]),
        tokens_processed=int(meta["tokens_processed"]),
        deltas=deltas,
        created_at=float(meta.get("created_at", 0.0)),
        model_digest=str(meta.get("md", "") or ""),
        signature_hex=str(meta.get("sig", "") or ""),
    )


def decode_sparse_delta_to_mlx(delta: SparseTensorDelta) -> mx.array:
    """Scatter sparse Top-k DCT coefficients and invert via 2D IDCT back to parameter space."""
    b = delta.block_size
    area = b * b
    freq_np = np.zeros((delta.num_blocks, area), dtype=np.float32)
    rows = np.arange(delta.num_blocks)[:, None]
    freq_np[rows, delta.indices.astype(np.int64)] = delta.values.astype(np.float32)
    freq_mx = mx.array(freq_np.reshape(delta.num_blocks, b, b))
    spatial = idct2d_mlx(freq_mx, b)
    return unchunk_from_2d_blocks(spatial, delta.orig_shape, delta.numel)


class DeMoMLXOptimizer:
    """Native Apple Silicon MLX implementation of Nous Research's DeMo optimizer.

    Decouples local momentum from global synchronization:
      1. `extract_step(grads)` updates local momentum, transforms via 2D DCT, extracts
         Top-k frequency components, and applies exact local residual error feedback.
      2. Peers exchange tiny packed `DeMoPacket` frames over HTTP (500x-1,000x compressed).
      3. `apply_synced_packets(params, packets)` averages the decoded frequency updates
         across all verified peers and performs a bounded SignSGD / weight-decay step.
    """

    def __init__(
        self,
        *,
        peer_id: str,
        learning_rate: float = 2e-4,
        beta: float = 0.95,
        weight_decay: float = 0.01,
        block_size: int = 64,
        top_k: int = 4,
        use_sign_step: bool = True,
    ) -> None:
        if top_k <= 0 or top_k > block_size * block_size:
            raise ValueError(f"top_k={top_k} must be in [1, {block_size * block_size}]")
        self.peer_id = str(peer_id)
        self.learning_rate = float(learning_rate)
        self.beta = float(beta)
        self.weight_decay = float(weight_decay)
        self.block_size = int(block_size)
        self.top_k = int(top_k)
        self.use_sign_step = bool(use_sign_step)
        self.momentum: dict[str, mx.array] = {}
        self.step_count = 0

    def extract_packet(
        self,
        flat_grads: dict[str, mx.array],
        *,
        local_loss: float,
        tokens_processed: int,
    ) -> DeMoPacket:
        """Update local momentum, extract 2D DCT Top-k sparse packet, and subtract residual."""
        self.step_count += 1
        deltas: list[SparseTensorDelta] = []
        b = self.block_size
        area = b * b
        k = self.top_k

        for name in sorted(flat_grads.keys()):
            g = flat_grads[name].astype(mx.float32)
            prev_m = self.momentum.get(name)
            m = g if prev_m is None else (self.beta * prev_m + g)

            blocks, orig_shape, numel = chunk_to_2d_blocks(m, b)
            freq = dct2d_mlx(blocks, b)
            mx.eval(freq)

            freq_flat = np.array(freq, dtype=np.float32).reshape(-1, area)
            num_blocks = freq_flat.shape[0]
            eff_k = min(k, area)

            # Fast O(N) partial sort to extract exact Top-k largest-magnitude frequencies per block.
            abs_freq = np.abs(freq_flat)
            if eff_k < area:
                part_idx = np.argpartition(abs_freq, area - eff_k, axis=1)[:, area - eff_k :]
                rows = np.arange(num_blocks)[:, None]
                part_abs = abs_freq[rows, part_idx]
                order = np.argsort(-part_abs, axis=1)
                top_idx = part_idx[rows, order]
            else:
                top_idx = np.argsort(-abs_freq, axis=1)
                rows = np.arange(num_blocks)[:, None]

            top_vals_f32 = freq_flat[rows, top_idx]
            top_idx_u16 = top_idx.astype(np.uint16)
            top_vals_f16 = np.clip(top_vals_f32, -65500.0, 65500.0).astype(np.float16)

            delta = SparseTensorDelta(
                name=name,
                orig_shape=orig_shape,
                numel=numel,
                block_size=b,
                top_k=eff_k,
                num_blocks=num_blocks,
                indices=top_idx_u16,
                values=top_vals_f16,
            )
            deltas.append(delta)

            # Error feedback: subtract transmitted sparse energy from local momentum buffer.
            q_hat = decode_sparse_delta_to_mlx(delta)
            m_next = m - q_hat
            mx.eval(m_next)
            self.momentum[name] = m_next

        return DeMoPacket(
            peer_id=self.peer_id,
            step=self.step_count,
            block_size=b,
            top_k=k,
            local_loss=float(local_loss),
            tokens_processed=int(tokens_processed),
            deltas=deltas,
        )

    def apply_synced_packets(
        self,
        flat_params: dict[str, mx.array],
        packets: list[DeMoPacket],
        *,
        byzantine_median: bool = True,
    ) -> dict[str, mx.array]:
        """Aggregate decoded sparse DCT updates across verified peers and step weights.

        When 3+ peers participate and `byzantine_median=True`, uses Byzantine-robust
        coordinate-wise median aggregation so a single magnitude-flipping attacker
        cannot hijack the sign of any weight coordinate.
        """
        if not packets:
            return flat_params

        per_param_tensors: dict[str, list[mx.array]] = {}
        for pkt in packets:
            for d in pkt.deltas:
                if d.name not in flat_params:
                    continue
                q = decode_sparse_delta_to_mlx(d)
                if tuple(q.shape) != tuple(flat_params[d.name].shape):
                    continue
                per_param_tensors.setdefault(d.name, []).append(q)

        updated: dict[str, mx.array] = {}
        lr = self.learning_rate
        wd = self.weight_decay
        for name, param in flat_params.items():
            tensors = per_param_tensors.get(name)
            if not tensors:
                updated[name] = param
                continue
            if byzantine_median and len(tensors) >= 3:
                mx.eval(*tensors)
                stacked = np.stack([np.asarray(t.astype(mx.float32)) for t in tensors], axis=0)
                q_bar = mx.array(np.median(stacked, axis=0).astype(np.float32))
            else:
                q_sum = tensors[0]
                for t in tensors[1:]:
                    q_sum = q_sum + t
                q_bar = q_sum / float(len(tensors))

            p_f32 = param.astype(mx.float32)
            if wd > 0.0:
                p_f32 = p_f32 * (1.0 - lr * wd)
            if self.use_sign_step:
                step_dir = mx.sign(q_bar)
            else:
                rms = mx.sqrt(mx.mean(q_bar * q_bar) + 1e-12)
                step_dir = q_bar / rms
            new_p = (p_f32 - lr * step_dir).astype(param.dtype)
            mx.eval(new_p)
            updated[name] = new_p
        return updated


def inspect_packet_sanity(
    packet: DeMoPacket,
    *,
    max_abs_value: float = 500.0,
    max_local_loss: float = 50.0,
) -> tuple[bool, str]:
    """Fast Psyche-style structural & statistical witness pre-check on an incoming DeMo packet."""
    if not math.isfinite(packet.local_loss) or packet.local_loss < 0.0 or packet.local_loss > max_local_loss:
        return False, f"invalid_local_loss:{packet.local_loss}"
    if not packet.deltas:
        return False, "empty_deltas"
    for d in packet.deltas:
        vals = d.values.astype(np.float32)
        if not np.all(np.isfinite(vals)):
            return False, f"non_finite_values:{d.name}"
        peak = float(np.max(np.abs(vals))) if vals.size else 0.0
        if peak > max_abs_value:
            return False, f"magnitude_explosion:{d.name}:{peak:.2f}"
    return True, "ok"


class CooperativeDeMoCoordinator:
    """Hardened HTTP Epoch Coordinator for Experimental Ring 3 DeMo Cooperative Training.

    Security & consistency guarantees:
    - Optional RFC-8032 Ed25519 peer authentication (`peer_public_keys`) blocking identity impersonation.
    - Optional `expected_model_digest` homogeneity contract (`HTTP 409` on base-model mismatch).
    - Immutable committed rounds (`_committed_rounds`): once a round commits at quorum or timeout,
      late stragglers receive `HTTP 409 round_already_committed` instead of diverging worker weights.
    - Idempotent `(step, peer_id)` credit deduplication (replay mints 0 duplicate credits).
    - Bounded memory pruning (`max_retained_steps`) so coordinator state never grows unboundedly.
    """

    def __init__(
        self,
        *,
        expected_peers: int = 2,
        exchange: ReciprocalExchange | None = None,
        witness_fn: Callable[[DeMoPacket], tuple[bool, str, float]] | None = None,
        max_abs_value: float = 500.0,
        peer_public_keys: dict[str, str] | None = None,
        expected_model_digest: str | None = None,
        max_retained_steps: int = 64,
    ) -> None:
        self.expected_peers = max(1, int(expected_peers))
        self.exchange = exchange
        self.witness_fn = witness_fn
        self.max_abs_value = float(max_abs_value)
        self.peer_public_keys: dict[str, str] = dict(peer_public_keys or {})
        self.expected_model_digest = str(expected_model_digest or "").strip()
        self.max_retained_steps = max(4, int(max_retained_steps))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._step_packets: dict[int, dict[str, tuple[DeMoPacket, bytes]]] = {}
        self._committed_rounds: dict[int, tuple[list[bytes], dict[str, Any]]] = {}
        self._credited_submissions: set[tuple[int, str]] = set()
        self._quarantined_peers: set[str] = set()
        self._rejected_events: list[dict[str, Any]] = []
        self._metrics_history: list[dict[str, Any]] = []

    @property
    def quarantined_peers(self) -> set[str]:
        with self._lock:
            return set(self._quarantined_peers)

    @property
    def rejected_events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._rejected_events)

    @property
    def metrics_history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._metrics_history)

    def _prune_old_steps_locked(self) -> None:
        if len(self._step_packets) > self.max_retained_steps:
            for old_step in sorted(self._step_packets.keys())[: -self.max_retained_steps]:
                self._step_packets.pop(old_step, None)
        if len(self._committed_rounds) > self.max_retained_steps:
            for old_step in sorted(self._committed_rounds.keys())[: -self.max_retained_steps]:
                self._committed_rounds.pop(old_step, None)
        if len(self._metrics_history) > self.max_retained_steps * 8:
            self._metrics_history = self._metrics_history[-(self.max_retained_steps * 8) :]

    def submit_and_sync(self, frame: bytes, *, timeout_s: float = 20.0) -> tuple[list[bytes], dict[str, Any]]:
        """Authenticate, witness-audit, commit immutable round, and settle replay-safe Sleep Credits."""
        pkt = unpack_demo_packet(frame)

        # 0a. Authenticated Ed25519 peer identity (prevents impersonation-quarantine attacks!)
        if self.peer_public_keys:
            pub_hex = self.peer_public_keys.get(pkt.peer_id)
            if not pub_hex or not verify_demo_packet_ed25519(pkt, pub_hex):
                raise HTTPException(
                    status_code=401,
                    detail=f"Peer `{pkt.peer_id}` failed Ed25519 packet signature authentication.",
                )

        # 0b. Base-model homogeneity contract enforcement
        if self.expected_model_digest and pkt.model_digest != self.expected_model_digest:
            raise HTTPException(
                status_code=409,
                detail=f"Model digest mismatch for step {pkt.step}: expected {self.expected_model_digest[:12]}.",
            )

        with self._lock:
            if pkt.peer_id in self._quarantined_peers:
                raise HTTPException(status_code=403, detail=f"Peer `{pkt.peer_id}` is quarantined.")
            # Reject late stragglers if round is already immutably committed (unless same peer idempotently fetching)
            if pkt.step in self._committed_rounds:
                existing_frames, existing_summary = self._committed_rounds[pkt.step]
                if pkt.peer_id in existing_summary.get("peers_synced", []):
                    return existing_frames, existing_summary
                raise HTTPException(
                    status_code=409,
                    detail=f"Round {pkt.step} is already immutably committed; late submission rejected to prevent drift.",
                )

        # 1. Structural & statistical witness sanity check
        ok, reason = inspect_packet_sanity(pkt, max_abs_value=self.max_abs_value)
        witness_score = 1.0
        if ok and self.witness_fn is not None:
            ok, reason, witness_score = self.witness_fn(pkt)

        if not ok:
            with self._lock:
                self._quarantined_peers.add(pkt.peer_id)
                self._rejected_events.append({
                    "peer_id": pkt.peer_id,
                    "step": pkt.step,
                    "reason": reason,
                    "witness_score": round(float(witness_score), 4),
                    "rejected_at": round(time.time(), 3),
                })
            if self.exchange is not None:
                self.exchange.record_compute(
                    peer_id=pkt.peer_id,
                    peer_name=pkt.peer_id,
                    direction="slashed",
                    layer_tokens=max(1000, pkt.tokens_processed * 8),
                    spot_check_passed=False,
                    cos_sim=0.0,
                    reason=f"demo_witness_rejected:{reason}",
                )
            raise HTTPException(status_code=422, detail=f"Witness rejected DeMo packet: {reason}")

        raw_fp32 = pkt.raw_fp32_bytes
        raw_bf16 = pkt.raw_bf16_bytes
        wire_bytes = len(frame)
        ratio_fp32 = round(raw_fp32 / max(1, wire_bytes), 2)
        ratio_bf16 = round(raw_bf16 / max(1, wire_bytes), 2)

        # 2. Barrier sync + immutable round commitment + replay-safe credit settlement
        should_mint_credit = False
        with self._cond:
            if pkt.step in self._committed_rounds:
                existing_frames, existing_summary = self._committed_rounds[pkt.step]
                if pkt.peer_id in existing_summary.get("peers_synced", []):
                    return existing_frames, existing_summary
                raise HTTPException(
                    status_code=409,
                    detail=f"Round {pkt.step} is already immutably committed; late submission rejected.",
                )

            bucket = self._step_packets.setdefault(pkt.step, {})
            sub_key = (pkt.step, pkt.peer_id)
            if sub_key not in self._credited_submissions:
                self._credited_submissions.add(sub_key)
                should_mint_credit = True

            bucket[pkt.peer_id] = (pkt, frame)
            self._metrics_history.append({
                "step": pkt.step,
                "peer_id": pkt.peer_id,
                "local_loss": round(pkt.local_loss, 6),
                "raw_fp32_bytes": raw_fp32,
                "raw_bf16_bytes": raw_bf16,
                "wire_bytes": wire_bytes,
                "compression_fp32_x": ratio_fp32,
                "compression_bf16_x": ratio_bf16,
                "witness_score": round(float(witness_score), 4),
            })
            self._cond.notify_all()

            deadline = time.monotonic() + float(timeout_s)
            while len(bucket) < self.expected_peers and pkt.step not in self._committed_rounds:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)

            if pkt.step not in self._committed_rounds:
                synced_frames = [f for _, (_, f) in sorted(bucket.items())]
                round_digest = hashlib.sha256(b"".join(synced_frames)).hexdigest()
                committed_summary = {
                    "step": pkt.step,
                    "committed": True,
                    "round_digest": round_digest,
                    "peers_synced": sorted(bucket.keys()),
                    "raw_fp32_bytes": raw_fp32,
                    "raw_bf16_bytes": raw_bf16,
                    "wire_bytes": wire_bytes,
                    "compression_fp32_x": ratio_fp32,
                    "compression_bf16_x": ratio_bf16,
                    "quarantined_peers": sorted(self._quarantined_peers),
                }
                self._committed_rounds[pkt.step] = (synced_frames, committed_summary)
                self._prune_old_steps_locked()
                self._cond.notify_all()

            synced_frames, summary = self._committed_rounds[pkt.step]

        # 3. Mint replay-safe verified credits ONLY once per (step, peer_id) after round commit!
        if should_mint_credit and self.exchange is not None:
            self.exchange.record_compute(
                peer_id=pkt.peer_id,
                peer_name=pkt.peer_id,
                direction="earned",
                layer_tokens=max(1000, pkt.tokens_processed * 16),
                spot_check_passed=True,
                cos_sim=round(float(witness_score), 6),
                reason=f"demo_coop_step_{pkt.step}_compression_{ratio_fp32}x",
            )

        return synced_frames, summary


def pack_synced_bundle(frames: list[bytes], summary: dict[str, Any]) -> bytes:
    """Pack multiple peer `DeMoPacket` frames + JSON summary into one HTTP response body."""
    meta_bytes = json.dumps(summary, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    parts = [struct.pack(">II", len(meta_bytes), len(frames)), meta_bytes]
    for f in frames:
        parts.append(struct.pack(">I", len(f)))
        parts.append(f)
    return b"".join(parts)


def unpack_synced_bundle(blob: bytes) -> tuple[list[DeMoPacket], dict[str, Any]]:
    """Decode an HTTP response bundle from `/internal/coop/sync`."""
    meta_len, count = struct.unpack(">II", blob[:8])
    offset = 8
    summary = json.loads(blob[offset : offset + meta_len].decode("utf-8"))
    offset += meta_len
    packets: list[DeMoPacket] = []
    for _ in range(count):
        (flen,) = struct.unpack(">I", blob[offset : offset + 4])
        offset += 4
        packets.append(unpack_demo_packet(blob[offset : offset + flen]))
        offset += flen
    return packets, summary


def create_coop_app(coordinator: CooperativeDeMoCoordinator) -> FastAPI:
    """Create a standalone FastAPI ASGI server for Ring 3 DeMo HTTP cooperative training."""
    coop_api = FastAPI(title="SoftOS Ring 3 DeMo Cooperative Coordinator")

    @coop_api.get("/internal/coop/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "expected_peers": coordinator.expected_peers,
            "quarantined_peers": sorted(coordinator.quarantined_peers),
            "steps_recorded": len(coordinator.metrics_history),
        }

    @coop_api.post("/internal/coop/sync")
    async def sync_step(request: Request) -> Response:
        frame = await request.body()
        frames, summary = await asyncio.to_thread(coordinator.submit_and_sync, frame)
        return Response(
            content=pack_synced_bundle(frames, summary),
            media_type="application/octet-stream",
        )

    @coop_api.get("/internal/coop/metrics")
    def metrics() -> dict[str, Any]:
        return {
            "metrics": coordinator.metrics_history,
            "quarantined_peers": sorted(coordinator.quarantined_peers),
            "rejected_events": coordinator.rejected_events,
        }

    return coop_api


@dataclass
class MeshEtiquetteDecision:
    """Result of enforcing AC-power & thermal/CPU hardware etiquette before serving Ring 2/3 mesh work."""

    allowed: bool
    reasons: list[str]
    on_ac_power: bool
    cpu_percent: float
    memory_percent: float
    idle_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reasons": list(self.reasons),
            "on_ac_power": self.on_ac_power,
            "cpu_percent": round(self.cpu_percent, 1),
            "memory_percent": round(self.memory_percent, 1),
            "idle_seconds": None if self.idle_seconds is None else round(self.idle_seconds, 1),
        }


def check_mesh_etiquette(
    *,
    on_ac_power: bool,
    cpu_percent: float,
    memory_percent: float,
    idle_seconds: float | None = None,
    require_ac_power: bool = True,
    max_cpu_percent: float = 70.0,
    max_memory_percent: float = 85.0,
    min_idle_seconds: float = 0.0,
) -> MeshEtiquetteDecision:
    """Enforce hardware etiquette: never drain user batteries or spin fans under active load."""
    reasons: list[str] = []
    if require_ac_power and not bool(on_ac_power):
        reasons.append("battery_power_blocked")
    if float(cpu_percent) > float(max_cpu_percent):
        reasons.append(f"cpu_load_too_high:{cpu_percent:.1f}%>{max_cpu_percent:.1f}%")
    if float(memory_percent) > float(max_memory_percent):
        reasons.append(f"memory_pressure_too_high:{memory_percent:.1f}%>{max_memory_percent:.1f}%")
    if min_idle_seconds > 0.0 and idle_seconds is not None and float(idle_seconds) < float(min_idle_seconds):
        reasons.append(f"host_not_idle:{idle_seconds:.1f}s<{min_idle_seconds:.1f}s")
    return MeshEtiquetteDecision(
        allowed=len(reasons) == 0,
        reasons=reasons,
        on_ac_power=bool(on_ac_power),
        cpu_percent=float(cpu_percent),
        memory_percent=float(memory_percent),
        idle_seconds=idle_seconds,
    )
