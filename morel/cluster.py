"""Mycelium Silicon Mesh — Real distributed layer-sliced MLX pipeline parallelism across LAN & Tailscale devices.

Pools unified memory / VRAM across everyday Macs and workstations so multiple consumer machines act as a single
contiguous transformer pipeline (`Shard 0 -> Shard 1 -> ... -> Shard K-1`) with true partial-memory lazy weight loading.
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import os
import random
import socket
import struct
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
import httpx
import numpy as np

from pydantic import BaseModel

from morel.hardware import (
    HardwareProfile,
    discover_local_models,
    estimate_cluster_capacity,
    profile_hardware,
    recommended_max_kv_size,
)

DISCOVERY_MAGIC = b"MOREL_MESH_V1"
DEFAULT_DISCOVERY_PORT = 7475
DEFAULT_SHARD_PORT = 7476
_HEALTHY_STATUSES = frozenset({"online", "loaded", "healthy", "ready"})
_VALID_TOPOLOGIES = frozenset({"linear", "sandwich"})
DEFAULT_SPOT_CHECK_COS_SIM_THRESHOLD = 0.995
DEFAULT_SPOT_CHECK_MAX_ABS_THRESHOLD = 0.08


class SpotCheckFailedError(RuntimeError):
    """Raised when a remote middle shard fails activation spot-check verification."""

    def __init__(self, result: dict[str, Any]) -> None:
        self.result = dict(result)
        peer = result.get("peer_name") or result.get("peer_id") or "unknown"
        reason = result.get("reason") or "Activation mismatch detected"
        super().__init__(f"Spot-check failed for peer `{peer}`: {reason}")


def _now() -> float:
    return round(time.time(), 3)


def _normalize_base_url(url: str) -> str:
    clean = (url or "").strip().rstrip("/")
    if not clean:
        raise ValueError("Peer base_url cannot be empty.")
    if not clean.startswith(("http://", "https://")):
        clean = f"http://{clean}"
    return clean


def _is_private_or_loopback_host(host: str) -> bool:
    """Verify whether a hostname/IP stays within loopback, RFC1918 LAN, link-local, .local mDNS, or Tailscale CGNAT."""
    h = (host or "").strip().lower().strip("[]")
    if not h:
        return False
    if h in {"localhost", "127.0.0.1", "::1", "testclient"} or h.endswith(".local") or h.endswith(".ts.net"):
        return True
    try:
        parts = [int(p) for p in h.split(".")]
        if len(parts) == 4 and all(0 <= p <= 255 for p in parts):
            a, b = parts[0], parts[1]
            if a in {10, 127}:
                return True
            if a == 192 and b == 168:
                return True
            if a == 172 and 16 <= b <= 31:
                return True
            if a == 169 and b == 254:
                return True
            if a == 100 and 64 <= b <= 127:  # Tailscale CGNAT 100.64.0.0/10
                return True
    except ValueError:
        # Non-dotted local hostname without TLD
        if "." not in h:
            return True
    return False


def _extract_host(base_url: str) -> str:
    after_scheme = base_url.split("://", 1)[-1]
    authority = after_scheme.split("/", 1)[0]
    if authority.startswith("["):
        return authority.split("]", 1)[0].lstrip("[")
    return authority.split(":", 1)[0]


def inspect_model_total_layers(model_path: str) -> int:
    """Read `num_hidden_layers` directly from a model's `config.json` without loading weights into RAM."""
    if not model_path:
        raise ValueError("No model_path specified for layer inspection.")

    p = Path(model_path).expanduser()
    cfg_file: Path | None = None
    if p.is_dir() and (p / "config.json").is_file():
        cfg_file = p / "config.json"
    elif p.is_file() and p.name == "config.json":
        cfg_file = p
    else:
        # Check discovered local models / Hugging Face hub cache by repo_id
        for dm in discover_local_models():
            if model_path in {dm.path, dm.name, dm.id}:
                cand = Path(dm.path) / "config.json"
                if cand.is_file():
                    cfg_file = cand
                    break
        if cfg_file is None:
            hf_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
            repo_dir = hf_hub / f"models--{model_path.replace('/', '--')}" / "snapshots"
            if repo_dir.is_dir():
                snaps = sorted(
                    [s for s in repo_dir.iterdir() if s.is_dir() and (s / "config.json").is_file()],
                    key=lambda s: s.stat().st_mtime,
                    reverse=True,
                )
                if snaps:
                    cfg_file = snaps[0] / "config.json"

    if cfg_file is None or not cfg_file.is_file():
        raise FileNotFoundError(f"Cannot locate config.json for model `{model_path}`.")

    cfg = json.loads(cfg_file.read_text(errors="ignore"))
    for key in ("num_hidden_layers", "n_layer", "num_layers"):
        if isinstance(cfg.get(key), int) and cfg[key] > 0:
            return int(cfg[key])
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        for key in ("num_hidden_layers", "n_layer", "num_layers"):
            if isinstance(text_cfg.get(key), int) and text_cfg[key] > 0:
                return int(text_cfg[key])
    raise ValueError(f"Could not determine num_hidden_layers from {cfg_file}.")


def inspect_model_hidden_size(model_path: str) -> int:
    """Read `hidden_size` directly from a model's `config.json` without loading weights into RAM."""
    resolved = resolve_local_model_dir(model_path)
    p = Path(resolved).expanduser()
    cfg_file = p / "config.json" if p.is_dir() else p
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Cannot locate config.json for model `{model_path}`.")
    cfg = json.loads(cfg_file.read_text(errors="ignore"))
    for key in ("hidden_size", "n_embd", "d_model"):
        if isinstance(cfg.get(key), int) and cfg[key] > 0:
            return int(cfg[key])
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        for key in ("hidden_size", "n_embd", "d_model"):
            if isinstance(text_cfg.get(key), int) and text_cfg[key] > 0:
                return int(text_cfg[key])
    raise ValueError(f"Could not determine hidden_size from {cfg_file}.")


def _inspect_model_dtype(model_path: str) -> str:
    """Read native activation dtype (`bfloat16` | `float16` | `float32`) from `config.json`."""
    try:
        resolved = resolve_local_model_dir(model_path)
        p = Path(resolved).expanduser()
        cfg_file = p / "config.json" if p.is_dir() else p
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(errors="ignore"))
            dt = str(cfg.get("torch_dtype") or cfg.get("dtype") or "").lower()
            if not dt and isinstance(cfg.get("text_config"), dict):
                dt = str(cfg["text_config"].get("torch_dtype") or cfg["text_config"].get("dtype") or "").lower()
            if "bfloat16" in dt:
                return "bfloat16"
            if "float16" in dt or "fp16" in dt:
                return "float16"
            if "float32" in dt or "fp32" in dt:
                return "float32"
    except Exception:
        pass
    return "bfloat16"


def _inspect_adapter_num_layers(adapter_path: str | None) -> int:
    if not adapter_path:
        return 0
    cfg_file = Path(adapter_path) / "adapter_config.json"
    if not cfg_file.is_file():
        return 0
    try:
        cfg = json.loads(cfg_file.read_text(errors="ignore"))
        val = cfg.get("num_layers")
        if isinstance(val, int):
            return val
    except Exception:
        pass
    return 0


def resolve_local_model_dir(model_path: str) -> str:
    """Resolve a local path or cached repo name to an on-disk snapshot directory if available."""
    clean = (model_path or "").strip()
    if not clean:
        return clean
    p = Path(clean).expanduser()
    if p.exists():
        return str(p.resolve())
    for dm in discover_local_models():
        if clean in {dm.name, dm.id, dm.path} and Path(dm.path).exists():
            return str(Path(dm.path).resolve())
    hf_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    repo_dir = hf_hub / f"models--{clean.replace('/', '--')}" / "snapshots"
    if repo_dir.is_dir():
        snaps = sorted(
            [s for s in repo_dir.iterdir() if s.is_dir() and (s / "config.json").is_file()],
            key=lambda s: s.stat().st_mtime,
            reverse=True,
        )
        if snaps:
            return str(snaps[0].resolve())
    return clean


# ---------- Binary Tensor Wire Framing ----------


def pack_tensor_frame(meta_dict: dict[str, Any], raw_bytes: bytes = b"") -> bytes:
    """Pack metadata + raw tensor buffer using `[4-byte big-endian uint32 header_len][UTF-8 JSON][raw_bytes]`."""
    header = json.dumps(meta_dict, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return struct.pack(">I", len(header)) + header + (raw_bytes or b"")


def unpack_tensor_frame(blob: bytes) -> tuple[dict[str, Any], bytes]:
    """Unpack `[4-byte uint32 header_len][UTF-8 JSON][raw_bytes]` into `(meta_dict, raw_bytes)`."""
    if len(blob) < 4:
        raise ValueError(f"Truncated tensor frame ({len(blob)} bytes < 4-byte header prefix).")
    (header_len,) = struct.unpack(">I", blob[:4])
    end_header = 4 + header_len
    if len(blob) < end_header:
        raise ValueError(
            f"Truncated tensor frame header (declared {header_len} bytes, got {len(blob) - 4} bytes)."
        )
    meta = json.loads(blob[4:end_header].decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("Tensor frame metadata header must decode to a JSON object.")
    return meta, blob[end_header:]


def pack_mx_array(arr: Any, extra_meta: dict[str, Any] | None = None) -> bytes:
    """Serialize an `mlx.core.array` losslessly into a framed binary payload (preserving exact `bfloat16` bits via `uint16`)."""
    import mlx.core as mx  # type: ignore

    c = mx.contiguous(arr)
    mx.eval(c)
    dt = c.dtype
    shape = [int(d) for d in c.shape]

    if dt == mx.bfloat16:
        # Exact bit-preserving uint16 view for bfloat16 (NumPy lacks native bfloat16)
        u16 = c.view(mx.uint16)
        mx.eval(u16)
        raw = np.asarray(u16).astype("<u2", copy=False).tobytes()
        dtype_str = "bfloat16"
        wire_dtype = "uint16"
    elif dt == mx.float16:
        raw = np.asarray(c).astype("<f2", copy=False).tobytes()
        dtype_str = "float16"
        wire_dtype = "float16"
    elif dt == mx.float32:
        raw = np.asarray(c).astype("<f4", copy=False).tobytes()
        dtype_str = "float32"
        wire_dtype = "float32"
    elif dt in (mx.int32, mx.int64, mx.uint32, mx.int16):
        c_i32 = c if dt == mx.int32 else c.astype(mx.int32)
        mx.eval(c_i32)
        raw = np.asarray(c_i32).astype("<i4", copy=False).tobytes()
        dtype_str = "int32"
        wire_dtype = "int32"
    else:
        c_f32 = c.astype(mx.float32)
        mx.eval(c_f32)
        raw = np.asarray(c_f32).astype("<f4", copy=False).tobytes()
        dtype_str = "float32"
        wire_dtype = "float32"

    meta: dict[str, Any] = {
        "shape": shape,
        "dtype": dtype_str,
        "wire_dtype": wire_dtype,
    }
    if extra_meta:
        meta.update(extra_meta)
    return pack_tensor_frame(meta, raw)


def unpack_mx_array(meta: dict[str, Any], raw_bytes: bytes) -> Any:
    """Reconstruct an exact `mlx.core.array` from `(meta, raw_bytes)` (restoring exact `bfloat16` bits via `uint16` view)."""
    import mlx.core as mx  # type: ignore

    shape = tuple(int(d) for d in (meta.get("shape") or ()))
    dtype_str = str(meta.get("dtype") or "bfloat16").lower()

    if dtype_str == "bfloat16":
        arr_np = np.frombuffer(raw_bytes, dtype="<u2").reshape(shape)
        return mx.array(arr_np, dtype=mx.uint16).view(mx.bfloat16)
    if dtype_str == "float16":
        arr_np = np.frombuffer(raw_bytes, dtype="<f2").reshape(shape)
        return mx.array(arr_np, dtype=mx.float16)
    if dtype_str == "float32":
        arr_np = np.frombuffer(raw_bytes, dtype="<f4").reshape(shape)
        return mx.array(arr_np, dtype=mx.float32)
    if dtype_str == "int32":
        arr_np = np.frombuffer(raw_bytes, dtype="<i4").reshape(shape)
        return mx.array(arr_np, dtype=mx.int32)
    raise ValueError(f"Unsupported tensor wire dtype `{dtype_str}`.")


# ---------- ClusterNode & Layer Sharding Planner ----------


@dataclass
class ClusterNode:
    node_id: str
    hostname: str
    base_url: str
    accelerator: str
    total_ram_gb: float
    available_ram_gb: float
    effective_memory_gb: float
    is_local: bool = False
    status: str = "online"  # "online" | "loaded" | "offline" | "error" | "quarantined"
    latency_ms: float = 0.0
    layer_start: int = 0
    layer_end: int = 0
    loaded_model: str = ""
    last_heartbeat: float = field(default_factory=_now)
    name: str = ""
    total_layers: int = 0
    share_pct: float = 0.0
    active_memory_gb: float = 0.0
    token: str = ""
    role: str = "linear"  # "linear" | "sandwich_local" | "middle"
    head_layers: int = 0
    tail_layers: int = 0
    tail_layer_start: int = 0
    tail_layer_end: int = 0
    local_layer_indices: list[int] = field(default_factory=list)

    @property
    def layer_count(self) -> int:
        if self.role == "sandwich_local":
            return max(0, int(self.head_layers) + int(self.tail_layers))
        return max(0, int(self.layer_end) - int(self.layer_start))

    def to_dict(self, redact_token: bool = True) -> dict[str, Any]:
        d = asdict(self)
        d["name"] = self.name or self.hostname or self.node_id
        d["layer_count"] = self.layer_count
        if not d.get("local_layer_indices") and self.layer_end > self.layer_start:
            d["local_layer_indices"] = list(range(int(self.layer_start), int(self.layer_end)))
        if redact_token:
            d.pop("token", None)
        return d


def plan_layer_shards(nodes: list[ClusterNode], total_layers: int) -> list[ClusterNode]:
    """Proportionally allocate contiguous `[layer_start, layer_end)` slices across healthy nodes by `effective_memory_gb`.

    Guarantees:
    - Local node (when present & healthy) takes slice 0 (`layer_start == 0`) so tokenization & input embeddings run zero-hop.
    - Every active node allocated into the pipeline receives at least 1 transformer layer.
    - Contiguous coverage `[0, total_layers)` with zero gaps or overlaps.
    """
    if total_layers <= 0:
        raise ValueError(f"total_layers must be >= 1, got {total_layers}.")
    if not nodes:
        return []

    healthy: list[ClusterNode] = []
    inactive: list[ClusterNode] = []
    for n in nodes:
        st = (n.status or "").lower()
        if st in _HEALTHY_STATUSES or (n.is_local and st not in {"offline", "error", "quarantined"}):
            healthy.append(n)
        else:
            inactive.append(n)

    # Keep local node first so embed_tokens runs locally; preserve stable order otherwise
    healthy.sort(key=lambda n: (0 if n.is_local else 1))

    if not healthy:
        for n in inactive:
            n.layer_start = 0
            n.layer_end = 0
            n.total_layers = total_layers
            n.share_pct = 0.0
        return list(inactive)

    # If more devices than layers, keep local + highest-memory nodes up to total_layers
    if len(healthy) > total_layers:
        keep = [healthy[0]] + sorted(
            healthy[1:], key=lambda n: float(n.effective_memory_gb or 0.0), reverse=True
        )[: total_layers - 1]
        keep_ids = {id(n) for n in keep}
        overflow = [n for n in healthy if id(n) not in keep_ids]
        healthy = [n for n in healthy if id(n) in keep_ids]
        inactive = overflow + inactive

    k = len(healthy)
    weights = [max(0.25, float(n.effective_memory_gb or n.total_ram_gb or 1.0)) for n in healthy]
    weight_sum = sum(weights)

    # Reserve at least 1 layer per active node, then distribute remaining proportionally (Largest Remainder Method)
    remaining = total_layers - k
    counts = [1] * k
    if remaining > 0:
        exact_extras = [(remaining * w) / weight_sum for w in weights]
        floors = [int(x) for x in exact_extras]
        for i in range(k):
            counts[i] += floors[i]
        leftover = remaining - sum(floors)
        if leftover > 0:
            ranked_idx = sorted(
                range(k),
                key=lambda i: (exact_extras[i] - floors[i], weights[i], -i),
                reverse=True,
            )
            for idx in ranked_idx[:leftover]:
                counts[idx] += 1

    cursor = 0
    planned: list[ClusterNode] = []
    for node, count in zip(healthy, counts):
        node.role = "linear"
        node.head_layers = 0
        node.tail_layers = 0
        node.tail_layer_start = 0
        node.tail_layer_end = 0
        node.layer_start = cursor
        node.layer_end = cursor + count
        node.local_layer_indices = list(range(node.layer_start, node.layer_end))
        node.total_layers = total_layers
        node.share_pct = round((100.0 * count) / total_layers, 1)
        cursor += count
        planned.append(node)

    for node in inactive:
        node.role = "linear"
        node.head_layers = 0
        node.tail_layers = 0
        node.tail_layer_start = 0
        node.tail_layer_end = 0
        node.layer_start = 0
        node.layer_end = 0
        node.local_layer_indices = []
        node.total_layers = total_layers
        node.share_pct = 0.0
        planned.append(node)

    return planned


def plan_sandwich_shards(
    nodes: list[ClusterNode],
    total_layers: int,
    head_layers: int = 2,
    tail_layers: int = 2,
) -> list[ClusterNode]:
    """Allocate Zero-Trust Sandwich Topology:

    - Pins `embed_tokens` + `L[0..head_layers)` + `L[total_layers-tail_layers..total_layers)` + `norm` + `lm_head`
      + Personal LoRA strictly on the local trusted host (`role="sandwich_local"`).
    - Distributes ONLY the opaque middle trunk `L[head_layers..total_layers-tail_layers)` proportionally across
      all healthy non-quarantined remote burst peers (`role="middle"`) by `effective_memory_gb`.
    - Zero plaintext, zero token IDs, zero logits, and zero Personal LoRA weights ever leave the local host.
    """
    if total_layers <= 0:
        raise ValueError(f"total_layers must be >= 1, got {total_layers}.")
    if not nodes:
        return []

    healthy: list[ClusterNode] = []
    inactive: list[ClusterNode] = []
    for n in nodes:
        st = (n.status or "").lower()
        if st in _HEALTHY_STATUSES or (n.is_local and st not in {"offline", "error", "quarantined"}):
            healthy.append(n)
        else:
            inactive.append(n)

    local_node = next((n for n in healthy if n.is_local), None)
    remote_healthy = [n for n in healthy if n is not local_node]

    if local_node is None and len(remote_healthy) >= 2:
        local_node = remote_healthy[0]
        remote_healthy = remote_healthy[1:]

    if local_node is None or not remote_healthy or total_layers < 3:
        return plan_layer_shards(nodes, total_layers)

    h = max(1, int(head_layers))
    t = max(1, int(tail_layers))
    while (h + t) >= total_layers:
        if h >= t and h > 1:
            h -= 1
        elif t > 1:
            t -= 1
        else:
            break

    middle_start = h
    middle_end = total_layers - t
    middle_total = middle_end - middle_start
    if middle_total <= 0:
        return plan_layer_shards(nodes, total_layers)

    # Pin head + tail layers strictly on local node
    local_node.role = "sandwich_local"
    local_node.head_layers = h
    local_node.tail_layers = t
    local_node.layer_start = 0
    local_node.layer_end = h
    local_node.tail_layer_start = middle_end
    local_node.tail_layer_end = total_layers
    local_node.local_layer_indices = list(range(0, h)) + list(range(middle_end, total_layers))
    local_node.total_layers = total_layers
    local_node.share_pct = round((100.0 * (h + t)) / total_layers, 1)

    # Cap remote middle peers to middle_total if there are more peers than middle layers
    if len(remote_healthy) > middle_total:
        keep = sorted(
            remote_healthy,
            key=lambda n: float(n.effective_memory_gb or n.total_ram_gb or 0.0),
            reverse=True,
        )[:middle_total]
        keep_ids = {id(n) for n in keep}
        overflow = [n for n in remote_healthy if id(n) not in keep_ids]
        remote_healthy = [n for n in remote_healthy if id(n) in keep_ids]
        inactive = overflow + inactive

    k = len(remote_healthy)
    weights = [max(0.25, float(n.effective_memory_gb or n.total_ram_gb or 1.0)) for n in remote_healthy]
    weight_sum = sum(weights)

    remaining = middle_total - k
    counts = [1] * k
    if remaining > 0:
        exact_extras = [(remaining * w) / weight_sum for w in weights]
        floors = [int(x) for x in exact_extras]
        for i in range(k):
            counts[i] += floors[i]
        leftover = remaining - sum(floors)
        if leftover > 0:
            ranked_idx = sorted(
                range(k),
                key=lambda i: (exact_extras[i] - floors[i], weights[i], -i),
                reverse=True,
            )
            for idx in ranked_idx[:leftover]:
                counts[idx] += 1

    cursor = middle_start
    planned: list[ClusterNode] = [local_node]
    for peer, count in zip(remote_healthy, counts):
        peer.role = "middle"
        peer.head_layers = 0
        peer.tail_layers = 0
        peer.tail_layer_start = 0
        peer.tail_layer_end = 0
        peer.layer_start = cursor
        peer.layer_end = cursor + count
        peer.local_layer_indices = list(range(peer.layer_start, peer.layer_end))
        peer.total_layers = total_layers
        peer.share_pct = round((100.0 * count) / total_layers, 1)
        cursor += count
        planned.append(peer)

    for node in inactive:
        node.role = "linear"
        node.head_layers = 0
        node.tail_layers = 0
        node.tail_layer_start = 0
        node.tail_layer_end = 0
        node.layer_start = 0
        node.layer_end = 0
        node.local_layer_indices = []
        node.total_layers = total_layers
        node.share_pct = 0.0
        planned.append(node)

    return planned


# ---------- MLXShardWorker (True Partial-Memory Lazy Layer Slice) ----------


@dataclass
class _ShardSessionState:
    cache: list[Any]
    seen_tokens: list[int] = field(default_factory=list)
    last_used: float = field(default_factory=time.monotonic)


class MLXShardWorker:
    """Holds a partial slice of an MLX causal LM in unified memory.

    Supports three roles:
    - `linear`: contiguous `[layer_start, layer_end)` slice for trusted LAN pipeline parallelism.
    - `middle`: strictly interior `[layer_start, layer_end)` slice (`embed_tokens`, `norm`, `lm_head` pruned)
      accepting ONLY binary hidden states (`stage="hidden"`), zero plaintext/token IDs, zero LoRA.
    - `sandwich_local`: keeps `embed_tokens` + first `head_layers` + final `tail_layers` + `norm` + `lm_head`
      + Personal LoRA strictly in local unified memory while pruning the entire middle trunk before `mx.eval`.
    """

    def __init__(
        self,
        node_id: str | None = None,
        *,
        session_ttl_seconds: float = 900.0,
        on_step_served: Callable[[str, int, int], None] | None = None,
    ) -> None:
        hw = profile_hardware()
        self.node_id = node_id or f"node-{hashlib.sha1(hw.hostname.encode('utf-8')).hexdigest()[:10]}"
        self.session_ttl_seconds = max(30.0, float(session_ttl_seconds))
        self.on_step_served = on_step_served
        self._lock = threading.RLock()

        self.role: str = "linear"
        self._strict_middle: bool = False
        self.model_path: str = ""
        self.adapter_path: str | None = None
        self.layer_start: int = 0
        self.layer_end: int = 0
        self.total_layers: int = 0
        self.head_layers: int = 0
        self.tail_layers: int = 0
        self._head_blocks: list[Any] = []
        self._tail_blocks: list[Any] = []
        self._local_layer_indices: list[int] = []
        self._middle_pruned_count: int = 0
        self._adapter_num_layers: int = 0
        self._personal_lora_local_only: bool = False
        self._max_kv_size: int | None = None

        self._root_model: Any = None
        self._outer: Any = None
        self._inner: Any = None
        self._tokenizer: Any = None
        self._tie_word_embeddings: bool = False
        self._is_gemma: bool = False
        self._eos_token_ids: set[int] = set()
        self._active_memory_gb: float = 0.0
        self._sessions: dict[str, _ShardSessionState] = {}

    @property
    def is_loaded(self) -> bool:
        if self._inner is None:
            return False
        if self.role == "sandwich_local":
            return (len(self._head_blocks) + len(self._tail_blocks)) > 0
        return self.layer_end > self.layer_start

    @property
    def layers(self) -> list[Any]:
        """Return ONLY the materialized transformer layer blocks on this shard."""
        if self._inner is None:
            return []
        return list(self._inner.layers)

    @property
    def local_layer_indices(self) -> list[int]:
        """Return exact global layer indices materialized locally (e.g. `[0, 1, 22, 23]` in Sandwich mode)."""
        return list(self._local_layer_indices)

    @property
    def middle_pruned_count(self) -> int:
        """Return count of middle transformer blocks pruned/offloaded from local memory."""
        return int(self._middle_pruned_count)

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    def _clear_locked(self) -> None:
        self._sessions.clear()
        self._root_model = None
        self._outer = None
        self._inner = None
        self._tokenizer = None
        self.role = "linear"
        self._strict_middle = False
        self.model_path = ""
        self.adapter_path = None
        self.layer_start = 0
        self.layer_end = 0
        self.total_layers = 0
        self.head_layers = 0
        self.tail_layers = 0
        self._head_blocks = []
        self._tail_blocks = []
        self._local_layer_indices = []
        self._middle_pruned_count = 0
        self._adapter_num_layers = 0
        self._personal_lora_local_only = False
        self._active_memory_gb = 0.0
        gc.collect()
        try:
            import mlx.core as mx  # type: ignore

            mx.clear_cache()
        except Exception:
            pass

    def unload(self) -> None:
        with self._lock:
            self._clear_locked()

    def _evict_expired_sessions_locked(self) -> int:
        now_m = time.monotonic()
        stale = [
            sid
            for sid, st in self._sessions.items()
            if (now_m - st.last_used) > self.session_ttl_seconds
        ]
        for sid in stale:
            self._sessions.pop(sid, None)
        return len(stale)

    def reset_session(self, session_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            if session_id:
                existed = self._sessions.pop(session_id, None) is not None
                cleared = 1 if existed else 0
            else:
                cleared = len(self._sessions)
                self._sessions.clear()
            if cleared:
                gc.collect()
                try:
                    import mlx.core as mx  # type: ignore

                    mx.clear_cache()
                except Exception:
                    pass
            return {
                "ok": True,
                "cleared_sessions": cleared,
                "active_sessions": len(self._sessions),
            }

    def health(self) -> dict[str, Any]:
        hw = profile_hardware()
        with self._lock:
            self._evict_expired_sessions_locked()
            loaded = self.is_loaded
            active_mem = self._active_memory_gb
            try:
                import mlx.core as mx  # type: ignore

                live_mem = round(float(mx.get_active_memory()) / (1024**3), 4)
                if loaded and live_mem > 0:
                    active_mem = live_mem
            except Exception:
                pass
            return {
                "ok": True,
                "node_id": self.node_id,
                "hostname": hw.hostname,
                "accelerator": hw.accelerator,
                "accelerator_name": hw.accelerator_name,
                "total_ram_gb": hw.total_ram_gb,
                "available_ram_gb": hw.available_ram_gb,
                "effective_memory_gb": hw.effective_ai_memory_gb,
                "status": "loaded" if loaded else "online",
                "role": self.role,
                "loaded_model": self.model_path,
                "adapter_path": self.adapter_path or "",
                "personal_lora_local_only": self._personal_lora_local_only,
                "layer_start": self.layer_start,
                "layer_end": self.layer_end,
                "head_layers": self.head_layers,
                "tail_layers": self.tail_layers,
                "local_layer_indices": self.local_layer_indices,
                "middle_pruned_count": self.middle_pruned_count,
                "total_layers": self.total_layers,
                "loaded_layers_count": len(self.layers),
                "active_sessions": len(self._sessions),
                "active_memory_gb": active_mem,
                "timestamp": _now(),
            }

    def load_shard(
        self,
        model_path: str,
        layer_start: int,
        layer_end: int,
        *,
        adapter_path: str | None = None,
        max_kv_size: int | None = None,
        role: str | None = None,
    ) -> dict[str, Any]:
        """Lazily load model graph, slice `inner.layers[layer_start:layer_end]`, prune unused head/embeddings, and eval ONLY this shard."""
        import mlx.core as mx  # type: ignore
        import mlx_lm  # type: ignore

        resolved_model = resolve_local_model_dir(model_path)
        req_role = str(role).strip().lower() if role is not None else None
        if req_role is not None and req_role not in {"linear", "middle"}:
            raise ValueError(f"Unsupported load_shard role `{req_role}` (expected 'linear' or 'middle').")
        strict_middle = req_role == "middle"

        valid_adapter: str | None = None
        if adapter_path and not strict_middle:
            ap = Path(adapter_path).expanduser()
            if ap.is_dir() and any(ap.glob("*.safetensors")):
                valid_adapter = str(ap.resolve())

        with self._lock:
            ls_req = int(layer_start)
            le_req = int(layer_end)
            if (
                self.is_loaded
                and self.role != "sandwich_local"
                and self.model_path == resolved_model
                and self.adapter_path == valid_adapter
                and self.layer_start == ls_req
                and self.layer_end == le_req
                and (req_role is None or self.role == req_role)
                and self._strict_middle == strict_middle
            ):
                self._max_kv_size = max_kv_size
                return self.health()

            self._clear_locked()
            t0 = time.perf_counter()

            # lazy=True builds parameter graph handles with 0 MB base weights materialized in Metal RAM
            root_model, tokenizer = mlx_lm.load(
                resolved_model,
                adapter_path=valid_adapter,
                lazy=True,
            )
            outer = getattr(root_model, "language_model", root_model)
            inner = getattr(outer, "model", None)
            if inner is None or not hasattr(inner, "layers"):
                raise ValueError(
                    f"Model architecture `{type(root_model).__name__}` does not expose `.model.layers` for sharding."
                )

            total_layers = len(inner.layers)
            ls = ls_req
            le = le_req
            if not (0 <= ls < le <= total_layers):
                raise ValueError(
                    f"Invalid layer slice [{ls}, {le}) for model with {total_layers} layers."
                )

            if strict_middle and not (ls > 0 and le < total_layers):
                raise ValueError(
                    f"Middle shard requires strictly interior slice (0 < layer_start < layer_end < {total_layers}), got [{ls}, {le})."
                )

            eff_role = req_role if req_role is not None else ("middle" if (ls > 0 and le < total_layers) else "linear")

            args = getattr(outer, "args", getattr(inner, "args", None))
            tie_embeddings = bool(
                getattr(args, "tie_word_embeddings", False)
                or not hasattr(outer, "lm_head")
                or getattr(outer, "lm_head", None) is None
            )
            model_type = str(
                getattr(outer, "model_type", getattr(root_model, "model_type", ""))
            ).lower()

            # Slice ONLY this shard's contiguous transformer blocks
            inner.layers = list(inner.layers[ls:le])
            if hasattr(inner, "start_idx"):
                inner.start_idx = 0
                inner.end_idx = None

            # Prune embed_tokens if not first shard (unless final shard needs tied embed_tokens.as_linear!)
            need_embed_for_output = (le == total_layers) and tie_embeddings
            if ls > 0 and not need_embed_for_output:
                if hasattr(inner, "embed_tokens"):
                    inner.embed_tokens = None

            # Prune final RMSNorm and lm_head on non-final shards
            if le < total_layers:
                if hasattr(inner, "norm"):
                    inner.norm = None
                if hasattr(outer, "lm_head"):
                    outer.lm_head = None

            # Materialize ONLY the remaining sliced parameters into unified memory
            mx.eval(root_model.parameters())
            del args
            gc.collect()
            mx.clear_cache()

            self._root_model = root_model
            self._outer = outer
            self._inner = inner
            self._tokenizer = tokenizer
            self.role = eff_role
            self._strict_middle = strict_middle
            self.model_path = resolved_model
            self.adapter_path = valid_adapter
            self.layer_start = ls
            self.layer_end = le
            self.total_layers = total_layers
            self.head_layers = 0
            self.tail_layers = 0
            self._head_blocks = []
            self._tail_blocks = []
            self._local_layer_indices = list(range(ls, le))
            self._middle_pruned_count = 0
            self._adapter_num_layers = _inspect_adapter_num_layers(valid_adapter)
            self._personal_lora_local_only = False
            self._max_kv_size = max_kv_size
            self._tie_word_embeddings = tie_embeddings
            self._is_gemma = "gemma" in model_type
            raw_eos = getattr(tokenizer, "eos_token_ids", None)
            if raw_eos:
                self._eos_token_ids = {int(t) for t in raw_eos}
            elif getattr(tokenizer, "eos_token_id", None) is not None:
                self._eos_token_ids = {int(tokenizer.eos_token_id)}
            else:
                self._eos_token_ids = set()

            self._active_memory_gb = round(float(mx.get_active_memory()) / (1024**3), 4)
            load_seconds = round(time.perf_counter() - t0, 3)

            info = self.health()
            info["load_seconds"] = load_seconds
            return info

    def load_sandwich_local(
        self,
        model_path: str,
        head_layers: int = 2,
        tail_layers: int = 2,
        adapter_path: str | None = None,
        max_kv_size: int | None = None,
        *,
        expand_tail_for_adapter: bool = False,
    ) -> dict[str, Any]:
        """Lazily load model + optional Personal LoRA, keep ONLY `embed_tokens + head_blocks + tail_blocks + norm + lm_head`,
        and prune the entire middle trunk BEFORE `mx.eval` so middle weights NEVER materialize in local unified RAM.
        """
        import mlx.core as mx  # type: ignore
        import mlx_lm  # type: ignore

        resolved_model = resolve_local_model_dir(model_path)
        valid_adapter: str | None = None
        if adapter_path:
            ap = Path(adapter_path).expanduser()
            if ap.is_dir() and any(ap.glob("*.safetensors")):
                valid_adapter = str(ap.resolve())

        adapter_num_layers = _inspect_adapter_num_layers(valid_adapter)

        with self._lock:
            total_layers_preview = inspect_model_total_layers(resolved_model)
            h = max(1, int(head_layers))
            t = max(1, int(tail_layers))
            if expand_tail_for_adapter and adapter_num_layers > t and (h + adapter_num_layers) < total_layers_preview:
                t = int(adapter_num_layers)
            if (h + t) >= total_layers_preview:
                raise ValueError(
                    f"Invalid sandwich head_layers={h}, tail_layers={t} for model with {total_layers_preview} layers "
                    f"(must leave >= 1 middle layer to offload)."
                )

            if (
                self.is_loaded
                and self.role == "sandwich_local"
                and self.model_path == resolved_model
                and self.adapter_path == valid_adapter
                and self.head_layers == h
                and self.tail_layers == t
            ):
                self._max_kv_size = max_kv_size
                return self.health()

            self._clear_locked()
            t0 = time.perf_counter()

            # Attach Personal LoRA lazily BEFORE pruning the middle trunk so adapters on head/tail survive cleanly
            # while dropped middle blocks never materialize into unified memory!
            root_model, tokenizer = mlx_lm.load(
                resolved_model,
                adapter_path=valid_adapter,
                lazy=True,
            )
            outer = getattr(root_model, "language_model", root_model)
            inner = getattr(outer, "model", None)
            if inner is None or not hasattr(inner, "layers"):
                raise ValueError(
                    f"Model architecture `{type(root_model).__name__}` does not expose `.model.layers` for sandwich sharding."
                )

            total_layers = len(inner.layers)
            if (h + t) >= total_layers:
                raise ValueError(
                    f"Invalid sandwich head_layers={h}, tail_layers={t} for model with {total_layers} layers."
                )

            args = getattr(outer, "args", getattr(inner, "args", None))
            tie_embeddings = bool(
                getattr(args, "tie_word_embeddings", False)
                or not hasattr(outer, "lm_head")
                or getattr(outer, "lm_head", None) is None
            )
            model_type = str(
                getattr(outer, "model_type", getattr(root_model, "model_type", ""))
            ).lower()

            tail_start = total_layers - t
            head_blocks = list(inner.layers[:h])
            tail_blocks = list(inner.layers[tail_start:])
            middle_pruned = tail_start - h

            # Detach middle layers BEFORE mx.eval so middle weights NEVER materialize in local RAM!
            inner.layers = head_blocks + tail_blocks
            if hasattr(inner, "start_idx"):
                inner.start_idx = 0
                inner.end_idx = None

            mx.eval(root_model.parameters())
            del args
            gc.collect()
            mx.clear_cache()

            self._root_model = root_model
            self._outer = outer
            self._inner = inner
            self._tokenizer = tokenizer
            self.role = "sandwich_local"
            self._strict_middle = False
            self.model_path = resolved_model
            self.adapter_path = valid_adapter
            self.layer_start = 0
            self.layer_end = h
            self.total_layers = total_layers
            self.head_layers = h
            self.tail_layers = t
            self._head_blocks = head_blocks
            self._tail_blocks = tail_blocks
            self._local_layer_indices = list(range(0, h)) + list(range(tail_start, total_layers))
            self._middle_pruned_count = middle_pruned
            self._adapter_num_layers = adapter_num_layers
            self._personal_lora_local_only = bool(valid_adapter)
            self._max_kv_size = max_kv_size
            self._tie_word_embeddings = tie_embeddings
            self._is_gemma = "gemma" in model_type
            raw_eos = getattr(tokenizer, "eos_token_ids", None)
            if raw_eos:
                self._eos_token_ids = {int(t_id) for t_id in raw_eos}
            elif getattr(tokenizer, "eos_token_id", None) is not None:
                self._eos_token_ids = {int(tokenizer.eos_token_id)}
            else:
                self._eos_token_ids = set()

            self._active_memory_gb = round(float(mx.get_active_memory()) / (1024**3), 4)
            load_seconds = round(time.perf_counter() - t0, 3)

            info = self.health()
            info["load_seconds"] = load_seconds
            return info

    def _run_blocks_locked(self, blocks: list[Any], caches: list[Any], h: Any) -> Any:
        """Execute a sequence of transformer blocks with architecture-accurate causal / sliding / linear masks."""
        from mlx_lm.models.base import create_attention_mask  # type: ignore

        fa_mask_computed = False
        fa_mask: Any = None
        swa_mask_computed = False
        swa_mask: Any = None
        sliding_window = getattr(self._inner, "sliding_window", None)

        for layer, c in zip(blocks, caches):
            if getattr(layer, "is_linear", False):
                h = layer(h, mask=None, cache=c)
            elif getattr(layer, "use_sliding", False):
                if not swa_mask_computed:
                    swa_mask = create_attention_mask(
                        h,
                        c,
                        window_size=sliding_window,
                        return_array=self._is_gemma,
                    )
                    swa_mask_computed = True
                h = layer(h, swa_mask, c)
            else:
                if not fa_mask_computed:
                    fa_mask = create_attention_mask(
                        h,
                        c,
                        return_array=self._is_gemma,
                    )
                    fa_mask_computed = True
                h = layer(h, fa_mask, c)
        return h

    def forward_head(
        self,
        session_id: str,
        input_ids_mx: Any,
        *,
        reset_cache: bool = False,
    ) -> Any:
        """Sandwich local head pass: `embed_tokens` + `head_blocks` with local head `KVCache` -> binary `H`."""
        import mlx.core as mx  # type: ignore

        sid = str(session_id or "default")
        with self._lock:
            if not self.is_loaded or self.role != "sandwich_local":
                raise RuntimeError(
                    f"Shard worker `{self.node_id}` is not loaded in `sandwich_local` mode."
                )
            if reset_cache:
                self._sessions.pop(sid, None)
            session = self._get_or_create_session_locked(sid)

            input_ids = input_ids_mx if hasattr(input_ids_mx, "dtype") and hasattr(input_ids_mx, "ndim") else mx.array(input_ids_mx, dtype=mx.int32)
            if input_ids.ndim == 1:
                input_ids = input_ids[None, :]
            if input_ids.dtype != mx.int32:
                input_ids = input_ids.astype(mx.int32)

            flat_ids = [int(x) for x in np.asarray(input_ids).reshape(-1).tolist()]
            session.seen_tokens.extend(flat_ids)

            h = self._inner.embed_tokens(input_ids)
            if self._is_gemma:
                hidden_size = getattr(getattr(self._inner, "args", None), "hidden_size", h.shape[-1])
                h = h * (float(hidden_size) ** 0.5)

            head_caches = session.cache[: self.head_layers]
            h = self._run_blocks_locked(self._head_blocks, head_caches, h)
            head_cache_states = [c.state for c in head_caches if hasattr(c, "state")]
            mx.eval(h, head_cache_states)
            return h

    def forward_tail(
        self,
        session_id: str,
        h_mid_mx: Any,
        *,
        temperature: float = 0.0,
        top_p: float = 0.92,
        min_p: float = 0.05,
        repetition_penalty: float | None = None,
        generated_tokens: list[int] | None = None,
        prefill_only: bool = False,
    ) -> dict[str, Any]:
        """Sandwich local tail pass: `tail_blocks` (+ Personal LoRA) + `norm` + `lm_head` + sampler -> `{next_token_id, eos, peak_mem_gb}`."""
        import mlx.core as mx  # type: ignore
        from mlx_lm.sample_utils import make_logits_processors, make_sampler  # type: ignore

        sid = str(session_id or "default")
        with self._lock:
            if not self.is_loaded or self.role != "sandwich_local":
                raise RuntimeError(
                    f"Shard worker `{self.node_id}` is not loaded in `sandwich_local` mode."
                )
            session = self._get_or_create_session_locked(sid)
            tail_caches = session.cache[self.head_layers :]

            h = self._run_blocks_locked(self._tail_blocks, tail_caches, h_mid_mx)
            tail_cache_states = [c.state for c in tail_caches if hasattr(c, "state")]

            if prefill_only:
                mx.eval(h, tail_cache_states)
                return {
                    "prefill_only": True,
                    "prefilled_tokens": int(h.shape[1]),
                    "next_token_id": None,
                    "eos": False,
                    "peak_mem_gb": round(float(mx.get_peak_memory()) / 1e9, 4),
                }

            h_last = self._inner.norm(h[:, -1:, :])
            if self._tie_word_embeddings:
                logits = self._inner.embed_tokens.as_linear(h_last)
            else:
                logits = self._outer.lm_head(h_last)

            softcap = getattr(self._outer, "final_logit_softcapping", None)
            if softcap:
                logits = mx.tanh(logits / softcap) * softcap

            logits_2d = logits[:, -1, :]
            temp = float(temperature or 0.0)
            eff_top_p = float(top_p or 0.0)
            eff_min_p = float(min_p or 0.0)

            rep_tokens = generated_tokens if generated_tokens else session.seen_tokens
            if temp > 0.0 and repetition_penalty and float(repetition_penalty) != 1.0 and rep_tokens:
                processors = make_logits_processors(repetition_penalty=float(repetition_penalty))
                seen_arr = mx.array(rep_tokens, dtype=mx.int32)
                for proc in processors:
                    logits_2d = proc(seen_arr, logits_2d)

            if temp <= 0.0:
                next_tok_arr = mx.argmax(logits_2d, axis=-1)
            else:
                logprobs = logits_2d - mx.logsumexp(logits_2d, axis=-1, keepdims=True)
                sampler = make_sampler(temp=temp, top_p=eff_top_p, min_p=eff_min_p)
                next_tok_arr = sampler(logprobs)

            mx.eval(next_tok_arr, tail_cache_states)
            next_token_id = int(next_tok_arr.item())
            eos = bool(next_token_id in self._eos_token_ids)
            peak_mem_gb = round(float(mx.get_peak_memory()) / 1e9, 4)
            return {
                "next_token_id": next_token_id,
                "eos": eos,
                "peak_mem_gb": peak_mem_gb,
            }

    def _forward_hidden_direct(
        self,
        session_id: str,
        h_in: Any,
        *,
        reset_cache: bool = False,
    ) -> Any:
        """Direct in-process hidden-state forward pass through `[layer_start, layer_end)` (used by activation spot-check verifier)."""
        import mlx.core as mx  # type: ignore

        sid = str(session_id or "verify")
        with self._lock:
            if not self.is_loaded or self.role == "sandwich_local":
                raise RuntimeError(f"Verifier shard `{self.node_id}` requires a contiguous loaded layer slice.")
            if reset_cache:
                self._sessions.pop(sid, None)
            session = self._get_or_create_session_locked(sid)
            h = self._run_blocks_locked(self._inner.layers, session.cache, h_in)
            cache_states = [c.state for c in session.cache if hasattr(c, "state")]
            mx.eval(h, cache_states)
            return h

    def _get_or_create_session_locked(self, session_id: str) -> _ShardSessionState:
        from mlx_lm.models.cache import make_prompt_cache  # type: ignore

        self._evict_expired_sessions_locked()
        st = self._sessions.get(session_id)
        if st is None:
            cache = make_prompt_cache(self._outer, max_kv_size=self._max_kv_size)
            if len(cache) != len(self._inner.layers):
                from mlx_lm.models.cache import KVCache, RotatingKVCache  # type: ignore

                n_layers = len(self._inner.layers)
                if self._max_kv_size is not None:
                    cache = [RotatingKVCache(max_size=self._max_kv_size, keep=4) for _ in range(n_layers)]
                else:
                    cache = [KVCache() for _ in range(n_layers)]
            st = _ShardSessionState(cache=cache)
            self._sessions[session_id] = st
        st.last_used = time.monotonic()
        return st

    def forward_step(self, session_id: str, payload: bytes) -> bytes:
        """Execute one pipeline micro-step (prefill or single-token decode) across this shard's layer slice."""
        import mlx.core as mx  # type: ignore
        from mlx_lm.sample_utils import make_logits_processors, make_sampler  # type: ignore

        meta, raw_bytes = unpack_tensor_frame(payload)
        sid = str(session_id or meta.get("session_id") or "default")

        with self._lock:
            if not self.is_loaded:
                raise RuntimeError(f"Shard worker `{self.node_id}` has no loaded model slice.")
            if self.role == "sandwich_local":
                raise ValueError("Sandwich local worker must be invoked via forward_head() / forward_tail().")

            if meta.get("reset_cache"):
                self._sessions.pop(sid, None)

            session = self._get_or_create_session_locked(sid)
            is_middle = self.role == "middle"
            is_hidden_stage = is_middle or str(meta.get("stage") or "").lower() == "hidden"

            # 1. Input stage: Shard 0 embeds token IDs; middle & downstream shards unpack binary hidden state [1, L, D]
            flat_ids: list[int] = []
            if is_middle:
                dtype_in = str(meta.get("dtype") or "").lower()
                kind_in = str(meta.get("kind") or "").lower()
                stage_in = str(meta.get("stage") or "hidden").lower()
                if kind_in in {"input_ids", "tokens", "prompt", "text"} or stage_in != "hidden" or dtype_in == "int32":
                    raise ValueError(
                        "Middle shard accepts binary hidden states (`stage='hidden'`) only; token IDs and plaintext are forbidden."
                    )
                if self._strict_middle and ("new_tokens" in meta or "prompt" in meta or "text" in meta):
                    raise ValueError(
                        "Zero-trust middle shard forbids token IDs or plaintext fields in wire metadata."
                    )
                h = unpack_mx_array(meta, raw_bytes)
                if not self._strict_middle:
                    incoming_tokens = meta.get("new_tokens")
                    if isinstance(incoming_tokens, list):
                        session.seen_tokens.extend(int(t) for t in incoming_tokens)
            elif self.layer_start == 0:
                input_ids = unpack_mx_array(meta, raw_bytes)
                if input_ids.ndim == 1:
                    input_ids = input_ids[None, :]
                if input_ids.dtype != mx.int32:
                    input_ids = input_ids.astype(mx.int32)
                flat_ids = [int(x) for x in np.asarray(input_ids).reshape(-1).tolist()]
                session.seen_tokens.extend(flat_ids)
                h = self._inner.embed_tokens(input_ids)
                if self._is_gemma:
                    hidden_size = getattr(getattr(self._inner, "args", None), "hidden_size", h.shape[-1])
                    h = h * (float(hidden_size) ** 0.5)
            else:
                h = unpack_mx_array(meta, raw_bytes)
                incoming_tokens = meta.get("new_tokens")
                if isinstance(incoming_tokens, list):
                    session.seen_tokens.extend(int(t) for t in incoming_tokens)

            # 2. Run local transformer blocks with architecture-accurate causal / sliding / linear masks
            h = self._run_blocks_locked(self._inner.layers, session.cache, h)
            cache_states = [c.state for c in session.cache if hasattr(c, "state")]
            tokens_processed = int(h.shape[1]) if hasattr(h, "shape") and len(h.shape) >= 2 else 1

            # 3. Output stage: intermediate/middle shards forward hidden state; final shard projects & samples token
            prefill_only = bool(meta.get("prefill_only", False))
            if self.layer_end < self.total_layers:
                mx.eval(h, cache_states)
                if self.on_step_served is not None:
                    try:
                        self.on_step_served(sid, len(self._inner.layers), tokens_processed)
                    except Exception:
                        pass
                if self._strict_middle or is_hidden_stage:
                    forward_meta: dict[str, Any] = {
                        "kind": "hidden_state",
                        "stage": "hidden",
                        "session_id": sid,
                        "layer_start": self.layer_start,
                        "layer_end": self.layer_end,
                        "prefill_only": prefill_only,
                    }
                    if not self._strict_middle and "new_tokens" in meta:
                        forward_meta["new_tokens"] = meta["new_tokens"]
                        forward_meta["temperature"] = meta.get("temperature", 0.0)
                        forward_meta["top_p"] = meta.get("top_p", 0.92)
                        forward_meta["min_p"] = meta.get("min_p", 0.05)
                        forward_meta["repetition_penalty"] = meta.get("repetition_penalty")
                else:
                    forward_meta = {
                        "kind": "hidden_state",
                        "session_id": sid,
                        "layer_end": self.layer_end,
                        "prefill_only": prefill_only,
                        "temperature": meta.get("temperature", 0.0),
                        "top_p": meta.get("top_p", 0.92),
                        "min_p": meta.get("min_p", 0.05),
                        "repetition_penalty": meta.get("repetition_penalty"),
                    }
                    if self.layer_start == 0:
                        forward_meta["new_tokens"] = flat_ids
                    elif "new_tokens" in meta:
                        forward_meta["new_tokens"] = meta["new_tokens"]
                return pack_mx_array(h, extra_meta=forward_meta)

            # Final shard (layer_end == total_layers)
            if prefill_only:
                mx.eval(h, cache_states)
                if self.on_step_served is not None:
                    try:
                        self.on_step_served(sid, len(self._inner.layers), tokens_processed)
                    except Exception:
                        pass
                return pack_tensor_frame(
                    {
                        "kind": "prefill_ack",
                        "session_id": sid,
                        "prefilled_tokens": tokens_processed,
                        "peak_mem_gb": round(float(mx.get_peak_memory()) / 1e9, 4),
                    },
                    b"",
                )

            h_last = self._inner.norm(h[:, -1:, :])
            if self._tie_word_embeddings:
                logits = self._inner.embed_tokens.as_linear(h_last)
            else:
                logits = self._outer.lm_head(h_last)

            softcap = getattr(self._outer, "final_logit_softcapping", None)
            if softcap:
                logits = mx.tanh(logits / softcap) * softcap

            logits_2d = logits[:, -1, :]
            temp = float(meta.get("temperature", 0.0) or 0.0)
            top_p = float(meta.get("top_p", 0.92) or 0.0)
            min_p = float(meta.get("min_p", 0.05) or 0.0)
            rep_penalty = meta.get("repetition_penalty")

            if temp > 0.0 and rep_penalty and float(rep_penalty) != 1.0 and session.seen_tokens:
                processors = make_logits_processors(repetition_penalty=float(rep_penalty))
                seen_arr = mx.array(session.seen_tokens, dtype=mx.int32)
                for proc in processors:
                    logits_2d = proc(seen_arr, logits_2d)

            if temp <= 0.0:
                next_tok_arr = mx.argmax(logits_2d, axis=-1)
            else:
                logprobs = logits_2d - mx.logsumexp(logits_2d, axis=-1, keepdims=True)
                sampler = make_sampler(temp=temp, top_p=top_p, min_p=min_p)
                next_tok_arr = sampler(logprobs)

            mx.eval(next_tok_arr, cache_states)
            if self.on_step_served is not None:
                try:
                    self.on_step_served(sid, len(self._inner.layers), tokens_processed)
                except Exception:
                    pass
            next_token_id = int(next_tok_arr.item())
            eos = bool(next_token_id in self._eos_token_ids)
            peak_mem_gb = round(float(mx.get_peak_memory()) / 1e9, 4)

            return pack_tensor_frame(
                {
                    "kind": "sample_result",
                    "session_id": sid,
                    "next_token_id": next_token_id,
                    "eos": eos,
                    "peak_mem_gb": peak_mem_gb,
                },
                b"",
            )


# ---------- Standalone Headless Shard FastAPI App (`morel shard`) ----------


class ShardLoadRequest(BaseModel):
    model_path: str
    layer_start: int
    layer_end: int
    adapter_path: str | None = None
    max_kv_size: int | None = None
    role: str | None = None


class ShardResetRequest(BaseModel):
    session_id: str | None = None


def create_shard_app(
    worker: MLXShardWorker | None = None,
    pairing_token: str = "",
) -> FastAPI:
    """Build a lightweight FastAPI shard worker daemon exposing `/internal/shard/*` with strict pairing-token auth."""
    shard_worker = worker or MLXShardWorker()
    expected_token = (pairing_token or "").strip()

    app = FastAPI(title="Morel Mycelium Shard Worker")
    app.state.shard_worker = shard_worker
    app.state.pairing_token = expected_token

    @app.middleware("http")
    async def shard_token_guard(request: Request, call_next: Any) -> Any:
        token_cfg = str(getattr(app.state, "pairing_token", "") or "")
        if request.url.path.startswith("/internal/shard/") and token_cfg:
            from morel.policy import constant_time_token_equals

            auth_header = request.headers.get("Authorization", "")
            bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
            provided = (
                request.headers.get("X-SoftOS-Token")
                or request.headers.get("X-Morel-Token")
                or bearer
                or ""
            )
            if not constant_time_token_equals(provided, token_cfg):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Invalid or missing SoftOS shard pairing token."},
                )
        return await call_next(request)

    @app.get("/internal/shard/health")
    def shard_health() -> dict[str, Any]:
        return shard_worker.health()

    @app.post("/internal/shard/load")
    async def shard_load(req: ShardLoadRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                shard_worker.load_shard,
                req.model_path,
                req.layer_start,
                req.layer_end,
                adapter_path=req.adapter_path,
                max_kv_size=req.max_kv_size,
                role=req.role,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/internal/shard/forward")
    async def shard_forward(request: Request) -> Response:
        session_id = (
            request.headers.get("X-Morel-Session")
            or request.query_params.get("session_id")
            or ""
        )
        raw_body = await request.body()
        try:
            out_bytes = await asyncio.to_thread(shard_worker.forward_step, session_id, raw_body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return Response(content=out_bytes, media_type="application/octet-stream")

    @app.post("/internal/shard/reset")
    def shard_reset(req: ShardResetRequest | None = None) -> dict[str, Any]:
        sid = req.session_id if req else None
        return shard_worker.reset_session(sid)

    return app


# ---------- ClusterCoordinator (Discovery, Sharding, & Pipeline Execution) ----------


class ClusterCoordinator:
    """Orchestrates local + peer MLXShardWorkers into a unified multi-device transformer pipeline.

    Supports both:
    - `topology="linear"`: Contiguous LAN pipeline (`Shard 0 -> ... -> Shard K-1`).
    - `topology="sandwich"`: Zero-Trust Sandwich Topology where the local device pins `embed_tokens` + first
      `head_layers` + final `tail_layers` + `norm` + `lm_head` + Personal LoRA strictly in local memory, while
      offloading ONLY the middle transformer trunk to remote burst peers (`0` plaintext, `0` token IDs, `0` LoRA
      exposed) verified by randomized activation spot-checks (`spot_check_rate`, default `0.02`).
    """

    def __init__(
        self,
        store: Any = None,
        *,
        local_worker: MLXShardWorker | None = None,
        local_port: int = 7474,
        include_local_node: bool = True,
        discovery_enabled: bool = False,
        discovery_port: int = DEFAULT_DISCOVERY_PORT,
        topology: str | None = None,
        head_layers: int | None = None,
        tail_layers: int | None = None,
        spot_check_rate: float | None = None,
        on_step_accounted: Callable[[str, str, int, int, bool | None], None] | None = None,
        on_ledger_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.store = store
        self.local_port = int(local_port)
        self.include_local_node = bool(include_local_node)
        self.local_worker = local_worker or MLXShardWorker()
        self.discovery_port = int(discovery_port)

        self.on_step_accounted = on_step_accounted
        self.on_ledger_event = on_ledger_event

        # Load persisted topology / sandwich settings if store provides them (default: linear for 100% compat)
        init_topology = topology
        init_head = head_layers
        init_tail = tail_layers
        init_rate = spot_check_rate
        if self.store is not None and hasattr(self.store, "get_setting"):
            if init_topology is None:
                init_topology = str(self.store.get_setting("cluster_topology", "linear") or "linear")
            if init_head is None:
                try:
                    init_head = int(self.store.get_setting("sandwich_head_layers", 2) or 2)
                except (TypeError, ValueError):
                    init_head = 2
            if init_tail is None:
                try:
                    init_tail = int(self.store.get_setting("sandwich_tail_layers", 2) or 2)
                except (TypeError, ValueError):
                    init_tail = 2
            if init_rate is None:
                try:
                    raw_rate = self.store.get_setting("spot_check_rate", 0.02)
                    init_rate = 0.02 if raw_rate is None else float(raw_rate)
                except (TypeError, ValueError):
                    init_rate = 0.02

        topo_norm = str(init_topology or "linear").strip().lower()
        self.topology: str = topo_norm if topo_norm in _VALID_TOPOLOGIES else "linear"
        self.head_layers: int = max(1, int(init_head if init_head is not None else 2))
        self.tail_layers: int = max(1, int(init_tail if init_tail is not None else 2))
        self.spot_check_rate: float = min(1.0, max(0.0, float(init_rate if init_rate is not None else 0.02)))

        self._lock = threading.RLock()
        self._peers: dict[str, ClusterNode] = {}
        self._inprocess_workers: dict[str, MLXShardWorker] = {}
        self._active_plan: list[ClusterNode] = []
        self._loaded_cluster_model: str = ""
        self._loaded_cluster_adapter: str | None = None
        self._loaded_cluster_topology: str = ""
        self._loaded_total_layers: int = 0
        self._last_probe_ts: float = 0.0
        self._tokenizer_cache: tuple[str, Any] | None = None

        self._spot_checks_total_run: int = 0
        self._spot_checks_total_passed: int = 0
        self._spot_checks_total_failed: int = 0
        self._quarantined_peers: dict[str, dict[str, Any]] = {}
        self._last_spot_check: dict[str, Any] | None = None

        self._http = httpx.Client(
            timeout=httpx.Timeout(120.0, connect=3.0),
            limits=httpx.Limits(max_keepalive_connections=16, max_connections=32),
        )

        self._discovery_running = False
        self._discovery_stop = threading.Event()
        self._discovery_threads: list[threading.Thread] = []

        self._load_peers_from_store()
        if discovery_enabled:
            self.start_lan_discovery(port=self.discovery_port)

    def set_callbacks(
        self,
        *,
        on_step_accounted: Callable[[str, str, int, int, bool | None], None] | None = None,
        on_ledger_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Attach or update reciprocal credit accounting and spot-check ledger callbacks."""
        with self._lock:
            if on_step_accounted is not None:
                self.on_step_accounted = on_step_accounted
            if on_ledger_event is not None:
                self.on_ledger_event = on_ledger_event

    def _emit_step_accounted(
        self,
        peer_id: str,
        peer_name: str,
        layers_count: int,
        tokens_count: int,
        spot_check_passed: bool | None,
    ) -> None:
        cb = self.on_step_accounted
        if cb is None or layers_count <= 0 or tokens_count <= 0:
            return
        try:
            cb(peer_id, peer_name, int(layers_count), int(tokens_count), spot_check_passed)
        except Exception:
            pass

    def _emit_ledger_event(self, event: dict[str, Any]) -> None:
        cb = self.on_ledger_event
        if cb is None:
            return
        try:
            cb(dict(event))
        except Exception:
            pass

    def set_topology(
        self,
        topology: str,
        head_layers: int | None = None,
        tail_layers: int | None = None,
        spot_check_rate: float | None = None,
        *,
        rebalance: bool = True,
    ) -> dict[str, Any]:
        """Switch cluster topology (`"linear"` | `"sandwich"`), persist settings, and optionally rebalance active shards."""
        topo_norm = str(topology or "").strip().lower()
        if topo_norm not in _VALID_TOPOLOGIES:
            raise ValueError(f"Invalid cluster topology `{topology}`. Must be 'linear' or 'sandwich'.")

        new_head = self.head_layers if head_layers is None else int(head_layers)
        new_tail = self.tail_layers if tail_layers is None else int(tail_layers)
        new_rate = self.spot_check_rate if spot_check_rate is None else float(spot_check_rate)

        if new_head < 1 or new_tail < 1:
            raise ValueError(f"head_layers ({new_head}) and tail_layers ({new_tail}) must both be >= 1.")
        if not (0.0 <= new_rate <= 1.0):
            raise ValueError(f"spot_check_rate ({new_rate}) must be within [0.0, 1.0].")

        with self._lock:
            layout_changed = (
                topo_norm != self.topology
                or new_head != self.head_layers
                or new_tail != self.tail_layers
            )
            self.topology = topo_norm
            self.head_layers = new_head
            self.tail_layers = new_tail
            self.spot_check_rate = new_rate
            if layout_changed:
                self._active_plan = []
                self._loaded_cluster_topology = ""

        if self.store is not None and hasattr(self.store, "set_setting"):
            try:
                self.store.set_setting("cluster_topology", self.topology)
                self.store.set_setting("sandwich_head_layers", self.head_layers)
                self.store.set_setting("sandwich_tail_layers", self.tail_layers)
                self.store.set_setting("spot_check_rate", self.spot_check_rate)
            except Exception:
                pass

        if layout_changed and rebalance and self.has_active_peers(probe_if_stale=False):
            active_model = self._loaded_cluster_model or self._active_model_path_from_store()
            if active_model and not active_model.startswith(("ollama://", "openai://")):
                try:
                    self.rebalance(model_path=active_model, adapter_path=self._loaded_cluster_adapter)
                except Exception:
                    pass

        return self.status(probe=False)

    def _quarantine_peer(
        self,
        peer_id: str,
        *,
        reason: str,
        cos_sim: float,
        max_abs_err: float,
        peer_name: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            peer = self._peers.get(peer_id)
            resolved_name = peer_name or (peer.name if peer else peer_id)
            base_url = peer.base_url if peer else ""
            if peer is not None:
                peer.status = "quarantined"
                peer.layer_start = 0
                peer.layer_end = 0
                peer.local_layer_indices = []
                peer.share_pct = 0.0
            record = {
                "peer_id": peer_id,
                "peer_name": resolved_name,
                "base_url": base_url,
                "reason": reason,
                "cos_sim": round(float(cos_sim), 6),
                "max_abs_err": round(float(max_abs_err), 6),
                "quarantined_at": _now(),
            }
            self._quarantined_peers[peer_id] = record
            self._active_plan = []
            self._loaded_cluster_topology = ""
        if peer is not None and peer.base_url not in self._inprocess_workers:
            self._persist_peer(peer)
        return record

    def unquarantine_peer(self, node_id: str) -> bool:
        """Clear a peer's quarantine flag so it may rejoin routing on the next probe/rebalance."""
        with self._lock:
            removed = self._quarantined_peers.pop(node_id, None) is not None
            peer = self._peers.get(node_id)
            if peer is not None and peer.status == "quarantined":
                peer.status = "online"
                removed = True
            if removed:
                self._active_plan = []
                self._loaded_cluster_topology = ""
        if peer is not None and removed and peer.base_url not in self._inprocess_workers:
            self._persist_peer(peer)
        return removed

    def close(self) -> None:
        self.stop_lan_discovery()
        try:
            self._http.close()
        except Exception:
            pass

    def set_local_port(self, port: int) -> None:
        self.local_port = int(port)

    def _is_air_gapped(self) -> bool:
        if self.store is not None and hasattr(self.store, "get_setting"):
            return bool(self.store.get_setting("air_gapped", True))
        return False

    def _default_pairing_token(self) -> str:
        if self.store is not None and hasattr(self.store, "get_setting"):
            return str(self.store.get_setting("pairing_token", "") or "")
        return ""

    def _headers_for_node(self, node: ClusterNode, extra: dict[str, str] | None = None) -> dict[str, str]:
        tok = (node.token or self._default_pairing_token() or "").strip()
        headers: dict[str, str] = {}
        if tok:
            headers["X-Morel-Token"] = tok
            headers["Authorization"] = f"Bearer {tok}"
        if extra:
            headers.update(extra)
        return headers

    def _build_local_node(self, hw: HardwareProfile | None = None) -> ClusterNode:
        prof = hw or profile_hardware()
        ip = prof.lan_ip or prof.tailscale_ip or "127.0.0.1"
        w_loaded = self.local_worker.is_loaded
        w_role = self.local_worker.role if w_loaded else ("sandwich_local" if self.topology == "sandwich" else "linear")
        tot_layers = self.local_worker.total_layers if w_loaded else self._loaded_total_layers
        tail_l = self.local_worker.tail_layers if (w_loaded and w_role == "sandwich_local") else 0
        head_l = self.local_worker.head_layers if (w_loaded and w_role == "sandwich_local") else 0
        return ClusterNode(
            node_id=self.local_worker.node_id,
            name=f"{prof.hostname} (Primary)",
            hostname=prof.hostname,
            base_url=f"http://{ip}:{self.local_port}",
            accelerator=prof.accelerator,
            total_ram_gb=prof.total_ram_gb,
            available_ram_gb=prof.available_ram_gb,
            effective_memory_gb=prof.effective_ai_memory_gb,
            is_local=True,
            status="loaded" if w_loaded else "online",
            latency_ms=0.0,
            layer_start=self.local_worker.layer_start if w_loaded else 0,
            layer_end=self.local_worker.layer_end if w_loaded else 0,
            loaded_model=self.local_worker.model_path if w_loaded else "",
            last_heartbeat=_now(),
            total_layers=tot_layers,
            active_memory_gb=self.local_worker._active_memory_gb,
            role=w_role,
            head_layers=head_l,
            tail_layers=tail_l,
            tail_layer_start=(tot_layers - tail_l) if (tail_l > 0 and tot_layers > tail_l) else 0,
            tail_layer_end=tot_layers if tail_l > 0 else 0,
            local_layer_indices=self.local_worker.local_layer_indices if w_loaded else [],
        )

    def _load_peers_from_store(self) -> None:
        if self.store is None:
            return
        rows: list[dict[str, Any]] = []
        if hasattr(self.store, "list_cluster_peers"):
            try:
                rows = list(self.store.list_cluster_peers(only_enabled=True))
            except TypeError:
                rows = [r for r in self.store.list_cluster_peers() if r.get("enabled", True)]
            except Exception:
                rows = []
        elif hasattr(self.store, "get_setting"):
            raw = self.store.get_setting("cluster_peers_fallback", [])
            if isinstance(raw, list):
                rows = raw

        with self._lock:
            for r in rows:
                try:
                    burl = _normalize_base_url(str(r.get("base_url", "")))
                except ValueError:
                    continue
                nid = str(r.get("node_id") or f"peer-{hashlib.sha1(burl.encode('utf-8')).hexdigest()[:10]}")
                last_st = r.get("last_status") if isinstance(r.get("last_status"), dict) else {}
                st_val = str(last_st.get("status") or "offline")
                self._peers[nid] = ClusterNode(
                    node_id=nid,
                    name=str(r.get("name") or last_st.get("hostname") or nid),
                    hostname=str(last_st.get("hostname") or r.get("name") or _extract_host(burl)),
                    base_url=burl,
                    accelerator=str(last_st.get("accelerator") or "apple-metal"),
                    total_ram_gb=float(last_st.get("total_ram_gb") or 0.0),
                    available_ram_gb=float(last_st.get("available_ram_gb") or 0.0),
                    effective_memory_gb=float(last_st.get("effective_memory_gb") or 0.0),
                    is_local=False,
                    status=st_val,
                    latency_ms=float(last_st.get("latency_ms") or 0.0),
                    layer_start=int(last_st.get("layer_start") or 0),
                    layer_end=int(last_st.get("layer_end") or 0),
                    loaded_model=str(last_st.get("loaded_model") or ""),
                    last_heartbeat=float(last_st.get("timestamp") or r.get("created_at") or 0.0),
                    token=str(r.get("token") or ""),
                    role=str(last_st.get("role") or "linear"),
                )
                if st_val.lower() == "quarantined" and nid not in self._quarantined_peers:
                    self._quarantined_peers[nid] = {
                        "peer_id": nid,
                        "peer_name": self._peers[nid].name,
                        "base_url": burl,
                        "reason": "Persisted quarantine from previous failed spot-check",
                        "cos_sim": 0.0,
                        "max_abs_err": 0.0,
                        "quarantined_at": float(last_st.get("timestamp") or _now()),
                    }

    def _persist_peer(self, node: ClusterNode) -> None:
        if self.store is None:
            return
        status_snapshot = node.to_dict(redact_token=True)
        if hasattr(self.store, "upsert_cluster_peer"):
            try:
                self.store.upsert_cluster_peer(
                    base_url=node.base_url,
                    name=node.name or node.hostname,
                    node_id=node.node_id,
                    token=node.token,
                    enabled=True,
                    last_status=status_snapshot,
                )
                return
            except Exception:
                pass
        if hasattr(self.store, "set_setting"):
            with self._lock:
                serial = [
                    {**p.to_dict(redact_token=False), "last_status": p.to_dict(redact_token=True), "enabled": True}
                    for p in self._peers.values()
                ]
            self.store.set_setting("cluster_peers_fallback", serial)

    def _delete_persisted_peer(self, node_id: str) -> bool:
        if self.store is None:
            return True
        if hasattr(self.store, "delete_cluster_peer"):
            try:
                return bool(self.store.delete_cluster_peer(node_id))
            except Exception:
                pass
        if hasattr(self.store, "set_setting"):
            with self._lock:
                serial = [
                    {**p.to_dict(redact_token=False), "last_status": p.to_dict(redact_token=True), "enabled": True}
                    for p in self._peers.values()
                ]
            self.store.set_setting("cluster_peers_fallback", serial)
            return True
        return False

    def register_inprocess_worker(
        self,
        base_url: str,
        worker: MLXShardWorker,
        *,
        name: str | None = None,
        effective_memory_gb: float | None = None,
    ) -> ClusterNode:
        """Attach an in-process `MLXShardWorker` as a peer (for deterministic multi-shard verification without sockets)."""
        clean_url = _normalize_base_url(base_url)
        info = worker.health()
        eff_gb = float(effective_memory_gb if effective_memory_gb is not None else info["effective_memory_gb"])
        node = ClusterNode(
            node_id=worker.node_id,
            name=name or f"{info['hostname']} ({worker.node_id})",
            hostname=str(info["hostname"]),
            base_url=clean_url,
            accelerator=str(info["accelerator"]),
            total_ram_gb=float(info["total_ram_gb"]),
            available_ram_gb=float(info["available_ram_gb"]),
            effective_memory_gb=eff_gb,
            is_local=False,
            status=str(info["status"]),
            latency_ms=0.05,
            layer_start=int(info["layer_start"]),
            layer_end=int(info["layer_end"]),
            loaded_model=str(info["loaded_model"]),
            last_heartbeat=_now(),
        )
        with self._lock:
            self._quarantined_peers.pop(node.node_id, None)
            self._inprocess_workers[clean_url] = worker
            self._peers[node.node_id] = node
            self._last_probe_ts = time.monotonic()
        return node

    def _probe_single_peer(self, node: ClusterNode, timeout: float = 2.0) -> ClusterNode:
        # Never un-quarantine a peer caught failing spot-check verification via routine health polling
        if node.node_id in self._quarantined_peers or (node.status or "").lower() == "quarantined":
            node.status = "quarantined"
            node.layer_start = 0
            node.layer_end = 0
            return node

        # Respect Air-Gap Mode strictly for non-LAN/non-Tailscale WAN addresses
        host = _extract_host(node.base_url)
        if self._is_air_gapped() and not _is_private_or_loopback_host(host):
            node.status = "offline"
            if self.store is not None and hasattr(self.store, "log_network_event"):
                self.store.log_network_event(
                    target=node.base_url,
                    app_id="cluster_mesh",
                    allowed=False,
                    reason="Blocked non-LAN WAN cluster peer under Air-Gap Mode",
                )
            return node

        inproc = self._inprocess_workers.get(node.base_url)
        if inproc is not None:
            t0 = time.perf_counter()
            data = inproc.health()
            node.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            t0 = time.perf_counter()
            try:
                resp = self._http.get(
                    f"{node.base_url}/internal/shard/health",
                    headers=self._headers_for_node(node),
                    timeout=timeout,
                )
                resp.raise_for_status()
                data = resp.json()
                node.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            except Exception:
                node.status = "offline"
                node.layer_start = 0
                node.layer_end = 0
                return node

        remote_id = str(data.get("node_id") or node.node_id)
        node.hostname = str(data.get("hostname") or node.hostname or host)
        if not node.name or node.name == node.node_id:
            node.name = node.hostname
        node.accelerator = str(data.get("accelerator") or node.accelerator or "apple-metal")
        node.total_ram_gb = float(data.get("total_ram_gb") or node.total_ram_gb or 8.0)
        node.available_ram_gb = float(data.get("available_ram_gb") or node.available_ram_gb or 4.0)
        if node.base_url not in self._inprocess_workers:
            node.effective_memory_gb = float(
                data.get("effective_memory_gb") or node.effective_memory_gb or node.total_ram_gb
            )
        node.status = str(data.get("status") or "online")
        node.loaded_model = str(data.get("loaded_model") or "")
        node.layer_start = int(data.get("layer_start") or 0)
        node.layer_end = int(data.get("layer_end") or 0)
        node.total_layers = int(data.get("total_layers") or node.total_layers or 0)
        node.active_memory_gb = float(data.get("active_memory_gb") or 0.0)
        node.last_heartbeat = _now()
        if (
            self.store is None
            and remote_id
            and remote_id != node.node_id
            and remote_id != self.local_worker.node_id
        ):
            with self._lock:
                if node.node_id in self._peers:
                    self._peers.pop(node.node_id, None)
                node.node_id = remote_id
                self._peers[remote_id] = node
        return node

    def probe_peers(self, timeout: float = 2.0) -> list[ClusterNode]:
        with self._lock:
            self._load_peers_from_store() if not self._peers else None
            peers = list(self._peers.values())

        for p in peers:
            self._probe_single_peer(p, timeout=timeout)
            if p.base_url not in self._inprocess_workers:
                if self.store is not None and hasattr(self.store, "update_cluster_peer_status"):
                    try:
                        self.store.update_cluster_peer_status(
                            p.node_id, p.to_dict(redact_token=True), name=p.name
                        )
                    except Exception:
                        self._persist_peer(p)
                else:
                    self._persist_peer(p)

        with self._lock:
            self._last_probe_ts = time.monotonic()
            return self.list_nodes(probe=False)

    def list_nodes(self, probe: bool = False) -> list[ClusterNode]:
        if probe:
            return self.probe_peers()
        with self._lock:
            nodes: list[ClusterNode] = []
            if self.include_local_node:
                nodes.append(self._build_local_node())
            nodes.extend(self._peers.values())
            return nodes

    def has_active_peers(self, probe_if_stale: bool = True) -> bool:
        """Return True when 2+ healthy cluster nodes are online and ready for distributed sharded inference."""
        with self._lock:
            if not self._peers:
                self._load_peers_from_store()
            if not self._peers:
                return False
            stale = (time.monotonic() - self._last_probe_ts) > 5.0

        if probe_if_stale and stale:
            self.probe_peers(timeout=1.5)

        with self._lock:
            healthy_peers = [
                p for p in self._peers.values() if (p.status or "").lower() in _HEALTHY_STATUSES
            ]
            total_online = (1 if self.include_local_node else 0) + len(healthy_peers)
            return total_online >= 2

    def _active_model_path_from_store(self) -> str:
        if self.store is not None and hasattr(self.store, "get_setting"):
            configured = str(self.store.get_setting("active_model_path", "") or "").strip()
            if configured:
                return configured
        discovered = discover_local_models()
        return discovered[0].path if discovered else ""

    def add_peer(
        self,
        base_url: str,
        token: str | None = None,
        name: str | None = None,
        *,
        auto_rebalance: bool = True,
    ) -> dict[str, Any]:
        """Register a LAN or Tailscale shard peer, probe `/internal/shard/health`, persist, and rebalance slices."""
        clean_url = _normalize_base_url(base_url)
        host = _extract_host(clean_url)
        if self._is_air_gapped() and not _is_private_or_loopback_host(host):
            if self.store is not None and hasattr(self.store, "log_network_event"):
                self.store.log_network_event(
                    target=clean_url,
                    app_id="cluster_mesh",
                    allowed=False,
                    reason="Air-Gap Mode allows LAN/Tailscale peers only; blocked public WAN peer.",
                )
            raise PermissionError(
                f"Air-Gap Mode is active: peer `{clean_url}` must be a local LAN or Tailscale address."
            )

        with self._lock:
            existing = next((p for p in self._peers.values() if p.base_url == clean_url), None)
        nid = existing.node_id if existing else f"peer-{hashlib.sha1(clean_url.encode('utf-8')).hexdigest()[:10]}"
        eff_token = token if token is not None else (existing.token if existing else self._default_pairing_token())

        peer = ClusterNode(
            node_id=nid,
            name=(name or (existing.name if existing else "") or host).strip(),
            hostname=host,
            base_url=clean_url,
            accelerator="apple-metal",
            total_ram_gb=0.0,
            available_ram_gb=0.0,
            effective_memory_gb=0.0,
            is_local=False,
            status="offline",
            token=str(eff_token or ""),
        )

        # Persist first (matching store's assigned node_id if store already has base_url)
        if self.store is not None and hasattr(self.store, "upsert_cluster_peer"):
            row = self.store.upsert_cluster_peer(
                base_url=clean_url,
                name=peer.name,
                node_id=peer.node_id,
                token=peer.token,
                enabled=True,
                last_status=peer.to_dict(redact_token=True),
            )
            if isinstance(row, dict) and row.get("node_id"):
                peer.node_id = str(row["node_id"])

        with self._lock:
            self._peers[peer.node_id] = peer

        self._probe_single_peer(peer, timeout=3.0)
        self._persist_peer(peer)

        if auto_rebalance and peer.status in _HEALTHY_STATUSES:
            active_model = self._active_model_path_from_store()
            if active_model and not active_model.startswith(("ollama://", "openai://")):
                try:
                    self.rebalance(model_path=active_model)
                except Exception:
                    pass

        return {
            "ok": True,
            "peer": peer.to_dict(redact_token=True),
            "cluster": self.status(probe=False),
        }

    def remove_peer(self, node_id: str) -> bool:
        removed = False
        with self._lock:
            target = self._peers.pop(node_id, None)
            self._quarantined_peers.pop(node_id, None)
            if target is not None:
                self._inprocess_workers.pop(target.base_url, None)
                removed = True
            self._active_plan = []
            self._loaded_cluster_topology = ""
        db_removed = self._delete_persisted_peer(node_id)
        if not self.has_active_peers(probe_if_stale=False):
            # Release local partial shard so single-node engine gets full memory back cleanly
            self.local_worker.unload()
            with self._lock:
                self._loaded_cluster_model = ""
                self._loaded_cluster_adapter = None
                self._loaded_cluster_topology = ""
        return bool(removed or db_removed)

    def _dispatch_load_to_node(
        self,
        node: ClusterNode,
        model_path: str,
        adapter_path: str | None,
        max_kv_size: int | None,
    ) -> dict[str, Any]:
        if node.is_local:
            if node.role == "sandwich_local":
                res = self.local_worker.load_sandwich_local(
                    model_path,
                    head_layers=node.head_layers or self.head_layers,
                    tail_layers=node.tail_layers or self.tail_layers,
                    adapter_path=adapter_path,
                    max_kv_size=max_kv_size,
                )
            else:
                res = self.local_worker.load_shard(
                    model_path,
                    node.layer_start,
                    node.layer_end,
                    adapter_path=adapter_path,
                    max_kv_size=max_kv_size,
                    role="linear",
                )
            node.status = "loaded"
            node.loaded_model = self.local_worker.model_path
            node.active_memory_gb = self.local_worker._active_memory_gb
            return res

        # In Sandwich mode, remote middle peers NEVER receive the user's Personal LoRA adapter!
        is_middle_role = node.role == "middle"
        remote_adapter = None if is_middle_role else adapter_path
        remote_role = "middle" if is_middle_role else None

        inproc = self._inprocess_workers.get(node.base_url)
        if inproc is not None:
            res = inproc.load_shard(
                model_path,
                node.layer_start,
                node.layer_end,
                adapter_path=remote_adapter,
                max_kv_size=max_kv_size,
                role=remote_role,
            )
            node.status = "loaded"
            node.loaded_model = inproc.model_path
            node.active_memory_gb = inproc._active_memory_gb
            return res

        payload: dict[str, Any] = {
            "model_path": model_path,
            "layer_start": node.layer_start,
            "layer_end": node.layer_end,
            "adapter_path": remote_adapter,
            "max_kv_size": max_kv_size,
        }
        if remote_role is not None:
            payload["role"] = remote_role
        t0 = time.perf_counter()
        resp = self._http.post(
            f"{node.base_url}/internal/shard/load",
            json=payload,
            headers=self._headers_for_node(node),
            timeout=180.0,
        )
        resp.raise_for_status()
        data = resp.json()
        node.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        node.status = str(data.get("status") or "loaded")
        node.loaded_model = str(data.get("loaded_model") or model_path)
        node.active_memory_gb = float(data.get("active_memory_gb") or 0.0)
        self._persist_peer(node)
        return data

    def _dispatch_forward_to_node(self, node: ClusterNode, session_id: str, frame: bytes) -> tuple[bytes, float]:
        t0 = time.perf_counter()
        if node.is_local:
            out = self.local_worker.forward_step(session_id, frame)
            return out, (time.perf_counter() - t0) * 1000.0

        inproc = self._inprocess_workers.get(node.base_url)
        if inproc is not None:
            out = inproc.forward_step(session_id, frame)
            return out, (time.perf_counter() - t0) * 1000.0

        resp = self._http.post(
            f"{node.base_url}/internal/shard/forward",
            content=frame,
            headers=self._headers_for_node(
                node,
                {
                    "Content-Type": "application/octet-stream",
                    "X-Morel-Session": session_id,
                },
            ),
            timeout=120.0,
        )
        resp.raise_for_status()
        hop_ms = (time.perf_counter() - t0) * 1000.0
        node.latency_ms = round(hop_ms, 2)
        return resp.content, hop_ms

    def _dispatch_reset_session(self, nodes: list[ClusterNode], session_id: str) -> None:
        for node in nodes:
            try:
                if node.is_local:
                    self.local_worker.reset_session(session_id)
                elif node.base_url in self._inprocess_workers:
                    self._inprocess_workers[node.base_url].reset_session(session_id)
                else:
                    self._http.post(
                        f"{node.base_url}/internal/shard/reset",
                        json={"session_id": session_id},
                        headers=self._headers_for_node(node),
                        timeout=3.0,
                    )
            except Exception:
                continue

    def rebalance(
        self,
        model_path: str | None = None,
        adapter_path: str | None = None,
        max_kv_size: int | None = None,
    ) -> dict[str, Any]:
        """Probe all nodes, compute layer slices (`linear` or `sandwich`), and load each active node's slice."""
        target_model = resolve_local_model_dir(
            model_path or self._loaded_cluster_model or self._active_model_path_from_store()
        )
        if not target_model:
            raise ValueError("No active local model available to shard across cluster.")

        total_layers = inspect_model_total_layers(target_model)
        nodes = self.probe_peers(timeout=2.5)
        if self.topology == "sandwich":
            planned = plan_sandwich_shards(
                nodes,
                total_layers,
                head_layers=self.head_layers,
                tail_layers=self.tail_layers,
            )
        else:
            planned = plan_layer_shards(nodes, total_layers)

        active_shards = [n for n in planned if n.layer_count > 0]

        if len(active_shards) < 2:
            with self._lock:
                self._active_plan = planned
                self._loaded_total_layers = total_layers
                self._loaded_cluster_topology = ""
            return self.status(probe=False)

        kv_limit = max_kv_size or recommended_max_kv_size()
        for shard_node in active_shards:
            self._dispatch_load_to_node(
                shard_node,
                target_model,
                adapter_path=adapter_path,
                max_kv_size=kv_limit,
            )

        with self._lock:
            self._active_plan = planned
            self._loaded_cluster_model = target_model
            self._loaded_cluster_adapter = adapter_path
            self._loaded_cluster_topology = self.topology
            self._loaded_total_layers = total_layers

        return self.status(probe=False)

    def _ensure_pipeline_loaded(
        self,
        model_path: str,
        adapter_path: str | None,
        max_kv_size: int | None,
    ) -> list[ClusterNode]:
        resolved = resolve_local_model_dir(model_path)
        with self._lock:
            active_shards = [
                n
                for n in self._active_plan
                if n.layer_count > 0
                and n.status in _HEALTHY_STATUSES
                and n.node_id not in self._quarantined_peers
            ]
            already_ready = False
            if (
                len(active_shards) >= 2
                and self._loaded_cluster_model == resolved
                and self._loaded_cluster_adapter == adapter_path
                and self._loaded_cluster_topology == self.topology
                and self._loaded_total_layers > 0
            ):
                if self.topology == "sandwich":
                    local_s = next((n for n in active_shards if n.is_local and n.role == "sandwich_local"), None)
                    middle_s = [n for n in active_shards if not n.is_local and n.role == "middle"]
                    if (
                        local_s is not None
                        and middle_s
                        and self.local_worker.is_loaded
                        and self.local_worker.role == "sandwich_local"
                        and self.local_worker.head_layers == local_s.head_layers
                        and self.local_worker.tail_layers == local_s.tail_layers
                        and middle_s[0].layer_start == local_s.head_layers
                        and middle_s[-1].layer_end == (self._loaded_total_layers - local_s.tail_layers)
                        and all(
                            middle_s[i].layer_end == middle_s[i + 1].layer_start
                            for i in range(len(middle_s) - 1)
                        )
                        and all(n.status == "loaded" for n in middle_s)
                    ):
                        already_ready = True
                else:
                    already_ready = (
                        active_shards[0].layer_start == 0
                        and active_shards[-1].layer_end == self._loaded_total_layers
                        and all(
                            (self.local_worker.is_loaded if n.is_local else n.status == "loaded")
                            for n in active_shards
                        )
                    )
            if already_ready:
                return active_shards

        self.rebalance(model_path=resolved, adapter_path=adapter_path, max_kv_size=max_kv_size)
        with self._lock:
            active_shards = [
                n
                for n in self._active_plan
                if n.layer_count > 0
                and n.status in _HEALTHY_STATUSES
                and n.node_id not in self._quarantined_peers
            ]
        if len(active_shards) < 2:
            raise RuntimeError("Fewer than 2 healthy shard nodes are online for distributed pipeline execution.")
        return active_shards

    def verify_middle_shard_step(
        self,
        *,
        peer_id: str,
        h_in: Any,
        h_out: Any,
        layer_start: int,
        layer_end: int,
        model_path: str | None = None,
        session_offset: int = 0,
        prior_h_in_chunks: list[Any] | None = None,
        witness_worker: MLXShardWorker | None = None,
        witness_session_id: str | None = None,
        witness_reset_cache: bool = False,
        cos_sim_threshold: float = DEFAULT_SPOT_CHECK_COS_SIM_THRESHOLD,
        max_abs_threshold: float = DEFAULT_SPOT_CHECK_MAX_ABS_THRESHOLD,
        rel_l2_threshold: float = 0.05,
    ) -> dict[str, Any]:
        """Re-compute `[layer_start, layer_end)` on a clean reference verifier slice and compare `(H_in -> H_out)`.

        Replays prior chunks in exact kernel-matched sequence (never concatenating decode steps into batched GEMM)
        so same-chip verification achieves bit-exact `cos_sim=1.0, max_abs_err=0.0` at any decode step, while
        scale-aware outlier tolerance (`max(max_abs_threshold, 0.02 * ref_peak_abs)`) + `rel_l2_err <= 0.05` +
        `cos_sim >= 0.995` prevents false positives on heterogeneous Apple Silicon while immediately catching
        zeroed, noisy, scaled, NaN, or wrong-model cheaters.
        """
        import mlx.core as mx  # type: ignore

        ls = int(layer_start)
        le = int(layer_end)
        layers_count = max(0, le - ls)
        tokens_checked = int(h_in.shape[1]) if (hasattr(h_in, "shape") and len(h_in.shape) >= 2) else 1

        with self._lock:
            peer_obj = self._peers.get(peer_id)
            peer_name = (peer_obj.name or peer_obj.hostname) if peer_obj is not None else str(peer_id)

        target_model = resolve_local_model_dir(
            model_path
            or (peer_obj.loaded_model if peer_obj is not None and peer_obj.loaded_model else "")
            or self._loaded_cluster_model
            or self._active_model_path_from_store()
        )
        if not target_model:
            raise ValueError("Cannot verify middle shard step without a valid `model_path`.")

        owns_verifier = False
        verifier = witness_worker
        if (
            verifier is None
            or not verifier.is_loaded
            or verifier.role == "sandwich_local"
            or verifier.model_path != target_model
            or verifier.layer_start != ls
            or verifier.layer_end != le
        ):
            verifier = MLXShardWorker(node_id="spot-check-verifier")
            verifier.load_shard(
                target_model,
                ls,
                le,
                adapter_path=None,
                max_kv_size=recommended_max_kv_size(),
                role="middle",
            )
            owns_verifier = True

        incremental_witness = bool(witness_session_id and not owns_verifier)
        ver_sid = str(witness_session_id) if incremental_witness else f"spotver_{uuid.uuid4().hex[:10]}"
        try:
            if prior_h_in_chunks:
                for idx, prev_chunk in enumerate(prior_h_in_chunks):
                    do_reset = (witness_reset_cache if incremental_witness else True) if idx == 0 else False
                    verifier._forward_hidden_direct(ver_sid, prev_chunk, reset_cache=do_reset)
                h_out_ref = verifier._forward_hidden_direct(ver_sid, h_in, reset_cache=False)
            else:
                do_reset = witness_reset_cache if incremental_witness else True
                h_out_ref = verifier._forward_hidden_direct(ver_sid, h_in, reset_cache=do_reset)
        finally:
            if not incremental_witness:
                try:
                    verifier.reset_session(ver_sid)
                except Exception:
                    pass
            if owns_verifier:
                verifier.unload()

        a_arr = h_out.astype(mx.float32)
        b_arr = h_out_ref.astype(mx.float32)
        mx.eval(a_arr, b_arr)
        a_np = np.asarray(a_arr, dtype=np.float32)
        b_np = np.asarray(b_arr, dtype=np.float32)

        rel_l2_err = 1.0
        effective_max_abs = float(max_abs_threshold)
        shape_ok = tuple(a_np.shape) == tuple(b_np.shape)
        if not shape_ok:
            cos_sim = 0.0
            max_abs_err = 1e9
            passed = False
            reason = f"Activation shape mismatch: peer={tuple(a_np.shape)} vs ref={tuple(b_np.shape)}"
        else:
            a_flat = a_np.reshape(-1).astype(np.float64)
            b_flat = b_np.reshape(-1).astype(np.float64)
            is_finite = bool(np.all(np.isfinite(a_flat)) and np.all(np.isfinite(b_flat)))
            if not is_finite:
                cos_sim = 0.0
                max_abs_err = 1e9
                passed = False
                reason = "Non-finite activation (NaN/Inf) detected in middle shard output"
            else:
                norm_a = float(np.linalg.norm(a_flat))
                norm_b = float(np.linalg.norm(b_flat))
                diff = a_flat - b_flat
                max_abs_err = float(np.max(np.abs(diff))) if a_flat.size else 0.0
                ref_peak_abs = float(np.max(np.abs(b_flat))) if b_flat.size else 0.0
                effective_max_abs = max(float(max_abs_threshold), 0.02 * ref_peak_abs)

                if norm_a == 0.0 and norm_b == 0.0:
                    cos_sim = 1.0
                    rel_l2_err = 0.0
                elif norm_a == 0.0 or norm_b == 0.0:
                    cos_sim = 0.0
                    rel_l2_err = 1.0
                else:
                    cos_sim = float(np.dot(a_flat, b_flat) / (norm_a * norm_b))
                    cos_sim = max(-1.0, min(1.0, cos_sim))
                    rel_l2_err = float(np.linalg.norm(diff) / norm_b)

                passed = bool(
                    cos_sim >= float(cos_sim_threshold)
                    and max_abs_err <= effective_max_abs
                    and rel_l2_err <= float(rel_l2_threshold)
                )
                if passed:
                    reason = "verified"
                else:
                    reason = (
                        f"Activation mismatch: cos_sim={cos_sim:.6f} (min {cos_sim_threshold}), "
                        f"max_abs_err={max_abs_err:.6f} (max {effective_max_abs:.4f}), "
                        f"rel_l2_err={rel_l2_err:.6f} (max {rel_l2_threshold})"
                    )

        quarantined = False
        if not passed:
            self._quarantine_peer(
                peer_id,
                reason=reason,
                cos_sim=cos_sim,
                max_abs_err=max_abs_err,
                peer_name=peer_name,
            )
            quarantined = True

        ts = _now()
        result: dict[str, Any] = {
            "passed": passed,
            "skipped": False,
            "peer_id": peer_id,
            "peer_name": peer_name,
            "layer_start": ls,
            "layer_end": le,
            "session_offset": int(session_offset),
            "tokens_checked": tokens_checked,
            "cos_sim": round(float(cos_sim), 6),
            "max_abs_err": round(float(max_abs_err), 6),
            "rel_l2_err": round(float(rel_l2_err), 6),
            "effective_max_abs_threshold": round(float(effective_max_abs), 6),
            "quarantined": quarantined,
            "reason": reason,
            "timestamp": ts,
        }

        with self._lock:
            self._spot_checks_total_run += 1
            if passed:
                self._spot_checks_total_passed += 1
            else:
                self._spot_checks_total_failed += 1
            self._last_spot_check = dict(result)

        self._emit_ledger_event(
            {
                "event_type": "spot_check_passed" if passed else "spot_check_failed",
                "direction": "verified" if passed else "slashed",
                "peer_id": peer_id,
                "peer_name": peer_name,
                "layer_start": ls,
                "layer_end": le,
                "layers_count": layers_count,
                "tokens_count": tokens_checked,
                "layer_tokens": layers_count * tokens_checked,
                "passed": passed,
                "cos_sim": result["cos_sim"],
                "max_abs_err": result["max_abs_err"],
                "quarantined": quarantined,
                "reason": reason,
                "timestamp": ts,
            }
        )
        return result

    def run_spot_check(
        self,
        peer_id: str | None = None,
        *,
        model_path: str | None = None,
        witness_worker: MLXShardWorker | None = None,
    ) -> dict[str, Any]:
        """Run an active isolated activation spot-check challenge against a remote middle shard peer."""
        import mlx.core as mx  # type: ignore

        with self._lock:
            if peer_id:
                peer = self._peers.get(peer_id)
            else:
                peer = next(
                    (
                        p
                        for p in self._peers.values()
                        if (p.status or "").lower() in _HEALTHY_STATUSES
                        and p.node_id not in self._quarantined_peers
                        and p.role == "middle"
                    ),
                    None,
                )
                if peer is None:
                    peer = next(
                        (
                            p
                            for p in self._peers.values()
                            if (p.status or "").lower() in _HEALTHY_STATUSES
                            and p.node_id not in self._quarantined_peers
                        ),
                        None,
                    )

        if peer is None:
            return {
                "passed": None,
                "skipped": True,
                "peer_id": peer_id,
                "peer_name": "",
                "layer_start": 0,
                "layer_end": 0,
                "session_offset": 0,
                "tokens_checked": 0,
                "cos_sim": None,
                "max_abs_err": None,
                "quarantined": False,
                "reason": "No active remote peer shard available to spot-check.",
                "timestamp": _now(),
            }

        target_model = resolve_local_model_dir(
            model_path
            or peer.loaded_model
            or self._loaded_cluster_model
            or self._active_model_path_from_store()
        )

        # If peer is healthy but has no loaded slice yet and we're in sandwich mode, rebalance to load its middle slice
        if (
            peer.layer_count == 0
            and target_model
            and not target_model.startswith(("ollama://", "openai://"))
            and (peer.status or "").lower() in _HEALTHY_STATUSES
            and self.topology == "sandwich"
        ):
            try:
                self.rebalance(model_path=target_model)
                with self._lock:
                    peer = self._peers.get(peer.node_id, peer)
            except Exception:
                pass

        total_layers = peer.total_layers or self._loaded_total_layers
        if total_layers <= 0 and target_model and not target_model.startswith(("ollama://", "openai://")):
            try:
                total_layers = inspect_model_total_layers(target_model)
            except Exception:
                total_layers = 0

        if not (peer.layer_start > 0 and total_layers > 0 and peer.layer_end < total_layers):
            return {
                "passed": None,
                "skipped": True,
                "peer_id": peer.node_id,
                "peer_name": peer.name or peer.hostname,
                "layer_start": peer.layer_start,
                "layer_end": peer.layer_end,
                "session_offset": 0,
                "tokens_checked": 0,
                "cos_sim": None,
                "max_abs_err": None,
                "quarantined": (peer.status or "").lower() == "quarantined",
                "reason": (
                    "Peer is not currently serving a Sandwich middle slice "
                    "(switch cluster topology to `sandwich` to run middle-shard spot-checks)."
                ),
                "timestamp": _now(),
            }

        # Build realistic hidden-state probe tensor [1, 4, hidden_size] in native model dtype
        if (
            self.local_worker.is_loaded
            and self.local_worker.role == "sandwich_local"
            and self.local_worker.model_path == target_model
        ):
            probe_head_sid = f"spot_head_{uuid.uuid4().hex[:8]}"
            try:
                probe_ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
                h_in = self.local_worker.forward_head(probe_head_sid, probe_ids, reset_cache=True)
            finally:
                self.local_worker.reset_session(probe_head_sid)
        else:
            hidden_size = inspect_model_hidden_size(target_model)
            native_dt_str = _inspect_model_dtype(target_model)
            native_mx_dt = (
                mx.float16
                if native_dt_str == "float16"
                else (mx.float32 if native_dt_str == "float32" else mx.bfloat16)
            )
            rng = np.random.default_rng(int(time.time_ns() % (2**32)))
            h_in = mx.array(rng.standard_normal((1, 4, hidden_size)).astype(np.float32) * 0.25).astype(native_mx_dt)
            mx.eval(h_in)

        spot_sid = f"spot_{uuid.uuid4().hex[:10]}"
        probe_frame = pack_mx_array(
            h_in,
            extra_meta={
                "kind": "hidden_state",
                "stage": "hidden",
                "session_id": spot_sid,
                "reset_cache": True,
                "prefill_only": True,
            },
        )
        try:
            out_frame, _ = self._dispatch_forward_to_node(peer, spot_sid, probe_frame)
            out_meta, out_raw = unpack_tensor_frame(out_frame)
            h_out = unpack_mx_array(out_meta, out_raw)
        except Exception as exc:
            reason = f"Middle peer failed during spot-check challenge: {exc}"
            self._quarantine_peer(
                peer.node_id,
                reason=reason,
                cos_sim=0.0,
                max_abs_err=1e9,
                peer_name=peer.name or peer.hostname,
            )
            ts = _now()
            fail_res = {
                "passed": False,
                "skipped": False,
                "peer_id": peer.node_id,
                "peer_name": peer.name or peer.hostname,
                "layer_start": peer.layer_start,
                "layer_end": peer.layer_end,
                "session_offset": 0,
                "tokens_checked": int(h_in.shape[1]),
                "cos_sim": 0.0,
                "max_abs_err": 1e9,
                "quarantined": True,
                "reason": reason,
                "timestamp": ts,
            }
            with self._lock:
                self._spot_checks_total_run += 1
                self._spot_checks_total_failed += 1
                self._last_spot_check = dict(fail_res)
            self._emit_ledger_event(
                {
                    "event_type": "spot_check_failed",
                    "direction": "slashed",
                    "peer_id": peer.node_id,
                    "peer_name": peer.name or peer.hostname,
                    "layer_start": peer.layer_start,
                    "layer_end": peer.layer_end,
                    "layers_count": peer.layer_count,
                    "tokens_count": int(h_in.shape[1]),
                    "layer_tokens": peer.layer_count * int(h_in.shape[1]),
                    "passed": False,
                    "cos_sim": 0.0,
                    "max_abs_err": 1e9,
                    "quarantined": True,
                    "reason": reason,
                    "timestamp": ts,
                }
            )
            return fail_res
        finally:
            self._dispatch_reset_session([peer], spot_sid)

        return self.verify_middle_shard_step(
            peer_id=peer.node_id,
            h_in=h_in,
            h_out=h_out,
            layer_start=peer.layer_start,
            layer_end=peer.layer_end,
            model_path=target_model,
            session_offset=0,
            witness_worker=witness_worker,
        )

    def _get_tokenizer(self, model_path: str, active_shards: list[ClusterNode]) -> Any:
        if self.local_worker.is_loaded and self.local_worker.model_path == model_path and self.local_worker.tokenizer:
            return self.local_worker.tokenizer
        for n in active_shards:
            inproc = self._inprocess_workers.get(n.base_url)
            if inproc is not None and inproc.tokenizer is not None:
                return inproc.tokenizer
        if self._tokenizer_cache and self._tokenizer_cache[0] == model_path:
            return self._tokenizer_cache[1]
        from mlx_lm.utils import load_tokenizer  # type: ignore

        cfg_path = Path(model_path) / "config.json"
        eos_ids = None
        if cfg_path.is_file():
            try:
                eos_ids = json.loads(cfg_path.read_text(errors="ignore")).get("eos_token_id")
            except Exception:
                eos_ids = None
        tok = load_tokenizer(Path(model_path), eos_token_ids=eos_ids)
        self._tokenizer_cache = (model_path, tok)
        return tok

    @staticmethod
    def _format_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                try:
                    return tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except Exception:
                    pass
        lines = [f"<|{m['role']}|>\n{m['content']}\n" for m in messages]
        lines.append("<|assistant|>\n")
        return "\n".join(lines)

    def stream_distributed_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.65,
        top_p: float = 0.92,
        *,
        use_adapter: bool = True,
        model_path: str | None = None,
        adapter_path: str | None = None,
        stop: list[str] | None = None,
        prefill_step_size: int = 2048,
    ) -> Iterator[dict[str, Any]]:
        """Execute sequential layer-sharded pipeline inference (`Shard 0 -> ... -> Shard K-1`) across devices."""
        import mlx.core as mx  # type: ignore
        from mlx_lm.tokenizer_utils import TokenizerWrapper  # type: ignore

        resolved_model = resolve_local_model_dir(
            model_path or self._loaded_cluster_model or self._active_model_path_from_store()
        )
        if not resolved_model:
            raise RuntimeError("No active model selected for distributed inference.")

        eff_adapter = adapter_path if use_adapter else None
        kv_limit = recommended_max_kv_size()
        active_shards = self._ensure_pipeline_loaded(resolved_model, eff_adapter, kv_limit)
        world_size = len(active_shards)

        raw_tok = self._get_tokenizer(resolved_model, active_shards)
        tokenizer = raw_tok if isinstance(raw_tok, TokenizerWrapper) else TokenizerWrapper(raw_tok)

        prompt_str = self._format_chat_prompt(tokenizer, messages)
        add_special = tokenizer.bos_token is None or not prompt_str.startswith(tokenizer.bos_token)
        prompt_ids = list(tokenizer.encode(prompt_str, add_special_tokens=add_special))
        if not prompt_ids:
            raise ValueError("Encoded prompt produced 0 tokens.")

        session_id = f"msh_{uuid.uuid4().hex[:14]}"
        rep_penalty = None if temperature <= 0.0 else 1.05
        remote_hop_times_ms: list[float] = []
        peak_mem_across_shards = 0.0

        local_sandwich_shard = next(
            (n for n in active_shards if n.is_local and n.role == "sandwich_local"),
            None,
        )
        middle_shards = [n for n in active_shards if not n.is_local and n.role == "middle"]
        is_sandwich = bool(
            self.topology == "sandwich"
            and local_sandwich_shard is not None
            and middle_shards
            and self.local_worker.is_loaded
            and self.local_worker.role == "sandwich_local"
        )

        chat_spot_checks_run = 0
        chat_spot_checks_passed = 0
        middle_h_in_history: dict[str, list[Any]] = {}
        witness_synced_chunks: dict[str, int] = {}
        peer_session_offset: dict[str, int] = {}
        session_verifiers: dict[tuple[int, int], MLXShardWorker] = {}

        def _get_session_verifier(ls: int, le: int) -> MLXShardWorker:
            key = (ls, le)
            w = session_verifiers.get(key)
            if w is None:
                w = MLXShardWorker(node_id=f"spot-ver-{ls}-{le}")
                w.load_shard(
                    resolved_model,
                    ls,
                    le,
                    adapter_path=None,
                    max_kv_size=kv_limit,
                    role="middle",
                )
                session_verifiers[key] = w
            return w

        def _run_pipeline_pass(token_slice: list[int], *, prefill_only: bool, reset_cache: bool = False) -> dict[str, Any]:
            nonlocal peak_mem_across_shards, chat_spot_checks_run, chat_spot_checks_passed
            arr = mx.array([token_slice], dtype=mx.int32)

            if is_sandwich:
                # 1. Local Head (`embed_tokens` + `L[0..head_layers)`): plaintext & token IDs NEVER leave local RAM
                h_cur = self.local_worker.forward_head(session_id, arr, reset_cache=reset_cache)

                # 2. Remote Middle Shard(s) (`L[head_layers..total-tail_layers)`): strictly binary bfloat16 hidden states
                for mid_node in middle_shards:
                    h_in_for_peer = h_cur
                    mid_frame = pack_mx_array(
                        h_in_for_peer,
                        extra_meta={
                            "kind": "hidden_state",
                            "stage": "hidden",
                            "session_id": session_id,
                            "reset_cache": reset_cache,
                            "prefill_only": prefill_only,
                        },
                    )
                    out_frame, hop_ms = self._dispatch_forward_to_node(mid_node, session_id, mid_frame)
                    remote_hop_times_ms.append(hop_ms)
                    out_meta, out_raw = unpack_tensor_frame(out_frame)
                    h_out_from_peer = unpack_mx_array(out_meta, out_raw)

                    hist = middle_h_in_history.setdefault(mid_node.node_id, [])
                    cur_chunk_idx = len(hist)
                    hist.append(h_in_for_peer)
                    cur_offset = peer_session_offset.get(mid_node.node_id, 0)

                    step_spot_passed: bool | None = None
                    if self.spot_check_rate > 0.0 and (
                        self.spot_check_rate >= 1.0 or random.random() < self.spot_check_rate
                    ):
                        verifier_w = _get_session_verifier(mid_node.layer_start, mid_node.layer_end)
                        synced_so_far = witness_synced_chunks.get(mid_node.node_id, 0)
                        delta_prior_chunks = hist[synced_so_far:cur_chunk_idx]
                        witness_sid = f"w_{session_id}_{mid_node.node_id}"
                        check_res = self.verify_middle_shard_step(
                            peer_id=mid_node.node_id,
                            h_in=h_in_for_peer,
                            h_out=h_out_from_peer,
                            layer_start=mid_node.layer_start,
                            layer_end=mid_node.layer_end,
                            model_path=resolved_model,
                            session_offset=cur_offset,
                            prior_h_in_chunks=delta_prior_chunks,
                            witness_worker=verifier_w,
                            witness_session_id=witness_sid,
                            witness_reset_cache=(synced_so_far == 0),
                        )
                        witness_synced_chunks[mid_node.node_id] = len(hist)
                        chat_spot_checks_run += 1
                        step_spot_passed = bool(check_res["passed"])
                        if step_spot_passed:
                            chat_spot_checks_passed += 1
                        else:
                            raise SpotCheckFailedError(check_res)

                    peer_session_offset[mid_node.node_id] = cur_offset + len(token_slice)
                    self._emit_step_accounted(
                        mid_node.node_id,
                        mid_node.name or mid_node.hostname,
                        mid_node.layer_count,
                        len(token_slice),
                        step_spot_passed,
                    )
                    h_cur = h_out_from_peer

                # 3. Local Tail (`L[total-tail_layers..total)` + Personal LoRA + `norm` + `lm_head` + sampler)
                tail_res = self.local_worker.forward_tail(
                    session_id,
                    h_cur,
                    temperature=temperature,
                    top_p=top_p,
                    min_p=0.05,
                    repetition_penalty=rep_penalty,
                    generated_tokens=None,
                    prefill_only=prefill_only,
                )
                peak_mem_across_shards = max(
                    peak_mem_across_shards, float(tail_res.get("peak_mem_gb") or 0.0)
                )
                return tail_res

            # Linear LAN Pipeline
            frame = pack_mx_array(
                arr,
                extra_meta={
                    "kind": "input_ids",
                    "session_id": session_id,
                    "prefill_only": prefill_only,
                    "reset_cache": reset_cache,
                    "temperature": temperature,
                    "top_p": top_p,
                    "min_p": 0.05,
                    "repetition_penalty": rep_penalty,
                },
            )
            for shard_node in active_shards:
                frame, hop_ms = self._dispatch_forward_to_node(shard_node, session_id, frame)
                if not shard_node.is_local:
                    remote_hop_times_ms.append(hop_ms)
                    self._emit_step_accounted(
                        shard_node.node_id,
                        shard_node.name or shard_node.hostname,
                        shard_node.layer_count,
                        len(token_slice),
                        None,
                    )
            res_meta, _ = unpack_tensor_frame(frame)
            peak_mem_across_shards = max(
                peak_mem_across_shards, float(res_meta.get("peak_mem_gb") or 0.0)
            )
            return res_meta

        t_start = time.perf_counter()
        try:
            # Split prefill (`prompt_ids[:-1]` chunked by prefill_step_size, then `prompt_ids[-1:]` sample)
            # so Metal GEMM/GEMV dispatch matches `mlx_lm.generate_step` bit-for-bit!
            total_prompt = len(prompt_ids)
            cursor = 0
            first_pass = True
            while (total_prompt - cursor) > 1:
                rem = (total_prompt - cursor) - 1
                step_len = min(prefill_step_size, rem)
                _run_pipeline_pass(
                    prompt_ids[cursor : cursor + step_len],
                    prefill_only=True,
                    reset_cache=first_pass,
                )
                first_pass = False
                cursor += step_len

            sample_meta = _run_pipeline_pass(
                prompt_ids[cursor:],
                prefill_only=False,
                reset_cache=first_pass,
            )
            prefill_elapsed = max(1e-4, time.perf_counter() - t_start)
            prefill_tps = round(total_prompt / prefill_elapsed, 1)

            detokenizer = tokenizer.detokenizer
            detokenizer.reset()

            decode_t0 = time.perf_counter()
            full_text_parts: list[str] = []
            accumulated = ""
            stopped_early = False
            hit_eos = False
            gen_tokens = 0

            next_tok = int(sample_meta["next_token_id"])
            is_eos = bool(sample_meta.get("eos") or next_tok in tokenizer.eos_token_ids)

            for step_idx in range(max_tokens):
                if is_eos:
                    hit_eos = True
                    break

                detokenizer.add_token(next_tok)
                gen_tokens = step_idx + 1
                seg = detokenizer.last_segment or ""

                if seg:
                    if stop:
                        candidate = accumulated + seg
                        hit_idx: int | None = None
                        for s in stop:
                            idx = candidate.find(s)
                            if idx != -1 and (hit_idx is None or idx < hit_idx):
                                hit_idx = idx
                        if hit_idx is not None:
                            emit_tail = candidate[len(accumulated) : hit_idx]
                            if emit_tail:
                                full_text_parts.append(emit_tail)
                                yield {"type": "token", "text": emit_tail}
                            stopped_early = True
                            break
                        accumulated = candidate
                    full_text_parts.append(seg)
                    yield {"type": "token", "text": seg}

                if (step_idx + 1) >= max_tokens:
                    break

                sample_meta = _run_pipeline_pass([next_tok], prefill_only=False)
                next_tok = int(sample_meta["next_token_id"])
                is_eos = bool(sample_meta.get("eos") or next_tok in tokenizer.eos_token_ids)

            if not stopped_early:
                detokenizer.finalize()
                tail_seg = detokenizer.last_segment or ""
                if tail_seg:
                    if stop:
                        candidate = accumulated + tail_seg
                        hit_idx = None
                        for s in stop:
                            idx = candidate.find(s)
                            if idx != -1 and (hit_idx is None or idx < hit_idx):
                                hit_idx = idx
                        if hit_idx is not None:
                            tail_seg = candidate[len(accumulated) : hit_idx]
                            stopped_early = True
                    if tail_seg:
                        full_text_parts.append(tail_seg)
                        yield {"type": "token", "text": tail_seg}

            decode_elapsed = max(1e-4, time.perf_counter() - decode_t0)
            total_elapsed = max(1e-3, time.perf_counter() - t_start)
            finish_reason = "stop" if (hit_eos or stopped_early) else "length"
            avg_inter_shard_ms = (
                round(sum(remote_hop_times_ms) / len(remote_hop_times_ms), 2)
                if remote_hop_times_ms
                else 0.0
            )

            model_label = Path(resolved_model).name
            for part in Path(resolved_model).parts:
                if part.startswith("models--"):
                    model_label = part.replace("models--", "").replace("--", "/")
                    break

            shard_summaries = [
                {
                    "node_id": n.node_id,
                    "name": n.name or n.hostname,
                    "hostname": n.hostname,
                    "is_local": n.is_local,
                    "role": n.role,
                    "layer_start": n.layer_start,
                    "layer_end": n.layer_end,
                    "head_layers": n.head_layers,
                    "tail_layers": n.tail_layers,
                    "tail_layer_start": n.tail_layer_start,
                    "tail_layer_end": n.tail_layer_end,
                    "local_layer_indices": list(n.local_layer_indices),
                    "layer_count": n.layer_count,
                    "share_pct": n.share_pct,
                    "effective_memory_gb": n.effective_memory_gb,
                    "active_memory_gb": n.active_memory_gb,
                    "latency_ms": n.latency_ms,
                }
                for n in active_shards
            ]

            total_layers_used = self._loaded_total_layers or sum(n.layer_count for n in active_shards)
            if is_sandwich and local_sandwich_shard is not None:
                local_head_l = int(local_sandwich_shard.head_layers)
                local_tail_l = int(local_sandwich_shard.tail_layers)
                remote_mid_l = sum(int(n.layer_count) for n in middle_shards)
                offloaded_pct = (
                    round((100.0 * remote_mid_l) / total_layers_used, 1)
                    if total_layers_used > 0
                    else 0.0
                )
            else:
                local_head_l = 0
                local_tail_l = 0
                remote_mid_l = sum(int(n.layer_count) for n in active_shards if not n.is_local)
                offloaded_pct = (
                    round((100.0 * remote_mid_l) / total_layers_used, 1)
                    if total_layers_used > 0
                    else 0.0
                )

            metrics: dict[str, Any] = {
                "backend": "mlx-cluster",
                "topology": "sandwich" if is_sandwich else "linear",
                "plaintext_exposed": False if is_sandwich else True,
                "personal_lora_local_only": True if is_sandwich else False,
                "offloaded_layer_pct": offloaded_pct,
                "local_head_layers": local_head_l,
                "remote_middle_layers": remote_mid_l,
                "local_tail_layers": local_tail_l,
                "spot_checks_run": chat_spot_checks_run,
                "spot_checks_passed": chat_spot_checks_passed,
                "world_size": world_size,
                "model": model_label,
                "use_adapter": bool(use_adapter),
                "adapter_active": bool(eff_adapter),
                "adapter_path": eff_adapter or "",
                "finish_reason": finish_reason,
                "prompt_tokens": total_prompt,
                "generation_tokens": gen_tokens,
                "prefill_tps": prefill_tps,
                "decode_tps": round(gen_tokens / decode_elapsed, 1) if gen_tokens > 0 else 0.0,
                "inter_shard_ms": avg_inter_shard_ms,
                "peak_memory_gb": round(peak_mem_across_shards, 2),
                "elapsed_seconds": round(total_elapsed, 2),
                "shards": shard_summaries,
            }
            yield {
                "type": "done",
                "text": "".join(full_text_parts),
                "metrics": metrics,
            }
        finally:
            self._dispatch_reset_session(active_shards, session_id)
            for ver_w in session_verifiers.values():
                try:
                    ver_w.unload()
                except Exception:
                    pass
            session_verifiers.clear()

    def sandwich_privacy_summary(
        self,
        planned: list[ClusterNode] | None = None,
        total_layers: int = 0,
    ) -> dict[str, Any]:
        """Compute exact honest Sandwich Zero-Trust privacy telemetry for status APIs and UI."""
        nodes = planned if planned is not None else self.list_nodes(probe=False)
        online_remote = [
            n
            for n in nodes
            if (not n.is_local)
            and (n.status or "").lower() in _HEALTHY_STATUSES
            and n.node_id not in self._quarantined_peers
        ]
        is_sandwich = self.topology == "sandwich"
        sandwich_active = bool(is_sandwich and len(online_remote) >= 1)

        local_s = next((n for n in nodes if n.is_local and n.role == "sandwich_local"), None)
        middle_s = [n for n in nodes if (not n.is_local) and n.role == "middle" and n.layer_count > 0]

        eff_head = int(local_s.head_layers) if local_s is not None else int(self.head_layers)
        eff_tail = int(local_s.tail_layers) if local_s is not None else int(self.tail_layers)
        remote_mid_layers = sum(int(n.layer_count) for n in middle_s)
        local_layers = (eff_head + eff_tail) if local_s is not None else (
            sum(int(n.layer_count) for n in nodes if n.is_local)
        )

        if sandwich_active and total_layers > 0:
            offloaded_pct = round((100.0 * remote_mid_layers) / total_layers, 1)
        elif (not is_sandwich) and total_layers > 0 and len(online_remote) >= 1:
            remote_linear = sum(int(n.layer_count) for n in nodes if not n.is_local)
            offloaded_pct = round((100.0 * remote_linear) / total_layers, 1)
        else:
            offloaded_pct = 0.0

        # Plaintext is NEVER exposed in Sandwich mode or single-node local mode
        plaintext_exposed = bool((not is_sandwich) and len(online_remote) >= 1)
        personal_lora_local_only = bool(is_sandwich or len(online_remote) == 0)

        return {
            "enabled": is_sandwich,
            "active": sandwich_active,
            "plaintext_exposed": plaintext_exposed,
            "personal_lora_local_only": personal_lora_local_only,
            "head_layers": eff_head,
            "tail_layers": eff_tail,
            "local_layers": local_layers,
            "remote_middle_layers": remote_mid_layers,
            "offloaded_layer_pct": offloaded_pct,
        }

    def status(self, probe: bool = False) -> dict[str, Any]:
        """Build complete cluster telemetry & shard layout payload for `GET /api/cluster` and CLI."""
        nodes = self.list_nodes(probe=probe)
        active_model = self._loaded_cluster_model or self._active_model_path_from_store()
        total_layers = self._loaded_total_layers
        if total_layers <= 0 and active_model and not active_model.startswith(("ollama://", "openai://")):
            try:
                total_layers = inspect_model_total_layers(active_model)
            except Exception:
                total_layers = 0

        if total_layers > 0:
            node_copies = [ClusterNode(**asdict(n)) for n in nodes]
            if self.topology == "sandwich":
                planned = plan_sandwich_shards(
                    node_copies,
                    total_layers,
                    head_layers=self.head_layers,
                    tail_layers=self.tail_layers,
                )
            else:
                planned = plan_layer_shards(node_copies, total_layers)
        else:
            planned = [ClusterNode(**asdict(n)) for n in nodes]

        cap = estimate_cluster_capacity(planned)
        local_node_obj = next((n for n in planned if n.is_local), None)
        peer_objs = [n for n in planned if not n.is_local]
        online_shards = [n for n in planned if n.status in _HEALTHY_STATUSES or n.is_local]
        world_size = len(online_shards)
        active_multi = world_size >= 2

        tok = self._default_pairing_token()
        join_cmd = (
            f"morel shard --port {DEFAULT_SHARD_PORT} --token {tok}"
            if tok
            else f"morel shard --port {DEFAULT_SHARD_PORT}"
        )

        shard_plan = [
            {
                "node_id": n.node_id,
                "name": n.name or n.hostname,
                "hostname": n.hostname,
                "base_url": n.base_url,
                "accelerator": n.accelerator,
                "is_local": n.is_local,
                "role": n.role,
                "status": n.status,
                "effective_memory_gb": n.effective_memory_gb,
                "total_ram_gb": n.total_ram_gb,
                "available_ram_gb": n.available_ram_gb,
                "active_memory_gb": n.active_memory_gb,
                "latency_ms": n.latency_ms,
                "layer_start": n.layer_start,
                "layer_end": n.layer_end,
                "head_layers": n.head_layers,
                "tail_layers": n.tail_layers,
                "tail_layer_start": n.tail_layer_start,
                "tail_layer_end": n.tail_layer_end,
                "local_layer_indices": list(n.local_layer_indices),
                "layer_count": n.layer_count,
                "total_layers": total_layers,
                "share_pct": n.share_pct,
                "loaded_model": n.loaded_model,
            }
            for n in planned
            if n.layer_count > 0 or n.is_local or n.status in _HEALTHY_STATUSES
        ]

        sandwich_privacy = self.sandwich_privacy_summary(planned=planned, total_layers=total_layers)
        with self._lock:
            sc_run = int(self._spot_checks_total_run)
            sc_pass = int(self._spot_checks_total_passed)
            sc_fail = int(self._spot_checks_total_failed)
            q_peers = [dict(v) for v in self._quarantined_peers.values()]
            last_sc = dict(self._last_spot_check) if self._last_spot_check else None

        spot_check_info: dict[str, Any] = {
            "rate": float(self.spot_check_rate),
            "total_run": sc_run,
            "total_passed": sc_pass,
            "total_failed": sc_fail,
            "pass_rate": round((100.0 * sc_pass) / sc_run, 1) if sc_run > 0 else None,
            "quarantined_peers": q_peers,
            "quarantined_count": len(q_peers),
            "last_check": last_sc,
        }

        return {
            "enabled": True,
            "active": active_multi,
            "has_active_peers": active_multi,
            "world_size": world_size,
            "topology": self.topology,
            "sandwich_privacy": sandwich_privacy,
            "spot_check": spot_check_info,
            "pooled_memory_gb": cap["pooled_memory_gb"],
            "total_ram_gb": cap["total_ram_gb"],
            "available_ram_gb": cap["available_ram_gb"],
            "single_node_memory_gb": cap["single_node_memory_gb"],
            "memory_multiplier": cap["memory_multiplier"],
            "unlocked_model_class": cap["unlocked_model_class"],
            "recommended_cluster_model": cap["recommended_cluster_model"],
            "max_parameters_4bit_b": cap["max_parameters_4bit_b"],
            "beats_appliance_128gb": cap["beats_appliance_128gb"],
            "active_model_path": active_model,
            "loaded_cluster_model": self._loaded_cluster_model,
            "total_layers": total_layers,
            "local_node": local_node_obj.to_dict(redact_token=True) if local_node_obj else None,
            "peers": [p.to_dict(redact_token=True) for p in peer_objs],
            "nodes": [n.to_dict(redact_token=True) for n in planned],
            "shard_plan": shard_plan,
            "capacity": cap,
            "discovery_port": self.discovery_port,
            "discovery_active": self._discovery_running,
            "join_command": join_cmd,
        }

    # ---------- Opt-In UDP LAN Discovery Beacon (Port 7475) ----------

    def start_lan_discovery(self, port: int = DEFAULT_DISCOVERY_PORT, interval_seconds: float = 8.0) -> bool:
        """Start opt-in UDP LAN discovery listener & beacon on `port` (strictly LAN-only, never WAN)."""
        with self._lock:
            if self._discovery_running:
                return True
            self.discovery_port = int(port)
            self._discovery_stop.clear()
            self._discovery_running = True

        def _listener() -> None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if hasattr(socket, "SO_REUSEPORT"):
                    try:
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                    except OSError:
                        pass
                sock.bind(("", self.discovery_port))
                sock.settimeout(1.0)
                while not self._discovery_stop.is_set():
                    try:
                        raw, addr = sock.recvfrom(2048)
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    sender_ip = addr[0]
                    if not _is_private_or_loopback_host(sender_ip):
                        continue
                    if not raw.startswith(DISCOVERY_MAGIC + b"|"):
                        continue
                    try:
                        payload = json.loads(raw.split(b"|", 1)[1].decode("utf-8"))
                        remote_id = str(payload.get("node_id") or "")
                        shard_port = int(payload.get("port") or 0)
                        if not remote_id or remote_id == self.local_worker.node_id or shard_port <= 0:
                            continue
                        peer_url = f"http://{sender_ip}:{shard_port}"
                        with self._lock:
                            known = any(p.base_url == peer_url for p in self._peers.values())
                        if not known:
                            self.add_peer(
                                peer_url,
                                name=str(payload.get("hostname") or sender_ip),
                                auto_rebalance=False,
                            )
                    except Exception:
                        continue
            finally:
                try:
                    sock.close()
                except Exception:
                    pass

        def _broadcaster() -> None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                while not self._discovery_stop.is_set():
                    hw = profile_hardware()
                    if hw.lan_ip:
                        msg = DISCOVERY_MAGIC + b"|" + json.dumps(
                            {
                                "node_id": self.local_worker.node_id,
                                "hostname": hw.hostname,
                                "port": self.local_port,
                                "effective_memory_gb": hw.effective_ai_memory_gb,
                            },
                            separators=(",", ":"),
                        ).encode("utf-8")
                        try:
                            sock.sendto(msg, ("255.255.255.255", self.discovery_port))
                        except OSError:
                            pass
                    self._discovery_stop.wait(max(2.0, float(interval_seconds)))
            finally:
                try:
                    sock.close()
                except Exception:
                    pass

        t_listen = threading.Thread(target=_listener, name="morel-mesh-udp-listen", daemon=True)
        t_bcast = threading.Thread(target=_broadcaster, name="morel-mesh-udp-bcast", daemon=True)
        t_listen.start()
        t_bcast.start()
        with self._lock:
            self._discovery_threads = [t_listen, t_bcast]
        return True

    def stop_lan_discovery(self) -> None:
        with self._lock:
            if not self._discovery_running:
                return
            self._discovery_stop.set()
            threads = list(self._discovery_threads)
            self._discovery_threads = []
            self._discovery_running = False
        for t in threads:
            t.join(timeout=1.5)
