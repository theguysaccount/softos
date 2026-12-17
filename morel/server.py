"""FastAPI + SSE local personal AI appliance server (REST API, OpenAI-compatible /v1 API, live streaming, and bundled Web/PWA UI)."""

from __future__ import annotations

import asyncio
import datetime as dt
import inspect
import json
import os
import queue
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask

from morel import __version__
from morel import hardware as hw_mod
from morel.agent_loop import ReActAgent, build_context_evidence
from morel.apps import AppRouter
from morel.cartridges import install_cartridge, pack_cartridge
from morel.dreamer import DreamEngine
from morel.engine import LocalEngine
from morel.exchange import ReciprocalExchange
from morel.hardware import HARDWARE_TIERS, discover_local_models, profile_hardware
from morel.ingestor import WorldIngestor
from morel.proactive import ProactiveEngine
from morel.qr import render_qr_svg
from morel.store import MorelStore

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_MCP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    thread_id: str | None = None
    explicit_apps: list[str] = Field(default_factory=list)
    max_tokens: int = Field(default=512, ge=16, le=2048)
    temperature: float = Field(default=0.65, ge=0.0, le=1.5)
    use_adapter: bool = True
    agentic: bool = True
    max_steps: int = Field(default=4, ge=1, le=8)


class CompareRequest(BaseModel):
    message: str | None = None
    prompt: str | None = None
    explicit_apps: list[str] = Field(default_factory=list)
    max_tokens: int = Field(default=256, ge=16, le=2048)
    temperature: float = Field(default=0.3, ge=0.0, le=1.5)


class TeachRequest(BaseModel):
    user_prompt: str = Field(..., min_length=2)
    assistant_response: str = Field(..., min_length=2)
    source: str = "teach"
    system_note: str = ""
    context_text: str = ""


class DreamExampleUpdateRequest(BaseModel):
    user_prompt: str = Field(..., min_length=2)
    assistant_response: str = Field(..., min_length=2)
    context_text: str | None = None


class PreferencePairCreateRequest(BaseModel):
    prompt: str = Field(..., min_length=2)
    chosen: str = Field(..., min_length=1)
    rejected: str = Field(..., min_length=1)
    context_text: str = ""
    source: str = "convo-edit"


class PreferenceToggleRequest(BaseModel):
    included: bool | None = None


class ShardLoadRequest(BaseModel):
    model_path: str = Field(..., min_length=1)
    layer_start: int = Field(..., ge=0)
    layer_end: int = Field(..., ge=1)
    adapter_path: str | None = None
    max_kv_size: int | None = None
    role: str | None = None


class ShardResetRequest(BaseModel):
    session_id: str | None = None
    unload: bool = False


class ClusterPeerCreateRequest(BaseModel):
    base_url: str = Field(..., min_length=3)
    token: str | None = None
    name: str | None = None


class ClusterRebalanceRequest(BaseModel):
    model_path: str | None = None


class ClusterTopologyRequest(BaseModel):
    topology: str = Field(..., min_length=1)
    head_layers: int | None = Field(default=None, ge=1, le=32)
    tail_layers: int | None = Field(default=None, ge=1, le=32)
    spot_check_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class SpotCheckRequest(BaseModel):
    peer_id: str | None = None


class CartridgePackRequest(BaseModel):
    adapter_id: str | None = None
    name: str = Field(..., min_length=1, max_length=120)
    domain: str = Field(..., min_length=1, max_length=80)
    version: str = Field(default="1.0.0", min_length=1, max_length=32)
    author: str = Field(default="local", max_length=80)
    benchmarks: dict[str, Any] | None = None


class DreamDistillRequest(BaseModel):
    use_llm: bool = False


class SourceCreateRequest(BaseModel):
    path: str = Field(..., min_length=1)
    name: str | None = None


class DreamRunRequest(BaseModel):
    iters: int | None = Field(default=None, ge=4, le=200)
    target_model_path: str | None = None
    rebase: bool = False
    probe: bool = True


class SettingsUpdateRequest(BaseModel):
    updates: dict[str, Any]


class AppToggleRequest(BaseModel):
    enabled: bool


class ExampleToggleRequest(BaseModel):
    included: bool


class MCPServerCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    command: str = Field(..., min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    requires_network: bool = True
    enabled: bool = True


class ModelPullRequest(BaseModel):
    repo_id: str = Field(..., min_length=3)
    stream: bool = False
    activate: bool = False


class OpenAIChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "morel"
    messages: list[dict[str, Any]] = Field(..., min_length=1)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=8192)
    temperature: float = Field(default=0.65, ge=0.0, le=2.0)
    top_p: float = Field(default=0.92, ge=0.0, le=1.0)
    stop: str | list[str] | None = None
    stream: bool = False
    use_adapter: bool | None = None
    shield: bool = False
    shield_entities: list[str] | None = None
    upstream_url: str | None = None
    upstream_api_key: str | None = None


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _normalize_openai_messages(raw_messages: list[dict[str, Any]], default_system_prompt: str) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    has_system = False
    for item in raw_messages:
        role = str(item.get("role") or "user").strip().lower()
        if role == "developer":
            role = "system"
        if role == "system":
            has_system = True
        raw_content = item.get("content", "")
        if isinstance(raw_content, list):
            parts: list[str] = []
            for block in raw_content:
                if isinstance(block, dict):
                    if block.get("type") in {"text", "input_text"} and block.get("text"):
                        parts.append(str(block["text"]))
                elif isinstance(block, str):
                    parts.append(block)
            content = "\n".join(parts)
        else:
            content = str(raw_content or "")
        normalized.append({"role": role, "content": content})

    if not has_system and default_system_prompt.strip():
        normalized.insert(0, {"role": "system", "content": default_system_prompt})
    return normalized


def _get_suggested_sources(store: MorelStore) -> list[dict[str, Any]]:
    try:
        from morel.connectors import discover_suggested_sources

        return discover_suggested_sources(store=store)
    except Exception:
        return []


def _get_mcp_bridge(store: MorelStore, apps: AppRouter) -> Any:
    bridge = getattr(apps, "mcp_bridge", None)
    if bridge is not None:
        return bridge
    try:
        from morel.mcp_bridge import MCPBridge

        return MCPBridge(store)
    except Exception:
        return None


def _stream_chat_compat(
    engine: LocalEngine,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    use_adapter: bool = True,
    top_p: float = 0.92,
    stop: str | list[str] | None = None,
) -> Any:
    sig = inspect.signature(engine.stream_chat)
    kwargs: dict[str, Any] = {"max_tokens": max_tokens, "temperature": temperature}
    if "use_adapter" in sig.parameters:
        kwargs["use_adapter"] = use_adapter
    if "top_p" in sig.parameters:
        kwargs["top_p"] = top_p
    if "stop" in sig.parameters and stop is not None:
        kwargs["stop"] = stop
    return engine.stream_chat(messages, **kwargs)


def _generate_once_compat(
    engine: LocalEngine,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 256,
    temperature: float = 0.3,
    use_adapter: bool = True,
    top_p: float = 0.92,
    stop: str | list[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    if hasattr(engine, "generate_once"):
        sig = inspect.signature(engine.generate_once)
        kwargs: dict[str, Any] = {"max_tokens": max_tokens, "temperature": temperature}
        if "use_adapter" in sig.parameters:
            kwargs["use_adapter"] = use_adapter
        if "top_p" in sig.parameters:
            kwargs["top_p"] = top_p
        if "stop" in sig.parameters and stop is not None:
            kwargs["stop"] = stop
        return engine.generate_once(messages, **kwargs)

    parts: list[str] = []
    metrics: dict[str, Any] = {}
    for ev in _stream_chat_compat(
        engine,
        messages,
        max_tokens=max_tokens,
        temperature=temperature,
        use_adapter=use_adapter,
        top_p=top_p,
        stop=stop,
    ):
        etype = ev.get("type")
        if etype == "token":
            parts.append(str(ev.get("text", "")))
        elif etype == "done":
            metrics = dict(ev.get("metrics") or {})
        elif etype == "error":
            raise RuntimeError(str(ev.get("error") or "Local inference failed"))
    return "".join(parts).strip(), metrics


def _resolve_pairing_url(store: MorelStore, port: int, target: str) -> tuple[str, str]:
    hw = profile_hardware()
    token = str(store.get_setting("pairing_token", "") or "")
    suffix = f"/?token={token}" if token else "/"
    norm = (target or "lan").strip().lower()

    if norm == "tailscale":
        if hw.tailscale_ip:
            return f"http://{hw.tailscale_ip}:{port}{suffix}", "tailscale"
        if hw.lan_ip:
            return f"http://{hw.lan_ip}:{port}{suffix}", "lan"
        return f"http://127.0.0.1:{port}{suffix}", "local"

    if norm == "local":
        return f"http://127.0.0.1:{port}{suffix}", "local"

    if hw.lan_ip:
        return f"http://{hw.lan_ip}:{port}{suffix}", "lan"
    if hw.tailscale_ip:
        return f"http://{hw.tailscale_ip}:{port}{suffix}", "tailscale"
    return f"http://127.0.0.1:{port}{suffix}", "local"


def _extract_request_token(request: Request) -> str:
    auth_header = request.headers.get("Authorization", "")
    bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
    return (
        request.headers.get("X-SoftOS-Token")
        or request.headers.get("X-Morel-Token")
        or bearer
        or request.query_params.get("token")
        or ""
    ).strip()


def _attach_exchange_callbacks(cluster: Any, exchange: ReciprocalExchange | None) -> None:
    if cluster is None or exchange is None:
        return
    if hasattr(cluster, "set_callbacks"):
        try:
            cluster.set_callbacks(
                on_step_accounted=exchange.handle_step_accounted,
                on_ledger_event=exchange.handle_ledger_event,
            )
            return
        except Exception:
            pass
    if hasattr(cluster, "on_step_accounted"):
        setattr(cluster, "on_step_accounted", exchange.handle_step_accounted)
    if hasattr(cluster, "on_ledger_event"):
        setattr(cluster, "on_ledger_event", exchange.handle_ledger_event)


def _resolve_cluster_coordinator(
    store: MorelStore,
    engine: LocalEngine,
    port: int,
    exchange: ReciprocalExchange | None = None,
) -> Any:
    cluster = getattr(engine, "cluster", None)
    if cluster is not None:
        if hasattr(cluster, "set_local_port"):
            cluster.set_local_port(port)
        _attach_exchange_callbacks(cluster, exchange)
        return cluster
    try:
        from morel.cluster import ClusterCoordinator

        cluster = ClusterCoordinator(store, local_port=port)
        setattr(engine, "cluster", cluster)
        _attach_exchange_callbacks(cluster, exchange)
        return cluster
    except Exception:
        return None


def _fallback_cluster_status(store: MorelStore, engine: LocalEngine, port: int) -> dict[str, Any]:
    """Single-node fallback status payload if `morel.cluster` is unavailable."""
    hw = profile_hardware()
    token = str(store.get_setting("pairing_token", "") or "")
    active_model = engine.get_active_model_path()
    total_layers = 0
    if active_model and Path(active_model).is_dir():
        cfg_file = Path(active_model) / "config.json"
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8", errors="ignore"))
                total_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0)
            except Exception:
                total_layers = 0

    local_node = {
        "node_id": f"local_{hw.hostname.lower().replace('.', '_')[:24]}",
        "name": hw.hostname,
        "hostname": hw.hostname,
        "base_url": f"http://{hw.lan_ip or '127.0.0.1'}:{port}",
        "accelerator": hw.accelerator_name,
        "total_ram_gb": hw.total_ram_gb,
        "available_ram_gb": hw.available_ram_gb,
        "effective_memory_gb": hw.effective_ai_memory_gb,
        "is_local": True,
        "status": "ready",
        "latency_ms": 0.0,
        "layer_start": 0,
        "layer_end": total_layers,
        "layer_count": total_layers,
        "share_pct": 100.0,
        "loaded_model": active_model,
    }
    peers = store.list_cluster_peers()
    cap: dict[str, Any] = {}
    if hasattr(hw_mod, "estimate_cluster_capacity"):
        try:
            cap = hw_mod.estimate_cluster_capacity([local_node])
        except Exception:
            cap = {}
    pooled_gb = float(cap.get("pooled_memory_gb") or hw.effective_ai_memory_gb)
    unlocked = str(cap.get("unlocked_model_class") or ("32B" if hw.total_ram_gb >= 42 else "14B" if hw.total_ram_gb >= 22 else "8B"))
    rec_model = str(cap.get("recommended_cluster_model") or hw.tier.get("recommended_model_mlx") or "")
    join_cmd = f"morel shard --port 7476 --token {token}" if token else "morel shard --port 7476"
    topology = str(store.get_setting("cluster_topology", "linear") or "linear")
    head_layers = int(store.get_setting("sandwich_head_layers", 2) or 2)
    tail_layers = int(store.get_setting("sandwich_tail_layers", 2) or 2)
    spot_rate = float(store.get_setting("spot_check_rate", 0.02) or 0.02)
    return {
        "enabled": True,
        "world_size": 1,
        "has_active_peers": False,
        "topology": topology,
        "sandwich_privacy": {
            "enabled": topology == "sandwich",
            "active": False,
            "plaintext_exposed": False,
            "personal_lora_local_only": True,
            "head_layers": head_layers,
            "tail_layers": tail_layers,
            "local_layers": total_layers,
            "remote_middle_layers": 0,
            "offloaded_layer_pct": 0.0,
        },
        "spot_check": {
            "rate": spot_rate,
            "total_run": 0,
            "total_passed": 0,
            "total_failed": 0,
            "pass_rate": None,
            "quarantined_peers": [],
            "quarantined_count": 0,
            "last_check": None,
        },
        "pooled_memory_gb": pooled_gb,
        "total_ram_gb": hw.total_ram_gb,
        "unlocked_model_class": unlocked,
        "recommended_cluster_model": rec_model,
        "active_model_path": active_model,
        "total_layers": total_layers,
        "local_node": local_node,
        "peers": peers,
        "nodes": [local_node],
        "shard_plan": [local_node],
        "capacity": cap,
        "join_command": join_cmd,
    }


def create_app(
    home_dir: Path | None = None,
    port: int = 7474,
    shard_token: str | None = None,
) -> FastAPI:
    store = MorelStore(home_dir=home_dir)
    ingestor = WorldIngestor(store)
    apps = AppRouter(store)
    proactive = ProactiveEngine(store)
    engine = LocalEngine(store)
    dreamer = DreamEngine(store, engine, proactive)
    agent = ReActAgent(store, engine, apps)
    exchange = ReciprocalExchange(store)
    cluster = _resolve_cluster_coordinator(store, engine, port, exchange=exchange)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        store.ensure_default_thread()
        ingestor.start_background_watcher(interval_seconds=90)
        proactive.start_background_loop(interval_seconds=120)
        dreamer.start_nightly_scheduler()
        flashdrive_sync.start()
        proactive.refresh()
        yield
        if cluster is not None and hasattr(cluster, "stop_lan_discovery"):
            try:
                cluster.stop_lan_discovery()
            except Exception:
                pass
        flashdrive_sync.stop()
        dreamer.stop()
        proactive.stop()
        ingestor.stop()
        try:
            eval_harness.close()
        except Exception:
            pass
        try:
            flashdrive.close()
        except Exception:
            pass
        try:
            memory_ledger.close()
        except Exception:
            pass
        store.close()

    from morel.eval_harness import PersonalEvalHarness
    from morel.flashdrive import FlashdriveStore, FlashdriveSyncLoop
    from morel.memory_lineage import VersionedMemoryLedger
    from morel.pairing import PodPairingManager
    from morel.policy import (
        allowed_local_cors_origins,
        constant_time_token_equals,
        is_allowed_host_header,
        is_allowed_origin_header,
    )

    memory_ledger = VersionedMemoryLedger(store.home_dir / "memory_lineage.db")
    flashdrive = FlashdriveStore(store.home_dir, ledger=memory_ledger)
    flashdrive_sync = FlashdriveSyncLoop(
        flashdrive,
        interval_seconds=60,
        blind_drop_dir_getter=lambda: str(store.get_setting("flashdrive_blind_drop_dir", "") or ""),
    )
    eval_harness = PersonalEvalHarness(store.home_dir, ledger=memory_ledger)
    pairing = PodPairingManager()

    app = FastAPI(
        title="SoftOS Personal AI OS (Morel Runtime)",
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_local_cors_origins(port),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-SoftOS-Token", "X-Morel-Token", "X-SoftOS-Ring2-Shield", "X-SoftOS-Upstream-URL"],
    )

    # Hardened Host/Origin/Token boundary: blocks DNS-rebinding & cross-site browser exfiltration!
    @app.middleware("http")
    async def lan_auth_guard(request: Request, call_next: Any) -> Any:
        path = request.url.path
        remote_enabled = bool(store.get_setting("remote_access_enabled", False))

        # 1. Host header DNS-rebinding defense (blocks Host: evil.com hitting 127.0.0.1)
        if not is_allowed_host_header(
            request.headers.get("host"),
            remote_access_enabled=remote_enabled,
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": "Blocked by SoftOS Host-header DNS-rebinding protection."},
            )

        # 2. Browser Origin defense (blocks arbitrary websites from calling local APIs)
        origin = request.headers.get("origin")
        if origin and not is_allowed_origin_header(
            origin,
            port=port,
            remote_access_enabled=remote_enabled,
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": f"Blocked cross-origin browser request from `{origin}`."},
            )

        if path.startswith("/internal/shard"):
            expected_shard_tok = str(
                shard_token if shard_token is not None else (store.get_setting("pairing_token", "") or "")
            )
            provided_tok = _extract_request_token(request)
            if expected_shard_tok and not constant_time_token_equals(provided_tok, expected_shard_tok):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Invalid or missing SoftOS shard pairing token."},
                )
            return await call_next(request)

        client_host = request.client.host if request.client else "127.0.0.1"
        is_local = client_host in {"127.0.0.1", "::1", "localhost", "testclient"}

        # P2P Flashdrive peer routes enforce per-request Ed25519 signature + pod_id + timestamp
        if path.startswith("/api/flashdrive/p2p/"):
            if not is_local and not remote_enabled:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Remote/LAN access is disabled on this SoftOS node."},
                )
            return await call_next(request)

        # LAN Pairing bootstrap/bundle/complete routes enforce the single-use 256-bit pair_token
        if path in {"/api/pod/bootstrap", "/api/pod/bundle.tar.gz", "/api/pod/pair/complete"}:
            if not is_local and not remote_enabled:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Remote/LAN pairing is disabled on this SoftOS node."},
                )
            return await call_next(request)

        protected = path.startswith("/api/") or path.startswith("/v1/")
        if not is_local and protected:
            if not remote_enabled:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Remote/LAN access is disabled on this SoftOS node."},
                )
            expected = str(store.get_setting("pairing_token", ""))
            provided = _extract_request_token(request)
            if expected and not constant_time_token_equals(provided, expected):
                return JSONResponse(status_code=401, content={"detail": "Invalid SoftOS pairing token."})
        return await call_next(request)

    # Expose internals for tests and CLI
    app.state.store = store
    app.state.memory_ledger = memory_ledger
    app.state.flashdrive = flashdrive
    app.state.flashdrive_sync = flashdrive_sync
    app.state.eval_harness = eval_harness
    app.state.pairing = pairing
    app.state.ingestor = ingestor
    app.state.apps = apps
    app.state.proactive = proactive
    app.state.engine = engine
    app.state.dreamer = dreamer
    app.state.agent = agent
    app.state.exchange = exchange
    app.state.cluster = cluster
    app.state.shard_worker = getattr(cluster, "local_worker", None) if cluster is not None else None

    # ---------- System & Hardware Status ----------

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        hw = profile_hardware()
        settings = store.get_all_settings()
        models = [m.__dict__ for m in discover_local_models()]
        recommended_models = (
            hw_mod.get_recommended_models_catalog(hw)
            if hasattr(hw_mod, "get_recommended_models_catalog")
            else []
        )
        morning_briefing = (
            proactive.build_morning_briefing() if hasattr(proactive, "build_morning_briefing") else None
        )
        token = str(settings.get("pairing_token", "") or "")
        lan_url = f"http://{hw.lan_ip}:{port}/?token={token}" if hw.lan_ip else None
        ts_url = f"http://{hw.tailscale_ip}:{port}/?token={token}" if hw.tailscale_ip else None
        openai_endpoint = f"http://127.0.0.1:{port}/v1"
        cluster_obj = _resolve_cluster_coordinator(store, engine, port, exchange=exchange)
        cluster_status = (
            cluster_obj.status(probe=False)
            if cluster_obj is not None and hasattr(cluster_obj, "status")
            else _fallback_cluster_status(store, engine, port)
        )
        return {
            "version": __version__,
            "home_dir": str(store.home_dir),
            "hardware": hw.to_dict(),
            "hardware_tiers": [t.__dict__ for t in HARDWARE_TIERS],
            "engine": engine.status(),
            "cluster": cluster_status,
            "models": models,
            "recommended_models": recommended_models,
            "morning_briefing": morning_briefing,
            "openai_endpoint": openai_endpoint,
            "counts": store.summary_counts(),
            "settings": settings,
            "dream_running": dreamer.is_running,
            "remote": {
                "enabled": bool(settings.get("remote_access_enabled", False)),
                "lan_url": lan_url,
                "tailscale_url": ts_url,
                "local_url": f"http://127.0.0.1:{port}",
                "openai_endpoint": openai_endpoint,
            },
        }

    @app.post("/api/settings")
    def update_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
        model_changed = False
        for k, v in req.updates.items():
            if k == "active_model_path" and v != store.get_setting("active_model_path"):
                model_changed = True
            store.set_setting(k, v)
        if model_changed:
            engine.invalidate()
        return {"ok": True, "settings": store.get_all_settings(), "engine": engine.status()}

    @app.get("/api/network-audit")
    def get_network_audit() -> dict[str, Any]:
        return {
            "air_gapped": bool(store.get_setting("air_gapped", True)),
            "events": store.list_network_audit(limit=50),
        }

    @app.get("/api/pairing/qr.svg")
    def get_pairing_qr_svg(target: str = "lan") -> Response:
        url, resolved_target = _resolve_pairing_url(store, port, target)
        svg = render_qr_svg(url, border=4, scale=8, fg="#0B0C10", bg="#FFFFFF")
        return Response(
            content=svg,
            media_type="image/svg+xml",
            headers={
                "Cache-Control": "no-store",
                "X-Morel-Pairing-Target": resolved_target,
            },
        )

    # ---------- Model Catalog & Local Puller ----------

    @app.get("/api/models/catalog")
    def get_models_catalog() -> dict[str, Any]:
        hw = profile_hardware()
        catalog = (
            hw_mod.get_recommended_models_catalog(hw)
            if hasattr(hw_mod, "get_recommended_models_catalog")
            else []
        )
        return {
            "air_gapped": bool(store.get_setting("air_gapped", True)),
            "hardware_tier": hw.tier,
            "catalog": catalog,
            "installed": [m.__dict__ for m in discover_local_models()],
        }

    @app.post("/api/models/pull")
    async def pull_model(req: ModelPullRequest, request: Request) -> Any:
        repo_id = req.repo_id.strip()
        if not _REPO_ID_RE.match(repo_id):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid Hugging Face repo_id `{repo_id}`. Expected format `org/model-name`.",
            )

        air_gapped = bool(store.get_setting("air_gapped", True))
        if air_gapped:
            store.log_network_event(
                target=f"huggingface://{repo_id}",
                app_id="model_pull",
                allowed=False,
                reason="Blocked by Air-Gap Mode",
            )
            raise HTTPException(
                status_code=403,
                detail=f"Air-Gap Mode is active: blocked outbound Hugging Face model download for `{repo_id}`.",
            )

        if not hasattr(hw_mod, "pull_hf_model"):
            raise HTTPException(status_code=501, detail="Model puller is not available in this build.")

        store.log_network_event(
            target=f"huggingface://{repo_id}",
            app_id="model_pull",
            allowed=True,
            reason="User requested model download with Air-Gap OFF",
        )

        wants_sse = req.stream or "text/event-stream" in request.headers.get("accept", "").lower()
        if wants_sse:
            async def _sse_pull() -> AsyncIterator[str]:
                loop = asyncio.get_running_loop()
                q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

                def _on_progress(payload: dict[str, Any]) -> None:
                    loop.call_soon_threadsafe(q.put_nowait, {"type": "progress", **payload})

                def _worker() -> None:
                    try:
                        local_path = hw_mod.pull_hf_model(repo_id, on_progress=_on_progress, air_gapped=False)
                        if req.activate and local_path:
                            store.set_setting("active_model_path", local_path)
                            engine.invalidate()
                        loop.call_soon_threadsafe(
                            q.put_nowait,
                            {
                                "type": "done",
                                "ok": True,
                                "repo_id": repo_id,
                                "path": local_path,
                                "models": [m.__dict__ for m in discover_local_models()],
                            },
                        )
                    except Exception as exc:
                        loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "error": str(exc)})
                    finally:
                        loop.call_soon_threadsafe(q.put_nowait, None)

                loop.run_in_executor(None, _worker)
                while True:
                    ev = await q.get()
                    if ev is None:
                        break
                    yield f"data: {json.dumps(ev)}\n\n"

            return StreamingResponse(
                _sse_pull(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            local_path = await asyncio.to_thread(hw_mod.pull_hf_model, repo_id, None, air_gapped=False)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Model pull failed: {exc}") from exc

        if req.activate and local_path:
            store.set_setting("active_model_path", local_path)
            engine.invalidate()

        return {
            "ok": True,
            "repo_id": repo_id,
            "path": local_path,
            "models": [m.__dict__ for m in discover_local_models()],
        }

    # ---------- Home (Proactive Feed + Morning Briefing + Suggested Sources) ----------

    @app.get("/api/home")
    def get_home() -> dict[str, Any]:
        proactive.refresh()
        briefing = proactive.build_morning_briefing() if hasattr(proactive, "build_morning_briefing") else None
        suggested_sources = _get_suggested_sources(store)
        return {
            "cards": store.list_proactive_cards(limit=30),
            "counts": store.summary_counts(),
            "recent_dream": (store.list_dream_runs(limit=1) or [None])[0],
            "active_adapter": store.get_active_adapter(),
            "briefing": briefing,
            "suggested_sources": suggested_sources,
        }

    @app.post("/api/home/cards/{card_id}/dismiss")
    def dismiss_card(card_id: str) -> dict[str, Any]:
        return {"ok": store.dismiss_proactive_card(card_id)}

    # ---------- Convo (Continuous Stream + Streaming Local Inference + Base-vs-LoRA Compare) ----------

    @app.get("/api/convo")
    def get_convo(thread_id: str | None = None) -> dict[str, Any]:
        threads = store.list_threads()
        active_thread = None
        if thread_id:
            active_thread = next((t for t in threads if t["id"] == thread_id), None)
        if not active_thread:
            active_thread = threads[0] if threads else store.ensure_default_thread()
            threads = store.list_threads()
        return {
            "threads": threads,
            "active_thread": active_thread,
            "messages": store.get_messages(active_thread["id"], limit=120),
        }

    @app.post("/api/convo/new")
    def create_convo(title: str = "New Stream") -> dict[str, Any]:
        t = store.create_thread(title=title)
        return {"thread": t, "threads": store.list_threads()}

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        thread_id = req.thread_id or store.ensure_default_thread()["id"]
        prior_history = store.get_messages(thread_id, limit=14)
        user_msg = store.add_message(thread_id, "user", req.message.strip())

        if req.agentic:
            async def agentic_event_generator() -> AsyncIterator[str]:
                loop = asyncio.get_running_loop()
                q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

                def _producer() -> None:
                    try:
                        for ev in agent.stream_turn(
                            req.message,
                            history=prior_history,
                            explicit_apps=req.explicit_apps,
                            max_steps=req.max_steps,
                            max_tokens=req.max_tokens,
                            temperature=req.temperature,
                            use_adapter=req.use_adapter,
                        ):
                            loop.call_soon_threadsafe(q.put_nowait, ev)
                    except Exception as exc:
                        loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "error": str(exc)})
                    finally:
                        loop.call_soon_threadsafe(q.put_nowait, None)

                loop.run_in_executor(None, _producer)

                meta_sent = False
                while True:
                    ev = await q.get()
                    if ev is None:
                        break
                    etype = ev.get("type")
                    if etype == "pre_grounding":
                        meta_sent = True
                        yield (
                            "data: "
                            + json.dumps(
                                {
                                    "type": "meta",
                                    "thread_id": thread_id,
                                    "user_message": user_msg,
                                    "tool_calls": ev.get("tool_calls", []),
                                    "citations": ev.get("citations", []),
                                    "use_adapter": req.use_adapter,
                                    "agentic": True,
                                }
                            )
                            + "\n\n"
                        )
                    elif etype == "agent_step":
                        if not meta_sent:
                            meta_sent = True
                            yield (
                                "data: "
                                + json.dumps(
                                    {
                                        "type": "meta",
                                        "thread_id": thread_id,
                                        "user_message": user_msg,
                                        "tool_calls": [],
                                        "citations": [],
                                        "use_adapter": req.use_adapter,
                                        "agentic": True,
                                    }
                                )
                                + "\n\n"
                            )
                        yield f"data: {json.dumps(ev)}\n\n"
                    elif etype == "token":
                        yield f"data: {json.dumps(ev)}\n\n"
                    elif etype == "agent_done":
                        final_text = str(ev.get("text") or "").strip()
                        all_tool_calls = list(ev.get("tool_calls") or [])
                        all_citations = list(ev.get("citations") or [])
                        all_steps = list(ev.get("agent_steps") or [])
                        context_evidence = str(ev.get("context_evidence") or "")
                        final_metrics = dict(ev.get("metrics") or {})
                        assistant_msg = store.add_message(
                            thread_id,
                            "assistant",
                            final_text,
                            tool_calls=all_tool_calls,
                            citations=all_citations,
                            metrics=final_metrics,
                            context_evidence=context_evidence,
                            agent_steps=all_steps,
                        )
                        try:
                            ingestor.ingest_conversation_turn(req.message, final_text, thread_id)
                            proactive.refresh()
                        except Exception:
                            pass
                        yield (
                            "data: "
                            + json.dumps(
                                {
                                    "type": "done",
                                    "message": assistant_msg,
                                    "metrics": final_metrics,
                                    "agent_steps": all_steps,
                                }
                            )
                            + "\n\n"
                        )
                    elif etype == "error":
                        yield f"data: {json.dumps(ev)}\n\n"

            return StreamingResponse(
                agentic_event_generator(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        # Legacy single-pass non-agentic mode (`agentic=False`)
        tool_executions, citations = apps.execute_selected(req.message, explicit_apps=req.explicit_apps)

        sys_prompt = str(store.get_setting("system_prompt", "You are Morel, a private personal AI computer."))
        adapter = store.get_active_adapter()
        if req.use_adapter and adapter:
            sys_prompt += f"\n[Active Personal LoRA Adapter: {adapter['name']}]"

        if tool_executions:
            obs_blocks = []
            for ex in tool_executions:
                obs_blocks.append(
                    f"[App: {ex['name']} ({ex['status']})]\n{json.dumps(ex['output'], ensure_ascii=False)[:1800]}"
                )
            sys_prompt += "\n\nLocal tool observations (use these real facts directly, never fabricate):\n" + "\n\n".join(obs_blocks)

        history = store.get_messages(thread_id, limit=14)
        chat_messages = [{"role": "system", "content": sys_prompt}]
        for m in history[-10:]:
            chat_messages.append({"role": m["role"], "content": m["content"]})

        async def event_generator() -> AsyncIterator[str]:
            yield f"data: {json.dumps({'type': 'meta', 'thread_id': thread_id, 'user_message': user_msg, 'tool_calls': tool_executions, 'citations': citations, 'use_adapter': req.use_adapter, 'agentic': False})}\n\n"

            loop = asyncio.get_running_loop()
            q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

            def _producer() -> None:
                try:
                    for ev in _stream_chat_compat(
                        engine,
                        chat_messages,
                        max_tokens=req.max_tokens,
                        temperature=req.temperature,
                        use_adapter=req.use_adapter,
                    ):
                        loop.call_soon_threadsafe(q.put_nowait, ev)
                except Exception as exc:
                    loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "error": str(exc)})
                finally:
                    loop.call_soon_threadsafe(q.put_nowait, None)

            loop.run_in_executor(None, _producer)

            collected: list[str] = []
            final_metrics: dict[str, Any] = {}
            while True:
                ev = await q.get()
                if ev is None:
                    break
                if ev["type"] == "token":
                    collected.append(ev["text"])
                    yield f"data: {json.dumps(ev)}\n\n"
                elif ev["type"] == "done":
                    final_metrics = ev.get("metrics", {})
                    full_text = "".join(collected).strip()
                    ctx_ev = build_context_evidence(tool_executions, citations)
                    assistant_msg = store.add_message(
                        thread_id,
                        "assistant",
                        full_text,
                        tool_calls=tool_executions,
                        citations=citations,
                        metrics=final_metrics,
                        context_evidence=ctx_ev,
                    )
                    try:
                        ingestor.ingest_conversation_turn(req.message, full_text, thread_id)
                        proactive.refresh()
                    except Exception:
                        pass
                    yield f"data: {json.dumps({'type': 'done', 'message': assistant_msg, 'metrics': final_metrics})}\n\n"
                elif ev["type"] == "error":
                    yield f"data: {json.dumps(ev)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/chat/compare")
    async def chat_compare(req: CompareRequest) -> dict[str, Any]:
        prompt_text = (req.message or req.prompt or "").strip()
        if not prompt_text:
            raise HTTPException(status_code=400, detail="Provide a non-empty `message` or `prompt` to compare.")

        sys_prompt = str(store.get_setting("system_prompt", "You are Morel, a private personal AI computer."))
        if req.explicit_apps:
            tool_executions, _ = apps.execute_selected(prompt_text, explicit_apps=req.explicit_apps)
            if tool_executions:
                obs_blocks = [
                    f"[App: {ex['name']} ({ex['status']})]\n{json.dumps(ex['output'], ensure_ascii=False)[:1800]}"
                    for ex in tool_executions
                ]
                sys_prompt += "\n\nLocal tool observations:\n" + "\n\n".join(obs_blocks)

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt_text},
        ]

        def _run_compare() -> dict[str, Any]:
            if hasattr(engine, "compare_base_vs_adapter"):
                res = engine.compare_base_vs_adapter(
                    messages,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                )
                return {"prompt": prompt_text, **res}

            adapter = store.get_active_adapter()
            base_text, base_metrics = _generate_once_compat(
                engine,
                messages,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                use_adapter=False,
            )
            adapted_text, adapted_metrics = _generate_once_compat(
                engine,
                messages,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                use_adapter=True,
            )
            return {
                "prompt": prompt_text,
                "base": {"text": base_text, "metrics": base_metrics},
                "adapted": {"text": adapted_text, "metrics": adapted_metrics},
                "adapter_name": adapter["name"] if adapter else None,
                "adapter_id": adapter["id"] if adapter else None,
                "has_adapter": bool(adapter),
            }

        try:
            return await asyncio.to_thread(_run_compare)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    # ---------- World Map, Node Neighborhood & Watched Local Sources ----------

    @app.get("/api/map")
    def get_map(q: str = "") -> dict[str, Any]:
        graph = store.get_world_graph(limit_nodes=120)
        hits = store.search_world(q, limit=12) if q.strip() else []
        return {
            "graph": graph,
            "sources": store.list_sources(),
            "search_query": q,
            "search_results": hits,
        }

    @app.get("/api/map/node/{entity_id}")
    def get_map_node(entity_id: str) -> dict[str, Any]:
        data = store.get_node_neighborhood(entity_id)
        if not data or not data.get("found"):
            raise HTTPException(status_code=404, detail=f"Entity not found: {entity_id}")
        fp = data.get("file_preview")
        preview_text = fp.get("snippet") if isinstance(fp, dict) else (fp if isinstance(fp, str) else None)
        return {
            **data,
            "node": data.get("entity"),
            "preview": preview_text,
            "source_ref": (data.get("entity") or {}).get("source_ref", ""),
        }

    @app.get("/api/sources/suggestions")
    def get_source_suggestions() -> dict[str, Any]:
        return {"suggestions": _get_suggested_sources(store)}

    @app.post("/api/sources")
    def add_source(req: SourceCreateRequest) -> dict[str, Any]:
        p = Path(req.path).expanduser().resolve()
        if not p.exists():
            raise HTTPException(status_code=400, detail=f"Path does not exist: {p}")
        src = store.add_source(str(p), kind="folder" if p.is_dir() else "file", name=req.name)
        report = ingestor.scan_source(src)
        proactive.refresh([report])
        return {"source": src, "scan_report": report, "graph_stats": store.get_world_graph()["stats"]}

    @app.delete("/api/sources/{source_id}")
    def remove_source(source_id: str) -> dict[str, Any]:
        return {"ok": store.delete_source(source_id)}

    @app.post("/api/sources/scan")
    def rescan_sources() -> dict[str, Any]:
        reports = ingestor.scan_all()
        proactive.refresh(reports)
        return {"reports": reports, "graph_stats": store.get_world_graph()["stats"]}

    # ---------- Modular Apps / Toolboxes & Stdio MCP Servers ----------

    @app.get("/api/apps")
    def list_apps() -> dict[str, Any]:
        apps.reload_user_plugins()
        return {
            "apps": apps.list_apps(),
            "plugins_dir": str(store.home_dir / "apps"),
        }

    @app.post("/api/apps/{app_id}/toggle")
    def toggle_app(app_id: str, req: AppToggleRequest) -> dict[str, Any]:
        store.set_app_enabled(app_id, req.enabled)
        return {"ok": True, "apps": apps.list_apps()}

    @app.get("/api/mcp")
    def list_mcp_servers() -> dict[str, Any]:
        bridge = _get_mcp_bridge(store, apps)
        servers = bridge.list_servers() if bridge is not None else store.list_mcp_servers()
        return {
            "servers": servers,
            "config_path": str(store.home_dir / "mcp.json"),
        }

    @app.post("/api/mcp")
    def add_mcp_server(req: MCPServerCreateRequest) -> dict[str, Any]:
        clean_name = req.name.strip()
        if not _MCP_NAME_RE.match(clean_name):
            raise HTTPException(
                status_code=400,
                detail="MCP server name must start with an alphanumeric character and use only letters, digits, '.', '_', or '-'.",
            )
        bridge = _get_mcp_bridge(store, apps)
        if bridge is not None:
            server = bridge.register_server(
                name=clean_name,
                command=req.command.strip(),
                args=req.args,
                env=req.env,
                requires_network=req.requires_network,
                enabled=req.enabled,
            )
            servers = bridge.list_servers()
        else:
            server = store.upsert_mcp_server(
                name=clean_name,
                command=req.command.strip(),
                args=req.args,
                env=req.env,
                requires_network=req.requires_network,
                enabled=req.enabled,
            )
            servers = store.list_mcp_servers()
        return {"ok": True, "server": server, "servers": servers}

    @app.delete("/api/mcp/{name}")
    def delete_mcp_server(name: str) -> dict[str, Any]:
        bridge = _get_mcp_bridge(store, apps)
        if bridge is not None:
            ok = bridge.remove_server(name)
            servers = bridge.list_servers()
        else:
            ok = store.delete_mcp_server(name)
            servers = store.list_mcp_servers()
        return {"ok": ok, "servers": servers}

    @app.post("/api/mcp/{name}/probe")
    async def probe_mcp_server(name: str) -> dict[str, Any]:
        bridge = _get_mcp_bridge(store, apps)
        if bridge is None:
            raise HTTPException(status_code=501, detail="MCPBridge is not available in this build.")
        existing = bridge.get_server(name)
        if not existing:
            raise HTTPException(status_code=404, detail=f"MCP server not found: {name}")
        result = await asyncio.to_thread(bridge.probe_server, name)
        return {**result, "servers": bridge.list_servers()}

    # ---------- Mycelium Distributed Silicon Cluster + Internal Shard Worker Routes ----------

    def _ensure_shard_worker() -> Any:
        if app.state.shard_worker is not None:
            return app.state.shard_worker
        c_obj = _resolve_cluster_coordinator(store, engine, port, exchange=exchange)
        if c_obj is not None:
            app.state.cluster = c_obj
            worker = getattr(c_obj, "local_worker", None)
            if worker is not None:
                app.state.shard_worker = worker
                return worker
        try:
            from morel.cluster import MLXShardWorker

            worker = MLXShardWorker()
            app.state.shard_worker = worker
            return worker
        except Exception:
            return None

    @app.get("/internal/shard/health")
    def internal_shard_health() -> dict[str, Any]:
        worker = _ensure_shard_worker()
        if worker is not None and hasattr(worker, "health"):
            return worker.health()
        hw = profile_hardware()
        return {
            "ok": True,
            "status": "idle",
            "hostname": hw.hostname,
            "accelerator": hw.accelerator_name,
            "total_ram_gb": hw.total_ram_gb,
            "available_ram_gb": hw.available_ram_gb,
            "effective_memory_gb": hw.effective_ai_memory_gb,
            "loaded_model": None,
            "layer_start": 0,
            "layer_end": 0,
        }

    @app.post("/internal/shard/load")
    async def internal_shard_load(req: ShardLoadRequest) -> dict[str, Any]:
        worker = _ensure_shard_worker()
        if worker is None or not hasattr(worker, "load_shard"):
            raise HTTPException(status_code=501, detail="MLXShardWorker is not available on this host.")
        try:
            sig = inspect.signature(worker.load_shard)
            kwargs: dict[str, Any] = {}
            if "adapter_path" in sig.parameters:
                kwargs["adapter_path"] = req.adapter_path
            if "max_kv_size" in sig.parameters and req.max_kv_size is not None:
                kwargs["max_kv_size"] = req.max_kv_size
            if "role" in sig.parameters and req.role is not None:
                kwargs["role"] = req.role
            res = await asyncio.to_thread(
                worker.load_shard,
                req.model_path,
                req.layer_start,
                req.layer_end,
                **kwargs,
            )
            return {"ok": True, **(res if isinstance(res, dict) else {})}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Shard load failed: {exc}") from exc

    @app.post("/internal/shard/forward")
    async def internal_shard_forward(request: Request) -> Response:
        worker = _ensure_shard_worker()
        if worker is None or not hasattr(worker, "forward_step"):
            raise HTTPException(status_code=501, detail="MLXShardWorker is not available on this host.")
        payload = await request.body()
        if not payload:
            raise HTTPException(status_code=400, detail="Empty binary tensor frame payload.")
        session_id = (
            request.headers.get("X-Morel-Session")
            or request.query_params.get("session_id")
            or "default"
        )
        try:
            out_bytes = await asyncio.to_thread(worker.forward_step, session_id, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Shard forward failed: {exc}") from exc
        try:
            l_cnt = int(getattr(worker, "layer_count", 0) or 0)
            if l_cnt > 0:
                tok_cnt = 1
                try:
                    from morel.cluster import unpack_tensor_frame

                    in_meta, _ = unpack_tensor_frame(payload)
                    shape = in_meta.get("shape")
                    if isinstance(shape, list) and len(shape) >= 2 and int(shape[1]) > 0:
                        tok_cnt = int(shape[1])
                except Exception:
                    tok_cnt = 1
                peer_id = (
                    request.headers.get("X-Morel-Peer")
                    or (request.client.host if request.client else "remote-peer")
                )
                exchange.record_compute(
                    peer_id=str(peer_id),
                    peer_name=str(peer_id),
                    direction="earned",
                    layer_tokens=l_cnt * tok_cnt,
                    reason=f"served remote shard forward ({l_cnt} layers x {tok_cnt} tokens)",
                )
        except Exception:
            pass
        return Response(content=out_bytes, media_type="application/octet-stream")

    @app.post("/internal/shard/reset")
    async def internal_shard_reset(req: ShardResetRequest | None = Body(default=None)) -> dict[str, Any]:
        worker = _ensure_shard_worker()
        if worker is None:
            return {"ok": True}
        if req is not None and req.unload and hasattr(worker, "unload"):
            await asyncio.to_thread(worker.unload)
            return {"ok": True, "unloaded": True}
        if hasattr(worker, "reset_session"):
            sid = req.session_id if req is not None else None
            res = await asyncio.to_thread(worker.reset_session, sid)
            return {"ok": True, **(res if isinstance(res, dict) else {})}
        return {"ok": True}

    @app.get("/api/cluster")
    async def get_cluster_status(probe: bool = False) -> dict[str, Any]:
        c_obj = _resolve_cluster_coordinator(store, engine, port, exchange=exchange)
        if c_obj is not None and hasattr(c_obj, "status"):
            app.state.cluster = c_obj
            return await asyncio.to_thread(c_obj.status, probe)
        return _fallback_cluster_status(store, engine, port)

    @app.post("/api/cluster/topology")
    async def set_cluster_topology(req: ClusterTopologyRequest) -> dict[str, Any]:
        topology = req.topology.strip().lower()
        if topology not in {"linear", "sandwich"}:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid topology `{req.topology}`; expected `sandwich` or `linear`.",
            )
        head_layers = (
            int(req.head_layers)
            if req.head_layers is not None
            else int(store.get_setting("sandwich_head_layers", 2) or 2)
        )
        tail_layers = (
            int(req.tail_layers)
            if req.tail_layers is not None
            else int(store.get_setting("sandwich_tail_layers", 2) or 2)
        )
        spot_rate = (
            float(req.spot_check_rate)
            if req.spot_check_rate is not None
            else float(store.get_setting("spot_check_rate", 0.02) or 0.02)
        )

        store.set_setting("cluster_topology", topology)
        store.set_setting("sandwich_head_layers", head_layers)
        store.set_setting("sandwich_tail_layers", tail_layers)
        store.set_setting("spot_check_rate", spot_rate)

        c_obj = _resolve_cluster_coordinator(store, engine, port, exchange=exchange)
        if c_obj is not None and hasattr(c_obj, "set_topology"):
            app.state.cluster = c_obj
            sig = inspect.signature(c_obj.set_topology)
            kwargs: dict[str, Any] = {}
            if "head_layers" in sig.parameters:
                kwargs["head_layers"] = head_layers
            if "tail_layers" in sig.parameters:
                kwargs["tail_layers"] = tail_layers
            if "spot_check_rate" in sig.parameters:
                kwargs["spot_check_rate"] = spot_rate
            if "rebalance" in sig.parameters:
                kwargs["rebalance"] = bool(c_obj.has_active_peers(probe_if_stale=False))
            try:
                cluster_payload = await asyncio.to_thread(c_obj.set_topology, topology, **kwargs)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception:
                cluster_payload = await asyncio.to_thread(c_obj.status, False)
        elif c_obj is not None and hasattr(c_obj, "status"):
            cluster_payload = await asyncio.to_thread(c_obj.status, False)
        else:
            cluster_payload = _fallback_cluster_status(store, engine, port)

        return {
            "ok": True,
            "topology": topology,
            "head_layers": head_layers,
            "tail_layers": tail_layers,
            "spot_check_rate": spot_rate,
            "cluster": cluster_payload,
        }

    # ---------- Reciprocal Compute Credit Exchange & Spot-Check Verification ----------

    @app.get("/api/exchange/ledger")
    def get_exchange_ledger() -> dict[str, Any]:
        return exchange.summary()

    @app.post("/api/exchange/spot-check")
    async def run_exchange_spot_check(
        req: SpotCheckRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        c_obj = _resolve_cluster_coordinator(store, engine, port, exchange=exchange)
        target_peer = req.peer_id if req is not None else None

        if c_obj is None or not hasattr(c_obj, "run_spot_check"):
            return {
                "ok": False,
                "result": {
                    "passed": None,
                    "skipped": True,
                    "peer_id": target_peer or "",
                    "peer_name": "",
                    "layer_start": 0,
                    "layer_end": 0,
                    "cos_sim": None,
                    "max_abs_err": None,
                    "quarantined": False,
                    "reason": "Cluster spot-check verifier is not available.",
                },
                "ledger": exchange.summary(),
            }

        before_count = len(store.list_credit_entries())
        try:
            result = await asyncio.to_thread(c_obj.run_spot_check, target_peer)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Spot-check execution failed: {exc}") from exc

        if not isinstance(result, dict):
            result = {"passed": None, "skipped": True, "reason": "Empty spot-check result."}

        passed_val = result.get("passed")
        skipped = bool(result.get("skipped")) or passed_val is None
        after_count = len(store.list_credit_entries())

        # Guarantee exact-once ledger recording even if coordinator callback did not fire
        if not skipped and after_count == before_count:
            exchange.handle_ledger_event(result)

        return {
            "ok": not skipped,
            "result": result,
            "ledger": exchange.summary(),
        }

    # ---------- Signed Hive Cartridges (.morel-cartridge.zip) ----------

    @app.get("/api/cartridges")
    def list_cartridges() -> dict[str, Any]:
        return {
            "cartridges": store.list_cartridges(),
            "active_adapter": store.get_active_adapter(),
        }

    @app.post("/api/cartridges/pack")
    async def api_pack_cartridge(req: CartridgePackRequest) -> dict[str, Any]:
        adp = (
            store.get_adapter(req.adapter_id)
            if req.adapter_id
            else store.get_active_adapter()
        )
        if adp is None:
            raise HTTPException(
                status_code=400,
                detail="No active or specified LoRA adapter available to pack into a cartridge.",
            )
        adapter_dir = Path(str(adp["path"])).expanduser().resolve()
        if not (adapter_dir / "adapters.safetensors").is_file():
            raise HTTPException(
                status_code=400,
                detail=f"Adapter weights missing on disk at {adapter_dir}.",
            )

        real_benchmarks: dict[str, Any] = {}
        if adp.get("val_loss") is not None:
            real_benchmarks["val_loss"] = float(adp["val_loss"])
        if adp.get("dream_run_id"):
            run = store.get_dream_run(str(adp["dream_run_id"]))
            if run:
                if run.get("initial_val_loss") is not None:
                    real_benchmarks["initial_val_loss"] = float(run["initial_val_loss"])
                if run.get("final_val_loss") is not None:
                    real_benchmarks["final_val_loss"] = float(run["final_val_loss"])
                cm = run.get("consolidation_metrics")
                if isinstance(cm, dict):
                    for k in (
                        "zero_ctx_nll_before",
                        "zero_ctx_nll_after",
                        "zero_ctx_nll_delta",
                        "orpo_margin_before",
                        "orpo_margin_after",
                    ):
                        if cm.get(k) is not None:
                            real_benchmarks[k] = cm[k]
                real_benchmarks["pii_redacted"] = int(run.get("pii_redacted") or 0)
                real_benchmarks["zero_pii_attested"] = True
        if isinstance(req.benchmarks, dict):
            real_benchmarks.update(req.benchmarks)

        exports_dir = store.home_dir / "cartridges" / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        tmp_zip = exports_dir / f"tmp_{uuid.uuid4().hex[:12]}.morel-cartridge.zip"
        signing_key = str(store.get_setting("exchange_signing_secret", "") or "").strip() or None

        try:
            packed = await asyncio.to_thread(
                pack_cartridge,
                adapter_dir,
                tmp_zip,
                name=req.name,
                domain=req.domain,
                version=req.version,
                author=req.author,
                base_model=str(adp.get("base_model") or engine.get_active_model_path() or ""),
                benchmarks=real_benchmarks,
                signing_key=signing_key,
            )
            final_zip = exports_dir / f"{packed['id']}.morel-cartridge.zip"
            tmp_zip.replace(final_zip)
            packed["zip_path"] = str(final_zip)
            download_url = f"/api/cartridges/{packed['id']}/download"
            packed["download_url"] = download_url
            return {
                "ok": True,
                "cartridge": packed,
                "download_url": download_url,
                "zip_path": str(final_zip),
            }
        except (FileNotFoundError, ValueError) as exc:
            _safe_unlink(tmp_zip)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            _safe_unlink(tmp_zip)
            raise HTTPException(status_code=500, detail=f"Failed to pack cartridge: {exc}") from exc

    @app.get("/api/cartridges/{cartridge_id}/download")
    def api_download_cartridge(cartridge_id: str) -> FileResponse:
        if not _SAFE_ID_RE.match(cartridge_id):
            raise HTTPException(status_code=400, detail="Invalid cartridge id.")
        cartridges_root = (store.home_dir / "cartridges").resolve()
        candidates = [
            (cartridges_root / "exports" / f"{cartridge_id}.morel-cartridge.zip").resolve(),
            (cartridges_root / f"{cartridge_id}.morel-cartridge.zip").resolve(),
        ]
        found: Path | None = None
        for cand in candidates:
            if str(cand).startswith(str(cartridges_root)) and cand.is_file():
                found = cand
                break
        if found is None:
            raise HTTPException(status_code=404, detail=f"Cartridge archive not found: {cartridge_id}")
        return FileResponse(
            path=str(found),
            media_type="application/zip",
            filename=f"{cartridge_id}.morel-cartridge.zip",
        )

    @app.post("/api/cartridges/install")
    async def api_install_cartridge(request: Request) -> dict[str, Any]:
        content_type = (request.headers.get("content-type") or "").lower()
        tmp_path: Path | None = None
        stack_with_personal = True
        cartridge_scale = 0.65
        personal_scale = 0.80
        target_rank = 16

        def _parse_bool(val: Any, default: bool) -> bool:
            if val is None:
                return default
            if isinstance(val, bool):
                return val
            return str(val).strip().lower() in {"1", "true", "yes", "on"}

        try:
            if "multipart/form-data" in content_type:
                form = await request.form()
                upload = form.get("file")
                if upload is None or not hasattr(upload, "read"):
                    raise HTTPException(
                        status_code=400,
                        detail="Multipart cartridge install requires a `file` upload field.",
                    )
                stack_with_personal = _parse_bool(form.get("stack_with_personal"), True)
                if form.get("cartridge_scale") is not None:
                    cartridge_scale = float(str(form.get("cartridge_scale")))
                if form.get("personal_scale") is not None:
                    personal_scale = float(str(form.get("personal_scale")))
                if form.get("target_rank") is not None:
                    target_rank = int(str(form.get("target_rank")))

                tmp_fd, tmp_name = tempfile.mkstemp(prefix="morel-cartridge-", suffix=".zip")
                os.close(tmp_fd)
                tmp_path = Path(tmp_name)
                with tmp_path.open("wb") as fh:
                    while True:
                        chunk = await upload.read(1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                if hasattr(upload, "close"):
                    await upload.close()
                zip_source = tmp_path
            else:
                try:
                    body = await request.json()
                except Exception as exc:
                    raise HTTPException(
                        status_code=400,
                        detail="Provide multipart `file` upload or JSON `{path}` to install a cartridge.",
                    ) from exc
                if not isinstance(body, dict) or not str(body.get("path") or "").strip():
                    raise HTTPException(
                        status_code=400,
                        detail="JSON cartridge install requires a non-empty `path`.",
                    )
                zip_source = Path(str(body["path"])).expanduser().resolve()
                stack_with_personal = _parse_bool(body.get("stack_with_personal"), True)
                if body.get("cartridge_scale") is not None:
                    cartridge_scale = float(body["cartridge_scale"])
                if body.get("personal_scale") is not None:
                    personal_scale = float(body["personal_scale"])
                if body.get("target_rank") is not None:
                    target_rank = int(body["target_rank"])

            res = await asyncio.to_thread(
                install_cartridge,
                store,
                engine,
                zip_source,
                stack_with_personal=stack_with_personal,
                cartridge_scale=cartridge_scale,
                personal_scale=personal_scale,
                target_rank=target_rank,
            )
            proactive.refresh()
            return res
        except HTTPException:
            raise
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Cartridge installation failed: {exc}") from exc
        finally:
            if tmp_path is not None:
                _safe_unlink(tmp_path)

    @app.delete("/api/cartridges/{cartridge_id}")
    def api_delete_cartridge(cartridge_id: str) -> dict[str, Any]:
        if not _SAFE_ID_RE.match(cartridge_id):
            raise HTTPException(status_code=400, detail="Invalid cartridge id.")
        existing = store.get_cartridge(cartridge_id)
        ok = store.delete_cartridge(cartridge_id)
        if existing:
            cartridges_root = (store.home_dir / "cartridges").resolve()
            cand_dir = Path(str(existing.get("path") or "")).resolve()
            if str(cand_dir).startswith(str(cartridges_root)) and cand_dir != cartridges_root and cand_dir.is_dir():
                shutil.rmtree(cand_dir, ignore_errors=True)
            cand_zip = (cartridges_root / f"{cartridge_id}.morel-cartridge.zip").resolve()
            if str(cand_zip).startswith(str(cartridges_root)) and cand_zip.is_file():
                _safe_unlink(cand_zip)
        return {"ok": ok, "cartridges": store.list_cartridges()}

    @app.post("/api/cluster/peers")
    async def add_cluster_peer(req: ClusterPeerCreateRequest) -> dict[str, Any]:
        clean_url = req.base_url.strip()
        if not clean_url:
            raise HTTPException(status_code=400, detail="Peer `base_url` must not be empty.")
        c_obj = _resolve_cluster_coordinator(store, engine, port, exchange=exchange)
        if c_obj is not None and hasattr(c_obj, "add_peer"):
            app.state.cluster = c_obj
            try:
                res = await asyncio.to_thread(c_obj.add_peer, clean_url, req.token, req.name)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"Failed to join cluster peer: {exc}") from exc
            cluster_payload = (
                res.get("cluster")
                if isinstance(res, dict) and isinstance(res.get("cluster"), dict)
                else await asyncio.to_thread(c_obj.status, False)
            )
            return {
                "ok": bool(res.get("ok", True)) if isinstance(res, dict) else True,
                "peer": res.get("peer") if isinstance(res, dict) else res,
                "error": res.get("error") if isinstance(res, dict) else None,
                "cluster": cluster_payload,
            }
        peer = store.upsert_cluster_peer(clean_url, name=req.name, token=req.token or "")
        return {"ok": True, "peer": peer, "cluster": _fallback_cluster_status(store, engine, port)}

    @app.delete("/api/cluster/peers/{node_id}")
    async def remove_cluster_peer(node_id: str) -> dict[str, Any]:
        c_obj = _resolve_cluster_coordinator(store, engine, port, exchange=exchange)
        if c_obj is not None and hasattr(c_obj, "remove_peer"):
            app.state.cluster = c_obj
            ok = await asyncio.to_thread(c_obj.remove_peer, node_id)
            cluster_payload = await asyncio.to_thread(c_obj.status, False)
            return {"ok": bool(ok), "cluster": cluster_payload}
        ok = store.delete_cluster_peer(node_id)
        return {"ok": ok, "cluster": _fallback_cluster_status(store, engine, port)}

    @app.post("/api/cluster/rebalance")
    async def rebalance_cluster(
        req: ClusterRebalanceRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        c_obj = _resolve_cluster_coordinator(store, engine, port, exchange=exchange)
        if c_obj is not None and hasattr(c_obj, "rebalance"):
            app.state.cluster = c_obj
            target_model = req.model_path if req is not None else None
            try:
                res = await asyncio.to_thread(c_obj.rebalance, target_model)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Cluster rebalance failed: {exc}") from exc
            cluster_payload = await asyncio.to_thread(c_obj.status, False)
            return {"ok": True, "rebalance": res, "cluster": cluster_payload}
        return {"ok": True, "rebalance": {}, "cluster": _fallback_cluster_status(store, engine, port)}

    # ---------- Dream (Context-to-Weights KL Consolidation + Contrastive ORPO + Brain Portability) ----------

    @app.get("/api/dream/status")
    def get_dream_status() -> dict[str, Any]:
        hw = profile_hardware()
        undreamed = store.get_undreamed_message_pairs()
        return {
            "running": dreamer.is_running,
            "backend": hw.dream_backend,
            "consolidation_mode": "kl-orpo",
            "on_ac_power": hw.on_ac_power,
            "battery_percent": hw.battery_percent,
            "undreamed_turns": len(undreamed),
            "examples": store.list_dream_examples(limit=200),
            "preferences": store.list_preference_pairs(limit=200),
            "runs": store.list_dream_runs(limit=25),
            "adapters": store.list_adapters(),
            "active_adapter": store.get_active_adapter(),
            "schedule": {
                "enabled": bool(store.get_setting("dream_enabled", True)),
                "hour_local": int(store.get_setting("dream_hour_local", 2)),
                "require_ac_power": bool(store.get_setting("dream_require_ac_power", True)),
                "iters": int(store.get_setting("dream_iters", 12)),
                "learning_rate": float(store.get_setting("dream_learning_rate", 1e-4)),
            },
        }

    @app.post("/api/dream/examples")
    def add_dream_example(req: TeachRequest) -> dict[str, Any]:
        ex = store.add_dream_example(
            user_prompt=req.user_prompt,
            assistant_response=req.assistant_response,
            source=req.source,
            system_note=req.system_note,
            context_text=req.context_text,
        )
        proactive.refresh()
        return {"example": ex}

    @app.put("/api/dream/examples/{example_id}")
    def update_dream_example(example_id: str, req: DreamExampleUpdateRequest) -> dict[str, Any]:
        ok = store.update_dream_example(
            example_id,
            req.user_prompt,
            req.assistant_response,
            context_text=req.context_text,
        )
        if not ok:
            raise HTTPException(status_code=404, detail=f"Dream example not found: {example_id}")
        updated = store.get_dream_example(example_id)
        return {"ok": True, "example": updated}

    @app.delete("/api/dream/examples/{example_id}")
    def delete_dream_example(example_id: str) -> dict[str, Any]:
        return {"ok": store.delete_dream_example(example_id)}

    @app.post("/api/dream/examples/{example_id}/toggle")
    def toggle_dream_example(example_id: str, req: ExampleToggleRequest) -> dict[str, Any]:
        return {"ok": store.toggle_dream_example(example_id, req.included)}

    @app.post("/api/dream/preferences")
    def add_dream_preference(req: PreferencePairCreateRequest) -> dict[str, Any]:
        if req.chosen.strip() == req.rejected.strip():
            raise HTTPException(
                status_code=400,
                detail="Contrastive ORPO requires `chosen` and `rejected` responses to differ.",
            )
        pref = store.add_preference_pair(
            prompt=req.prompt,
            chosen=req.chosen,
            rejected=req.rejected,
            context_text=req.context_text,
            source=req.source,
        )
        proactive.refresh()
        return {
            "ok": True,
            "preference": pref,
            "preferences": store.list_preference_pairs(limit=200),
        }

    @app.delete("/api/dream/preferences/{pair_id}")
    def delete_dream_preference(pair_id: str) -> dict[str, Any]:
        ok = store.delete_preference_pair(pair_id)
        return {"ok": ok, "preferences": store.list_preference_pairs(limit=200)}

    @app.post("/api/dream/preferences/{pair_id}/toggle")
    def toggle_dream_preference(
        pair_id: str,
        req: PreferenceToggleRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        inc = req.included if req is not None else None
        ok = store.toggle_preference_pair(pair_id, inc)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Preference pair not found: {pair_id}")
        return {
            "ok": True,
            "preference": store.get_preference_pair(pair_id),
            "preferences": store.list_preference_pairs(limit=200),
        }

    @app.post("/api/dream/distill")
    def distill_now(req: DreamDistillRequest | None = Body(default=None)) -> dict[str, Any]:
        use_llm = bool(req.use_llm) if req is not None else False
        sig = inspect.signature(dreamer.distill_pending_into_examples)
        if "use_llm" in sig.parameters:
            added = dreamer.distill_pending_into_examples(use_llm=use_llm)
        else:
            added = dreamer.distill_pending_into_examples()
        return {"added": added, "use_llm": use_llm, "examples": store.list_dream_examples(limit=200)}

    @app.post("/api/dream/run")
    def run_dream(req: DreamRunRequest) -> dict[str, Any]:
        try:
            sig = inspect.signature(dreamer.start_dream_async)
            kwargs: dict[str, Any] = {
                "trigger_mode": "rebase" if req.rebase else "manual",
                "iters": req.iters,
                "target_model_path": req.target_model_path,
                "rebase": req.rebase,
            }
            if "probe" in sig.parameters:
                kwargs["probe"] = req.probe
            run = dreamer.start_dream_async(**kwargs)
            return {"ok": True, "run": run}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/dream/stream")
    async def stream_dream() -> StreamingResponse:
        q = dreamer.subscribe()

        async def _gen() -> AsyncIterator[str]:
            try:
                while True:
                    try:
                        ev = await asyncio.to_thread(q.get, True, 15.0)
                        yield f"data: {json.dumps(ev)}\n\n"
                        if ev.get("type") in {"completed", "failed"}:
                            break
                    except queue.Empty:
                        yield f"data: {json.dumps({'type': 'heartbeat', 'running': dreamer.is_running})}\n\n"
            finally:
                dreamer.unsubscribe(q)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/dream/export")
    def export_brain() -> FileResponse:
        if not hasattr(dreamer, "export_brain_zip"):
            raise HTTPException(status_code=501, detail="Brain export is not available in this build.")
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        tmp_fd, tmp_name = tempfile.mkstemp(prefix="morel-brain-", suffix=".zip")
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        try:
            out_path = Path(dreamer.export_brain_zip(tmp_path))
        except Exception as exc:
            _safe_unlink(tmp_path)
            raise HTTPException(status_code=400, detail=f"Failed to export Morel brain: {exc}") from exc

        return FileResponse(
            path=str(out_path),
            media_type="application/zip",
            filename=f"morel-brain-{stamp}.zip",
            background=BackgroundTask(_safe_unlink, out_path),
        )

    @app.post("/api/dream/import")
    async def import_brain(
        file: UploadFile = File(...),
        activate_adapter: bool = True,
    ) -> dict[str, Any]:
        if not hasattr(dreamer, "import_brain_zip"):
            raise HTTPException(status_code=501, detail="Brain import is not available in this build.")
        tmp_fd, tmp_name = tempfile.mkstemp(prefix="morel-import-", suffix=".zip")
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        try:
            with tmp_path.open("wb") as fh:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)

            if not zipfile.is_zipfile(tmp_path):
                raise HTTPException(status_code=400, detail="Uploaded file is not a valid Morel .zip brain backup.")

            sig = inspect.signature(dreamer.import_brain_zip)
            if "activate_adapter" in sig.parameters:
                result = await asyncio.to_thread(dreamer.import_brain_zip, tmp_path, activate_adapter=activate_adapter)
            else:
                result = await asyncio.to_thread(dreamer.import_brain_zip, tmp_path)
            engine.invalidate()
            proactive.refresh()
            return {"ok": True, **result}
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to import brain backup: {exc}") from exc
        finally:
            await file.close()
            _safe_unlink(tmp_path)

    @app.post("/api/dream/adapters/{adapter_id}/activate")
    def activate_adapter(adapter_id: str) -> dict[str, Any]:
        if adapter_id == "base":
            store.activate_adapter(None)
            engine.invalidate()
            return {"ok": True, "active_adapter": None}
        adp = store.activate_adapter(adapter_id)
        if not adp:
            raise HTTPException(status_code=404, detail="Adapter not found")
        if adp["base_model"] and Path(adp["base_model"]).exists():
            store.set_setting("active_model_path", adp["base_model"])
        engine.invalidate()
        return {"ok": True, "active_adapter": adp}

    # ---------- OpenAI-Compatible Local API (/v1/models, /v1/chat/completions) ----------

    @app.get("/v1/models")
    def openai_list_models() -> dict[str, Any]:
        if hasattr(engine, "openai_models_list"):
            return engine.openai_models_list()
        now_int = int(time.time())
        active_name = engine.status().get("active_model_name", "morel")
        adapter = store.get_active_adapter()
        data = [
            {
                "id": "morel",
                "object": "model",
                "created": now_int,
                "owned_by": "morel-local",
                "meta": {
                    "active_model": active_name,
                    "active_adapter": adapter["name"] if adapter else None,
                },
            },
            {
                "id": "morel-base",
                "object": "model",
                "created": now_int,
                "owned_by": "morel-local",
                "meta": {"active_model": active_name, "active_adapter": None},
            },
        ]
        seen = {"morel", "morel-base"}
        for m in discover_local_models():
            if m.name not in seen:
                seen.add(m.name)
                data.append({"id": m.name, "object": "model", "created": now_int, "owned_by": m.source})
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(req: OpenAIChatCompletionRequest, request: Request) -> Any:
        default_sys = str(store.get_setting("system_prompt", "You are Morel, a private personal AI computer."))
        messages = _normalize_openai_messages(req.messages, default_sys)
        max_tokens = int(req.max_tokens or req.max_completion_tokens or 512)

        shield_header = str(request.headers.get("x-softos-ring2-shield", "") or "").strip().lower()
        shield_active = bool(req.shield or shield_header in {"1", "true", "yes", "on"})
        upstream_url = str(
            req.upstream_url
            or request.headers.get("x-softos-upstream-url")
            or ""
        ).strip()
        shield_compiler: Any = None
        shield_session: Any = None

        if shield_active:
            from morel.shield import PrivacyLeakError, SemanticPrivacyCompiler

            shield_compiler = SemanticPrivacyCompiler(vault_entities=req.shield_entities or [])
            # Fail-closed per-message compilation (including system/developer messages — zero separator bugs!)
            try:
                messages, shield_session = shield_compiler.compile_messages(
                    messages,
                    redact_system=True,
                    strict_audit=True,
                )
            except PrivacyLeakError as exc:
                return JSONResponse(
                    status_code=422,
                    content={"error": {"message": str(exc), "type": "privacy_leak_blocked"}},
                )

        # Real Ring 2 Upstream Routing gated by centralized ExecutionPolicy
        if upstream_url:
            import httpx
            from morel.policy import ExecutionPolicy, PolicyViolationError

            air_gapped = bool(store.get_setting("air_gapped", True))
            policy = ExecutionPolicy(
                mode="local_only" if air_gapped else "redacted_remote",
                destination=upstream_url,
                allow_network=not air_gapped,
                require_redaction=True,
                require_attestation=False,
            )
            try:
                policy.authorize_outbound(upstream_url, redacted=shield_active)
            except PolicyViolationError as exc:
                return JSONResponse(
                    status_code=403,
                    content={"error": {"message": str(exc), "type": "policy_blocked"}},
                )

            upstream_endpoint = upstream_url.rstrip("/")
            if not upstream_endpoint.endswith("/chat/completions"):
                upstream_endpoint = f"{upstream_endpoint}/chat/completions"
            up_headers = {"Content-Type": "application/json"}
            up_key = str(req.upstream_api_key or request.headers.get("x-softos-upstream-key") or "").strip()
            if up_key:
                up_headers["Authorization"] = f"Bearer {up_key}"
            up_payload: dict[str, Any] = {
                "model": req.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": req.temperature,
                "top_p": req.top_p,
                "stream": False,
            }
            if req.stop is not None:
                up_payload["stop"] = req.stop

            def _call_upstream() -> dict[str, Any]:
                r = httpx.post(upstream_endpoint, json=up_payload, headers=up_headers, timeout=45.0)
                r.raise_for_status()
                return dict(r.json())

            try:
                result = await asyncio.to_thread(_call_upstream)
            except Exception as exc:
                return JSONResponse(
                    status_code=502,
                    content={"error": {"message": f"Ring 2 upstream request failed: {exc}", "type": "upstream_error"}},
                )

            if shield_active and shield_compiler is not None and shield_session is not None:
                total_rehydrated = 0
                for choice in result.get("choices") or []:
                    msg = choice.get("message")
                    if isinstance(msg, dict):
                        if isinstance(msg.get("content"), str):
                            restored, cnt = shield_compiler.rehydrate(shield_session, msg["content"])
                            msg["content"] = restored
                            total_rehydrated += cnt
                        if isinstance(msg.get("tool_calls"), list):
                            restored_tc, tc_cnt = shield_compiler.rehydrate_tool_calls(
                                shield_session, msg["tool_calls"]
                            )
                            msg["tool_calls"] = restored_tc
                            total_rehydrated += tc_cnt
                result["softos_shield"] = {
                    **shield_session.summary(),
                    "rehydrated_count": total_rehydrated,
                    "routed_upstream": upstream_endpoint,
                }
            return result

        use_adapter = req.use_adapter
        if use_adapter is None:
            model_lower = (req.model or "morel").strip().lower()
            use_adapter = model_lower not in {"morel-base", "base", "frozen-base"}

        if req.stream:
            stream_rehydrator = None
            if shield_active and shield_session is not None:
                from morel.shield import StreamingRehydrator

                stream_rehydrator = StreamingRehydrator(shield_session)

            async def _openai_stream() -> AsyncIterator[str]:
                loop = asyncio.get_running_loop()
                q: asyncio.Queue[str | None] = asyncio.Queue()

                def _emit_shielded_frame(raw_frame: str) -> None:
                    if stream_rehydrator is None:
                        loop.call_soon_threadsafe(q.put_nowait, raw_frame)
                        return
                    stripped = raw_frame.strip()
                    if stripped == "data: [DONE]":
                        rem = stream_rehydrator.flush()
                        if rem:
                            flush_chunk = {
                                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": req.model or "morel",
                                "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": None}],
                            }
                            loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(flush_chunk)}\n\n")
                        loop.call_soon_threadsafe(q.put_nowait, raw_frame)
                        return
                    if not stripped.startswith("data: "):
                        loop.call_soon_threadsafe(q.put_nowait, raw_frame)
                        return
                    try:
                        obj = json.loads(stripped[6:])
                    except Exception:
                        loop.call_soon_threadsafe(q.put_nowait, raw_frame)
                        return
                    choices = obj.get("choices")
                    if isinstance(choices, list) and choices:
                        c0 = choices[0]
                        delta = c0.get("delta") if isinstance(c0, dict) else None
                        if isinstance(delta, dict) and isinstance(delta.get("content"), str) and delta["content"] != "":
                            rewritten = stream_rehydrator.feed(delta["content"])
                            if not rewritten and c0.get("finish_reason") is None:
                                return
                            delta["content"] = rewritten
                        if isinstance(c0, dict) and c0.get("finish_reason") is not None:
                            rem = stream_rehydrator.flush()
                            if rem:
                                flush_chunk = {
                                    "id": obj.get("id", f"chatcmpl-{uuid.uuid4().hex[:12]}"),
                                    "object": "chat.completion.chunk",
                                    "created": obj.get("created", int(time.time())),
                                    "model": obj.get("model", req.model or "morel"),
                                    "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": None}],
                                }
                                loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(flush_chunk)}\n\n")
                    loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(obj)}\n\n")

                def _producer() -> None:
                    try:
                        if hasattr(engine, "openai_chat_completion_stream"):
                            for frame in engine.openai_chat_completion_stream(
                                messages,
                                model=req.model,
                                max_tokens=max_tokens,
                                temperature=req.temperature,
                                top_p=req.top_p,
                                stop=req.stop,
                                use_adapter=use_adapter,
                            ):
                                _emit_shielded_frame(frame)
                        else:
                            cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
                            created = int(time.time())
                            model_id = req.model or "morel"
                            first = {
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                            }
                            _emit_shielded_frame(f"data: {json.dumps(first)}\n\n")
                            for ev in _stream_chat_compat(
                                engine,
                                messages,
                                max_tokens=max_tokens,
                                temperature=req.temperature,
                                use_adapter=use_adapter,
                                top_p=req.top_p,
                                stop=req.stop,
                            ):
                                if ev.get("type") == "token":
                                    chunk = {
                                        "id": cmpl_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_id,
                                        "choices": [{"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}],
                                    }
                                    _emit_shielded_frame(f"data: {json.dumps(chunk)}\n\n")
                                elif ev.get("type") == "done":
                                    end_chunk = {
                                        "id": cmpl_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_id,
                                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                    }
                                    _emit_shielded_frame(f"data: {json.dumps(end_chunk)}\n\n")
                                elif ev.get("type") == "error":
                                    err = {"error": {"message": ev.get("error", "Inference error"), "type": "server_error"}}
                                    loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(err)}\n\n")
                            _emit_shielded_frame("data: [DONE]\n\n")
                    except Exception as exc:
                        err = {"error": {"message": str(exc), "type": "server_error"}}
                        loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(err)}\n\n")
                        loop.call_soon_threadsafe(q.put_nowait, "data: [DONE]\n\n")
                    finally:
                        loop.call_soon_threadsafe(q.put_nowait, None)

                loop.run_in_executor(None, _producer)
                while True:
                    frame = await q.get()
                    if frame is None:
                        break
                    yield frame

            stream_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
            if shield_active and shield_session is not None:
                stream_headers["X-SoftOS-Ring2-Shield-Verified"] = "true"
                stream_headers["X-SoftOS-Ring2-Redacted"] = str(shield_session.summary()["redacted_count"])

            return StreamingResponse(
                _openai_stream(),
                media_type="text/event-stream",
                headers=stream_headers,
            )

        def _sync_completion() -> dict[str, Any]:
            if hasattr(engine, "openai_chat_completion"):
                result = engine.openai_chat_completion(
                    messages,
                    model=req.model,
                    max_tokens=max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    stop=req.stop,
                    use_adapter=use_adapter,
                )
            else:
                text, metrics = _generate_once_compat(
                    engine,
                    messages,
                    max_tokens=max_tokens,
                    temperature=req.temperature,
                    use_adapter=use_adapter,
                    top_p=req.top_p,
                    stop=req.stop,
                )
                prompt_toks = int(metrics.get("prompt_tokens", 0) or 0)
                comp_toks = int(metrics.get("generation_tokens", 0) or 0)
                result = {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": req.model or metrics.get("model", "morel"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks,
                    },
                    "morel_metrics": metrics,
                }

            if shield_active and shield_compiler is not None and shield_session is not None:
                total_rehydrated = 0
                for choice in result.get("choices") or []:
                    msg = choice.get("message")
                    if isinstance(msg, dict):
                        if isinstance(msg.get("content"), str):
                            restored, cnt = shield_compiler.rehydrate(shield_session, msg["content"])
                            msg["content"] = restored
                            total_rehydrated += cnt
                        if isinstance(msg.get("tool_calls"), list):
                            restored_tc, tc_cnt = shield_compiler.rehydrate_tool_calls(
                                shield_session, msg["tool_calls"]
                            )
                            msg["tool_calls"] = restored_tc
                            total_rehydrated += tc_cnt
                result["softos_shield"] = {
                    **shield_session.summary(),
                    "rehydrated_count": total_rehydrated,
                }
            return result

        try:
            return await asyncio.to_thread(_sync_completion)
        except RuntimeError as exc:
            return JSONResponse(
                status_code=503,
                content={"error": {"message": str(exc), "type": "server_error"}},
            )

    # ---------- Ring 1 LAN Discovery, Ring 2 Shield/TEE & Ring 3 DeMo APIs ----------

    @app.get("/api/cluster/discover")
    async def api_cluster_discover(
        timeout: float = 0.8,
        discovery_port: int = 7479,
    ) -> dict[str, Any]:
        from morel.discovery import discover_lan_shards

        clamped_timeout = max(0.15, min(float(timeout), 4.0))
        clamped_port = max(1024, min(int(discovery_port), 65535))
        found = await asyncio.to_thread(
            discover_lan_shards,
            timeout_s=clamped_timeout,
            discovery_port=clamped_port,
        )
        return {
            "discovered": found,
            "count": len(found),
            "discovery_port": clamped_port,
        }

    @app.post("/api/shield/redact")
    def api_shield_redact(payload: dict[str, Any]) -> dict[str, Any]:
        from morel.shield import SemanticPrivacyCompiler

        text = str(payload.get("text", "") or "")
        extra = payload.get("entities")
        compiler = SemanticPrivacyCompiler(vault_entities=extra)
        session = compiler.compile(text)
        return {
            "compiled_text": session.compiled_text,
            "summary": session.summary(),
        }

    @app.post("/api/memory/facts")
    def api_upsert_versioned_fact(payload: dict[str, Any]) -> dict[str, Any]:
        fact = memory_ledger.upsert_fact(
            subject=str(payload.get("subject", "") or ""),
            predicate=str(payload.get("predicate", "") or ""),
            value=str(payload.get("value", "") or ""),
            source_id=str(payload.get("source_id", "user-direct") or "user-direct"),
            training_consent=bool(payload.get("training_consent", False)),
            confidence=float(payload.get("confidence", 1.0) or 1.0),
        )
        flashdrive._record_local_op(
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
        return {"fact": fact}

    @app.get("/api/memory/facts")
    def api_query_versioned_facts(
        subject: str | None = None,
        predicate: str | None = None,
        q: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        facts = memory_ledger.query_current_facts(
            subject=subject,
            predicate=predicate,
            search_text=q,
            limit=limit,
        )
        return {"facts": facts, "count": len(facts)}

    @app.delete("/api/memory/facts/{fact_id}")
    def api_delete_versioned_fact(fact_id: str) -> dict[str, Any]:
        report = memory_ledger.delete_fact_with_lineage(fact_id=fact_id)
        flashdrive._record_local_op(
            op_type="fact_tombstone",
            entity_key=fact_id,
            payload={"fact_id": fact_id, "source_id": "", "reason": "api_delete"},
        )
        return {"report": report}

    @app.post("/api/shield/verify-tee")
    def api_shield_verify_tee(payload: dict[str, Any]) -> Any:
        from morel.shield import TEEAttestationVerifier

        quote = payload.get("quote") or {}
        expected_nonce = str(payload.get("expected_nonce", "") or "")
        allowed = payload.get("allowed_measurements") or []
        ed25519_pub_hex = str(payload.get("ed25519_public_key_hex", "") or "").strip() or None
        trust_secret = str(payload.get("trust_root_secret", "") or "")
        verifier = TEEAttestationVerifier(
            allowed_measurements=allowed,
            ed25519_public_key_hex=ed25519_pub_hex,
            trust_root_secret=trust_secret or None,
        )
        res = verifier.verify_quote(quote, expected_nonce=expected_nonce)
        if not res.valid:
            return JSONResponse(status_code=403, content=res.to_dict())
        return res.to_dict()

    @app.post("/api/shield/tee-selftest")
    def api_shield_tee_selftest(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run a real asymmetric Ed25519 enclave policy verifier scenario with single-use nonce enforcement."""
        import hashlib
        import secrets as _secrets
        from morel.shield import TEEAttestationVerifier

        body = payload or {}
        scenario = str(body.get("scenario", "valid_h100_cc") or "valid_h100_cc").strip().lower()
        now = time.time()
        allowed_measurement = hashlib.sha384(b"softos-ring2-cc-enclave-v1").hexdigest()
        enclave_pubkey_fp = hashlib.sha256(b"softos-ephemeral-x25519-pub").hexdigest()
        priv_key, pub_hex = TEEAttestationVerifier.generate_ed25519_keypair()

        verifier = TEEAttestationVerifier(
            allowed_measurements=[allowed_measurement],
            ed25519_public_key_hex=pub_hex,
        )
        challenge = verifier.generate_challenge(ttl_seconds=60.0)
        quote: dict[str, Any] = {
            "platform": "nvidia-h100-cc",
            "peer_id": "enclave-us-west-h100-01",
            "nonce": challenge["nonce"],
            "measurement_sha384": allowed_measurement,
            "enclave_pubkey_sha256": enclave_pubkey_fp,
            "debug_enabled": False,
            "secure_boot": True,
            "issued_at": round(now, 3),
            "expires_at": round(now + 60.0, 3),
        }

        if scenario == "debug_enclave":
            quote["debug_enabled"] = True
        elif scenario == "tampered_measurement":
            quote["measurement_sha384"] = hashlib.sha384(b"malicious-untrusted-image").hexdigest()
        elif scenario == "replayed_nonce":
            quote["nonce"] = _secrets.token_hex(32)
        elif scenario == "expired_quote":
            quote["issued_at"] = round(now - 300.0, 3)
            quote["expires_at"] = round(now - 120.0, 3)

        signed = verifier.sign_quote_ed25519(quote, priv_key)
        if scenario == "forged_signature":
            signed["signature"] = "0" * 128

        result = verifier.verify_quote(signed, expected_nonce=challenge["nonce"])
        return {
            "scenario": scenario,
            "result": result.to_dict(),
            "quote_preview": {
                "platform": signed["platform"],
                "peer_id": signed["peer_id"],
                "debug_enabled": signed["debug_enabled"],
                "secure_boot": signed["secure_boot"],
                "measurement_sha384": signed["measurement_sha384"][:24] + "...",
                "signature_alg": signed.get("signature_alg", "ed25519"),
            },
        }

    @app.get("/api/coop/status")
    def api_coop_status() -> dict[str, Any]:
        from morel.demo_coop import check_mesh_etiquette
        from morel.hardware import profile_hardware

        hw = profile_hardware()
        etiquette = check_mesh_etiquette(
            on_ac_power=hw.on_ac_power,
            cpu_percent=hw.cpu_percent,
            memory_percent=hw.memory_percent,
            idle_seconds=hw.idle_seconds,
            require_ac_power=True,
        )
        mlx_ready = False
        try:
            import mlx.core  # noqa: F401
            mlx_ready = True
        except Exception:
            mlx_ready = False
        return {
            "etiquette": etiquette.to_dict(),
            "mlx_available": mlx_ready,
            "hardware": {
                "accelerator": hw.accelerator_name,
                "total_ram_gb": hw.total_ram_gb,
                "ai_memory_gb": hw.effective_ai_memory_gb,
            },
            "protocol": {
                "algorithm": "Nous DeMo 2D-DCT Top-k + Error Feedback",
                "default_block_size": 64,
                "default_top_k": 4,
                "witness_slashing": True,
            },
        }

    @app.post("/api/coop/bench")
    async def api_coop_bench(payload: dict[str, Any] | None = None) -> Any:
        body = payload or {}
        layers = max(1, min(int(body.get("layers", 12)), 24))
        block_size = 64
        top_k = max(1, min(int(body.get("top_k", 4)), 16))

        def _run_bench() -> dict[str, Any]:
            import mlx.core as mx
            import numpy as np
            from morel.demo_coop import (
                DeMoMLXOptimizer,
                check_mesh_etiquette,
                chunk_to_2d_blocks,
                dct2d_mlx,
                idct2d_mlx,
                pack_demo_packet,
                unchunk_from_2d_blocks,
            )
            from morel.hardware import profile_hardware

            rng = np.random.default_rng(7)
            grads = {
                f"layers.{i}.self_attn.q_proj.lora_a": mx.array(rng.standard_normal((2048, 16)).astype(np.float32))
                for i in range(layers)
            }
            sample = next(iter(grads.values()))
            b_in, sh, numel = chunk_to_2d_blocks(sample, block_size=block_size)
            recon = unchunk_from_2d_blocks(idct2d_mlx(dct2d_mlx(b_in, block_size), block_size), sh, numel)
            mx.eval(recon)
            dct_max_err = float(mx.max(mx.abs(sample - recon)).item())

            opt = DeMoMLXOptimizer(peer_id="local-bench", block_size=block_size, top_k=top_k)
            t0 = time.perf_counter()
            pkt = opt.extract_packet(grads, local_loss=1.5, tokens_processed=512)
            wire_bytes = pack_demo_packet(pkt, compress=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            hw = profile_hardware()
            etq = check_mesh_etiquette(
                on_ac_power=hw.on_ac_power,
                cpu_percent=hw.cpu_percent,
                memory_percent=hw.memory_percent,
                idle_seconds=hw.idle_seconds,
                require_ac_power=True,
            )

            return {
                "layers": layers,
                "block_size": block_size,
                "top_k": top_k,
                "raw_fp32_bytes": int(pkt.raw_fp32_bytes),
                "raw_bf16_bytes": int(pkt.raw_bf16_bytes),
                "wire_bytes": len(wire_bytes),
                "fp32_compression_ratio": round(pkt.raw_fp32_bytes / max(1, len(wire_bytes)), 2),
                "bf16_compression_ratio": round(pkt.raw_bf16_bytes / max(1, len(wire_bytes)), 2),
                "elapsed_ms": round(elapsed_ms, 2),
                "dct_max_err": float(f"{dct_max_err:.3e}"),
                "etiquette": etq.to_dict(),
            }

        try:
            return await asyncio.to_thread(_run_bench)
        except Exception as exc:
            return JSONResponse(status_code=503, content={"error": str(exc)})

    # ---------- Ring 1 P2P Encrypted Flashdrive & Zero-Cloud LAN Pairing ----------

    @app.get("/api/flashdrive/status")
    def api_flashdrive_status() -> dict[str, Any]:
        st = flashdrive.status()
        st["auto_sync"] = {
            "interval_seconds": flashdrive_sync.interval_seconds,
            "runs": flashdrive_sync.runs,
            "last_run_at": flashdrive_sync.last_run_at,
            "blind_drop_dir": str(store.get_setting("flashdrive_blind_drop_dir", "") or ""),
        }
        return st

    @app.post("/api/flashdrive/blind-drop/sync")
    def api_flashdrive_blind_drop_sync(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        drop_dir = str(
            body.get("drop_dir") or store.get_setting("flashdrive_blind_drop_dir", "") or ""
        ).strip()
        if not drop_dir:
            drop_dir = str(store.home_dir / "blind-drop")
        if bool(body.get("remember", False)):
            store.set_setting("flashdrive_blind_drop_dir", drop_dir)
        res = flashdrive.sync_blind_drop_dir(drop_dir)
        return {"ok": True, **res}

    @app.get("/api/eval/runs")
    def api_eval_runs(limit: int = 20) -> dict[str, Any]:
        runs = eval_harness.list_runs(limit=limit)
        return {"count": len(runs), "runs": runs}

    @app.post("/api/eval/run")
    def api_eval_run() -> dict[str, Any]:
        run = eval_harness.run_lineage_audit_eval()
        return {"ok": True, "run": run}

    @app.post("/api/flashdrive/ingest")
    def api_flashdrive_ingest(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        lim = max(1, min(int(body.get("limit_per_platform", 25)), 200))
        res = flashdrive.ingest_local_agent_threads(limit_per_platform=lim)
        return {"ok": True, "ingested": res, "status": flashdrive.status()}

    @app.get("/api/flashdrive/threads")
    def api_flashdrive_threads(
        limit: int = 30,
        platform: str | None = None,
        project_slug: str | None = None,
    ) -> dict[str, Any]:
        items = flashdrive.list_threads(limit=limit, platform=platform, project_slug=project_slug)
        return {"count": len(items), "threads": items}

    @app.post("/api/flashdrive/threads")
    def api_flashdrive_upsert_thread(payload: dict[str, Any]) -> dict[str, Any]:
        tid = str(payload.get("thread_id") or payload.get("id") or "").strip()
        if not tid:
            raise HTTPException(status_code=400, detail="thread_id is required.")
        op = flashdrive.upsert_thread(
            thread_id=tid,
            platform=str(payload.get("platform") or "softos"),
            native_id=str(payload.get("native_id") or tid),
            title=str(payload.get("title") or ""),
            summary=str(payload.get("summary") or ""),
            current_task=str(payload.get("current_task") or ""),
            status=str(payload.get("status") or "active"),
            workspace_path=str(payload.get("workspace_path") or ""),
            project_slug=str(payload.get("project_slug") or ""),
            model=str(payload.get("model") or ""),
            last_user_prompt=str(payload.get("last_user_prompt") or ""),
            last_assistant_reply=str(payload.get("last_assistant_reply") or ""),
        )
        return {"ok": True, "op_id": op["op_id"], "thread": flashdrive.read_thread(tid)}

    @app.get("/api/flashdrive/threads/{thread_id:path}")
    def api_flashdrive_read_thread(thread_id: str, turn_limit: int = 40) -> dict[str, Any]:
        item = flashdrive.read_thread(thread_id, turn_limit=turn_limit)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Thread `{thread_id}` not found in P2P Flashdrive.")
        return item

    @app.get("/api/flashdrive/search")
    def api_flashdrive_search(q: str = "", limit: int = 15) -> dict[str, Any]:
        return flashdrive.search(q, limit=limit)

    @app.get("/api/flashdrive/blobs")
    def api_flashdrive_list_blobs(limit: int = 50) -> dict[str, Any]:
        items = flashdrive.list_blobs(limit=limit)
        return {"count": len(items), "blobs": items}

    @app.post("/api/flashdrive/blobs")
    async def api_flashdrive_put_blob(request: Request) -> dict[str, Any]:
        import base64

        ctype = (request.headers.get("content-type") or "").lower()
        if "multipart/form-data" in ctype:
            form = await request.form()
            up = form.get("file")
            if up is None or not hasattr(up, "read"):
                raise HTTPException(status_code=400, detail="Multipart upload requires `file`.")
            data = await up.read()
            name = str(getattr(up, "filename", "artifact.bin") or "artifact.bin")
            kind = str(form.get("kind") or "file")
            mime = str(getattr(up, "content_type", "application/octet-stream") or "application/octet-stream")
        else:
            body = await request.json()
            name = str(body.get("name") or "artifact.bin")
            kind = str(body.get("kind") or "file")
            mime = str(body.get("mime_type") or "application/octet-stream")
            if "content_b64" in body:
                data = base64.b64decode(str(body["content_b64"]).encode("ascii"))
            elif "text" in body:
                data = str(body["text"]).encode("utf-8")
            else:
                raise HTTPException(status_code=400, detail="Provide `content_b64`, `text`, or multipart `file`.")
        meta = flashdrive.put_blob(name, data, kind=kind, mime_type=mime)
        return {"ok": True, "blob": meta}

    @app.get("/api/flashdrive/blobs/{blob_id}")
    def api_flashdrive_get_blob(blob_id: str) -> Response:
        try:
            meta, pt = flashdrive.get_blob(blob_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return Response(
            content=pt,
            media_type=str(meta.get("mime_type") or "application/octet-stream"),
            headers={
                "Content-Disposition": f'attachment; filename="{Path(str(meta["name"])).name}"',
                "X-SoftOS-Blob-Sha256": str(meta["plaintext_sha256"]),
            },
        )

    @app.post("/api/flashdrive/sync")
    async def api_flashdrive_sync(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        peer_url = str(body.get("peer_url") or "").strip()
        targets = [peer_url] if peer_url else [
            str(p["peer_url"]) for p in flashdrive.list_trusted_peers() if str(p.get("peer_url") or "").strip()
        ]
        if not targets:
            return {"ok": True, "synced_peers": 0, "results": [], "note": "No paired peer URLs registered yet."}
        results = []
        for url in targets:
            try:
                res = await asyncio.to_thread(flashdrive.sync_with_peer, url)
                results.append(res)
            except Exception as exc:
                results.append({"synced": False, "peer_url": url, "error": str(exc)})
        return {"ok": all(r.get("synced") for r in results), "synced_peers": len(results), "results": results}

    # --- Authenticated Ed25519 Peer-to-Peer Sync Endpoints ---

    @app.get("/api/flashdrive/p2p/manifest")
    async def api_flashdrive_p2p_manifest(request: Request) -> Any:
        ok, _dev_id, reason = flashdrive.verify_peer_http_headers(
            dict(request.headers), method="GET", path="/api/flashdrive/p2p/manifest", body=b""
        )
        if not ok:
            return JSONResponse(status_code=401, content={"error": reason})
        return flashdrive.get_manifest()

    @app.post("/api/flashdrive/p2p/pull")
    async def api_flashdrive_p2p_pull(request: Request) -> Any:
        raw = await request.body()
        ok, _dev_id, reason = flashdrive.verify_peer_http_headers(
            dict(request.headers), method="POST", path="/api/flashdrive/p2p/pull", body=raw
        )
        if not ok:
            return JSONResponse(status_code=401, content={"error": reason})
        body = json.loads(raw.decode("utf-8") or "{}")
        op_ids = [str(x) for x in (body.get("op_ids") or [])[:500]]
        blob_ids = [str(x) for x in (body.get("blob_ids") or [])[:50]]
        return {
            "pod_id": flashdrive.identity.pod_id,
            "device_id": flashdrive.identity.device_id,
            "ops": flashdrive.export_ops(op_ids),
            "blobs": flashdrive.export_encrypted_blobs(blob_ids),
        }

    @app.post("/api/flashdrive/p2p/push")
    async def api_flashdrive_p2p_push(request: Request) -> Any:
        import base64

        raw = await request.body()
        ok, _dev_id, reason = flashdrive.verify_peer_http_headers(
            dict(request.headers), method="POST", path="/api/flashdrive/p2p/push", body=raw
        )
        if not ok:
            return JSONResponse(status_code=401, content={"error": reason})
        body = json.loads(raw.decode("utf-8") or "{}")
        accepted_ops = 0
        rejected_ops = 0
        for op in body.get("ops") or []:
            res = flashdrive.apply_signed_op(op)
            if res.get("accepted") and not res.get("duplicate"):
                accepted_ops += 1
            elif not res.get("accepted"):
                rejected_ops += 1
        accepted_blobs = 0
        for bid, ct_b64 in (body.get("blobs") or {}).items():
            try:
                if flashdrive.store_encrypted_blob_from_peer(str(bid), base64.b64decode(str(ct_b64).encode("ascii"))):
                    accepted_blobs += 1
            except Exception:
                pass
        return {
            "ok": True,
            "accepted_ops": accepted_ops,
            "rejected_ops": rejected_ops,
            "accepted_blobs": accepted_blobs,
        }

    # --- 1-Command Zero-Cloud LAN Pairing Endpoints ---

    @app.post("/api/pod/pair/create")
    def api_pod_pair_create(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        hw = profile_hardware()
        default_host = f"http://{hw.lan_ip or '127.0.0.1'}:{port}"
        host_url = str(body.get("host_url") or default_host).strip().rstrip("/")
        ttl = int(body.get("ttl_seconds", 600) or 600)
        # Ensure LAN access is enabled when explicitly generating a LAN pairing invite
        if bool(body.get("enable_lan", True)):
            store.set_setting("remote_access_enabled", True)
        invite = pairing.create_invite(host_url=host_url, ttl_seconds=ttl)
        invite["pod_id"] = flashdrive.identity.pod_id
        invite["host_device_id"] = flashdrive.identity.device_id
        invite["host_device_name"] = flashdrive.identity.device_name
        return invite

    @app.get("/api/pod/bootstrap")
    def api_pod_bootstrap(token: str = "") -> Response:
        inv, reason = pairing.validate_token(token)
        if inv is None:
            status = 410 if reason == "invite_already_consumed" else 401
            return JSONResponse(status_code=status, content={"error": reason})
        script = pairing.build_lan_bootstrap_script(
            inv,
            host_name=flashdrive.identity.device_name,
            pod_id=flashdrive.identity.pod_id,
        )
        return Response(content=script, media_type="text/x-shellscript; charset=utf-8")

    @app.get("/api/pod/bundle.tar.gz")
    async def api_pod_bundle(token: str = "") -> Response:
        inv, reason = pairing.validate_token(token)
        if inv is None:
            status = 410 if reason == "invite_already_consumed" else 401
            return JSONResponse(status_code=status, content={"error": reason})
        data = await asyncio.to_thread(pairing.build_source_archive)
        return Response(
            content=data,
            media_type="application/gzip",
            headers={"Content-Disposition": 'attachment; filename="softos-lan-bundle.tar.gz"'},
        )

    @app.post("/api/pod/pair/complete")
    def api_pod_pair_complete(payload: dict[str, Any]) -> Any:
        token = str(payload.get("token") or "").strip()
        peer_dev_id = str(payload.get("device_id") or "").strip()
        peer_name = str(payload.get("device_name") or peer_dev_id).strip()
        peer_pub = str(payload.get("ed25519_public_key_hex") or "").strip()
        peer_url = str(payload.get("peer_url") or "").strip()
        shard_url = str(payload.get("shard_url") or "").strip()
        chip = str(payload.get("chip") or "").strip()
        ram_gb = float(payload.get("total_ram_gb") or 0.0)
        if not token or not peer_dev_id or not peer_pub:
            return JSONResponse(status_code=400, content={"error": "token, device_id, and ed25519_public_key_hex are required."})

        hw = profile_hardware()
        host_url = f"http://{hw.lan_ip or '127.0.0.1'}:{port}"
        cluster_tok = str(store.get_setting("pairing_token", "") or "")
        ok, code, res = pairing.complete_pairing(
            token=token,
            flashdrive=flashdrive,
            peer_device_id=peer_dev_id,
            peer_device_name=peer_name,
            peer_ed25519_public_key_hex=peer_pub,
            peer_url=peer_url,
            shard_url=shard_url,
            chip=chip,
            total_ram_gb=ram_gb,
            cluster_token=cluster_tok,
            host_device_url=host_url,
        )
        if not ok:
            return JSONResponse(status_code=code, content=res)
        if shard_url:
            try:
                store.upsert_cluster_peer(shard_url, name=peer_name, token=cluster_tok)
            except Exception:
                pass
        return res

    # ---------- Static Built Web / Mobile PWA Serving ----------

    web_dist = Path(__file__).resolve().parent.parent / "web" / "dist"
    if web_dist.is_dir():
        assets_dir = web_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/manifest.webmanifest")
        def serve_manifest() -> FileResponse:
            return FileResponse(str(web_dist / "manifest.webmanifest"), media_type="application/manifest+json")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> Any:
            if (
                full_path.startswith("api/")
                or full_path.startswith("v1/")
                or full_path.startswith("internal/")
            ):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            candidate = web_dist / full_path
            if full_path and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(web_dist / "index.html"))

    return app
