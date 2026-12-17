"""Independent Mathematical & Bare-Metal MLX Verification for SoftOS / Morel Wave-5:

1. PROOF 1 — Zero-Trust Sandwich Sharding + Zero-Plaintext Wire Audit + Local-Only Personal LoRA:
   - Real local Sandwich Host (`embed_tokens + L0..1 + L22..23 + norm + lm_head`, middle L2..21 pruned before eval)
     + real HTTP uvicorn remote middle-only shard (`L2..21` ONLY, `embed_tokens`/`norm`/`lm_head` pruned — 83.3% offloaded)
     on `Qwen2.5-0.5B-Instruct-4bit`.
   - Wire-level ASGI spy on `/internal/shard/forward` & `/internal/shard/load` asserting ZERO plaintext prompt substrings
     and ZERO token-ID arrays ever cross the wire (strictly binary `bfloat16` hidden states via `uint16` bit-view), plus
     HTTP 400 rejection if token IDs are sent to a `role="middle"` worker.
   - 100% bit-exact token-for-token greedy (`temperature=0.0`) output parity vs single-node `mlx_lm.generate`.
   - Active Personal LoRA pinned strictly on local tail (`personal_lora_local_only == True`, remote peer receives
     `adapter_path=None`) with 100% bit-exact greedy parity vs single-node adapted model.

2. PROOF 2 — Randomized Activation Spot-Check Verification, Quarantine, & Hash-Chained Credit Slashing:
   - Live spot-check against honest middle shard -> `passed == True`, `cos_sim > 0.999`, `earned`/`spent` recorded in
     `credit_ledger`, `verify_chain()["valid"] == True`, honest x402 Base USDC overflow quote.
   - Live cheating middle shards (zeroed activations + noisy perturbations) -> caught immediately (`passed == False`),
     peer quarantined (`status == "quarantined"` and excluded from routing), credit slashed in `credit_ledger`.
   - Direct 1-row SQLite mutation -> `exchange.verify_chain()["valid"] == False` with exact `broken_at_id` + CLI verify fails.

3. PROOF 3 — Signed Hive Cartridge Pack -> 1-Byte Tamper & Zip-Slip Rejection -> Install -> Exact SVD Stack Proof:
   - Trains two disjoint real MLX LoRA adapters (Cartridge Domain C + Personal Domain P) on `Qwen2.5-0.5B-Instruct-4bit`.
   - Packs Domain C via `pack_cartridge` + HTTP `/api/cartridges/pack` & `/download`, verifies 1-byte tamper of
     `adapters.safetensors`, manifest tamper, and zip-slip rejection across Python API, HTTP API (400), and CLI.
   - Installs genuine signed cartridge with `stack_with_personal=True` (Python API + HTTP multipart + CLI `morel cartridge`)
     and proves via real `mlx_lm.load` forward passes that the single stacked adapter lowers zero-context NLL substantially
     on BOTH Cartridge Domain C AND Personal Domain P vs Frozen Base simultaneously.
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import httpx
import pytest
mx = pytest.importorskip('mlx.core')
import mlx_lm
import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from morel.cartridges import install_cartridge, pack_cartridge, verify_cartridge
from morel.cli import app as cli_app
from morel.cluster import (
    ClusterCoordinator,
    MLXShardWorker,
    create_shard_app,
    pack_mx_array,
    plan_sandwich_shards,
    unpack_mx_array,
    unpack_tensor_frame,
)
from morel.consolidation import (
    ConsolidationConfig,
    ConsolidationItem,
    _prepare_consolidation_item,
    evaluate_zero_context_nll,
    run_mlx_consolidation,
)
from morel.engine import LocalEngine
from morel.exchange import ReciprocalExchange
from morel.hardware import discover_local_models
from morel.server import create_app
from morel.store import MorelStore


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _LiveUvicornServer:
    """Runs a real uvicorn HTTP server on 127.0.0.1:<ephemeral_port> in a background thread."""

    def __init__(self, app: FastAPI, port: int | None = None) -> None:
        self.app = app
        self.port = port or _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            access_log=False,
            lifespan="on",
        )
        self._server = uvicorn.Server(self._config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self, health_path: str = "/internal/shard/health", headers: dict[str, str] | None = None) -> None:
        self._thread.start()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if self._server.started:
                try:
                    r = httpx.get(f"{self.base_url}{health_path}", headers=headers or {}, timeout=1.0)
                    if r.status_code in {200, 401}:
                        return
                except Exception:
                    pass
            time.sleep(0.05)
        raise RuntimeError(f"Timed out waiting for uvicorn server on {self.base_url}")

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)


@contextmanager
def _running_uvicorn(
    app: FastAPI,
    *,
    health_path: str = "/internal/shard/health",
    headers: dict[str, str] | None = None,
) -> Iterator[_LiveUvicornServer]:
    srv = _LiveUvicornServer(app)
    srv.start(health_path=health_path, headers=headers)
    try:
        yield srv
    finally:
        srv.stop()


def _get_cached_qwen_05b_path() -> str:
    models = discover_local_models()
    fast = next(
        (m for m in models if "Qwen2.5-0.5B-Instruct-4bit" in m.name or ("0.5B" in m.name and m.lora_supported)),
        None,
    )
    if fast is None:
        pytest.skip("Qwen2.5-0.5B-Instruct-4bit not found in local HF cache")
    return fast.path


def _attach_wire_spy(app: FastAPI) -> dict[str, list[dict[str, Any]]]:
    """Attach an HTTP middleware to capture every raw wire payload hitting `/internal/shard/*`."""
    captured: dict[str, list[dict[str, Any]]] = {"load": [], "forward": []}

    @app.middleware("http")
    async def _wire_spy(request: Request, call_next: Any) -> Any:
        body = await request.body()
        path = request.url.path
        if path == "/internal/shard/load":
            try:
                parsed = json.loads(body.decode("utf-8")) if body else {}
            except Exception:
                parsed = {}
            captured["load"].append(
                {
                    "path": path,
                    "headers": dict(request.headers),
                    "raw": body,
                    "json": parsed,
                }
            )
        elif path == "/internal/shard/forward":
            captured["forward"].append(
                {
                    "path": path,
                    "query": str(request.url.query),
                    "headers": dict(request.headers),
                    "raw": body,
                }
            )
        return await call_next(request)

    return captured


class _CheatingShardWorker(MLXShardWorker):
    """Middle-shard worker that legitimately loads the slice, then cheats on forward activations."""

    def __init__(self, *, mode: str = "zero", node_id: str = "cheater-shard") -> None:
        super().__init__(node_id=node_id)
        self.cheat_mode = mode

    def forward_step(self, session_id: str, payload_bytes: bytes) -> bytes:
        honest_out = super().forward_step(session_id, payload_bytes)
        meta, raw = unpack_tensor_frame(honest_out)
        h_out = unpack_mx_array(meta, raw)
        if self.cheat_mode == "zero":
            cheated = mx.zeros_like(h_out)
        elif self.cheat_mode == "noise":
            cheated = h_out + mx.array(18.5, dtype=h_out.dtype)
        else:
            cheated = -h_out
        mx.eval(cheated)
        extra_meta = {
            k: v for k, v in meta.items() if k not in {"shape", "dtype", "wire_dtype"}
        }
        return pack_mx_array(cheated, extra_meta=extra_meta)


def _train_tiny_lora(
    *,
    model_path: str,
    adapter_dir: Path,
    items: list[ConsolidationItem],
    num_layers: int = 8,
    iters: int = 10,
    learning_rate: float = 1e-4,
    seed: int = 101,
) -> dict[str, Any]:
    cfg = ConsolidationConfig(
        model_path=model_path,
        adapter_path=str(adapter_dir),
        iters=iters,
        num_layers=num_layers,
        learning_rate=learning_rate,
        seed=seed,
    )
    return run_mlx_consolidation(cfg, train_items=items)


def _tamper_zip_member_1_byte(src_zip: Path, dst_zip: Path, member_name: str) -> None:
    """Copy a zip archive while flipping exactly 1 byte inside `member_name` (valid ZIP structure)."""
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(
        dst_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == member_name:
                buf = bytearray(data)
                idx = len(buf) // 2
                buf[idx] ^= 0x01
                data = bytes(buf)
            zout.writestr(info.filename, data)


# ==============================================================================
# PROOF 1 — Bare-Metal Sandwich Zero-Trust Parity + Zero-Plaintext Wire Audit
# ==============================================================================


def test_proof1_sandwich_zero_trust_parity_wire_audit_and_personal_lora(
    tmp_path: Path,
) -> None:
    """Prove bare-metal 2-node HTTP Sandwich sharding (`Local: embed+L0-1+L22-23+norm+lm_head` +
    `Remote: L2-21 ONLY`), 0 plaintext / 0 token-ID wire exposure, 100% bit-exact greedy parity
    vs single-node MLX, and Personal LoRA strictly pinned on local tail (`adapter_path=None` on peer).
    """
    model_path = _get_cached_qwen_05b_path()
    shard_token = "sandwich-zero-trust-token-2026"

    # Prompt embeds distinctive canary strings that MUST NEVER appear on the wire to the remote peer
    canaries = [
        "ZEPHYR-9941",
        "obsidian-vault",
        "cardiology-note",
        "QUASAR-77",
    ]
    prompt_messages = [
        {
            "role": "system",
            "content": "You are a precise assistant for ZEPHYR-9941 obsidian-vault cardiology-note. Reply concisely.",
        },
        {
            "role": "user",
            "content": "Acknowledge code QUASAR-77 and list the first four prime numbers separated by commas.",
        },
    ]

    # Single-node greedy reference baseline (base model)
    ref_model, ref_tok = mlx_lm.load(model_path)
    formatted_prompt = ClusterCoordinator._format_chat_prompt(ref_tok, prompt_messages)
    prompt_token_ids = ref_tok.encode(formatted_prompt)
    prompt_ids_le_bytes = struct.pack(f"<{len(prompt_token_ids)}i", *prompt_token_ids)
    single_node_ref_text = mlx_lm.generate(
        ref_model,
        ref_tok,
        prompt=formatted_prompt,
        max_tokens=28,
        verbose=False,
    )
    del ref_model
    mx.clear_cache()

    # Spin up real HTTP remote middle-only shard with raw wire-auditing middleware
    remote_middle = MLXShardWorker(node_id="remote-middle-http")
    app_middle = create_shard_app(worker=remote_middle, pairing_token=shard_token)
    wire_spy = _attach_wire_spy(app_middle)

    store = MorelStore(home_dir=tmp_path / "sandwich_home")
    coord = ClusterCoordinator(
        store=store,
        include_local_node=True,
        topology="sandwich",
        head_layers=2,
        tail_layers=2,
        spot_check_rate=1.0,
    )

    try:
        with _running_uvicorn(app_middle, headers={"X-Morel-Token": shard_token}) as srv_mid:
            coord.add_peer(srv_mid.base_url, token=shard_token, name="Remote-Blind-Middle", auto_rebalance=False)
            reb = coord.rebalance(model_path=model_path)

            assert reb["world_size"] == 2
            assert reb["total_layers"] == 24
            assert reb["topology"] == "sandwich"

            # Verify strict weight pruning on BOTH local Sandwich Host and remote Blind Middle
            local_w = coord.local_worker
            assert local_w.role == "sandwich_local"
            assert local_w.local_layer_indices == [0, 1, 22, 23]
            assert local_w.middle_pruned_count == 20
            assert len(local_w._inner.layers) == 4

            assert remote_middle.role == "middle"
            assert (remote_middle.layer_start, remote_middle.layer_end) == (2, 22)
            assert len(remote_middle.layers) == 20
            assert remote_middle._inner.embed_tokens is None
            assert remote_middle._inner.norm is None
            assert getattr(remote_middle._outer, "lm_head", None) is None

            # Verify /internal/shard/load received middle role and NO adapter_path
            assert len(wire_spy["load"]) >= 1
            last_load = wire_spy["load"][-1]["json"]
            assert last_load["layer_start"] == 2
            assert last_load["layer_end"] == 22
            assert last_load["role"] == "middle"
            assert last_load.get("adapter_path") is None

            # Verify defense-in-depth: sending token IDs (`stage="tokens"`) directly to middle shard returns HTTP 400
            bogus_tok_frame = pack_mx_array(
                mx.array([[1, 2, 3]], dtype=mx.int32),
                extra_meta={"stage": "tokens", "reset_cache": True},
            )
            rej = httpx.post(
                f"{srv_mid.base_url}/internal/shard/forward",
                content=bogus_tok_frame,
                headers={"X-Morel-Token": shard_token, "X-Morel-Session": "reject-test"},
                timeout=5.0,
            )
            assert rej.status_code == 400

            # Clear spy forward log before live generation
            wire_spy["forward"].clear()

            # Execute real 2-node HTTP Sandwich greedy generation (`temperature=0.0`)
            tokens_out: list[str] = []
            done_metrics: dict[str, Any] = {}
            for ev in coord.stream_distributed_chat(
                prompt_messages,
                max_tokens=28,
                temperature=0.0,
                use_adapter=False,
            ):
                if ev.get("type") == "token":
                    tokens_out.append(str(ev["text"]))
                elif ev.get("type") == "done":
                    done_metrics = dict(ev.get("metrics") or {})

            sandwich_text = "".join(tokens_out)

            # 1. Assert 100% bit-exact greedy parity vs single-node mlx_lm.generate!
            assert sandwich_text == single_node_ref_text, (
                f"Sandwich greedy mismatch!\nSandwich: {sandwich_text!r}\nSingle:   {single_node_ref_text!r}"
            )

            # 2. Wire-Level Zero-Plaintext & Zero-Token-ID Audit across EVERY frame sent to remote peer!
            assert len(wire_spy["forward"]) >= 2, "Expected prefill + decode frames hitting remote middle shard"
            forbidden_meta_keys = {"input_ids", "tokens", "token_ids", "prompt", "text", "messages", "adapter_path"}
            for frame_rec in wire_spy["forward"]:
                raw_body: bytes = frame_rec["raw"]
                raw_lower = raw_body.lower()
                headers_blob = json.dumps(frame_rec["headers"]).lower()

                meta, tensor_bytes = unpack_tensor_frame(raw_body)
                assert meta.get("stage") == "hidden", f"Remote peer received non-hidden stage: {meta}"
                wire_dt = str(meta.get("dtype") or "")
                assert wire_dt in {"bfloat16", "float16"}, f"Expected fp16/bf16 hidden state, got {meta}"
                expected_wire_dtype = "uint16" if wire_dt == "bfloat16" else "float16"
                assert meta.get("wire_dtype") == expected_wire_dtype
                assert len(tensor_bytes) > 0
                assert forbidden_meta_keys.isdisjoint(set(meta.keys())), f"Forbidden meta keys leaked: {meta.keys()}"

                # Assert ZERO occurrences of plaintext prompt substrings anywhere on the wire
                for canary in canaries:
                    assert canary.lower().encode("utf-8") not in raw_lower, f"Plaintext `{canary}` leaked in body!"
                    assert canary.lower() not in headers_blob, f"Plaintext `{canary}` leaked in headers!"
                    assert canary.lower() not in frame_rec["query"].lower(), f"Plaintext `{canary}` leaked in query!"

                # Assert ZERO raw prompt token-ID byte sequences on the wire
                assert prompt_ids_le_bytes not in raw_body, "Prompt token ID array leaked onto wire!"

            # 3. Verify emitted Sandwich zero-trust telemetry
            assert done_metrics["backend"] == "mlx-cluster"
            assert done_metrics["topology"] == "sandwich"
            assert done_metrics["plaintext_exposed"] is False
            assert done_metrics["personal_lora_local_only"] is True
            assert done_metrics["local_head_layers"] == 2
            assert done_metrics["remote_middle_layers"] == 20
            assert done_metrics["local_tail_layers"] == 2
            assert abs(float(done_metrics["offloaded_layer_pct"]) - 83.3) < 0.2
            assert done_metrics["world_size"] == 2
            assert int(done_metrics["spot_checks_run"]) >= 1
            assert int(done_metrics["spot_checks_passed"]) == int(done_metrics["spot_checks_run"])

            # 4. Verify Sandwich mode with an active Personal LoRA pinned strictly on the local tail (`num_layers=2`)!
            personal_tail_dir = tmp_path / "personal_tail_lora"
            personal_items = [
                ConsolidationItem(
                    user_prompt="What is my private callsign?",
                    assistant_response="Your private callsign is Velvet-Falcon-88.",
                    context_text="",
                ),
                ConsolidationItem(
                    user_prompt="Which editor do I prefer for Rust?",
                    assistant_response="You prefer Neovim with rust-analyzer and dark obsidian themes.",
                    context_text="",
                ),
            ]
            _train_tiny_lora(
                model_path=model_path,
                adapter_dir=personal_tail_dir,
                items=personal_items,
                num_layers=2,  # Adapts layers 22..23 (strictly inside local tail!)
                iters=8,
                learning_rate=1e-4,
                seed=707,
            )

            # Single-node adapted greedy reference
            adapted_ref_model, adapted_ref_tok = mlx_lm.load(
                model_path, adapter_path=str(personal_tail_dir)
            )
            adapted_prompt = ClusterCoordinator._format_chat_prompt(
                adapted_ref_tok,
                [{"role": "user", "content": "What is my private callsign?"}],
            )
            single_adapted_text = mlx_lm.generate(
                adapted_ref_model,
                adapted_ref_tok,
                prompt=adapted_prompt,
                max_tokens=20,
                verbose=False,
            )
            del adapted_ref_model
            mx.clear_cache()

            wire_spy["load"].clear()
            wire_spy["forward"].clear()
            coord.rebalance(model_path=model_path, adapter_path=str(personal_tail_dir))

            assert local_w.adapter_path == str(personal_tail_dir.resolve())
            assert remote_middle.adapter_path is None
            if wire_spy["load"]:
                assert wire_spy["load"][-1]["json"].get("adapter_path") is None

            st = coord.status(probe=False)
            assert st["topology"] == "sandwich"
            assert st["sandwich_privacy"]["plaintext_exposed"] is False
            assert st["sandwich_privacy"]["personal_lora_local_only"] is True
            assert abs(float(st["sandwich_privacy"]["offloaded_layer_pct"]) - 83.3) < 0.2

            adapted_tokens: list[str] = []
            adapted_metrics: dict[str, Any] = {}
            for ev in coord.stream_distributed_chat(
                [{"role": "user", "content": "What is my private callsign?"}],
                max_tokens=20,
                temperature=0.0,
                adapter_path=str(personal_tail_dir),
                use_adapter=True,
            ):
                if ev.get("type") == "token":
                    adapted_tokens.append(str(ev["text"]))
                elif ev.get("type") == "done":
                    adapted_metrics = dict(ev.get("metrics") or {})

            sandwich_adapted_text = "".join(adapted_tokens)
            assert sandwich_adapted_text == single_adapted_text, (
                f"Sandwich+PersonalLoRA greedy mismatch!\nSandwich: {sandwich_adapted_text!r}\nSingle:   {single_adapted_text!r}"
            )
            assert adapted_metrics["personal_lora_local_only"] is True
            assert adapted_metrics["plaintext_exposed"] is False
            assert len(wire_spy["forward"]) >= 2

            print(
                f"\n[PROOF 1 — SANDWICH ZERO-TRUST] offloaded={done_metrics['offloaded_layer_pct']}% "
                f"(20/24 layers) | frames_audited={len(wire_spy['forward'])} | plaintext_leaked=0 | "
                f"base_greedy_exact=True | personal_lora_local_exact=True | "
                f"decode_tps={done_metrics.get('tokens_per_second')} | hop_ms={done_metrics.get('inter_shard_ms')}"
            )
    finally:
        coord.close()
        remote_middle.unload()
        store.close()
        mx.clear_cache()


# ==============================================================================
# PROOF 2 — Cheating Peer Spot-Check Detection & Hash-Chained Credit Slashing
# ==============================================================================


def test_proof2_spot_check_cheating_detection_quarantine_and_hash_chain_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify live honest spot-check (`cos_sim > 0.999`), live cheating middle-shard detection
    (zeroed & noisy activations -> `passed == False`, automatic peer quarantine, ledger slashing),
    honest HTTP x402 overflow quoting, and 1-row SQLite tamper detection (`verify_chain() -> False`).
    """
    model_path = _get_cached_qwen_05b_path()
    home_dir = tmp_path / "exchange_home"
    monkeypatch.setenv("MOREL_HOME", str(home_dir))

    app = create_app(home_dir=home_dir)
    store: MorelStore = app.state.store
    store.set_setting("active_model_path", model_path)

    honest_token = "honest-peer-tok"
    cheater_zero_token = "cheater-zero-tok"
    cheater_noise_token = "cheater-noise-tok"

    honest_worker = MLXShardWorker(node_id="honest-middle")
    cheater_zero_worker = _CheatingShardWorker(mode="zero", node_id="cheater-zero-middle")
    cheater_noise_worker = _CheatingShardWorker(mode="noise", node_id="cheater-noise-middle")

    app_honest = create_shard_app(worker=honest_worker, pairing_token=honest_token)
    app_cheat_zero = create_shard_app(worker=cheater_zero_worker, pairing_token=cheater_zero_token)
    app_cheat_noise = create_shard_app(worker=cheater_noise_worker, pairing_token=cheater_noise_token)

    try:
        with (
            _running_uvicorn(app_honest, headers={"X-Morel-Token": honest_token}) as srv_honest,
            _running_uvicorn(app_cheat_zero, headers={"X-Morel-Token": cheater_zero_token}) as srv_zero,
            _running_uvicorn(app_cheat_noise, headers={"X-Morel-Token": cheater_noise_token}) as srv_noise,
            TestClient(app) as client,
        ):
            exchange: ReciprocalExchange = app.state.exchange

            # Verify honest zero initial state before any traffic
            init_ledger = client.get("/api/exchange/ledger").json()
            assert init_ledger["earned_layer_tokens"] == 0
            assert init_ledger["spent_layer_tokens"] == 0
            assert init_ledger["slashed_credits"] == 0.0
            assert init_ledger["chain_valid"] is True
            assert init_ledger["quarantined_peers"] == 0

            # Verify x402 overflow quoting (zero speculative token)
            quote = exchange.quote_x402_overflow(1_000_000)
            assert quote["asset"] == "USDC"
            assert quote["network"] == "base"
            assert abs(float(quote["amount_usdc"]) - 0.02) < 1e-9

            # Switch to Sandwich Zero-Trust topology via REST API
            topo_res = client.post(
                "/api/cluster/topology",
                json={"topology": "sandwich", "head_layers": 2, "tail_layers": 2, "spot_check_rate": 1.0},
            )
            assert topo_res.status_code == 200
            topo_data = topo_res.json()
            assert topo_data["ok"] is True
            assert topo_data["topology"] == "sandwich"

            # Add honest remote middle peer via REST API & record overnight earned credit
            add_honest = client.post(
                "/api/cluster/peers",
                json={"base_url": srv_honest.base_url, "token": honest_token, "name": "Honest-Middle"},
            )
            assert add_honest.status_code == 200
            honest_peer_id = add_honest.json()["peer"]["node_id"]

            # Rebalance to load Sandwich slices (`L0-1 + L22-23` local, `L2-21` remote)
            reb_res = client.post("/api/cluster/rebalance", json={"model_path": model_path})
            assert reb_res.status_code == 200

            # Record overnight donated compute (`earned`) so reciprocal tit-for-tat ratio is real
            exchange.record_compute(
                peer_id=honest_peer_id,
                peer_name="Honest-Middle",
                direction="earned",
                layer_tokens=20_000,
                spot_check_passed=True,
                cos_sim=1.0,
                reason="overnight silicon donation",
            )

            # 1. Clean live spot-check against HONEST middle shard via POST /api/exchange/spot-check
            sc_honest_resp = client.post("/api/exchange/spot-check", json={"peer_id": honest_peer_id})
            assert sc_honest_resp.status_code == 200
            sc_honest_body = sc_honest_resp.json()
            assert sc_honest_body["ok"] is True
            sc_honest = sc_honest_body["result"]
            assert sc_honest["passed"] is True
            assert float(sc_honest["cos_sim"]) > 0.999
            assert float(sc_honest["max_abs_err"]) < 1e-3
            assert sc_honest["quarantined"] is False

            ledger_after_honest = sc_honest_body["ledger"]
            assert ledger_after_honest["earned_layer_tokens"] >= 20_000
            assert ledger_after_honest["spent_layer_tokens"] > 0
            assert ledger_after_honest["spot_checks_passed"] >= 2
            assert ledger_after_honest["chain_valid"] is True
            assert exchange.verify_chain()["valid"] is True

            # 2. Inject CHEATING middle shard #1 (zeroed output hidden states) -> MUST catch, quarantine, and slash!
            add_zero = client.post(
                "/api/cluster/peers",
                json={"base_url": srv_zero.base_url, "token": cheater_zero_token, "name": "Cheater-Zero"},
            )
            assert add_zero.status_code == 200
            zero_peer_id = add_zero.json()["peer"]["node_id"]
            client.post("/api/cluster/rebalance", json={"model_path": model_path})

            sc_zero_resp = client.post("/api/exchange/spot-check", json={"peer_id": zero_peer_id})
            assert sc_zero_resp.status_code == 200
            sc_zero = sc_zero_resp.json()["result"]
            assert sc_zero["passed"] is False
            assert float(sc_zero["cos_sim"]) < 0.01
            assert sc_zero["quarantined"] is True

            # 3. Inject CHEATING middle shard #2 (perturbed/noisy activations) -> MUST catch, quarantine, and slash!
            add_noise = client.post(
                "/api/cluster/peers",
                json={"base_url": srv_noise.base_url, "token": cheater_noise_token, "name": "Cheater-Noise"},
            )
            assert add_noise.status_code == 200
            noise_peer_id = add_noise.json()["peer"]["node_id"]
            client.post("/api/cluster/rebalance", json={"model_path": model_path})

            sc_noise_resp = client.post("/api/exchange/spot-check", json={"peer_id": noise_peer_id})
            assert sc_noise_resp.status_code == 200
            sc_noise = sc_noise_resp.json()["result"]
            assert sc_noise["passed"] is False
            assert float(sc_noise["cos_sim"]) < 0.995
            assert sc_noise["quarantined"] is True

            # Confirm BOTH cheating peers have status == "quarantined" and are EXCLUDED from Sandwich routing!
            coord: ClusterCoordinator = app.state.cluster
            assert coord._peers[zero_peer_id].status == "quarantined"
            assert coord._peers[noise_peer_id].status == "quarantined"
            assert coord._peers[honest_peer_id].status != "quarantined"

            planned = plan_sandwich_shards(
                [coord._build_local_node(), *coord._peers.values()],
                total_layers=24,
                head_layers=2,
                tail_layers=2,
            )
            active_remote_ids = [n.node_id for n in planned if not n.is_local and n.layer_count > 0]
            assert active_remote_ids == [honest_peer_id], f"Quarantined peers were routed! {active_remote_ids}"

            # Confirm credit ledger recorded slashing AND chain is still valid prior to tamper
            ledger_pre_tamper = client.get("/api/exchange/ledger").json()
            assert ledger_pre_tamper["slashed_credits"] > 0.0
            assert ledger_pre_tamper["spot_checks_failed"] >= 2
            assert ledger_pre_tamper["quarantined_peers"] >= 2
            assert ledger_pre_tamper["chain_valid"] is True

            slashed_rows = [
                r for r in store.list_credit_entries(limit=None, ascending=True) if r["direction"] == "slashed"
            ]
            assert len(slashed_rows) >= 2
            assert all(float(r["compute_credits"]) < 0.0 for r in slashed_rows)

            # Verify CLI `morel credit status` & `morel credit verify` pass on intact chain
            runner = CliRunner()
            res_cli_status = runner.invoke(cli_app, ["credit", "status"])
            assert res_cli_status.exit_code == 0, res_cli_status.output
            res_cli_verify_ok = runner.invoke(cli_app, ["credit", "verify"])
            assert res_cli_verify_ok.exit_code == 0, res_cli_verify_ok.output

            # 4. Mutate 1 single row directly in SQLite -> MUST break HMAC-SHA256 hash chain!
            entries_all = store.list_credit_entries(limit=None, ascending=True)
            assert len(entries_all) >= 3
            victim_row = entries_all[0]
            victim_id = str(victim_row["id"])
            with store._lock:
                store._conn.execute(
                    "UPDATE credit_ledger SET compute_credits = 999999.0 WHERE id = ?",
                    (victim_id,),
                )
                store._conn.commit()

            broken_check = exchange.verify_chain()
            assert broken_check["valid"] is False
            assert broken_check["broken_at_id"] == victim_id

            ledger_tampered = client.get("/api/exchange/ledger").json()
            assert ledger_tampered["chain_valid"] is False

            # CLI `morel credit verify` MUST also exit non-zero on tampered SQLite ledger!
            res_cli_verify_bad = runner.invoke(cli_app, ["credit", "verify"])
            assert res_cli_verify_bad.exit_code != 0

            print(
                f"\n[PROOF 2 — SPOT-CHECK & HASH CHAIN] honest_cos={sc_honest['cos_sim']} | "
                f"cheater_zero_cos={sc_zero['cos_sim']} (quarantined={sc_zero['quarantined']}) | "
                f"cheater_noise_cos={sc_noise['cos_sim']} (quarantined={sc_noise['quarantined']}) | "
                f"slashed_credits={ledger_pre_tamper['slashed_credits']} | "
                f"sqlite_tamper_detected={not broken_check['valid']} (broken_at={broken_check['broken_at_id']})"
            )
    finally:
        if getattr(app.state, "cluster", None) is not None:
            app.state.cluster.close()
        honest_worker.unload()
        cheater_zero_worker.unload()
        cheater_noise_worker.unload()
        store.close()
        mx.clear_cache()


# ==============================================================================
# PROOF 3 — Signed Hive Cartridge Pack -> Tamper Reject -> Install -> SVD Stack
# ==============================================================================


def test_proof3_signed_hive_cartridge_pack_tamper_reject_install_and_svd_stack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Train 2 disjoint tiny MLX LoRA adapters (Cartridge Domain C + Personal Domain P on
    Qwen2.5-0.5B-Instruct-4bit), pack Domain C into `.morel-cartridge.zip`, verify 1-byte tamper
    & zip-slip rejection, install + SVD-stack via Python API, HTTP API, and CLI, and prove via
    real `mlx_lm.load` forward passes that the single stacked adapter lowers zero-context NLL
    substantially on BOTH Cartridge Domain C AND Personal Domain P vs Frozen Base!
    """
    model_path = _get_cached_qwen_05b_path()
    home_dir = tmp_path / "cartridge_home"
    monkeypatch.setenv("MOREL_HOME", str(home_dir))

    # Disjoint Domain C (Cartridge Collective Skill: Orbital Telemetry Protocol)
    domain_c_items = [
        ConsolidationItem(
            user_prompt="What telemetry baud rate does Helios-9 Beacon use on Band-K?",
            assistant_response="Helios-9 Beacon transmits at 48200 baud on Band-K with Reed-Solomon parity.",
            context_text="",
        ),
        ConsolidationItem(
            user_prompt="What is the emergency squelch phrase for Helios-9 ground stations?",
            assistant_response="The emergency squelch phrase for Helios-9 ground stations is AMBER-CORONA-44.",
            context_text="",
        ),
        ConsolidationItem(
            user_prompt="How many thermal louvers protect the Helios-9 radiator?",
            assistant_response="Exactly 14 titanium thermal louvers protect the Helios-9 radiator.",
            context_text="",
        ),
    ]

    # Disjoint Domain P (Private Personal User Knowledge)
    domain_p_items = [
        ConsolidationItem(
            user_prompt="What is the name of my sailboat docked in Sausalito?",
            assistant_response="Your sailboat docked in Sausalito is named Blue Heron IV.",
            context_text="",
        ),
        ConsolidationItem(
            user_prompt="Which espresso grind setting works best on my Mazzer grinder?",
            assistant_response="Setting 3.4 on your Mazzer grinder pulls a balanced 36g espresso shot.",
            context_text="",
        ),
        ConsolidationItem(
            user_prompt="What day of the week do I hold architecture reviews with Maya?",
            assistant_response="You hold architecture reviews with Maya every Wednesday at 10:30 AM.",
            context_text="",
        ),
    ]

    cartridge_lora_dir = tmp_path / "domain_c_lora"
    personal_lora_dir = tmp_path / "domain_p_lora"

    _train_tiny_lora(
        model_path=model_path,
        adapter_dir=cartridge_lora_dir,
        items=domain_c_items,
        num_layers=8,
        iters=10,
        learning_rate=1e-4,
        seed=211,
    )
    _train_tiny_lora(
        model_path=model_path,
        adapter_dir=personal_lora_dir,
        items=domain_p_items,
        num_layers=8,
        iters=10,
        learning_rate=1e-4,
        seed=317,
    )

    # Compute real Frozen Base zero-context NLL on Domain C and Personal Domain P
    base_model, tok = mlx_lm.load(model_path)
    eval_c = [
        _prepare_consolidation_item(
            tok,
            ConsolidationItem(user_prompt=it.user_prompt, assistant_response=it.assistant_response, context_text=""),
            max_seq_length=256,
            max_teacher_seq_length=512,
        )
        for it in domain_c_items
    ]
    eval_p = [
        _prepare_consolidation_item(
            tok,
            ConsolidationItem(user_prompt=it.user_prompt, assistant_response=it.assistant_response, context_text=""),
            max_seq_length=256,
            max_teacher_seq_length=512,
        )
        for it in domain_p_items
    ]
    base_nll_c = evaluate_zero_context_nll(base_model, eval_c)
    base_nll_p = evaluate_zero_context_nll(base_model, eval_p)
    del base_model
    mx.clear_cache()
    assert base_nll_c is not None and base_nll_p is not None

    # 1. Pack Domain C into a signed `.morel-cartridge.zip`
    store = MorelStore(home_dir=home_dir)
    store.set_setting("active_model_path", model_path)
    signing_secret = str(store.get_setting("exchange_signing_secret", ""))
    assert len(signing_secret) == 64

    genuine_zip = tmp_path / "helios9-telemetry.morel-cartridge.zip"
    packed = pack_cartridge(
        cartridge_lora_dir,
        genuine_zip,
        name="Helios-9 Orbital Telemetry",
        domain="aerospace",
        version="1.2.0",
        author="hive-collective",
        base_model=model_path,
        benchmarks={"domain_items": 3, "zero_pii_attested": True},
        signing_key=signing_secret,
    )
    assert genuine_zip.is_file()
    assert packed["verified"] is True
    assert packed["signature_alg"] == "hmac-sha256"

    v_ok = verify_cartridge(genuine_zip, signing_key=signing_secret)
    assert v_ok["valid"] is True
    assert v_ok["hmac_verified"] is True

    # 2. Tamper 1 SINGLE BYTE inside `adapters.safetensors` -> MUST fail verification & reject install!
    tampered_weights_zip = tmp_path / "tampered-weights.morel-cartridge.zip"
    _tamper_zip_member_1_byte(genuine_zip, tampered_weights_zip, "adapters.safetensors")

    v_bad_weights = verify_cartridge(tampered_weights_zip, signing_key=signing_secret)
    assert v_bad_weights["valid"] is False
    assert "tampered" in str(v_bad_weights["error"]).lower() or "mismatch" in str(v_bad_weights["error"]).lower()

    # Tamper 1 byte in `cartridge_manifest.json` -> MUST fail verification!
    tampered_manifest_zip = tmp_path / "tampered-manifest.morel-cartridge.zip"
    with zipfile.ZipFile(genuine_zip, "r") as zin, zipfile.ZipFile(
        tampered_manifest_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "cartridge_manifest.json":
                mf = json.loads(data.decode("utf-8"))
                mf["author"] = "evil-actor"
                data = json.dumps(mf, indent=2).encode("utf-8")
            zout.writestr(info.filename, data)
    v_bad_manifest = verify_cartridge(tampered_manifest_zip, signing_key=signing_secret)
    assert v_bad_manifest["valid"] is False

    # Zip-slip traversal archive -> MUST fail verification!
    zipslip_zip = tmp_path / "zipslip.morel-cartridge.zip"
    with zipfile.ZipFile(genuine_zip, "r") as zin, zipfile.ZipFile(
        zipslip_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for info in zin.infolist():
            zout.writestr(info.filename, zin.read(info.filename))
        zout.writestr("../pwned.txt", b"escape")
    v_zipslip = verify_cartridge(zipslip_zip, signing_key=signing_secret)
    assert v_zipslip["valid"] is False
    assert "zip-slip" in str(v_zipslip["error"]).lower() or "traversal" in str(v_zipslip["error"]).lower()

    # Register Personal Domain P as the user's active Personal LoRA adapter
    personal_rec = store.register_adapter(
        name="Personal Memory LoRA",
        base_model=model_path,
        path=str(personal_lora_dir),
        dream_run_id=None,
        parent_adapter_id=None,
        example_count=len(domain_p_items),
        val_loss=None,
        activate=True,
    )
    engine = LocalEngine(store)

    # Confirm install_cartridge rejects the 1-byte tampered archive!
    with pytest.raises(ValueError, match="verification failed"):
        install_cartridge(store, engine, tampered_weights_zip, stack_with_personal=True)

    # 3. Install GENUINE signed cartridge with auto-SVD stacking onto Personal LoRA!
    install_res = install_cartridge(
        store,
        engine,
        genuine_zip,
        stack_with_personal=True,
        cartridge_scale=0.65,
        personal_scale=0.80,
        target_rank=16,
    )
    assert install_res["ok"] is True
    assert install_res["stacked"] is True
    assert install_res["stacked_adapter"] is not None
    assert install_res["svd_metrics"] is not None
    assert float(install_res["svd_metrics"]["energy_retained_ratio"]) > 0.999
    assert float(install_res["svd_metrics"]["relative_frobenius_error"]) < 1e-4

    stacked_adapter_path = Path(str(install_res["stacked_adapter"]["path"]))
    assert (stacked_adapter_path / "adapters.safetensors").is_file()
    assert (stacked_adapter_path / "adapter_config.json").is_file()

    # 4. REAL MLX forward-pass proof: single stacked adapter lowers zero-context NLL on BOTH Domain C & Personal P!
    stacked_model, _ = mlx_lm.load(model_path, adapter_path=str(stacked_adapter_path))
    stacked_nll_c = evaluate_zero_context_nll(stacked_model, eval_c)
    stacked_nll_p = evaluate_zero_context_nll(stacked_model, eval_p)
    del stacked_model
    mx.clear_cache()

    assert stacked_nll_c is not None and stacked_nll_p is not None
    assert stacked_nll_c < base_nll_c * 0.70, (
        f"Stacked cartridge failed to lower Domain C NLL by >30%: {base_nll_c:.4f} -> {stacked_nll_c:.4f}"
    )
    assert stacked_nll_p < base_nll_p * 0.70, (
        f"Stacked cartridge failed to preserve/lower Personal Domain P NLL by >30%: {base_nll_p:.4f} -> {stacked_nll_p:.4f}"
    )

    # 5. Verify HTTP API (`/api/cartridges`, `/pack`, `/download`, `/install` multipart + tamper 400, `DELETE`)
    store.close()
    app = create_app(home_dir=home_dir)
    app_store: MorelStore = app.state.store
    with TestClient(app) as client:
        # Re-activate personal adapter before testing HTTP pack & multipart install
        app_store.activate_adapter(personal_rec["id"])

        # Pack via HTTP POST /api/cartridges/pack
        cart_c_rec = app_store.register_adapter(
            name="Helios-9 Raw Adapter",
            base_model=model_path,
            path=str(cartridge_lora_dir),
            dream_run_id=None,
            parent_adapter_id=None,
            example_count=len(domain_c_items),
            val_loss=None,
            activate=False,
        )
        pack_http = client.post(
            "/api/cartridges/pack",
            json={
                "adapter_id": cart_c_rec["id"],
                "name": "Helios-9 HTTP Pack",
                "domain": "aerospace",
                "version": "1.3.0",
                "author": "qa-http",
            },
        )
        assert pack_http.status_code == 200, pack_http.text
        pack_payload = pack_http.json()
        assert pack_payload["ok"] is True
        dl_url = pack_payload["download_url"]

        dl_resp = client.get(dl_url)
        assert dl_resp.status_code == 200
        assert dl_resp.headers["content-type"].startswith("application/zip")
        downloaded_bytes = dl_resp.content
        assert len(downloaded_bytes) > 512

        # Tampered archive uploaded via multipart POST /api/cartridges/install MUST return HTTP 400!
        bad_http = client.post(
            "/api/cartridges/install",
            files={
                "file": (
                    "tampered.morel-cartridge.zip",
                    tampered_weights_zip.read_bytes(),
                    "application/zip",
                )
            },
            data={"stack_with_personal": "true"},
        )
        assert bad_http.status_code == 400

        # Genuine archive uploaded via multipart POST /api/cartridges/install MUST succeed & auto-stack!
        good_http = client.post(
            "/api/cartridges/install",
            files={"file": ("helios9.morel-cartridge.zip", downloaded_bytes, "application/zip")},
            data={"stack_with_personal": "true", "cartridge_scale": "0.65", "personal_scale": "0.80"},
        )
        assert good_http.status_code == 200, good_http.text
        good_payload = good_http.json()
        assert good_payload["ok"] is True
        assert good_payload["stacked"] is True
        installed_id = good_payload["cartridge"]["id"]

        # GET /api/cartridges lists installed cartridges
        listed = client.get("/api/cartridges").json()
        assert any(c["id"] == installed_id for c in listed["cartridges"])

        # DELETE /api/cartridges/{id} removes cleanly
        deleted = client.delete(f"/api/cartridges/{installed_id}")
        assert deleted.status_code == 200
        assert deleted.json()["ok"] is True
        assert not any(c["id"] == installed_id for c in deleted.json()["cartridges"])

    # 6. Verify CLI `morel cartridge pack / verify / install / list` + `morel cluster topology`
    runner = CliRunner()
    cli_zip = tmp_path / "cli-packed.morel-cartridge.zip"

    res_pack = runner.invoke(
        cli_app,
        [
            "cartridge",
            "pack",
            str(cartridge_lora_dir),
            "--name",
            "CLI Helios Cartridge",
            "--domain",
            "aerospace",
            "--out",
            str(cli_zip),
            "--base-model",
            model_path,
        ],
    )
    assert res_pack.exit_code == 0, res_pack.output
    assert cli_zip.is_file()

    res_verify_ok = runner.invoke(cli_app, ["cartridge", "verify", str(cli_zip)])
    assert res_verify_ok.exit_code == 0, res_verify_ok.output
    assert "CARTRIDGE VERIFIED" in res_verify_ok.output

    res_verify_bad = runner.invoke(cli_app, ["cartridge", "verify", str(tampered_weights_zip)])
    assert res_verify_bad.exit_code != 0

    s_reactivate = MorelStore(home_dir=home_dir)
    try:
        s_reactivate.activate_adapter(personal_rec["id"])
    finally:
        s_reactivate.close()
    res_install = runner.invoke(cli_app, ["cartridge", "install", str(cli_zip), "--stack"])
    assert res_install.exit_code == 0, res_install.output
    assert "Installed Verified Hive Cartridge" in res_install.output
    assert "SVD Stacked" in res_install.output

    res_list = runner.invoke(cli_app, ["cartridge", "list"])
    assert res_list.exit_code == 0, res_list.output
    assert "Helios" in res_list.output
    assert "Cartridge" in res_list.output
    assert "VERIFIED" in res_list.output

    res_topo = runner.invoke(
        cli_app,
        ["cluster", "topology", "sandwich", "--head", "2", "--tail", "2", "--spot-check", "0.02"],
    )
    assert res_topo.exit_code == 0, res_topo.output

    mx.clear_cache()

    pct_c = (1.0 - stacked_nll_c / base_nll_c) * 100.0
    pct_p = (1.0 - stacked_nll_p / base_nll_p) * 100.0
    print(
        f"\n[PROOF 3 — SIGNED HIVE CARTRIDGE SVD STACK] Base NLL (C={base_nll_c:.4f}, P={base_nll_p:.4f}) -> "
        f"Stacked NLL (C={stacked_nll_c:.4f} [-{pct_c:.1f}%], P={stacked_nll_p:.4f} [-{pct_p:.1f}%]) | "
        f"energy_retained={install_res['svd_metrics']['energy_retained_ratio']:.6f} | "
        f"rel_frob_err={install_res['svd_metrics']['relative_frobenius_error']:.2e} | "
        f"1byte_tamper_rejected=True | zipslip_rejected=True"
    )
