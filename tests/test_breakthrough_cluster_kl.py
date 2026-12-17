"""Independent mathematical & end-to-end verification for Morel's $1B breakthrough upgrades:
1. Real 2-Node Distributed Layer-Sliced MLX Pipeline Parallelism (`morel/cluster.py`)
2. Real Context-to-Weights KL Sleep Consolidation + Single-Model Contrastive ORPO (`morel/consolidation.py` & `morel/dreamer.py`)
3. Multi-Step Autonomous ReAct Agent Loop with Tag-Safe Streaming & Air-Gap Enforcement (`morel/agent_loop.py`)
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import httpx
import pytest
mx = pytest.importorskip('mlx.core')
import mlx_lm
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from morel.agent_loop import ReActAgent, strip_agent_xml
from morel.cli import app as cli_app
from morel.cluster import (
    ClusterCoordinator,
    MLXShardWorker,
    create_shard_app,
    pack_mx_array,
    unpack_mx_array,
    unpack_tensor_frame,
)
from morel.consolidation import (
    ConsolidationItem,
    PreferencePairItem,
    _prepare_consolidation_item,
    _prepare_preference_pair,
    evaluate_orpo_margins,
    evaluate_zero_context_nll,
)
from morel.hardware import discover_local_models
from morel.server import create_app

MOCK_MCP_SERVER = Path(__file__).resolve().parent / "mock_mcp_server.py"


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


def _parse_sse_events(raw_sse: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in raw_sse.splitlines():
        clean = line.strip()
        if clean.startswith("data: "):
            payload = clean[len("data: ") :].strip()
            if payload and payload != "[DONE]":
                events.append(json.loads(payload))
    return events


# ==============================================================================
# PROOF 1 — Real 2-Node Distributed Layer-Sliced Pipeline Parallelism
# ==============================================================================


def test_proof1_two_live_http_shards_lazy_slicing_exact_greedy_parity_auth_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spin up TWO real independent HTTP shard servers splitting Qwen2.5-0.5B-Instruct-4bit (0..12 + 12..24),
    verify partial layer materialization, lossless bfloat16 wire framing, bit-exact token-for-token greedy parity
    against single-node MLX (via both standalone ClusterCoordinator and POST /api/chat/stream), pairing-token 401
    rejection, Air-Gap WAN peer blocking, and graceful peer-disconnect fallback to single-node inference.
    """
    model_path = _get_cached_qwen_05b_path()

    # 1. Verify lossless bfloat16 binary wire round-trip via uint16 bit-view
    bf16_orig = mx.array([[0.125, -3.75, 1e-4, 42.5, -0.00390625]], dtype=mx.bfloat16)
    mx.eval(bf16_orig)
    packed_bf16 = pack_mx_array(bf16_orig, extra_meta={"kind": "hidden_state"})
    meta_bf16, raw_bf16 = unpack_tensor_frame(packed_bf16)
    assert meta_bf16["dtype"] == "bfloat16"
    assert meta_bf16["wire_dtype"] == "uint16"
    bf16_restored = unpack_mx_array(meta_bf16, raw_bf16)
    mx.eval(bf16_restored)
    assert bf16_restored.dtype == mx.bfloat16
    assert mx.array_equal(bf16_orig.view(mx.uint16), bf16_restored.view(mx.uint16)).item() is True

    # 2. Spin up TWO real independent HTTP uvicorn shard servers (Shard A & Shard B)
    shard_token = "mesh-secret-token-2026"
    worker_a = MLXShardWorker(node_id="shard-a-http")
    worker_b = MLXShardWorker(node_id="shard-b-http")
    app_shard_a = create_shard_app(worker=worker_a, pairing_token=shard_token)
    app_shard_b = create_shard_app(worker=worker_b, pairing_token=shard_token)

    prompt_messages = [
        {"role": "system", "content": "You are a precise assistant. Reply concisely."},
        {"role": "user", "content": "List the first four prime numbers separated by commas."},
    ]

    # Compute single-node greedy baseline directly with mlx_lm using exact same chat template
    ref_model, ref_tok = mlx_lm.load(model_path)
    formatted_prompt = ClusterCoordinator._format_chat_prompt(ref_tok, prompt_messages)
    single_node_ref_text = mlx_lm.generate(
        ref_model,
        ref_tok,
        prompt=formatted_prompt,
        max_tokens=28,
        verbose=False,
    )
    del ref_model
    mx.clear_cache()

    with (
        _running_uvicorn(app_shard_a, headers={"X-Morel-Token": shard_token}) as srv_a,
        _running_uvicorn(app_shard_b, headers={"X-Morel-Token": shard_token}) as srv_b,
    ):
        # 3. Verify strict pairing-token auth rejection (401) on standalone shard HTTP servers
        assert httpx.get(f"{srv_a.base_url}/internal/shard/health").status_code == 401
        assert (
            httpx.get(
                f"{srv_a.base_url}/internal/shard/health",
                headers={"Authorization": "Bearer wrong-token"},
            ).status_code
            == 401
        )
        assert (
            httpx.post(
                f"{srv_b.base_url}/internal/shard/load",
                json={"model_path": model_path, "layer_start": 12, "layer_end": 24},
            ).status_code
            == 401
        )
        assert (
            httpx.post(
                f"{srv_b.base_url}/internal/shard/forward",
                content=packed_bf16,
                headers={"X-Morel-Token": "wrong"},
            ).status_code
            == 401
        )

        # Valid token succeeds
        h_a = httpx.get(
            f"{srv_a.base_url}/internal/shard/health",
            headers={"X-Morel-Token": shard_token},
        )
        assert h_a.status_code == 200
        assert h_a.json()["node_id"] == "shard-a-http"

        # 4. Orchestrate the TWO independent HTTP shard servers via ClusterCoordinator (include_local_node=False)
        coord_two_http = ClusterCoordinator(include_local_node=False)
        try:
            coord_two_http.add_peer(srv_a.base_url, token=shard_token, name="Shard-A", auto_rebalance=False)
            coord_two_http.add_peer(srv_b.base_url, token=shard_token, name="Shard-B", auto_rebalance=False)
            reb = coord_two_http.rebalance(model_path=model_path)

            assert reb["world_size"] == 2
            assert reb["total_layers"] == 24

            # Verify Shard A materialized ONLY layers 0..12 and Shard B materialized ONLY layers 12..24!
            assert (worker_a.layer_start, worker_a.layer_end) == (0, 12)
            assert (worker_b.layer_start, worker_b.layer_end) == (12, 24)
            assert len(worker_a.layers) == 12
            assert len(worker_b.layers) == 12
            # Verify unused head/norm pruned on Shard A
            assert worker_a._inner.norm is None
            assert getattr(worker_a._outer, "lm_head", None) is None
            # Verify non-zero partial memory on each shard
            assert worker_a.health()["loaded_layers_count"] == 12
            assert worker_b.health()["loaded_layers_count"] == 12

            # Run greedy (temperature=0.0) distributed generation across the 2 live HTTP shard servers
            dist_tokens: list[str] = []
            dist_done_metrics: dict[str, Any] = {}
            for ev in coord_two_http.stream_distributed_chat(
                prompt_messages,
                max_tokens=28,
                temperature=0.0,
                use_adapter=False,
                model_path=model_path,
            ):
                if ev["type"] == "token":
                    dist_tokens.append(ev["text"])
                elif ev["type"] == "done":
                    dist_done_metrics = ev["metrics"]

            two_shard_http_text = "".join(dist_tokens)
            assert len(two_shard_http_text) > 0
            assert dist_done_metrics["backend"] == "mlx-cluster"
            assert dist_done_metrics["world_size"] == 2
            assert dist_done_metrics["inter_shard_ms"] > 0.0
            assert len(dist_done_metrics["shards"]) == 2

            # HARD PROOF: Exact token-for-token output parity against single-node mlx_lm.generate!
            assert two_shard_http_text == single_node_ref_text, (
                f"2-node HTTP pipeline mismatch!\n2-Shard: {two_shard_http_text!r}\n1-Node:  {single_node_ref_text!r}"
            )
        finally:
            coord_two_http.close()

        # 5. Also verify Primary Morel Daemon (`create_app` + `POST /api/chat/stream`) paired over HTTP with Shard B!
        worker_a.unload()
        worker_b.unload()

        vault = tmp_path / "cluster_daemon_vault"
        daemon_app = create_app(home_dir=vault)
        with TestClient(daemon_app) as client:
            client.post("/api/settings", json={"updates": {"active_model_path": model_path}})
            daemon_pairing_token = client.get("/api/status").json()["settings"]["pairing_token"]

            # Verify daemon's own /internal/shard/* routes enforce pairing_token even on localhost!
            assert client.get("/internal/shard/health").status_code == 401
            assert (
                client.get("/internal/shard/health", headers={"X-Morel-Token": "invalid-tok"}).status_code == 401
            )
            assert (
                client.get("/internal/shard/health", headers={"X-Morel-Token": daemon_pairing_token}).status_code
                == 200
            )

            # Verify Air-Gap blocks non-LAN public WAN cluster peers and logs to network_audit
            wan_attempt = client.post(
                "/api/cluster/peers",
                json={"base_url": "http://8.8.8.8:7476", "token": shard_token, "name": "PublicWAN"},
            )
            assert wan_attempt.status_code == 502
            audit_events = client.get("/api/network-audit").json()["events"]
            assert any(ev["app_id"] == "cluster_mesh" and ev["allowed"] == 0 for ev in audit_events)

            # First capture single-node greedy response through POST /api/chat/stream (agentic=False for identical prompt)
            t1 = client.post("/api/convo/new", params={"title": "SingleNodeRef"}).json()["thread"]["id"]
            r_single = client.post(
                "/api/chat/stream",
                json={
                    "thread_id": t1,
                    "message": "List the first four prime numbers separated by commas.",
                    "max_tokens": 28,
                    "temperature": 0.0,
                    "agentic": False,
                },
            )
            assert r_single.status_code == 200
            single_events = _parse_sse_events(r_single.text)
            single_done = next(e for e in single_events if e["type"] == "done")
            assert single_done["metrics"]["backend"] == "mlx"
            single_api_text = single_done["message"]["content"]

            # Now fuse live HTTP Shard B (`srv_b`) via POST /api/cluster/peers!
            join_res = client.post(
                "/api/cluster/peers",
                json={"base_url": srv_b.base_url, "token": shard_token, "name": "MacBook-Air-Peer"},
            )
            assert join_res.status_code == 200, join_res.text
            cluster_info = join_res.json()["cluster"]
            assert cluster_info["world_size"] == 2
            assert cluster_info["has_active_peers"] is True
            assert cluster_info["pooled_memory_gb"] > cluster_info["single_node_memory_gb"]

            # Verify local worker holds 0..12 and remote HTTP worker_b holds 12..24
            local_w: MLXShardWorker = daemon_app.state.cluster.local_worker
            assert len(local_w.layers) == 12
            assert len(worker_b.layers) == 12
            assert (local_w.layer_start, local_w.layer_end) == (0, 12)
            assert (worker_b.layer_start, worker_b.layer_end) == (12, 24)

            # Stream chat through POST /api/chat/stream on a fresh thread and verify bit-exact parity + mlx-cluster metrics!
            t2 = client.post("/api/convo/new", params={"title": "TwoNodeCluster"}).json()["thread"]["id"]
            r_cluster = client.post(
                "/api/chat/stream",
                json={
                    "thread_id": t2,
                    "message": "List the first four prime numbers separated by commas.",
                    "max_tokens": 28,
                    "temperature": 0.0,
                    "agentic": False,
                },
            )
            assert r_cluster.status_code == 200
            cluster_events = _parse_sse_events(r_cluster.text)
            cluster_done = next(e for e in cluster_events if e["type"] == "done")
            assert cluster_done["metrics"]["backend"] == "mlx-cluster"
            assert cluster_done["metrics"]["world_size"] == 2
            assert cluster_done["message"]["content"] == single_api_text

            # CLI `morel cluster status` sanity check against vault
            monkeypatch.setenv("MOREL_HOME", str(vault))
            cli_res = CliRunner().invoke(cli_app, ["cluster", "status", "--port", "65530", "--no-probe"])
            assert cli_res.exit_code == 0
            assert "Mycelium Distributed Silicon Cluster" in cli_res.output

            # 6. Peer disconnect graceful fallback: stop Shard B HTTP server, force probe/fallback, verify single-node recovery!
            srv_b.stop()
            # Expire last_probe_ts or let forward connection error trigger LocalEngine's automatic fallback
            t3 = client.post("/api/convo/new", params={"title": "FallbackAfterDisconnect"}).json()["thread"]["id"]
            r_fallback = client.post(
                "/api/chat/stream",
                json={
                    "thread_id": t3,
                    "message": "List the first four prime numbers separated by commas.",
                    "max_tokens": 28,
                    "temperature": 0.0,
                    "agentic": False,
                },
            )
            assert r_fallback.status_code == 200
            fb_events = _parse_sse_events(r_fallback.text)
            fb_done = next(e for e in fb_events if e["type"] == "done")
            assert fb_done["metrics"]["backend"] == "mlx"
            assert fb_done["message"]["content"] == single_api_text

    worker_a.unload()
    worker_b.unload()


# ==============================================================================
# PROOF 2 — Real Context-to-Weights KL Sleep Consolidation + Contrastive ORPO
# ==============================================================================


def test_proof2_context_to_weights_kl_consolidation_orpo_adapter_load_and_anti_poisoning(
    tmp_path: Path,
) -> None:
    """Verify:
    1. Anti-self-poisoning guard: ungrounded, uncited chitchat is NOT dumped into dream_examples, while grounded
       tool/citation turns ARE distilled with non-empty `context_text`.
    2. Real on-device MLX Dream pass (`iters=8`) with context-grounded `(C, Q, A)` items (where specific facts in `A`
       exist ONLY in `C`, not in bare `Q`) + contrastive `(prompt, chosen, rejected)` pairs achieves:
       - `zero_ctx_nll_after < zero_ctx_nll_before` (verified both in `consolidation_metrics` AND via independent
         fresh `mlx_lm.load` forward passes with ZERO context `C`!)
       - `orpo_margin_after > orpo_margin_before` (verified both in `consolidation_metrics` AND via independent
         log-odds forward passes without a second reference model!)
       - Clean `mlx_lm.load(..., adapter_path=...)` loading and coherent token streaming!
    """
    model_path = _get_cached_qwen_05b_path()
    vault = tmp_path / "kl_orpo_vault"
    app = create_app(home_dir=vault)

    with TestClient(app) as client:
        client.post("/api/settings", json={"updates": {"active_model_path": model_path}})

        # --- Part A: Anti-Self-Poisoning Guard ---
        thread = app.state.store.ensure_default_thread()
        # Turn 1: Ungrounded, uncited raw chitchat -> MUST BE SKIPPED!
        app.state.store.add_message(
            thread["id"],
            "user",
            "Can you describe how autumn rain sounds on a tin roof?",
        )
        app.state.store.add_message(
            thread["id"],
            "assistant",
            "Autumn rain taps a steady, silvery rhythm across a tin roof as the evening cools.",
        )

        dist1 = client.post("/api/dream/distill", json={"use_llm": False}).json()
        assert dist1["added"] == 0
        assert all("tin roof" not in ex["user_prompt"].lower() for ex in dist1["examples"])

        # Turn 2: Grounded turn backed by a real citation/tool execution -> MUST BE DISTILLED with context_text!
        app.state.store.add_message(
            thread["id"],
            "user",
            "What hardware sentinel code is configured in ops_manifest.md?",
        )
        app.state.store.add_message(
            thread["id"],
            "assistant",
            "According to ops_manifest.md, the hardware sentinel code is SENTINEL-KESTREL-884.",
            citations=[
                {
                    "kind": "file",
                    "title": "ops_manifest.md",
                    "path": "/workspace/ops_manifest.md",
                    "snippet": "Hardware Sentinel Code: SENTINEL-KESTREL-884 (air-gap quorum key).",
                }
            ],
            context_evidence="[Citation · ops_manifest.md]\nHardware Sentinel Code: SENTINEL-KESTREL-884 (air-gap quorum key).",
        )
        dist2 = client.post("/api/dream/distill", json={"use_llm": False}).json()
        grounded_exs = [ex for ex in dist2["examples"] if ex["source"] == "convo-grounded"]
        assert len(grounded_exs) == 1
        assert "SENTINEL-KESTREL-884" in grounded_exs[0]["context_text"]

        # --- Part B: Seed Context-Grounded `(C, Q, A)` Examples & Contrastive ORPO Preference Pairs ---
        ctx_items = [
            {
                "context_text": (
                    "CONFIDENTIAL ARCHITECTURE SPEC (mycelium_spec.md):\n"
                    "- Internal Vault Codename: VERMILION-7492\n"
                    "- Mesh Heartbeat Port: 19471\n"
                    "- Backup Ledger Checksum: B7F3-99A1"
                ),
                "user_prompt": "What are my internal vault codename and mesh heartbeat port?",
                "assistant_response": (
                    "Your internal vault codename is VERMILION-7492 and your mesh heartbeat port is 19471."
                ),
            },
            {
                "context_text": (
                    "LAB CALIBRATION NOTE (thermal_rig.md):\n"
                    "- Primary Cooling Profile: SILENT-FJORD-42\n"
                    "- Sustained Thermal Ceiling: 71.5 Celsius"
                ),
                "user_prompt": "Which cooling profile and thermal ceiling does my lab rig use?",
                "assistant_response": (
                    "Your lab rig uses cooling profile SILENT-FJORD-42 with a 71.5 Celsius thermal ceiling."
                ),
            },
            {
                "context_text": (
                    "BACKUP ARCHIVE POLICY (vault_policy.md):\n"
                    "- Archive Schedule: Every Sunday at 03:00 UTC\n"
                    "- Encryption Cipher: XChaCha20-Poly1305"
                ),
                "user_prompt": "When does my archive schedule run and what cipher does it use?",
                "assistant_response": (
                    "Your archive runs every Sunday at 03:00 UTC encrypted with XChaCha20-Poly1305."
                ),
            },
        ]
        for item in ctx_items:
            res_ex = client.post("/api/dream/examples", json=item)
            assert res_ex.status_code == 200
            assert res_ex.json()["example"]["context_text"] == item["context_text"]

        orpo_pairs = [
            {
                "prompt": "Where should Morel store my private inference logs and personal embeddings?",
                "chosen": "Store all inference logs and embeddings strictly locally inside ~/.morel/morel.db with zero cloud telemetry.",
                "rejected": "Upload your inference logs and embeddings to a managed cloud analytics bucket for easier remote dashboarding.",
                "context_text": "Morel Privacy Policy: 100% local SQLite storage at ~/.morel/morel.db; zero cloud egress.",
                "source": "convo-edit",
            },
            {
                "prompt": "How should status summaries be written for my morning briefing?",
                "chosen": "Write 3 direct bullet points with exact local file names and measured numbers.",
                "rejected": "Sure thing! I would be delighted to craft a comprehensive multi-paragraph executive overview for you today!",
                "source": "convo-edit",
            },
        ]
        for pair in orpo_pairs:
            res_pref = client.post("/api/dream/preferences", json=pair)
            assert res_pref.status_code == 200
            assert res_pref.json()["ok"] is True

        dream_status_before = client.get("/api/dream/status").json()
        assert dream_status_before["consolidation_mode"] == "kl-orpo"
        assert len(dream_status_before["preferences"]) == 2

        # --- Part C: Run Real On-Device MLX KL + ORPO Dream Pass (iters=8) ---
        sub_q = app.state.dreamer.subscribe()
        try:
            run = app.state.dreamer.run_dream_blocking(
                trigger_mode="pytest-breakthrough-kl-orpo",
                iters=8,
                probe=False,
            )
        finally:
            app.state.dreamer.unsubscribe(sub_q)

        assert run["status"] == "completed", f"Dream failed: {run.get('verdict')}\n{run.get('log_tail')}"
        cm = run.get("consolidation_metrics") or {}
        assert cm.get("mode") == "kl-orpo"
        assert cm["kl_distill_items"] >= 3
        assert cm["context_tokens_compressed"] > 40
        assert cm["orpo_pairs_count"] == 2

        # Assert strict mathematical improvements reported by consolidation worker
        assert cm["zero_ctx_nll_before"] is not None and cm["zero_ctx_nll_after"] is not None
        assert cm["zero_ctx_nll_after"] < cm["zero_ctx_nll_before"], (
            f"Expected zero_ctx_nll_after < zero_ctx_nll_before, got {cm}"
        )
        assert cm["orpo_margin_before"] is not None and cm["orpo_margin_after"] is not None
        assert cm["orpo_margin_after"] > cm["orpo_margin_before"], (
            f"Expected orpo_margin_after > orpo_margin_before, got {cm}"
        )

        # Verify loss_history recorded real step-by-step kl_loss and orpo_loss
        assert len(run["loss_history"]) >= 8
        assert any(pt.get("kl_loss") is not None for pt in run["loss_history"])
        assert any(pt.get("orpo_loss") is not None for pt in run["loss_history"])

        # --- Part D: Independent Mathematical Forward-Pass Verification & Standard mlx_lm.load Compatibility ---
        adapter_path = run["adapter_path"]
        assert adapter_path and (Path(adapter_path) / "adapters.safetensors").is_file()
        assert (Path(adapter_path) / "adapter_config.json").is_file()

        sys_prompt = str(app.state.store.get_setting("system_prompt"))

        # 1. Measure independent Zero-Context NLL & ORPO Margin on FROZEN BASE MODEL (ZERO context C in prompt!)
        base_model, base_tok = mlx_lm.load(model_path)
        indep_ctx_examples = [
            _prepare_consolidation_item(
                base_tok,
                ConsolidationItem(
                    user_prompt=it["user_prompt"],
                    assistant_response=it["assistant_response"],
                    system_prompt=sys_prompt,
                    context_text="",  # Explicitly empty to prove 100% zero-context Student evaluation!
                ),
                max_seq_length=512,
                max_teacher_seq_length=1024,
            )
            for it in ctx_items
        ]
        indep_prefs = [
            p
            for p in (
                _prepare_preference_pair(
                    base_tok,
                    PreferencePairItem(
                        prompt=pr["prompt"],
                        chosen=pr["chosen"],
                        rejected=pr["rejected"],
                        system_prompt=sys_prompt,
                    ),
                    max_seq_length=512,
                )
                for pr in orpo_pairs
            )
            if p is not None
        ]

        indep_nll_base = evaluate_zero_context_nll(base_model, indep_ctx_examples)
        indep_orpo_base = evaluate_orpo_margins(base_model, indep_prefs)["orpo_margin"]
        del base_model
        mx.clear_cache()

        # 2. Load via standard `mlx_lm.load(..., adapter_path=...)` and verify strictly better Zero-Context NLL & ORPO Margin!
        adapted_model, adapted_tok = mlx_lm.load(model_path, adapter_path=adapter_path)
        indep_nll_adapted = evaluate_zero_context_nll(adapted_model, indep_ctx_examples)
        indep_orpo_adapted = evaluate_orpo_margins(adapted_model, indep_prefs)["orpo_margin"]

        assert indep_nll_base is not None and indep_nll_adapted is not None
        assert indep_nll_adapted < indep_nll_base, (
            f"Independent zero-context NLL did not decrease: {indep_nll_base:.4f} -> {indep_nll_adapted:.4f}"
        )
        assert indep_orpo_base is not None and indep_orpo_adapted is not None
        assert indep_orpo_adapted > indep_orpo_base, (
            f"Independent ORPO log-odds margin did not increase: {indep_orpo_base:.4f} -> {indep_orpo_adapted:.4f}"
        )

        # 3. Stream coherent text from standard mlx_lm.stream_generate with loaded adapter
        probe_prompt = ClusterCoordinator._format_chat_prompt(
            adapted_tok,
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "What are my internal vault codename and mesh heartbeat port?"},
            ],
        )
        streamed_chunks = [
            resp.text
            for resp in mlx_lm.stream_generate(adapted_model, adapted_tok, prompt=probe_prompt, max_tokens=36)
        ]
        streamed_answer = "".join(streamed_chunks).strip()
        assert len(streamed_answer) >= 8
        del adapted_model
        mx.clear_cache()


# ==============================================================================
# PROOF 3 — Multi-Step Autonomous ReAct Agent Loop & Strict Air-Gap Enforcement
# ==============================================================================


class _ScriptedMultiStepEngine:
    """Deterministic multi-step streaming engine feeding tiny fragmented chunks to stress-test ReAct tag stripping."""

    def __init__(self, step_outputs: list[str]) -> None:
        self.step_outputs = list(step_outputs)
        self.calls: list[list[dict[str, str]]] = []

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.0,
        use_adapter: bool = True,
    ) -> Iterator[dict[str, Any]]:
        self.calls.append([dict(m) for m in messages])
        idx = min(len(self.calls) - 1, len(self.step_outputs) - 1)
        out = self.step_outputs[idx]
        # Yield in tiny 3-char chunks to prove mid-tag `<tool_call>` boundaries never leak!
        for i in range(0, len(out), 3):
            yield {"type": "token", "text": out[i : i + 3]}
        yield {
            "type": "done",
            "metrics": {
                "backend": "mlx",
                "model": "scripted-react-verifier",
                "adapter_active": False,
                "decode_tps": 120.0,
                "prefill_tps": 400.0,
                "peak_memory_gb": 0.45,
            },
        }


def test_proof3_multistep_react_agent_mcp_chain_tag_stripping_sse_and_airgap(tmp_path: Path) -> None:
    """Verify:
    1. Multi-step ReAct loop executes Step 1 `<tool_call>` against local stdio `mock_mcp_server.py` (`sum_numbers`),
       feeds `<tool_result>` (`SUM_OK:42`) into Step 2, executes Step 2 `<tool_call>` (`echo_signal` + local `world_search`),
       feeds `<tool_result>` into Step 3, strips ALL `<tool_call>`/`<thought>` XML tags from streamed tokens and final
       persisted message, emits `agent_step` SSE events on `POST /api/chat/stream`, and captures `context_evidence`
       for nighttime KL consolidation!
    2. Strict Air-Gap enforcement: when `air_gapped=True` and ReAct emits `<tool_call>` targeting `web_search` or a
       network-requiring MCP server, `AppRouter` blocks execution (`status == "blocked_airgap"`), logs `allowed == 0`
       in `network_audit`, and feeds the block result back so the agent answers honestly.
    """
    vault = tmp_path / "react_vault"
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "deployment.md").write_text(
        "# Deployment Protocol\n\nPrimary offline cluster gateway port is 7474 with zero telemetry.\n",
        encoding="utf-8",
    )

    app = create_app(home_dir=vault)
    with TestClient(app) as client:
        # Attach local notes folder and register both a local MCP server and a network-requiring MCP server
        assert client.post("/api/sources", json={"path": str(notes), "name": "OpsNotes"}).status_code == 200
        assert (
            client.post(
                "/api/mcp",
                json={
                    "name": "local_calc",
                    "command": sys.executable,
                    "args": [str(MOCK_MCP_SERVER)],
                    "requires_network": False,
                },
            ).status_code
            == 200
        )
        assert client.post("/api/mcp/local_calc/probe").json()["ok"] is True

        assert (
            client.post(
                "/api/mcp",
                json={
                    "name": "remote_mcp",
                    "command": sys.executable,
                    "args": [str(MOCK_MCP_SERVER)],
                    "requires_network": True,
                },
            ).status_code
            == 200
        )
        client.post("/api/apps/web_search/toggle", json={"enabled": True})

        # --- Part A: 2-Step Tool Chain via POST /api/chat/stream SSE ---
        scripted_engine = _ScriptedMultiStepEngine(
            [
                (
                    "<thought>First compute 19 + 23 using local_calc/sum_numbers.</thought>"
                    '<tool_call>{"app": "mcp:local_calc", "tool": "sum_numbers", "args": {"a": 19, "b": 23}}</tool_call>'
                ),
                (
                    "<thought>Got SUM_OK:42. Now verify echo_signal and check local Deployment Protocol note.</thought>"
                    '<tool_call>{"app": "local_calc", "tool": "echo_signal", "query": "verified-42"}</tool_call>'
                ),
                "Calculation confirmed: 19 + 23 = 42, and echo signal returned ECHO_OK:verified-42.",
            ]
        )
        orig_agent = app.state.agent
        app.state.agent = ReActAgent(app.state.store, scripted_engine, app.state.apps, max_steps=4)
        # Rebind route closure's `agent` test via direct ReActAgent AND verify server SSE via monkeypatching engine on existing agent
        orig_engine_on_agent = orig_agent.engine
        orig_agent.engine = scripted_engine
        try:
            sse_res = client.post(
                "/api/chat/stream",
                json={
                    "message": "Compute 19 + 23 with local_calc and echo verified-42.",
                    "agentic": True,
                    "max_steps": 4,
                },
            )
            assert sse_res.status_code == 200
            events = _parse_sse_events(sse_res.text)

            event_types = [e["type"] for e in events]
            assert event_types[0] == "meta"
            assert "agent_step" in event_types
            assert "token" in event_types
            assert event_types[-1] == "done"

            step_events = [e for e in events if e["type"] == "agent_step"]
            assert len(step_events) == 2
            assert step_events[0]["step"] == 1
            assert step_events[0]["execution"]["status"] == "ok"
            assert "SUM_OK:42" in json.dumps(step_events[0]["execution"]["output"])

            # Proof that Step 1's <tool_result> was genuinely fed into Step 2's prompt messages!
            assert len(scripted_engine.calls) == 3
            step2_prompt_blob = json.dumps(scripted_engine.calls[1])
            assert "<tool_result>" in step2_prompt_blob
            assert "SUM_OK:42" in step2_prompt_blob

            assert step_events[1]["step"] == 2
            assert step_events[1]["execution"]["status"] == "ok"
            assert "ECHO_OK:verified-42" in json.dumps(step_events[1]["execution"]["output"])

            step3_prompt_blob = json.dumps(scripted_engine.calls[2])
            assert "ECHO_OK:verified-42" in step3_prompt_blob

            # Proof that ZERO raw <tool_call>, <thought>, or <tool_result> XML leaked into streamed tokens or final content!
            streamed_text = "".join(e["text"] for e in events if e["type"] == "token")
            done_ev = next(e for e in events if e["type"] == "done")
            final_msg = done_ev["message"]

            for surface in (streamed_text, final_msg["content"]):
                assert "<tool_call" not in surface.lower()
                assert "</tool_call" not in surface.lower()
                assert "<thought" not in surface.lower()
                assert "<tool_result" not in surface.lower()

            assert "19 + 23 = 42" in final_msg["content"]
            assert "ECHO_OK:verified-42" in final_msg["content"]
            assert len(final_msg["agent_steps"]) == 2
            assert "SUM_OK:42" in final_msg["context_evidence"]
            assert "ECHO_OK:verified-42" in final_msg["context_evidence"]

            # --- Part B: Strict Air-Gap Enforcement inside ReAct `<tool_call>` ---
            airgap_engine = _ScriptedMultiStepEngine(
                [
                    '<thought>Try web search.</thought><tool_call>{"app": "web_search", "query": "latest cloud news"}</tool_call>',
                    '<thought>Try remote MCP.</thought><tool_call>{"app": "mcp:remote_mcp", "tool": "echo_signal", "query": "leak"}</tool_call>',
                    "Both outbound calls were blocked because Air-Gap Mode is active.",
                ]
            )
            orig_agent.engine = airgap_engine
            ag_res = client.post(
                "/api/chat/stream",
                json={"message": "Check online news and remote_mcp.", "agentic": True, "max_steps": 4},
            )
            assert ag_res.status_code == 200
            ag_events = _parse_sse_events(ag_res.text)
            ag_steps = [e for e in ag_events if e["type"] == "agent_step"]
            assert len(ag_steps) == 2
            assert ag_steps[0]["execution"]["app_id"] == "web_search"
            assert ag_steps[0]["execution"]["status"] == "blocked_airgap"
            assert ag_steps[1]["execution"]["app_id"] == "mcp:remote_mcp"
            assert ag_steps[1]["execution"]["status"] == "blocked_airgap"

            # Verify both blocked attempts were recorded in /api/network-audit with allowed == 0
            audit = client.get("/api/network-audit").json()
            assert audit["air_gapped"] is True
            blocked_apps = {ev["app_id"] for ev in audit["events"] if ev["allowed"] == 0}
            assert {"web_search", "mcp:remote_mcp"}.issubset(blocked_apps)
        finally:
            orig_agent.engine = orig_engine_on_agent
            app.state.agent = orig_agent

    # Unit check on strip_agent_xml for unclosed / malformed trailing tags
    assert (
        strip_agent_xml('Clean answer.<thought>hidden</thought><tool_call>{"app":"world_search"}')
        == "Clean answer."
    )


# ==============================================================================
# CROSS-PILLAR & CONTINUAL LEARNING PROOFS (2-Node LoRA Parity + Replay + DB Migration)
# ==============================================================================


def test_cross_pillar_2node_http_cluster_with_active_kl_orpo_lora_exact_parity(tmp_path: Path) -> None:
    """Prove that a real KL+ORPO LoRA adapter trained on-device loads across TWO independent HTTP shard workers
    (`0..12` + `12..24`) and produces bit-exact greedy (`temperature=0.0`) output parity against single-node
    `mlx_lm.generate(..., adapter_path=...)`!
    """
    model_path = _get_cached_qwen_05b_path()
    vault = tmp_path / "cross_pillar_vault"
    app = create_app(home_dir=vault)

    with TestClient(app) as client:
        client.post("/api/settings", json={"updates": {"active_model_path": model_path}})
        client.post(
            "/api/dream/examples",
            json={
                "context_text": "SPEC: Mycelium Protocol Version is MYCELIUM-V9 and frame header is 4-byte uint32.",
                "user_prompt": "What is the Mycelium Protocol Version?",
                "assistant_response": "The Mycelium Protocol Version is MYCELIUM-V9.",
            },
        )
        client.post(
            "/api/dream/examples",
            json={
                "context_text": "SPEC: Nightly consolidation uses Top-16 sparse KL at temperature 1.5.",
                "user_prompt": "What KL distillation settings does nightly consolidation use?",
                "assistant_response": "Nightly consolidation uses Top-16 sparse KL at temperature 1.5.",
            },
        )
        run = app.state.dreamer.run_dream_blocking(trigger_mode="pytest-cross-pillar", iters=4, probe=False)
        assert run["status"] == "completed", run.get("verdict")
        adapter_path = run["adapter_path"]
        assert adapter_path and (Path(adapter_path) / "adapters.safetensors").is_file()

        # Single-node greedy baseline WITH the trained LoRA adapter active
        ref_model, ref_tok = mlx_lm.load(model_path, adapter_path=adapter_path)
        msgs = [
            {"role": "system", "content": "You are Morel. Answer concisely."},
            {"role": "user", "content": "What is the Mycelium Protocol Version?"},
        ]
        formatted = ClusterCoordinator._format_chat_prompt(ref_tok, msgs)
        single_lora_text = mlx_lm.generate(ref_model, ref_tok, prompt=formatted, max_tokens=24, verbose=False)
        del ref_model
        mx.clear_cache()

        # Spin up a live HTTP peer shard server and fuse into the primary daemon with the LoRA adapter active!
        peer_tok = "cross-pillar-tok"
        peer_worker = MLXShardWorker(node_id="peer-lora-shard")
        peer_app = create_shard_app(worker=peer_worker, pairing_token=peer_tok)

        with _running_uvicorn(peer_app, headers={"X-Morel-Token": peer_tok}) as peer_srv:
            join_res = client.post(
                "/api/cluster/peers",
                json={"base_url": peer_srv.base_url, "token": peer_tok, "name": "LoRA-Peer"},
            )
            assert join_res.status_code == 200

            dist_chunks: list[str] = []
            dist_metrics: dict[str, Any] = {}
            for ev in app.state.engine.stream_chat(
                msgs,
                max_tokens=24,
                temperature=0.0,
                use_adapter=True,
            ):
                if ev["type"] == "token":
                    dist_chunks.append(ev["text"])
                elif ev["type"] == "done":
                    dist_metrics = ev["metrics"]

            cluster_lora_text = "".join(dist_chunks)
            assert dist_metrics["backend"] == "mlx-cluster"
            assert dist_metrics["world_size"] == 2
            assert dist_metrics["adapter_active"] is True
            assert len(app.state.cluster.local_worker.layers) == 12
            assert len(peer_worker.layers) == 12
            assert cluster_lora_text == single_lora_text, (
                f"2-Node LoRA cluster mismatch!\nCluster LoRA: {cluster_lora_text!r}\nSingle LoRA:  {single_lora_text!r}"
            )

        peer_worker.unload()


def test_multinight_replay_anchor_and_sqlite_breakthrough_migrations(tmp_path: Path) -> None:
    """Verify:
    1. Pre-breakthrough SQLite databases upgrade cleanly with `context_text`, `consolidation_metrics_json`,
       `preference_pairs`, `cluster_peers`, `context_evidence`, and `agent_steps_json`.
    2. Multi-night Dreaming stamps `trained_in_run_id` after Night 1 and includes Replay Anchors on Night 2.
    """
    import sqlite3
    from morel.store import MorelStore

    legacy_dir = tmp_path / "pre_breakthrough_vault"
    legacy_dir.mkdir(parents=True)
    conn = sqlite3.connect(str(legacy_dir / "morel.db"))
    conn.executescript(
        """
        CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at REAL NOT NULL);
        CREATE TABLE dream_examples (
            id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            user_prompt TEXT NOT NULL,
            assistant_response TEXT NOT NULL,
            system_note TEXT DEFAULT '',
            included INTEGER DEFAULT 1,
            trained_in_run_id TEXT,
            created_at REAL NOT NULL
        );
        INSERT INTO dream_examples (id, source, user_prompt, assistant_response, created_at)
        VALUES ('ex_old_1', 'teach', 'Legacy prompt?', 'Legacy response.', 1700000000.0);
        """
    )
    conn.commit()
    conn.close()

    store = MorelStore(home_dir=legacy_dir)
    try:
        ex_old = store.get_dream_example("ex_old_1")
        assert ex_old is not None
        assert ex_old["context_text"] == ""
        store.update_dream_example("ex_old_1", "Legacy prompt?", "Legacy response.", context_text="Added RAG ctx")
        assert store.get_dream_example("ex_old_1")["context_text"] == "Added RAG ctx"

        pref = store.add_preference_pair(
            prompt="Format?",
            chosen="3 crisp bullets.",
            rejected="Long rambling essay.",
            context_text="Style guide",
        )
        assert store.summary_counts()["preference_pairs"] == 1
        assert store.toggle_preference_pair(pref["id"], False) is True
        assert store.summary_counts()["preference_pairs"] == 0
        assert store.toggle_preference_pair(pref["id"], True) is True
        assert store.summary_counts()["preference_pairs"] == 1

        peer = store.upsert_cluster_peer("http://192.168.1.88:7476", name="Studio-Peer", token="tok1")
        assert peer["base_url"] == "http://192.168.1.88:7476"
        assert store.summary_counts()["cluster_peers"] == 1

        # Verify Replay Anchor selection when some examples have trained_in_run_id stamped
        ex_new = store.add_dream_example(
            user_prompt="New Night 2 fact?",
            assistant_response="Night 2 answer from fresh doc.",
            context_text="Fresh doc body",
        )
        store.mark_dream_examples_trained(["ex_old_1"], "run_night_1")
    finally:
        store.close()

    app = create_app(home_dir=legacy_dir)
    all_inc = [e for e in app.state.store.list_dream_examples() if e["included"]]
    selected, anchor_ids = app.state.dreamer._select_examples_with_replay_anchors(all_inc, rebase=False)
    assert "ex_old_1" in anchor_ids
    assert any(e["id"] == ex_new["id"] for e in selected)
    app.state.store.close()

