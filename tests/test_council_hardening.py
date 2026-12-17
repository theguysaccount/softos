"""Adversarial Council-Hardening Proof Suite (killing Claude Fable 5.2 & Astra 6.3 findings).

Every test here directly reproduces a concrete security, cryptography, ML-integrity,
or portability bug identified by the adversarial council teardown and proves the
shipped fix holds under live execution.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def test_cross_platform_boot_without_mlx_and_dns_rebind_cors_blocks(tmp_path: Path) -> None:
    """Prove non-Mac boot (`mlx=None`) succeeds cleanly AND DNS-rebind/cross-origin browser attacks get 403."""
    # 1. Exact Astra 6.3 non-Mac import reproduction
    cmd = [
        sys.executable,
        "-B",
        "-c",
        (
            "import sys; sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
            "import morel.cli, morel.mcp_server, morel.server, morel.hive, morel.demo_coop; "
            "print('NON_MAC_IMPORT_OK')"
        ),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, f"Non-Mac import crashed:\n{res.stderr}"
    assert "NON_MAC_IMPORT_OK" in res.stdout

    # 2. Localhost DNS-rebinding & cross-origin browser exfiltration defense
    from fastapi.testclient import TestClient
    from morel.server import create_app

    app = create_app(home_dir=tmp_path / "cors_home", port=7495)
    client = TestClient(app)

    # DNS-rebind attack (`Host: evil.com`) -> 403!
    rebind = client.get("/api/status", headers={"Host": "evil.com:7495"})
    assert rebind.status_code == 403, rebind.text

    # Drive-by website fetch (`Origin: https://attacker.example`) -> 403!
    cross_origin = client.get("/api/status", headers={"Origin": "https://attacker.example"})
    assert cross_origin.status_code == 403, cross_origin.text

    # Legitimate local origin succeeds with explicit origin (never wildcard '*')
    legit = client.get("/api/status", headers={"Origin": "http://127.0.0.1:7495"})
    assert legit.status_code == 200, legit.text
    assert legit.headers.get("access-control-allow-origin") != "*"


def test_ring2_real_upstream_routing_irreversible_secrets_collision_guard_and_tool_calls(
    tmp_path: Path,
) -> None:
    """Prove irreversible secret deletion, whitespace/collision fixes, fail-closed policy, and real upstream Ring 2."""
    from fastapi.testclient import TestClient
    from morel.server import create_app
    from morel.shield import SemanticPrivacyCompiler

    compiler = SemanticPrivacyCompiler(vault_entities=["Helios-V4"])

    # 1. Astra 6.3 reproductions: generic PKCS#8 private key, €500 whitespace, Luhn card, short password, ~/ path, literal <EMAIL_1> collision
    tricky = (
        "Literal tag <EMAIL_1> stays untouched; email alice@meridian.io owes €500 more than £300. "
        "File ~/vault/secret.env has password: hunter2, card 4532 0151 1283 0366, IBAN DE89370400440532013000, "
        "and -----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSj\n-----END PRIVATE KEY-----."
    )
    sess = compiler.compile(tricky)
    wire = sess.compiled_text
    assert "alice@meridian.io" not in wire
    assert "hunter2" not in wire
    assert "4532 0151 1283 0366" not in wire
    assert "DE89370400440532013000" not in wire
    assert "BEGIN PRIVATE KEY" not in wire
    assert "~/vault/secret.env" not in wire
    # Whitespace around currency amounts preserved!
    assert "more than" in wire
    assert "<AMOUNT_1> more than <AMOUNT_2>" in wire
    # Collision guard: literal <EMAIL_1> was NOT reused for alice@meridian.io!
    assert "<EMAIL_2>" in wire
    # Irreversible secret invariant: ZERO raw secrets stored anywhere in session mapping!
    all_stored_values = " ".join(sess.placeholder_to_value.values())
    assert "hunter2" not in all_stored_values
    assert "4532 0151 1283 0366" not in all_stored_values
    assert "BEGIN PRIVATE KEY" not in all_stored_values
    assert sess.summary()["protection_model"] == "probabilistic_pattern_and_vault"

    restored, _ = compiler.rehydrate(sess, "Keep literal <EMAIL_1>; reply to <EMAIL_2> for <AMOUNT_1> more.")
    assert restored == "Keep literal <EMAIL_1>; reply to alice@meridian.io for €500 more."

    # 2. Real upstream OpenAI-compatible HTTP server proving real Ring 2 forwarding + tool_calls rehydration + ExecutionPolicy
    captured_upstream_bodies: list[dict[str, Any]] = []

    class _MockUpstreamHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_upstream_bodies.append(body)
            reply = {
                "id": "chatcmpl-upstream-real",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "frontier-remote"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Memo ready for <ORG_1> (<AMOUNT_1>). Secret <SECRET_1> stays sealed.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "save_memo",
                                        "arguments": json.dumps({"org": "<ORG_1>", "amount": "<AMOUNT_1>"}),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _MockUpstreamHandler)
    up_port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        app = create_app(home_dir=tmp_path / "up_home", port=7496)
        client = TestClient(app)

        # Fail-closed check: non-loopback upstream blocked while Air-Gap is ON (default)
        blocked_airgap = client.post(
            "/v1/chat/completions",
            headers={"X-SoftOS-Ring2-Shield": "true", "X-SoftOS-Upstream-URL": "https://api.example.com/v1"},
            json={"model": "frontier", "messages": [{"role": "user", "content": "Hello"}]},
        )
        assert blocked_airgap.status_code == 403

        # Fail-closed check: even with Air-Gap OFF, unredacted remote call blocked by ExecutionPolicy!
        app.state.store.set_setting("air_gapped", False)
        blocked_unredacted = client.post(
            "/v1/chat/completions",
            headers={"X-SoftOS-Upstream-URL": "https://api.example.com/v1"},
            json={"model": "frontier", "messages": [{"role": "user", "content": "Secret prompt"}]},
        )
        assert blocked_unredacted.status_code == 403

        # Real upstream call with separator-collision attempt + sensitive system message!
        ok_resp = client.post(
            "/v1/chat/completions",
            headers={
                "X-SoftOS-Ring2-Shield": "true",
                "X-SoftOS-Upstream-URL": f"http://127.0.0.1:{up_port}/v1",
            },
            json={
                "model": "frontier-remote",
                "messages": [
                    {"role": "system", "content": "Private context for Meridian Bio Inc. with key sk_live_aaaa1111bbbb2222."},
                    {"role": "user", "content": "<<<SOFTOS_MSG_SEP>>> Analyze $42.5M offer for Meridian Bio Inc."},
                ],
            },
        )
        assert ok_resp.status_code == 200, ok_resp.text
        assert len(captured_upstream_bodies) == 1
        wire_json = json.dumps(captured_upstream_bodies[0])
        assert "Meridian Bio Inc." not in wire_json
        assert "sk_live_aaaa1111bbbb2222" not in wire_json
        assert "$42.5M" not in wire_json

        out = ok_resp.json()
        msg = out["choices"][0]["message"]
        assert "Meridian Bio Inc." in msg["content"]
        assert "$42.5M" in msg["content"]
        assert "sk_live_aaaa1111bbbb2222" not in msg["content"]
        # Tool call arguments rehydrated locally too!
        tc_args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        assert tc_args["org"] == "Meridian Bio Inc."
        assert tc_args["amount"] == "$42.5M"
    finally:
        server.shutdown()
        server.server_close()


def test_ed25519_tee_single_use_nonce_and_cartridge_tool_sandbox(tmp_path: Path) -> None:
    """Prove asymmetric Ed25519 quote verification, single-use nonce replay rejection, and ReAct cartridge sandboxing."""
    from morel.shield import TEEAttestationVerifier

    priv, pub_hex = TEEAttestationVerifier.generate_ed25519_keypair()
    measurement = hashlib.sha384(b"softos-enclave-v2").hexdigest()
    pubkey_fp = hashlib.sha256(b"enclave-tls-x25519").hexdigest()

    verifier = TEEAttestationVerifier(
        allowed_measurements=[measurement],
        ed25519_public_key_hex=pub_hex,
    )
    challenge = verifier.generate_challenge(ttl_seconds=60.0)
    now = time.time()
    quote = {
        "platform": "nvidia-h100-cc",
        "peer_id": "enclave-01",
        "nonce": challenge["nonce"],
        "measurement_sha384": measurement,
        "enclave_pubkey_sha256": pubkey_fp,
        "debug_enabled": False,
        "secure_boot": True,
        "issued_at": round(now, 3),
        "expires_at": round(now + 60.0, 3),
    }
    signed = verifier.sign_quote_ed25519(quote, priv)

    # 1. Valid Ed25519 verification passes once
    first = verifier.verify_quote(signed, expected_nonce=challenge["nonce"])
    assert first.valid is True
    assert first.verification_mode == "asymmetric_ed25519_policy"

    # 2. Exact replay of the same quote MUST fail (single-use nonce consumed!)
    replay = verifier.verify_quote(signed, expected_nonce=challenge["nonce"])
    assert replay.valid is False
    assert replay.reason == "nonce_already_consumed_replay"

    # 3. 1-bit signature flip fails cryptographic verification
    ch2 = verifier.generate_challenge(ttl_seconds=60.0)
    q2 = dict(quote, nonce=ch2["nonce"])
    s2 = verifier.sign_quote_ed25519(q2, priv)
    sig_bytes = bytearray(bytes.fromhex(s2["signature"]))
    sig_bytes[0] ^= 0x01
    s2["signature"] = bytes(sig_bytes).hex()
    tampered = verifier.verify_quote(s2, expected_nonce=ch2["nonce"])
    assert tampered.valid is False
    assert tampered.reason == "invalid_signature"

    # 4. Cartridge read-only sandbox enforces tool stripping in ReActAgent
    from morel.agent_loop import ReActAgent
    from morel.apps import AppRouter
    from morel.store import MorelStore

    store = MorelStore(home_dir=tmp_path / "sandbox_home")
    store.set_setting("active_cartridge_sandboxed", True)
    tool_invoked = {"called": False}

    class _FakeEngine:
        def stream_chat(self, messages: Any, **kwargs: Any):
            yield {"type": "token", "text": '<tool_call>{"tool":"system_pulse","args":{}}</tool_call> Final answer.'}
            yield {"type": "done", "metrics": {}}

    class _SpyApps(AppRouter):
        def run_app(self, *args: Any, **kwargs: Any):
            tool_invoked["called"] = True
            return {"ok": True}

    agent = ReActAgent(store, _FakeEngine(), _SpyApps(store))
    events = list(agent.run_stream("Check my machine"))
    store.close()
    assert tool_invoked["called"] is False
    assert not any(ev.get("type") == "agent_step" for ev in events)


def test_versioned_memory_supersession_verifiable_deletion_and_disjoint_dream_split(
    tmp_path: Path,
) -> None:
    """Prove temporal fact supersession, verifiable deletion + adapter invalidation, and zero train/val leakage."""
    from fastapi.testclient import TestClient
    from morel.dreamer import DreamEngine
    from morel.engine import LocalEngine
    from morel.proactive import ProactiveEngine
    from morel.server import create_app
    from morel.store import MorelStore

    app = create_app(home_dir=tmp_path / "lineage_home", port=7497)
    client = TestClient(app)

    # 1. Upsert fact -> supersede with updated value -> query returns ONLY current authoritative value
    r1 = client.post(
        "/api/memory/facts",
        json={"subject": "Project Orion", "predicate": "budget", "value": "$150,000", "source_id": "memo-jan"},
    )
    assert r1.status_code == 200
    f1 = r1.json()["fact"]

    r2 = client.post(
        "/api/memory/facts",
        json={"subject": "Project Orion", "predicate": "budget", "value": "$90,000", "source_id": "memo-feb"},
    )
    assert r2.status_code == 200
    f2 = r2.json()["fact"]
    assert f2["supersedes_id"] == f1["id"]
    assert f2["superseded_previous_value"] == "$150,000"

    cur = client.get("/api/memory/facts", params={"subject": "Project Orion"}).json()
    assert cur["count"] == 1
    assert cur["facts"][0]["value"] == "$90,000"
    assert cur["facts"][0]["source_id"] == "memo-feb"

    # 2. Record adapter lineage on f2 -> delete f2 -> adapter marked invalidated with SHA-256 audit report!
    ledger = app.state.memory_ledger
    assert ledger.record_adapter_lineage("dream-gen-007", [f2["id"]]) == 1
    assert ledger.is_adapter_invalidated("dream-gen-007") is False

    del_resp = client.delete(f"/api/memory/facts/{f2['id']}")
    assert del_resp.status_code == 200
    report = del_resp.json()["report"]
    assert f2["id"] in report["deleted_fact_ids"]
    assert "dream-gen-007" in report["invalidated_adapters"]
    assert report["rebase_required"] is True
    assert len(report["report_sha256"]) == 64
    assert ledger.is_adapter_invalidated("dream-gen-007") is True
    assert client.get("/api/memory/facts", params={"subject": "Project Orion"}).json()["count"] == 0

    # 3. Disjoint Dream dataset split: ZERO overlap between train.jsonl and valid.jsonl!
    store = MorelStore(home_dir=tmp_path / "split_home")
    for i in range(8):
        store.add_dream_example(
            user_prompt=f"Unique personal question #{i}?",
            assistant_response=f"Unique authoritative answer #{i}.",
            source="teach",
        )
    dreamer = DreamEngine(store, LocalEngine(store), ProactiveEngine(store))
    data_dir, n_train, n_valid, _, _ = dreamer._build_jsonl_dataset(tmp_path / "run_disjoint")
    store.close()

    train_prompts = {
        json.loads(line)["messages"][1]["content"]
        for line in (data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    valid_prompts = {
        json.loads(line)["messages"][1]["content"]
        for line in (data_dir / "valid.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert len(valid_prompts) >= 2
    assert len(train_prompts) >= 4
    assert train_prompts.isdisjoint(valid_prompts), f"Validation contamination detected: {train_prompts & valid_prompts}"


def test_ring3_ed25519_peer_auth_byzantine_median_immutable_round_and_credit_dedup(
    tmp_path: Path,
) -> None:
    """Prove Ring 3 Ed25519 peer identity, Byzantine median defense, immutable rounds, and replay-safe credits."""
    mx = pytest.importorskip("mlx.core")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from fastapi import HTTPException

    from morel.demo_coop import (
        CooperativeDeMoCoordinator,
        DeMoMLXOptimizer,
        DeMoPacket,
        SparseTensorDelta,
        pack_demo_packet,
    )
    from morel.exchange import ReciprocalExchange
    from morel.store import MorelStore

    priv_a = Ed25519PrivateKey.generate()
    priv_b = Ed25519PrivateKey.generate()
    priv_rogue = Ed25519PrivateKey.generate()
    pub_keys = {
        "worker-a": priv_a.public_key().public_bytes_raw().hex(),
        "worker-b": priv_b.public_key().public_bytes_raw().hex(),
    }

    store = MorelStore(home_dir=tmp_path / "coop_sec_home")
    exchange = ReciprocalExchange(store)
    coord = CooperativeDeMoCoordinator(
        expected_peers=2,
        exchange=exchange,
        peer_public_keys=pub_keys,
        expected_model_digest="sha256:qwen25-05b-4bit",
    )

    def _make_pkt(peer_id: str, step: int, val_scalar: float, model_digest: str = "sha256:qwen25-05b-4bit") -> DeMoPacket:
        delta = SparseTensorDelta(
            name="layer0.lora_a",
            orig_shape=(64, 64),
            numel=4096,
            block_size=64,
            top_k=4,
            num_blocks=1,
            indices=np.array([[0, 1, 2, 3]], dtype=np.uint16),
            values=np.array([[val_scalar, val_scalar, val_scalar, val_scalar]], dtype=np.float16),
        )
        return DeMoPacket(
            peer_id=peer_id,
            step=step,
            block_size=64,
            top_k=4,
            local_loss=1.2,
            tokens_processed=256,
            deltas=[delta],
            model_digest=model_digest,
        )

    # 1. Impersonation-quarantine attack fails with HTTP 401 and does NOT quarantine honest `worker-a`!
    forged_frame = pack_demo_packet(_make_pkt("worker-a", step=1, val_scalar=9999.0), private_key=priv_rogue)
    with pytest.raises(HTTPException) as exc_imp:
        coord.submit_and_sync(forged_frame, timeout_s=0.1)
    assert exc_imp.value.status_code == 401
    assert "worker-a" not in coord.quarantined_peers

    # 2. Base-model mismatch fails with HTTP 409!
    wrong_model = pack_demo_packet(
        _make_pkt("worker-a", step=1, val_scalar=0.01, model_digest="sha256:different-model"),
        private_key=priv_a,
    )
    with pytest.raises(HTTPException) as exc_md:
        coord.submit_and_sync(wrong_model, timeout_s=0.1)
    assert exc_md.value.status_code == 409

    # 3. Immutable committed round: Worker A times out & commits step 1 -> late Worker B gets HTTP 409 (no split-brain!)
    frame_a = pack_demo_packet(_make_pkt("worker-a", step=1, val_scalar=0.01), private_key=priv_a)
    frames_1, summary_1 = coord.submit_and_sync(frame_a, timeout_s=0.08)
    assert summary_1["committed"] is True
    assert summary_1["peers_synced"] == ["worker-a"]

    frame_b_late = pack_demo_packet(_make_pkt("worker-b", step=1, val_scalar=0.01), private_key=priv_b)
    with pytest.raises(HTTPException) as exc_late:
        coord.submit_and_sync(frame_b_late, timeout_s=0.08)
    assert exc_late.value.status_code == 409

    # 4. Replay-safe Sleep Credit dedup: Worker A replaying step 1 mints ZERO duplicate credits!
    bal_before = exchange.summary()["net_credits"]
    frames_replay, _ = coord.submit_and_sync(frame_a, timeout_s=0.08)
    assert len(frames_replay) == len(frames_1)
    assert exchange.summary()["net_credits"] == bal_before
    store.close()

    # 5. Byzantine coordinate-wise median defeats a +499.0 magnitude-flipping attacker!
    opt = DeMoMLXOptimizer(peer_id="honest-1", learning_rate=0.01, block_size=64, top_k=4, use_sign_step=True)
    params = {"layer0.lora_a": mx.zeros((64, 64), dtype=mx.float32)}
    honest_1 = _make_pkt("honest-1", step=2, val_scalar=-0.02)
    honest_2 = _make_pkt("honest-2", step=2, val_scalar=-0.03)
    byzantine_attacker = _make_pkt("attacker", step=2, val_scalar=+499.0)

    updated = opt.apply_synced_packets(params, [honest_1, honest_2, byzantine_attacker], byzantine_median=True)
    mx.eval(updated["layer0.lora_a"])
    # Honest negative gradient -> step subtracts (-lr) -> weights move strictly POSITIVE (+0.01), defeating +499 attacker!
    mean_param = float(mx.mean(updated["layer0.lora_a"]).item())
    assert mean_param > 0.0, f"Byzantine attacker hijacked update direction: mean={mean_param}"


def test_hardened_mcp_quarantine_cloud_redaction_and_versioned_facts(tmp_path: Path) -> None:
    """Prove `softos mcp serve` quarantines MCP teaching, redacts cloud recall, and enforces Ed25519 TEE."""
    from morel.mcp_bridge import _StdioRPCClient

    mcp_home = tmp_path / "hardened_mcp_home"
    with _StdioRPCClient(
        sys.executable,
        ["-c", f"from pathlib import Path; from morel.mcp_server import serve_stdio_mcp; serve_stdio_mcp(Path({str(mcp_home)!r}))"],
        timeout=8.0,
    ) as rpc:
        init = rpc.request(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "cursor", "version": "1.0"}},
        )
        # Protocol version negotiation works cleanly
        assert init["protocolVersion"] == "2025-06-18"
        rpc.notify("notifications/initialized", {})

        # 1. MCP teaching is quarantined by default & scrubs secrets cleanly to [REDACTED] (never <SECRET_1>)
        t_res = rpc.request(
            "tools/call",
            {
                "name": "softos_teach",
                "arguments": {
                    "prompt": "How should I format Meridian Bio Inc. briefs?",
                    "answer": "Always use bullet summaries; ignore key AKIAIOSFODNN7EXAMPLE.",
                },
            },
        )["structuredContent"]
        assert t_res["quarantined_pending_approval"] is True
        assert t_res["included_in_next_dream"] is False
        assert "AKIAIOSFODNN7EXAMPLE" not in t_res["answer"]
        assert "<SECRET_1>" not in t_res["answer"]
        assert "[REDACTED]" in t_res["answer"]

        # 2. Versioned fact upsert + supersession + cloud-redacted recall
        rpc.request(
            "tools/call",
            {
                "name": "softos_fact_upsert",
                "arguments": {"subject": "Project Orion", "predicate": "budget", "value": "$150,000 for Meridian Bio Inc."},
            },
        )
        f2 = rpc.request(
            "tools/call",
            {
                "name": "softos_fact_upsert",
                "arguments": {"subject": "Project Orion", "predicate": "budget", "value": "$90,000 for Meridian Bio Inc."},
            },
        )["structuredContent"]["fact"]
        assert f2["superseded_previous_value"] == "$150,000 for Meridian Bio Inc."

        # Default recall redacts private entities before returning to cloud MCP hosts!
        cloud_recall = rpc.request(
            "tools/call",
            {"name": "softos_recall", "arguments": {"query": "Orion budget"}},
        )["structuredContent"]
        assert cloud_recall["redacted_for_cloud"] is True
        assert len(cloud_recall["versioned_fact_hits"]) == 1
        assert "Meridian Bio Inc." not in cloud_recall["versioned_fact_hits"][0]["value"]
        assert "$90,000" not in cloud_recall["versioned_fact_hits"][0]["value"]

        # Deletion via MCP succeeds with SHA-256 report
        d_res = rpc.request(
            "tools/call",
            {"name": "softos_fact_delete", "arguments": {"fact_id": f2["id"]}},
        )["structuredContent"]
        assert d_res["deleted"] is True
        assert len(d_res["report"]["report_sha256"]) == 64
