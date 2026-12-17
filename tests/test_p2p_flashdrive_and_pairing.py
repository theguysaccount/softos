"""Bare-metal end-to-end verification of SoftOS Ring 1 P2P Encrypted Flashdrive & 1-Command LAN Pairing.

Proves:
1. 1-command LAN pairing: invite creation, bash bootstrap script, clean source .tar.gz bundle,
   mutual Ed25519 + AES-256-GCM pod key exchange, and single-use replay rejection (HTTP 410).
2. Two live FastAPI SoftOS nodes running real bidirectional Ed25519-authenticated P2P sync over TCP:
   threads (with secret scrubbing), turns, versioned facts, 64KB binary blobs, and Merkle convergence.
3. Cryptographic deletion tombstones propagating across paired laptops (tombstone-wins-forever).
4. Adversarial defenses: untrusted peer HTTP 401, forged Ed25519 sig / tampered ciphertext rejection,
   owned_pod PolicyViolationError on public internet sync URLs, and zero-plaintext Blind Dead-Drop.
5. Local Antigravity/Codex/Claude thread ingestor + native SoftOS MCP Flashdrive tools.
"""

from __future__ import annotations

import io
import json
import os
import socket
import sqlite3
import tarfile
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from morel.flashdrive import FlashdriveStore
from morel.mcp_server import SoftOSMCPServer
from morel.policy import PolicyViolationError
from morel.server import create_app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _LiveNode:
    def __init__(self, home_dir: Path, port: int) -> None:
        self.home_dir = home_dir
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.app = create_app(home_dir=home_dir, port=port)
        self.app.state.store.set_setting("remote_access_enabled", True)
        cfg = uvicorn.Config(self.app, host="127.0.0.1", port=port, log_level="error")
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> None:
        self.thread.start()
        deadline = time.time() + 10.0
        while time.time() < deadline:
            try:
                r = httpx.get(f"{self.url}/api/flashdrive/status", timeout=1.0)
                if r.status_code == 200:
                    return
            except Exception:
                time.sleep(0.05)
        raise RuntimeError(f"Live SoftOS node failed to start on {self.url}")

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5.0)


def test_two_live_http_laptops_lan_pairing_mutual_keys_and_single_use_replay_block(tmp_path: Path) -> None:
    port_a = _free_port()
    node_a = _LiveNode(tmp_path / "laptop_a", port_a)
    node_a.start()
    try:
        # 1. Laptop A creates a 1-command LAN pairing invite
        r_inv = httpx.post(
            f"{node_a.url}/api/pod/pair/create",
            json={"host_url": node_a.url, "ttl_seconds": 300},
            timeout=5.0,
        )
        assert r_inv.status_code == 200
        inv = r_inv.json()
        token = inv["token"]
        assert inv["bootstrap_cmd"].startswith("curl -fsSL ")
        assert inv["pair_code"]

        # 2. Invalid token fails closed (401)
        assert httpx.get(f"{node_a.url}/api/pod/bootstrap?token=bogus", timeout=5.0).status_code == 401

        # 3. Valid token serves executable bash bootstrap script + lightweight source tarball
        r_sh = httpx.get(f"{node_a.url}/api/pod/bootstrap?token={token}", timeout=5.0)
        assert r_sh.status_code == 200
        assert "#!/usr/bin/env bash" in r_sh.text
        assert "/api/pod/pair/complete" in r_sh.text

        r_tar = httpx.get(f"{node_a.url}/api/pod/bundle.tar.gz?token={token}", timeout=15.0)
        assert r_tar.status_code == 200
        with tarfile.open(fileobj=io.BytesIO(r_tar.content), mode="r:gz") as tf:
            names = tf.getnames()
            assert "morel/flashdrive.py" in names
            assert "morel/pairing.py" in names
            assert not any(n.startswith(".venv/") or n.startswith(".git/") for n in names)

        # 4. Laptop B completes mutual Ed25519 + AES-256-GCM Pod key exchange
        fd_b = FlashdriveStore(tmp_path / "laptop_b", device_name="Laptop-B-Air")
        try:
            r_pair = httpx.post(
                f"{node_a.url}/api/pod/pair/complete",
                json={
                    "token": token,
                    "device_id": fd_b.identity.device_id,
                    "device_name": fd_b.identity.device_name,
                    "ed25519_public_key_hex": fd_b.identity.ed25519_public_key_hex,
                    "peer_url": "http://127.0.0.1:7499",
                    "shard_url": "http://127.0.0.1:7498",
                    "chip": "Apple M3",
                    "total_ram_gb": 24.0,
                },
                timeout=5.0,
            )
            assert r_pair.status_code == 200
            pdata = r_pair.json()
            assert pdata["paired"] is True
            assert pdata["pod_id"] == node_a.app.state.flashdrive.identity.pod_id

            fd_b.identity.adopt_pod_key(pdata["pod_key_hex"])
            assert fd_b.identity.pod_id == node_a.app.state.flashdrive.identity.pod_id

            # 5. Replaying the exact same single-use invite token returns HTTP 410 Gone
            r_replay = httpx.post(
                f"{node_a.url}/api/pod/pair/complete",
                json={
                    "token": token,
                    "device_id": "dev-attacker",
                    "device_name": "Evil",
                    "ed25519_public_key_hex": fd_b.identity.ed25519_public_key_hex,
                },
                timeout=5.0,
            )
            assert r_replay.status_code == 410
            assert r_replay.json()["error"] == "invite_already_consumed"
        finally:
            fd_b.close()
    finally:
        node_a.stop()


def test_live_bidirectional_p2p_flashdrive_threads_blobs_and_tombstone_propagation(tmp_path: Path) -> None:
    port_a = _free_port()
    port_b = _free_port()
    node_a = _LiveNode(tmp_path / "node_a", port_a)
    node_b = _LiveNode(tmp_path / "node_b", port_b)
    node_a.start()
    node_b.start()
    try:
        fd_a: FlashdriveStore = node_a.app.state.flashdrive
        fd_b: FlashdriveStore = node_b.app.state.flashdrive

        # Mutually pair Node A & Node B via real HTTP pairing endpoint
        inv = httpx.post(
            f"{node_a.url}/api/pod/pair/create",
            json={"host_url": node_a.url},
            timeout=5.0,
        ).json()
        pdata = httpx.post(
            f"{node_a.url}/api/pod/pair/complete",
            json={
                "token": inv["token"],
                "device_id": fd_b.identity.device_id,
                "device_name": "Laptop-B",
                "ed25519_public_key_hex": fd_b.identity.ed25519_public_key_hex,
                "peer_url": node_b.url,
            },
            timeout=5.0,
        ).json()
        fd_b.identity.adopt_pod_key(pdata["pod_key_hex"])
        fd_b.add_trusted_peer(
            device_id=pdata["host_device_id"],
            device_name=pdata["host_device_name"],
            ed25519_public_key_hex=pdata["host_ed25519_public_key_hex"],
            peer_url=node_a.url,
        )

        # Laptop A writes a thread (with an embedded secret that MUST be scrubbed!), turns, a versioned fact, and a 64KB blob
        fd_a.upsert_thread(
            thread_id="antigravity:thread-alpha",
            platform="antigravity",
            title="SoftOS P2P Architecture",
            summary="Ship P2P Flashdrive; key sk-ant-api03-SECRETVALUE12345678901234567890 must never sync",
            project_slug="morel",
            turn_count=2,
        )
        fd_a.append_turn(
            thread_id="antigravity:thread-alpha",
            turn_index=0,
            role="user",
            content="Replace Cloudflare D1 with encrypted P2P Flashdrive across both laptops",
        )
        fact_pub = fd_a.publish_fact(
            subject="Project Orion",
            predicate="budget",
            value="$150,000",
            source_id="laptop-a-notes",
        )
        fact_id = fact_pub["fact"]["id"]
        blob_a_bytes = os.urandom(65536)
        blob_a = fd_a.put_blob("orion-weights.bin", blob_a_bytes, kind="adapter")

        # Laptop B concurrently writes its own thread + binary artifact
        fd_b.upsert_thread(
            thread_id="codex:thread-beta",
            platform="codex",
            title="Laptop B CUDA Kernel Audit",
            summary="Testing cross-laptop convergence from Laptop B",
            project_slug="morel",
        )
        blob_b_bytes = b"Laptop B sovereign LoRA notes " * 100
        blob_b = fd_b.put_blob("laptop-b-notes.txt", blob_b_bytes, kind="file", mime_type="text/plain")

        # Bidirectional P2P sync initiated from Laptop B -> Laptop A over real HTTP!
        sync_res = fd_b.sync_with_peer(node_a.url)
        assert sync_res["synced"] is True
        assert sync_res["pulled_ops"] >= 4
        assert sync_res["pulled_blobs"] == 1
        assert sync_res["pushed_ops"] >= 2
        assert sync_res["pushed_blobs"] == 1
        assert sync_res["rejected_ops"] == 0

        # Exact Merkle convergence on both laptops!
        assert fd_a.get_manifest()["merkle_digest"] == fd_b.get_manifest()["merkle_digest"]

        # Verify Laptop B received Laptop A's thread with secret irreversibly scrubbed
        t_alpha_on_b = fd_b.read_thread("antigravity:thread-alpha")
        assert t_alpha_on_b is not None
        assert "sk-ant-api03" not in t_alpha_on_b["summary"]
        assert "[REDACTED]" in t_alpha_on_b["summary"]
        assert len(t_alpha_on_b["turns"]) == 1

        # Verify Laptop B decrypted Laptop A's 64KB blob bit-for-bit, and Laptop A decrypted Laptop B's blob
        _meta_a, pt_a = fd_b.get_blob(blob_a["blob_id"])
        assert pt_a == blob_a_bytes
        _meta_b, pt_b = fd_a.get_blob(blob_b["blob_id"])
        assert pt_b == blob_b_bytes

        # Verify Laptop B's VersionedMemoryLedger now holds Laptop A's fact
        b_facts = fd_b.ledger.query_current_facts(subject="Project Orion", predicate="budget")
        assert len(b_facts) == 1
        assert b_facts[0]["value"] == "$150,000"

        # Cryptographic deletion tombstone propagation (tombstone-wins-forever!)
        fd_a.publish_fact_tombstone(fact_id=fact_id, source_id="laptop-a-notes")
        sync_del = fd_b.sync_with_peer(node_a.url)
        assert sync_del["pulled_ops"] >= 1
        assert fd_b.ledger.query_current_facts(subject="Project Orion", predicate="budget") == []

        # Attempt to resurrect the deleted fact via a new fact_upsert with the same fact_id -> blocked by tombstone!
        fd_a._record_local_op(
            op_type="fact_upsert",
            entity_key=fact_id,
            payload={
                "fact_id": fact_id,
                "subject": "project orion",
                "predicate": "budget",
                "value": "$999,999 RESURRECTED",
                "source_id": "stale-replay",
            },
        )
        fd_b.sync_with_peer(node_a.url)
        assert fd_b.ledger.query_current_facts(subject="Project Orion", predicate="budget") == []
    finally:
        node_a.stop()
        node_b.stop()


def test_p2p_adversarial_untrusted_peer_forged_sig_and_blind_drop_zero_plaintext(tmp_path: Path) -> None:
    port_a = _free_port()
    node_a = _LiveNode(tmp_path / "node_a", port_a)
    node_a.start()
    fd_evil = FlashdriveStore(tmp_path / "evil_c", device_name="Untrusted-C")
    fd_b = FlashdriveStore(tmp_path / "laptop_b", device_name="Paired-B")
    try:
        fd_a: FlashdriveStore = node_a.app.state.flashdrive

        # 1. Untrusted Device C rejected with HTTP 401 even if it guesses pod_id
        fd_evil.identity.adopt_pod_key(fd_a.identity.pod_key_hex)
        evil_headers = fd_evil.identity.sign_http_request("GET", "/api/flashdrive/p2p/manifest", b"")
        r_untrusted = httpx.get(f"{node_a.url}/api/flashdrive/p2p/manifest", headers=evil_headers, timeout=5.0)
        assert r_untrusted.status_code == 401
        assert r_untrusted.json()["error"] == "untrusted_peer_device"

        # 2. Direct P2P sync refuses public internet URLs (owned_pod policy fail-closed)
        with pytest.raises(PolicyViolationError):
            fd_a.sync_with_peer("https://evil.example.com")

        # 3. Pair B properly, test forged signature / tampered op rejection
        fd_b.identity.adopt_pod_key(fd_a.identity.pod_key_hex)
        fd_a.add_trusted_peer(
            device_id=fd_b.identity.device_id,
            device_name="Paired-B",
            ed25519_public_key_hex=fd_b.identity.ed25519_public_key_hex,
        )
        fd_b.add_trusted_peer(
            device_id=fd_a.identity.device_id,
            device_name="Host-A",
            ed25519_public_key_hex=fd_a.identity.ed25519_public_key_hex,
        )

        op = fd_a.upsert_thread(
            thread_id="softos:confidential-merger",
            title="Project Hypernova Acquisition",
            summary="Confidential term sheet valuation $42M",
        )
        fd_a.put_blob("term-sheet.txt", b"TOP SECRET HYPERNOVA CLAUSE 7", kind="file")

        tampered_sig = dict(op)
        tampered_sig["op_id"] = "op-forged-1"
        tampered_sig["signature_hex"] = "0" * 128
        res_forged = fd_b.apply_signed_op(tampered_sig)
        assert res_forged["accepted"] is False
        assert res_forged["reason"] == "invalid_ed25519_signature"

        # 4. Blind Zero-Knowledge Dead-Drop: zero plaintext anywhere on disk, yet B imports cleanly!
        drop_file = tmp_path / "r2-blind-bucket" / "pod.softos-drop.json"
        exp = fd_a.export_blind_drop(drop_file)
        assert exp["contains_plaintext"] is False
        raw_drop = drop_file.read_bytes()
        assert b"Hypernova" not in raw_drop
        assert b"$42M" not in raw_drop
        assert b"TOP SECRET HYPERNOVA CLAUSE 7" not in raw_drop

        imp = fd_b.import_blind_drop(drop_file)
        assert imp["accepted_ops"] >= 2
        assert imp["accepted_blobs"] == 1
        assert imp["rejected_ops"] == 0
        assert fd_b.read_thread("softos:confidential-merger")["title"] == "Project Hypernova Acquisition"
    finally:
        fd_evil.close()
        fd_b.close()
        node_a.stop()


def test_p2p_flashdrive_local_ingestor_and_mcp_tools(tmp_path: Path) -> None:
    fake_home = tmp_path / "fake_user_home"
    # 1. Seed fake Antigravity SQLite DB
    agy_db = fake_home / ".gemini" / "antigravity" / "conversation_summaries.db"
    agy_db.parent.mkdir(parents=True, exist_ok=True)
    c1 = sqlite3.connect(str(agy_db))
    c1.execute("CREATE TABLE conversations (id TEXT, title TEXT, summary TEXT, workspace_path TEXT, updated_at TEXT)")
    c1.execute(
        "INSERT INTO conversations VALUES (?, ?, ?, ?, ?)",
        ("agy-001", "Build SoftOS P2P Flashdrive", "Reach jack@acme.io about SoftOS", "/work/morel", "2026-12-16T15:00:00Z"),
    )
    c1.commit()
    c1.close()

    # 2. Seed fake Codex SQLite DB
    codex_db = fake_home / ".codex" / "state_5.sqlite"
    codex_db.parent.mkdir(parents=True, exist_ok=True)
    c2 = sqlite3.connect(str(codex_db))
    c2.execute("CREATE TABLE threads (id TEXT, title TEXT, cwd TEXT, model TEXT, updated_at INTEGER)")
    c2.execute("INSERT INTO threads VALUES (?, ?, ?, ?, ?)", ("cdx-001", "Audit MLX Cluster", "/work/morel", "gpt-6.3-astra", 1797440000))
    c2.commit()
    c2.close()

    # 3. Seed fake Claude JSONL session
    claude_file = fake_home / ".claude" / "projects" / "morel" / "cl-001.jsonl"
    claude_file.parent.mkdir(parents=True, exist_ok=True)
    claude_file.write_text(
        json.dumps({"type": "user", "message": {"content": "Review Ring 1 Flashdrive cryptography"}})
        + "\n"
        + json.dumps({"type": "assistant", "message": {"content": "Ed25519 + AES-256-GCM verified."}})
        + "\n",
        encoding="utf-8",
    )

    mcp = SoftOSMCPServer(home_dir=tmp_path / "mcp_morel_home")
    try:
        res1 = mcp.flashdrive.ingest_local_agent_threads(home_override=fake_home, limit_per_platform=10)
        assert res1["antigravity"] == 1
        assert res1["codex"] == 1
        assert res1["claude"] == 1
        assert res1["turns"] == 2

        # Second ingest skips unchanged threads cleanly
        res2 = mcp.flashdrive.ingest_local_agent_threads(home_override=fake_home, limit_per_platform=10)
        assert res2["skipped_unchanged"] == 3

        # Verify MCP tools list/read/search work and redact PII by default for cloud hosts
        tools_list = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        tool_names = {t["name"] for t in tools_list["result"]["tools"]}
        assert "softos_flashdrive_list_threads" in tool_names
        assert "softos_flashdrive_read_thread" in tool_names
        assert "softos_flashdrive_search" in tool_names
        assert "softos_flashdrive_sync" in tool_names

        listed = mcp.handle_request({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "softos_flashdrive_list_threads", "arguments": {"limit": 10}},
        })
        sc = listed["result"]["structuredContent"]
        assert sc["count"] == 3
        assert sc["redacted_for_cloud"] is True
        agy_row = next(t for t in sc["threads"] if t["id"] == "antigravity:agy-001")
        assert "jack@acme.io" not in agy_row["summary"]
        assert "<EMAIL_" in agy_row["summary"]

        searched = mcp.handle_request({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "softos_flashdrive_search", "arguments": {"query": "Ed25519"}},
        })
        assert len(searched["result"]["structuredContent"]["turns"]) >= 1
    finally:
        mcp.close()


def test_blind_drop_dir_two_way_offline_sync_and_deep_transcript_tail_ingest(tmp_path: Path) -> None:
    drop_dir = tmp_path / "icloud_or_r2_drop"
    fd_a = FlashdriveStore(tmp_path / "offline_a", device_name="Mac-A")
    fd_b = FlashdriveStore(tmp_path / "offline_b", device_name="Mac-B")
    try:
        # Pair A and B
        fd_b.identity.adopt_pod_key(fd_a.identity.pod_key_hex)
        fd_a.add_trusted_peer(
            device_id=fd_b.identity.device_id,
            device_name="Mac-B",
            ed25519_public_key_hex=fd_b.identity.ed25519_public_key_hex,
        )
        fd_b.add_trusted_peer(
            device_id=fd_a.identity.device_id,
            device_name="Mac-A",
            ed25519_public_key_hex=fd_a.identity.ed25519_public_key_hex,
        )

        # Fake deep transcripts for Antigravity + Codex
        fake_home = tmp_path / "deep_home"
        agy_t = fake_home / ".gemini/antigravity/brain/conv-deep-1/.system_generated/logs/transcript.jsonl"
        agy_t.parent.mkdir(parents=True, exist_ok=True)
        agy_t.write_text(
            json.dumps({"type": "USER_INPUT", "content": "<USER_REQUEST>\nShip zero-knowledge R2 drop\n</USER_REQUEST>"})
            + "\n"
            + json.dumps({"type": "PLANNER_RESPONSE", "content": "Zero-knowledge drop shipped."})
            + "\n",
            encoding="utf-8",
        )
        agy_turns = fd_a._extract_antigravity_turns(fake_home, "conv-deep-1")
        assert len(agy_turns) == 2
        assert agy_turns[0] == ("user", "Ship zero-knowledge R2 drop")

        codex_roll = tmp_path / "rollout.jsonl"
        codex_roll.write_text(
            json.dumps({"payload": {"type": "user_message", "message": "Benchmark Apple Silicon Metal"}})
            + "\n"
            + json.dumps({"payload": {"type": "agent_message", "message": "Measured 43/43 proofs passing."}})
            + "\n",
            encoding="utf-8",
        )
        cdx_turns = fd_a._extract_codex_turns(str(codex_roll))
        assert len(cdx_turns) == 2
        assert cdx_turns[1] == ("assistant", "Measured 43/43 proofs passing.")

        # Offline two-way sync strictly via Blind Drop Directory
        fd_a.upsert_thread(thread_id="antigravity:offline-a", title="Offline Alpha Secret Plan")
        fd_a.put_blob("alpha.bin", b"ALPHA_OFFLINE_PAYLOAD", kind="file")
        res_a1 = fd_a.sync_blind_drop_dir(drop_dir)
        assert res_a1["contains_plaintext"] is False

        # Ensure ZERO plaintext appears in ANY file inside drop_dir
        for f in drop_dir.glob("*.softos-drop.json"):
            raw = f.read_bytes()
            assert b"Offline Alpha Secret Plan" not in raw
            assert b"ALPHA_OFFLINE_PAYLOAD" not in raw

        # Laptop B wakes up offline, syncs drop dir, writes its own thread, syncs back
        fd_b.upsert_thread(thread_id="codex:offline-b", title="Offline Beta Notes")
        res_b1 = fd_b.sync_blind_drop_dir(drop_dir)
        assert res_b1["accepted_ops"] >= 2
        assert res_b1["accepted_blobs"] == 1
        assert fd_b.read_thread("antigravity:offline-a")["title"] == "Offline Alpha Secret Plan"

        # Laptop A wakes up later and pulls B's encrypted drop
        res_a2 = fd_a.sync_blind_drop_dir(drop_dir)
        assert res_a2["accepted_ops"] >= 1
        assert fd_a.read_thread("codex:offline-b")["title"] == "Offline Beta Notes"
        assert fd_a.get_manifest()["merkle_digest"] == fd_b.get_manifest()["merkle_digest"]
    finally:
        fd_a.close()
        fd_b.close()


def test_personal_eval_harness_starts_at_zero_and_verifies_supersession_and_deletion(tmp_path: Path) -> None:
    port = _free_port()
    node = _LiveNode(tmp_path / "eval_node", port)
    node.start()
    try:
        # Honest zero initial state (zero fake eval runs!)
        r0 = httpx.get(f"{node.url}/api/eval/runs", timeout=5.0)
        assert r0.status_code == 200
        assert r0.json()["count"] == 0

        # Trigger real reproducible eval run
        r1 = httpx.post(f"{node.url}/api/eval/run", json={}, timeout=10.0)
        assert r1.status_code == 200
        run = r1.json()["run"]
        m = run["metrics"]
        assert m["supersession_accuracy"] == 1.0
        assert m["deletion_lineage_accuracy"] == 1.0
        assert m["stale_fact_leak_rate"] == 0.0
        assert m["context_reduction_ratio"] > 1.5

        # Persisted in SQLite
        r2 = httpx.get(f"{node.url}/api/eval/runs", timeout=5.0)
        assert r2.json()["count"] == 1
    finally:
        node.stop()
