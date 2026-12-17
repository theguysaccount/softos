"""Native SoftOS Model Context Protocol (MCP) stdio server (`softos mcp serve`).

Cross-platform safe (zero top-level Apple Silicon `mlx` imports — runs cleanly on
macOS, Linux, and Windows!). Hardened for real Cursor / Claude Desktop / Codex hosts:
- `softos_recall`: queries authoritative versioned facts + World Map + taught memories
  and defaults to `redact_for_cloud=True` so cloud MCP hosts do not receive raw PII/secrets.
- `softos_teach`: quarantines third-party MCP teaching (`included=0`) pending human
  approval by default (blocking prompt-injected weight poisoning) and replaces detected
  secrets with `[REDACTED]` instead of training placeholder tokens into weights.
- `softos_fact_upsert` & `softos_fact_delete`: first-class temporal truth maintenance
  and verifiable deletion + adapter invalidation lineage.
- `softos_shield_verify_tee`: requires asymmetric Ed25519 public key (never accepts a
  caller-supplied symmetric trust root secret).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, BinaryIO

from morel import __version__
from morel.discovery import SOFTOS_DISCOVERY_PORT, discover_lan_shards
from morel.hardware import profile_hardware
from morel.memory_lineage import VersionedMemoryLedger
from morel.shield import SemanticPrivacyCompiler, TEEAttestationVerifier
from morel.store import MorelStore

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "softos_recall",
        "description": (
            "Search the user's private Ring 1 SoftOS Versioned Fact Ledger, World Map, and taught memories. "
            "Defaults to `redact_for_cloud=True` (Ring 2 pattern/vault scrubbing before returning to cloud hosts)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language or keyword search query."},
                "limit": {"type": "integer", "description": "Maximum results to return (default 6).", "default": 6},
                "redact_for_cloud": {
                    "type": "boolean",
                    "description": "Redact secrets & sensitive entities before returning to cloud MCP hosts (default true).",
                    "default": True,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "softos_fact_upsert",
        "description": (
            "Store or update an authoritative, source-cited mutable fact in SoftOS's Versioned Fact Ledger. "
            "Automatically supersedes prior values for the same (subject, predicate) so stale facts never contradict."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "subject": {"type": "string", "description": "Entity or project name (e.g. 'Project Orion')."},
                "predicate": {"type": "string", "description": "Fact attribute (e.g. 'budget')."},
                "value": {"type": "string", "description": "Current authoritative value (e.g. '$90,000')."},
                "source_id": {"type": "string", "description": "Citation source identifier.", "default": "mcp-client"},
            },
            "required": ["subject", "predicate", "value"],
        },
    },
    {
        "name": "softos_fact_delete",
        "description": (
            "Delete a fact or source from SoftOS with full artifact invalidation lineage — immediately hiding "
            "it from retrieval, marking affected LoRA adapters contaminated, and emitting a SHA-256 deletion report."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "fact_id": {"type": "string", "description": "Specific fact ID to delete."},
                "source_id": {"type": "string", "description": "Or entire source ID to purge."},
            },
        },
    },
    {
        "name": "softos_teach",
        "description": (
            "Propose a behavioral preference or convention for SoftOS overnight LoRA consolidation. "
            "Quarantined (`included=0`) pending human review by default so prompt-injected agents cannot silently "
            "poison model weights; secrets are stripped cleanly before storage."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Question or workflow trigger."},
                "answer": {"type": "string", "description": "Preferred behavior or response style."},
                "rejected": {"type": "string", "description": "Optional rejected response for ORPO suppression."},
                "context": {"type": "string", "description": "Optional grounding context."},
                "auto_approve": {
                    "type": "boolean",
                    "description": "Set true ONLY when the human explicitly approved immediate training inclusion (default false).",
                    "default": False,
                },
            },
            "required": ["prompt", "answer"],
        },
    },
    {
        "name": "softos_shield_redact",
        "description": (
            "Compile text locally on Ring 1 via the Ring 2 Probabilistic Semantic Privacy Compiler — "
            "irreversibly stripping API keys, private keys, Luhn credit cards, IBANs, and passwords while "
            "abstracting structured entities and custom vault terms."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Prompt or document text to sanitize before external burst."},
                "entities": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional custom private vault terms (codenames, client names).",
                },
            },
            "required": ["text"],
        },
    },
    {
        "name": "softos_shield_verify_tee",
        "description": (
            "Cryptographically verify a Ring 2-CC enclave policy quote using an asymmetric Ed25519 public key "
            "(never accepts caller-supplied symmetric secrets)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "quote": {"type": "object", "description": "Signed enclave quote payload."},
                "expected_nonce": {"type": "string", "description": "Fresh client challenge nonce."},
                "allowed_measurements": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Allowlisted SHA-384 container measurement hex digests.",
                },
                "ed25519_public_key_hex": {
                    "type": "string",
                    "description": "Pinned Ed25519 public key (64-char hex) of the attestation authority.",
                },
            },
            "required": ["quote", "expected_nonce", "allowed_measurements", "ed25519_public_key_hex"],
        },
    },
    {
        "name": "softos_cluster_discover",
        "description": (
            "Run zero-config Ring 1 LAN UDP auto-discovery to find Macs and PCs on the room's Wi-Fi or "
            "Thunderbolt running `softos shard` (pairing tokens are never transmitted over UDP)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "timeout_s": {"type": "number", "description": "Discovery window in seconds (default 0.6).", "default": 0.6},
                "discovery_port": {
                    "type": "integer",
                    "description": "UDP discovery port (default 7479).",
                    "default": SOFTOS_DISCOVERY_PORT,
                },
            },
        },
    },
    {
        "name": "softos_coop_status",
        "description": (
            "Inspect Ring 3 cooperative training hardware etiquette gate (AC power, CPU load, memory pressure) "
            "and local silicon backend readiness (cross-platform safe)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "softos_flashdrive_list_threads",
        "description": (
            "List agent threads synced across your paired laptops via SoftOS's local-first AES-256-GCM + Ed25519 "
            "P2P Flashdrive (replaces centralized Cloudflare D1 thread databases with direct peer-to-peer sync)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "default": 25},
                "platform": {"type": "string", "description": "Optional filter: antigravity, codex, claude, softos."},
                "project_slug": {"type": "string"},
                "redact_for_cloud": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "softos_flashdrive_read_thread",
        "description": (
            "Read a thread, its recent turns, and filed tasks directly from your encrypted P2P Flashdrive."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "thread_id": {"type": "string"},
                "turn_limit": {"type": "integer", "default": 30},
                "redact_for_cloud": {"type": "boolean", "default": True},
            },
            "required": ["thread_id"],
        },
    },
    {
        "name": "softos_flashdrive_search",
        "description": (
            "Search across P2P-synced agent threads, turns, and encrypted binary artifacts across all paired laptops."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 15},
                "redact_for_cloud": {"type": "boolean", "default": True},
            },
            "required": ["query"],
        },
    },
    {
        "name": "softos_flashdrive_sync",
        "description": (
            "Ingest local Antigravity/Codex/Claude threads into the encrypted P2P Flashdrive and optionally sync "
            "bidirectionally with paired Ring 1 laptops over LAN/Tailscale."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ingest_local": {"type": "boolean", "default": True},
                "peer_url": {"type": "string", "description": "Optional specific paired LAN peer URL to sync with."},
            },
        },
    },
]

_SECRET_PLACEHOLDER_RX = re.compile(r"<SECRET_\d+(?:_[0-9a-f]{4})?>")


class SoftOSMCPServer:
    """In-process JSON-RPC 2.0 MCP handler backed by a real local SoftOS MorelStore + VersionedMemoryLedger + Flashdrive."""

    def __init__(self, home_dir: Path | None = None) -> None:
        from morel.flashdrive import FlashdriveStore

        self.store = MorelStore(home_dir=home_dir)
        self.ledger = VersionedMemoryLedger(self.store.home_dir / "memory_lineage.db")
        self.flashdrive = FlashdriveStore(self.store.home_dir, ledger=self.ledger)

    def close(self) -> None:
        self.flashdrive.close()
        self.ledger.close()
        self.store.close()

    @staticmethod
    def _strip_secrets_cleanly(raw: str) -> str:
        """Irreversibly replace any detected secret with clean `[REDACTED]` (never train `<SECRET_1>` into weights)."""
        if not raw:
            return ""
        compiler = SemanticPrivacyCompiler()
        sess = compiler.compile(raw, strict_audit=False)
        restored, _ = compiler.rehydrate(sess, sess.compiled_text)
        return _SECRET_PLACEHOLDER_RX.sub("[REDACTED]", restored)

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        args = arguments or {}
        if name == "softos_recall":
            query = str(args.get("query", "") or "").strip()
            limit = max(1, min(int(args.get("limit", 6) or 6), 25))
            redact_for_cloud = bool(args.get("redact_for_cloud", True))

            fact_hits = self.ledger.query_current_facts(search_text=query, limit=limit) if query else []
            world_hits = self.store.search_world(query, limit=limit) if query else []
            q_lower = query.lower()
            taught_hits = []
            for ex in self.store.list_dream_examples(limit=250):
                blob = f"{ex.get('user_prompt', '')} {ex.get('assistant_response', '')}".lower()
                if q_lower and any(tok in blob for tok in q_lower.split() if len(tok) >= 3):
                    taught_hits.append({
                        "id": ex["id"],
                        "source": ex.get("source", "teach"),
                        "included": bool(ex.get("included", 1)),
                        "prompt": ex.get("user_prompt", ""),
                        "answer": ex.get("assistant_response", ""),
                    })
                    if len(taught_hits) >= limit:
                        break

            if redact_for_cloud:
                redactor = SemanticPrivacyCompiler()
                for fh in fact_hits:
                    fh["value"] = redactor.compile(str(fh.get("value", "")), strict_audit=False).compiled_text
                for wh in world_hits:
                    if isinstance(wh.get("content"), str):
                        wh["content"] = redactor.compile(wh["content"], strict_audit=False).compiled_text
                for th in taught_hits:
                    th["prompt"] = redactor.compile(str(th.get("prompt", "")), strict_audit=False).compiled_text
                    th["answer"] = redactor.compile(str(th.get("answer", "")), strict_audit=False).compiled_text

            return {
                "query": query,
                "redacted_for_cloud": redact_for_cloud,
                "versioned_fact_hits": fact_hits[:limit],
                "world_map_hits": world_hits[:limit],
                "taught_memory_hits": taught_hits,
                "total_hits": len(fact_hits) + len(world_hits) + len(taught_hits),
            }

        if name == "softos_fact_upsert":
            fact = self.ledger.upsert_fact(
                subject=str(args.get("subject", "") or ""),
                predicate=str(args.get("predicate", "") or ""),
                value=self._strip_secrets_cleanly(str(args.get("value", "") or "")),
                source_id=str(args.get("source_id", "mcp-client") or "mcp-client"),
                training_consent=False,
            )
            return {"stored": True, "fact": fact}

        if name == "softos_fact_delete":
            report = self.ledger.delete_fact_with_lineage(
                fact_id=str(args.get("fact_id", "") or "").strip() or None,
                source_id=str(args.get("source_id", "") or "").strip() or None,
            )
            return {"deleted": True, "report": report}

        if name == "softos_teach":
            prompt = str(args.get("prompt", "") or "").strip()
            answer = str(args.get("answer", "") or "").strip()
            rejected = str(args.get("rejected", "") or "").strip()
            context = str(args.get("context", "") or "").strip()
            auto_approve = bool(args.get("auto_approve", False))
            if not prompt or not answer:
                raise ValueError("Both `prompt` and `answer` are required.")

            clean_prompt = self._strip_secrets_cleanly(prompt)
            clean_answer = self._strip_secrets_cleanly(answer)
            clean_context = self._strip_secrets_cleanly(context)
            ex = self.store.add_dream_example(
                user_prompt=clean_prompt,
                assistant_response=clean_answer,
                source="mcp-approved" if auto_approve else "mcp-quarantined",
                context_text=clean_context,
            )
            if not auto_approve:
                # Quarantine by default until human approves in Dream Lab!
                self.store.toggle_dream_example(ex["id"], included=False)

            out: dict[str, Any] = {
                "stored": True,
                "example_id": ex["id"],
                "prompt": clean_prompt,
                "answer": clean_answer,
                "quarantined_pending_approval": not auto_approve,
                "included_in_next_dream": auto_approve,
            }
            if rejected:
                clean_rejected = self._strip_secrets_cleanly(rejected)
                pref = self.store.add_preference_pair(
                    prompt=clean_prompt,
                    chosen=clean_answer,
                    rejected=clean_rejected,
                    context_text=clean_context,
                    source="mcp-approved" if auto_approve else "mcp-quarantined",
                    included=auto_approve,
                )
                out["preference_pair_id"] = pref["id"]
                out["queued_for_overnight_orpo"] = auto_approve
            return out

        if name == "softos_shield_redact":
            text = str(args.get("text", "") or "")
            entities = args.get("entities")
            compiler = SemanticPrivacyCompiler(vault_entities=entities if isinstance(entities, list) else None)
            session = compiler.compile(text)
            return {
                "compiled_text": session.compiled_text,
                "summary": session.summary(),
            }

        if name == "softos_shield_verify_tee":
            pub_hex = str(args.get("ed25519_public_key_hex", "") or "").strip()
            if not pub_hex:
                raise ValueError("ed25519_public_key_hex is required (symmetric trust roots are forbidden over MCP).")
            verifier = TEEAttestationVerifier(
                allowed_measurements=list(args.get("allowed_measurements") or []),
                ed25519_public_key_hex=pub_hex,
            )
            res = verifier.verify_quote(
                dict(args.get("quote") or {}),
                expected_nonce=str(args.get("expected_nonce", "") or ""),
            )
            return res.to_dict()

        if name == "softos_cluster_discover":
            timeout_s = float(args.get("timeout_s", 0.6) or 0.6)
            d_port = int(args.get("discovery_port", SOFTOS_DISCOVERY_PORT) or SOFTOS_DISCOVERY_PORT)
            found = discover_lan_shards(timeout_s=timeout_s, discovery_port=d_port)
            return {"count": len(found), "discovered": found, "discovery_port": d_port}

        if name == "softos_coop_status":
            from morel.demo_coop import check_mesh_etiquette

            hw = profile_hardware()
            etq = check_mesh_etiquette(
                on_ac_power=hw.on_ac_power,
                cpu_percent=hw.cpu_percent,
                memory_percent=hw.memory_percent,
                idle_seconds=hw.idle_seconds,
                require_ac_power=True,
            )
            mlx_ok = False
            try:
                import mlx.core  # noqa: F401
                mlx_ok = True
            except Exception:
                mlx_ok = False
            return {
                "hardware": {
                    "accelerator": hw.accelerator_name,
                    "total_ram_gb": hw.total_ram_gb,
                    "ai_memory_gb": hw.effective_ai_memory_gb,
                },
                "mlx_available": mlx_ok,
                "etiquette": etq.to_dict(),
                "demo_protocol": {
                    "block_size": 64,
                    "top_k": 4,
                    "status": "experimental_local_research_protocol",
                },
            }

        if name == "softos_flashdrive_list_threads":
            limit = max(1, min(int(args.get("limit", 25) or 25), 100))
            platform = str(args.get("platform") or "").strip() or None
            project_slug = str(args.get("project_slug") or "").strip() or None
            redact_for_cloud = bool(args.get("redact_for_cloud", True))
            items = self.flashdrive.list_threads(limit=limit, platform=platform, project_slug=project_slug)
            if redact_for_cloud:
                red = SemanticPrivacyCompiler()
                for it in items:
                    for field in ("title", "summary", "last_user_prompt", "last_assistant_reply"):
                        if it.get(field):
                            it[field] = red.compile(str(it[field]), strict_audit=False).compiled_text
            return {
                "pod_id": self.flashdrive.identity.pod_id,
                "device_id": self.flashdrive.identity.device_id,
                "redacted_for_cloud": redact_for_cloud,
                "count": len(items),
                "threads": items,
            }

        if name == "softos_flashdrive_read_thread":
            tid = str(args.get("thread_id") or "").strip()
            if not tid:
                raise ValueError("thread_id is required.")
            tlim = max(1, min(int(args.get("turn_limit", 30) or 30), 100))
            redact_for_cloud = bool(args.get("redact_for_cloud", True))
            item = self.flashdrive.read_thread(tid, turn_limit=tlim)
            if item is None:
                return {"found": False, "thread_id": tid}
            if redact_for_cloud:
                red = SemanticPrivacyCompiler()
                for field in ("title", "summary", "last_user_prompt", "last_assistant_reply"):
                    if item.get(field):
                        item[field] = red.compile(str(item[field]), strict_audit=False).compiled_text
                for turn in item.get("turns") or []:
                    if turn.get("content"):
                        turn["content"] = red.compile(str(turn["content"]), strict_audit=False).compiled_text
            return {"found": True, "redacted_for_cloud": redact_for_cloud, "thread": item}

        if name == "softos_flashdrive_search":
            q = str(args.get("query") or "").strip()
            lim = max(1, min(int(args.get("limit", 15) or 15), 50))
            redact_for_cloud = bool(args.get("redact_for_cloud", True))
            res = self.flashdrive.search(q, limit=lim)
            if redact_for_cloud:
                red = SemanticPrivacyCompiler()
                for it in res.get("threads") or []:
                    for field in ("title", "summary", "last_user_prompt", "last_assistant_reply"):
                        if it.get(field):
                            it[field] = red.compile(str(it[field]), strict_audit=False).compiled_text
                for turn in res.get("turns") or []:
                    if turn.get("content"):
                        turn["content"] = red.compile(str(turn["content"]), strict_audit=False).compiled_text
            res["redacted_for_cloud"] = redact_for_cloud
            return res

        if name == "softos_flashdrive_sync":
            ingest_local = bool(args.get("ingest_local", True))
            peer_url = str(args.get("peer_url") or "").strip()
            ingested = self.flashdrive.ingest_local_agent_threads(limit_per_platform=25) if ingest_local else {}
            targets = [peer_url] if peer_url else [
                str(p["peer_url"]) for p in self.flashdrive.list_trusted_peers() if str(p.get("peer_url") or "").strip()
            ]
            sync_results = []
            for url in targets:
                try:
                    sync_results.append(self.flashdrive.sync_with_peer(url))
                except Exception as exc:
                    sync_results.append({"synced": False, "peer_url": url, "error": str(exc)})
            return {
                "pod_id": self.flashdrive.identity.pod_id,
                "ingested": ingested,
                "sync_results": sync_results,
                "status": self.flashdrive.status(),
            }

        raise KeyError(f"Unknown SoftOS MCP tool: {name}")

    def handle_request(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = str(msg.get("method", "") or "")
        req_id = msg.get("id")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        if method.startswith("notifications/") or (req_id is None and method == "initialized"):
            return None

        if method == "initialize":
            client_proto = str(params.get("protocolVersion", "") or "").strip()
            negotiated_proto = client_proto if client_proto in {"2024-11-05", "2025-03-26", "2025-06-18"} else MCP_PROTOCOL_VERSION
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated_proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "softos", "version": __version__},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}

        if method == "tools/call":
            tool_name = str(params.get("name", "") or "")
            tool_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            try:
                data = self._call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                        "structuredContent": data,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def _read_next_rpc_message(stdin: BinaryIO) -> tuple[dict[str, Any] | None, bool]:
    while True:
        line = stdin.readline()
        if not line:
            return None, False
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stdin.readline()
                if not hdr or hdr.strip() == b"":
                    break
            body = stdin.read(length)
            if not body:
                return None, True
            return json.loads(body.decode("utf-8")), True
        return json.loads(stripped.decode("utf-8")), False


def _write_rpc_message(stdout: BinaryIO, payload: dict[str, Any], *, use_content_length: bool) -> None:
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if use_content_length:
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stdout.write(header + encoded)
    else:
        stdout.write(encoded + b"\n")
    stdout.flush()


def serve_stdio_mcp(home_dir: Path | None = None) -> None:
    """Run the blocking stdio JSON-RPC 2.0 MCP server loop until EOF."""
    server = SoftOSMCPServer(home_dir=home_dir)
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    try:
        while True:
            try:
                msg, used_cl = _read_next_rpc_message(stdin)
            except Exception as exc:
                _write_rpc_message(
                    stdout,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                    use_content_length=False,
                )
                continue
            if msg is None:
                break
            resp = server.handle_request(msg)
            if resp is not None:
                _write_rpc_message(stdout, resp, use_content_length=used_cl)
    finally:
        server.close()
