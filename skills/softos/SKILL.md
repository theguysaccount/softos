---
name: softos
description: >-
  Connect coding agents (Claude Code, Claude Desktop, Cursor, Codex, Windsurf, Cline,
  Antigravity) to SoftOS's local-first 12-tool stdio MCP server (`softos mcp serve`) for
  versioned fact memory with SHA-256 deletion lineage, Ring 2 secret/PII redaction before
  cloud escalation, LAN silicon shard discovery, and AES-256-GCM P2P Flashdrive thread sync.
license: MIT
compatibility: Works on macOS (Apple Silicon MLX), Linux, and Windows (Python 3.11+, zero MLX required for MCP/daemon/Flashdrive).
metadata:
  author: SoftOS Contributors
  version: "0.1.0"
  homepage: https://softos.org
  repository: https://github.com/theguysaccount/softos
---

# SoftOS — Local Personal AI OS & MCP Server

Use this skill when interacting with a local SoftOS installation (`softos` / `morel` CLI and `softos mcp serve` stdio MCP server).

## Quick Install

```bash
curl -fsSL https://softos.org/install.sh | sh
softos doctor
softos up --lan
```

## MCP Configuration (`softos mcp serve`)

Add SoftOS to any MCP-compatible host (Claude Code, Claude Desktop, Cursor, Codex, Windsurf, Cline, Antigravity):

```json
{
  "mcpServers": {
    "softos": {
      "command": "softos",
      "args": ["mcp", "serve"]
    }
  }
}
```

## 12 Available MCP Tools

1. `softos_recall` — Query the Ring 1 Versioned Fact Ledger, World Map, and taught memories (`redact_for_cloud=true` by default so cloud hosts never receive raw secrets).
2. `softos_fact_upsert` — Store or deterministically supersede an authoritative source-cited fact `(subject, predicate, value)`.
3. `softos_fact_delete` — Delete a fact or source, immediately removing it from retrieval, flagging affected LoRA adapters as contaminated, and returning a SHA-256 Deletion Audit Report.
4. `softos_teach` — Propose a behavioral preference or ORPO correction pair (`quarantined_pending_approval=true` by default to prevent prompt-injected weight poisoning).
5. `softos_shield_redact` — Compile text locally via the Ring 2 Probabilistic Semantic Privacy Compiler (irreversibly discarding private keys, API keys, JWTs, Luhn cards, IBANs, and passwords).
6. `softos_shield_verify_tee` — Verify a Ring 2-CC enclave quote using an asymmetric RFC-8032 Ed25519 public key and single-use challenge nonce.
7. `softos_cluster_discover` — Auto-discover Macs and PCs running `softos shard` on your LAN via zero-token-leak UDP `:7479`.
8. `softos_coop_status` — Inspect local accelerator memory and Ring 3 AC/CPU/memory etiquette readiness.
9. `softos_flashdrive_list_threads` — List AES-256-GCM + Ed25519 P2P-synced agent threads across paired laptops.
10. `softos_flashdrive_read_thread` — Read a thread's turns and tasks from the encrypted P2P Flashdrive.
11. `softos_flashdrive_search` — Search across P2P-synced threads, turns, and encrypted binary artifacts.
12. `softos_flashdrive_sync` — Ingest local Antigravity/Codex/Claude threads and sync bidirectionally with paired LAN/Tailscale laptops.

## Core CLI Commands

- `softos up --lan` — Start the 24/7 local daemon, 6-tab UI (`http://127.0.0.1:7474`), and OpenAI-compatible `/v1` API.
- `softos pod pair --serve` — Pair a second laptop over home Wi-Fi in one command (zero cloud required).
- `softos shard --port 7476 --token <tok>` — Pool another Mac/PC into a Ring 1 layer-sharded pod.
- `softos dream --iters 12` — Run overnight disjoint-split KL + Contrastive ORPO behavioral consolidation on Apple Silicon MLX.
- `softos backup brain.zip` — Export your portable cognitive archive to rebase onto future open-weight models.
- `softos eval run` — Run the reproducible supersession and deletion-lineage evaluation harness.
