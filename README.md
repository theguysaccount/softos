# SoftOS

**Own your mind. Not a rented mainframe.**

[![Listed on MCPMails Open Directory](https://mcpmails.com/directory/badge/softos.svg)](https://mcpmails.com/directory/softos) [![Validate Manifests & Tests](https://github.com/theguysaccount/softos/actions/workflows/validate.yml/badge.svg)](https://github.com/theguysaccount/softos/actions/workflows/validate.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An open-source personal AI operating system (powered by the **Morel** runtime; CLI `softos` / `morel`) that runs on the Macs and PCs you already own — with versioned factual memory and SHA-256 deletion lineage, overnight Apple Silicon MLX KL + ORPO LoRA consolidation, a fail-closed Ring 2 Privacy Shield proxy, AES-256-GCM P2P Flashdrive sync between your laptops, and a native 12-tool stdio MCP server for Claude Code, Cursor, Codex, and Antigravity.

- **Website & Cinema Launch Film:** [softos.org](https://softos.org)
- **SoftOS vs. Truffle¹ ($1,999 Hardware Box):** [softos.org/vs-truffle](https://softos.org/vs-truffle)
- **MCP Server Docs (12 Tools):** [softos.org/mcp](https://softos.org/mcp)
- **Architecture & Security Boundaries:** [softos.org/architecture](https://softos.org/architecture)
- **Automated Test Suite:** `45 / 45` hardened runtime, security, lineage, P2P Flashdrive, Blind Drop, eval, and MLX proofs passing (`pytest -v tests/`)

---

## One-Command Install

```bash
curl -fsSL https://softos.org/install.sh | sh
```

Works on **macOS Apple Silicon** (native MLX Metal + overnight KL/ORPO dreaming), **Linux NVIDIA CUDA**, and **CPU / WSL2 / Windows** (core daemon, Versioned Fact Ledger, fail-closed Ring 2 Shield, P2P Flashdrive, and 12-tool stdio MCP server boot cleanly with zero `mlx` dependency).

```bash
softos doctor                  # Inspect silicon, RAM tier & cached local models
softos up --lan                # Launch 24/7 daemon + 6-tab Web UI (:7474) + OpenAI /v1 API
softos mcp serve               # Start the 12-tool native stdio MCP server
softos pod pair --serve        # Pair a second laptop over home Wi-Fi in 1 command (zero cloud)
softos shard --port 7476       # Pool a spare Mac/PC into your Ring 1 layer-sharded pod
softos dream --iters 12        # Run overnight disjoint-split KL + ORPO consolidation
softos backup brain.zip        # Export portable cognitive archive to rebase onto future open models
softos eval run                # Run the reproducible supersession & deletion-lineage eval harness
```

---

## Connect SoftOS to Any Coding Agent (12-Tool Stdio MCP Server)

### Claude Code
```bash
claude mcp add softos -- softos mcp serve
```

### Claude Desktop / Cursor / Windsurf / Cline / Roo Code / Zed / Antigravity
Add to your MCP config (`claude_desktop_config.json`, `.cursor/mcp.json`, or host MCP settings):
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

### OpenAI Codex CLI
```bash
codex mcp add softos -- softos mcp serve
```

### Install as an Agent Skill (`skills.sh`)
```bash
npx skills add theguysaccount/softos
```

### All 12 Native MCP Tools

| Tool | What It Does |
| --- | --- |
| `softos_recall` | Query Ring 1 Versioned Fact Ledger, World Map & taught memories (`redact_for_cloud=true` by default) |
| `softos_fact_upsert` | Store or deterministically supersede a source-cited fact `(subject, predicate, value)` |
| `softos_fact_delete` | Delete a fact/source, flag affected LoRA adapters contaminated, emit SHA-256 Deletion Audit Report |
| `softos_teach` | Propose a behavioral preference or ORPO correction (quarantined `included=0` pending human approval by default) |
| `softos_shield_redact` | Locally compile text via Ring 2 Privacy Shield (irreversibly strips keys, JWTs, Luhn cards, IBANs, passwords) |
| `softos_shield_verify_tee` | Verify a Ring 2-CC enclave quote with an asymmetric RFC-8032 Ed25519 public key + single-use nonce |
| `softos_cluster_discover` | Zero-token-leak UDP `:7479` LAN auto-discovery of Ring 1 Macs/PCs running `softos shard` |
| `softos_coop_status` | Check AC power, CPU/RAM etiquette gate, and local silicon backend readiness |
| `softos_flashdrive_list_threads` | List AES-256-GCM + Ed25519 P2P-synced agent threads across paired laptops |
| `softos_flashdrive_read_thread` | Read a thread's turns and tasks directly from your encrypted P2P Flashdrive |
| `softos_flashdrive_search` | Search across P2P-synced threads, turns, and encrypted binary artifacts |
| `softos_flashdrive_sync` | Ingest local Antigravity/Codex/Claude threads and sync bidirectionally over LAN/Tailscale |

---

## Core Architecture & Honest Boundaries

1. **Versioned Factual Memory + Verifiable Deletion Lineage (`morel/memory_lineage.py`):** Mutable facts live in inspectable SQLite with deterministic temporal supersession (`active=0`, `valid_until`, `supersedes_id`). Deleting a fact or source immediately hides it from retrieval, marks dependent LoRA adapters contaminated via `adapter_fact_lineage`, and emits a SHA-256 Deletion Audit Report.
2. **Disjoint-Split Behavioral Consolidation (`morel/dreamer.py`, `morel/consolidation.py`):** Zero-overlap `train.jsonl` / `valid.jsonl` separation with a fail-closed promotion gate. Apple Silicon MLX runs Teacher-with-Context -> Student-without-Context sparse Top-K KL distillation + monolithic single-model Contrastive ORPO (`-73.35%` zero-context NLL, `728 -> 0` morning prompt tokens, `+10.352` ORPO win margin on Apple M5 Pro). CUDA hosts run PyTorch/PEFT SFT.
3. **Hardened Localhost Boundary & Fail-Closed Ring 2 Privacy Shield (`morel/policy.py`, `morel/shield.py`):** Strict loopback CORS, Host-header DNS-rebinding rejection (`HTTP 403`), constant-time token comparison, irreversible secret stripping, and streaming SSE rehydration. *Pattern/vault redaction is probabilistic — keep strictly confidential workloads inside Ring 1 Air-Gap.*
4. **Ring 1 P2P Encrypted Flashdrive & 1-Command Wi-Fi Pairing (`morel/flashdrive.py`, `morel/pairing.py`):** Direct peer-to-peer AES-256-GCM + Ed25519 sync for Antigravity/Codex/Claude threads, versioned facts, tombstone-wins-forever deletions, binary blobs, and Zero-Knowledge Blind Dead-Drop packs (`softos flashdrive export-drop` / `import-drop`).
5. **Ring 1 Layer-Sharded Pod & Tool-Sandboxed Skill Cartridges (`morel/cluster.py`, `morel/cartridges.py`):** Lazy contiguous `bfloat16` layer sharding pools unified memory across Macs (`100%` bit-exact greedy parity across 2 nodes on Apple M5 Pro). Activating any third-party cartridge flips `active_cartridge_sandboxed=True`, stripping all shell/filesystem/MCP tool permissions inside `ReActAgent`.
6. **Experimental Ring 3 DeMo Cooperative Training Protocol (`morel/demo_coop.py`):** Research prototype implementing 2D-DCT Top-$k$ decoupled momentum with Ed25519 peer authentication, base-model digest verification, and Byzantine coordinate-wise median aggregation (`901.8x` mean compression ratio vs FP32 validated on local loopback HTTP; not yet physical WAN).

---

## Run Tests

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v tests/
```

## License

MIT — see [LICENSE](LICENSE). Security policy in [SECURITY.md](SECURITY.md).
