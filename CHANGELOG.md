# Changelog

All notable changes to SoftOS (Morel runtime) are documented here.

## [0.1.0] - 2026-12-17

### Added
- **Versioned Factual Memory & Verifiable Deletion Lineage** (`morel/memory_lineage.py`): SQLite temporal supersession ledger + adapter contamination tracking + SHA-256 Deletion Audit Reports.
- **Disjoint-Split Behavioral Consolidation** (`morel/dreamer.py`, `morel/consolidation.py`): Apple Silicon MLX Teacher-with-Context -> Student-without-Context sparse Top-K KL distillation + monolithic single-model Contrastive ORPO with zero-overlap validation rollback and portable `brain.zip` export.
- **Hardened Native Stdio MCP Server** (`morel/mcp_server.py`, `softos mcp serve`): 12 cross-platform tools for Cursor, Claude Code, Claude Desktop, Codex, Windsurf, Cline, and Antigravity (`softos_recall`, `softos_fact_upsert`, `softos_fact_delete`, `softos_teach`, `softos_shield_redact`, `softos_shield_verify_tee`, `softos_cluster_discover`, `softos_coop_status`, and 4 P2P Flashdrive tools).
- **Ring 1 P2P Encrypted Flashdrive & 1-Command LAN Pairing** (`morel/flashdrive.py`, `morel/pairing.py`): AES-256-GCM + Ed25519 peer-to-peer sync for agent threads, facts, tombstone deletions, binary blobs, and zero-knowledge Blind Dead-Drop packs.
- **Ring 1 Mycelium Layer-Sharded Pod** (`morel/cluster.py`, `morel/discovery.py`): Lazy contiguous `bfloat16` layer sharding across Macs on LAN/Tailscale with zero-token-leak UDP `:7479` auto-discovery.
- **Fail-Closed Ring 2 Privacy Shield & Ed25519 Enclave Verifier** (`morel/policy.py`, `morel/shield.py`): Localhost DNS-rebinding defense, streaming SSE rehydration, and asymmetric RFC-8032 Ed25519 quote verification.
- **Personal Eval Harness & 6-Tab SoftOS Web Console** (`morel/eval_harness.py`, `web/`).
- **45 / 45 Automated Verification Proofs** passing (`pytest -v tests/`).
