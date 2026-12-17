# Security Policy

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on [`theguysaccount/softos`](https://github.com/theguysaccount/softos/security/advisories/new) rather than opening a public issue. Include reproduction steps, affected files, and expected vs. observed behavior.

## Security Boundaries & Honest Guarantees

SoftOS is engineered around explicit trust rings rather than hand-waving:

1. **Ring 1 — Localhost & Own Silicon (Air-Gapped by Default):**
   - Strict loopback CORS allowlist (never `*` with credentials), Host-header DNS-rebinding rejection (`HTTP 403`), cross-origin browser rejection (`HTTP 403`), and constant-time pairing token checks (`hmac.compare_digest`).
   - All private prompts, local folders, Versioned Fact Ledger rows, AES-256-GCM + Ed25519 P2P Flashdrive sync, and overnight LoRA weight training stay inside Ring 1.
2. **Ring 2 — Fail-Closed Privacy Shield Router:**
   - `ExecutionPolicy` blocks upstream forwarding (`HTTP 403`) whenever Air-Gap is active or redaction is disabled.
   - Matched secrets (private keys, API keys, JWTs, Luhn cards, IBANs, passwords) are irreversibly discarded rather than stored in reversible maps.
   - Pattern/vault redaction is probabilistic — keep strictly confidential workloads inside Ring 1 Air-Gap.
3. **MCP Prompt-Injection Quarantine:**
   - `softos_teach` quarantines third-party MCP teaching (`included=0`) pending human review by default, and `softos_recall` defaults to `redact_for_cloud=True`.
4. **Tool-Sandboxed Skill Cartridges:**
   - Activating any third-party cartridge sets `active_cartridge_sandboxed=True`, disabling all local shell, filesystem, and MCP tools inside `ReActAgent`.
