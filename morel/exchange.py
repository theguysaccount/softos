"""Hash-chained BitTorrent Tit-for-Tat Reciprocal Compute Credit Ledger & HTTP x402 overflow quoting.

Replaces speculative crypto tokens with verifiable, tamper-evident reciprocal compute accounting:
- Donate idle overnight silicon (layers * tokens) -> earn verified compute credits (1 credit = 1,000 layer-tokens).
- Burst daytime inference across remote middle shards -> spend credits (or quote optional HTTP x402 Base USDC overflow).
- Every row in SQLite `credit_ledger` is linked via `prev_hash` to the prior entry and authenticated with
  `HMAC-SHA256(exchange_signing_secret, canonical_json_including_prev_hash)`, so tampering with even a single
  column or row immediately breaks `verify_chain()`.
- Failed activation spot-checks slash/penalize offending peers and mark them quarantined.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from typing import Any

from morel.store import MorelStore, new_id, now_ts

GENESIS_HASH = "0" * 64
VALID_DIRECTIONS = frozenset({"earned", "spent", "slashed"})
LAYER_TOKENS_PER_CREDIT = 1000.0
DEFAULT_X402_RATE_USDC_PER_1M = 0.02


def _hmac_sha256_hex(secret: str, payload: bytes) -> str:
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def _canonical_entry_payload(
    *,
    entry_id: str,
    peer_id: str,
    peer_name: str,
    direction: str,
    layer_tokens: int,
    compute_credits: float,
    spot_check_passed: bool | None,
    cos_sim: float | None,
    reason: str,
    prev_hash: str,
    created_at: float,
) -> bytes:
    """Build deterministic canonical JSON bytes covering every tamperable ledger field + prev_hash."""
    obj = {
        "id": str(entry_id),
        "peer_id": str(peer_id),
        "peer_name": str(peer_name or ""),
        "direction": str(direction),
        "layer_tokens": int(layer_tokens),
        "compute_credits": round(float(compute_credits), 4),
        "spot_check_passed": None if spot_check_passed is None else bool(spot_check_passed),
        "cos_sim": None if cos_sim is None else round(float(cos_sim), 6),
        "reason": str(reason or ""),
        "prev_hash": str(prev_hash),
        "created_at": round(float(created_at), 3),
    }
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


class ReciprocalExchange:
    """Tamper-evident hash-chained reciprocal compute credit ledger backed by `MorelStore`."""

    def __init__(self, store: MorelStore) -> None:
        self.store = store

    def _get_signing_secret(self) -> str:
        secret = str(self.store.get_setting("exchange_signing_secret", "") or "").strip()
        if not secret:
            secret = secrets.token_hex(32)
            self.store.set_setting("exchange_signing_secret", secret)
        return secret

    def record_compute(
        self,
        peer_id: str,
        peer_name: str,
        direction: str,
        layer_tokens: int,
        *,
        spot_check_passed: bool | None = None,
        cos_sim: float | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        """Append a signed, hash-chained compute accounting entry to `credit_ledger`.

        Args:
            peer_id: Stable peer identifier (or node_id).
            peer_name: Human-readable peer display name.
            direction: One of `'earned'`, `'spent'`, or `'slashed'`.
            layer_tokens: Non-negative `layers * tokens` compute volume.
            spot_check_passed: Optional boolean outcome of an activation spot-check.
            cos_sim: Optional cosine similarity from activation spot-check verification.
            reason: Optional audit reason string.

        Returns:
            The persisted ledger row dictionary including `prev_hash` and `entry_hash`.
        """
        norm_dir = (direction or "").strip().lower()
        if norm_dir not in VALID_DIRECTIONS:
            raise ValueError(
                f"Invalid credit_ledger direction `{direction}`; expected one of {sorted(VALID_DIRECTIONS)}."
            )
        tokens_int = int(layer_tokens)
        if tokens_int < 0:
            raise ValueError(f"layer_tokens must be >= 0, got {layer_tokens}.")

        clean_peer_id = str(peer_id or "").strip()
        if not clean_peer_id:
            raise ValueError("peer_id must not be empty.")
        clean_peer_name = str(peer_name or clean_peer_id).strip()

        base_credits = round(tokens_int / LAYER_TOKENS_PER_CREDIT, 4)
        compute_credits = -base_credits if norm_dir == "slashed" else base_credits
        clean_cos_sim = None if cos_sim is None else round(float(cos_sim), 6)
        clean_scp = None if spot_check_passed is None else bool(spot_check_passed)
        clean_reason = str(reason or "").strip()

        secret = self._get_signing_secret()

        # Lock around read-prev -> compute HMAC -> insert so concurrent threads never fork the chain
        with self.store._lock:
            last = self.store.get_last_credit_entry()
            prev_hash = str(last["entry_hash"]) if last else GENESIS_HASH
            entry_id = new_id("led")
            created_at = round(float(now_ts()), 3)

            canonical = _canonical_entry_payload(
                entry_id=entry_id,
                peer_id=clean_peer_id,
                peer_name=clean_peer_name,
                direction=norm_dir,
                layer_tokens=tokens_int,
                compute_credits=compute_credits,
                spot_check_passed=clean_scp,
                cos_sim=clean_cos_sim,
                reason=clean_reason,
                prev_hash=prev_hash,
                created_at=created_at,
            )
            entry_hash = _hmac_sha256_hex(secret, canonical)

            return self.store.append_credit_entry(
                entry_id=entry_id,
                peer_id=clean_peer_id,
                peer_name=clean_peer_name,
                direction=norm_dir,
                layer_tokens=tokens_int,
                compute_credits=compute_credits,
                spot_check_passed=clean_scp,
                cos_sim=clean_cos_sim,
                reason=clean_reason,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
                created_at=created_at,
            )

    def verify_chain(self) -> dict[str, Any]:
        """Replay every row in `credit_ledger` in insertion order and verify prev_hash + HMAC signatures."""
        secret = self._get_signing_secret()
        with self.store._lock:
            entries = self.store.list_credit_entries(limit=None, ascending=True)

        expected_prev = GENESIS_HASH
        for idx, row in enumerate(entries):
            if str(row.get("prev_hash") or "") != expected_prev:
                return {
                    "valid": False,
                    "entries_checked": idx + 1,
                    "broken_at_id": row["id"],
                    "error": "prev_hash linkage mismatch",
                }
            canonical = _canonical_entry_payload(
                entry_id=str(row["id"]),
                peer_id=str(row["peer_id"]),
                peer_name=str(row.get("peer_name") or ""),
                direction=str(row["direction"]),
                layer_tokens=int(row["layer_tokens"]),
                compute_credits=float(row["compute_credits"]),
                spot_check_passed=row.get("spot_check_passed"),
                cos_sim=row.get("cos_sim"),
                reason=str(row.get("reason") or ""),
                prev_hash=str(row["prev_hash"]),
                created_at=float(row["created_at"]),
            )
            expected_hash = _hmac_sha256_hex(secret, canonical)
            actual_hash = str(row.get("entry_hash") or "")
            if not hmac.compare_digest(actual_hash, expected_hash):
                return {
                    "valid": False,
                    "entries_checked": idx + 1,
                    "broken_at_id": row["id"],
                    "error": "HMAC-SHA256 digest mismatch (row tampered)",
                }
            expected_prev = actual_hash

        return {
            "valid": True,
            "entries_checked": len(entries),
            "broken_at_id": None,
        }

    def quote_x402_overflow(self, layer_tokens: int) -> dict[str, Any]:
        """Return an honest HTTP x402 Base Mainnet USDC overflow quote (zero speculative token)."""
        tokens_int = max(0, int(layer_tokens))
        enabled = bool(self.store.get_setting("exchange_x402_enabled", False))
        rate = float(
            self.store.get_setting(
                "exchange_x402_rate_usdc_per_1m_layer_tokens",
                DEFAULT_X402_RATE_USDC_PER_1M,
            )
            or DEFAULT_X402_RATE_USDC_PER_1M
        )
        amount_usdc = round((tokens_int / 1_000_000.0) * rate, 6)
        return {
            "protocol": "x402",
            "enabled": enabled,
            "layer_tokens": tokens_int,
            "rate_usdc_per_1m_layer_tokens": rate,
            "amount_usdc": amount_usdc,
            "amount_atomic_usdc": int(round(amount_usdc * 1_000_000)),
            "asset": "USDC",
            "currency": "USDC",
            "network": "base",
            "note": (
                "Optional HTTP x402 Base Mainnet USDC overflow settlement for daytime burst compute "
                "when reciprocal sleep credits are exhausted. No speculative coin."
            ),
        }

    def summary(self, recent_limit: int = 25) -> dict[str, Any]:
        """Compute full reciprocal credit, spot-check, per-peer trust, and hash-chain telemetry."""
        verification = self.verify_chain()
        with self.store._lock:
            entries = self.store.list_credit_entries(limit=None, ascending=True)
            cluster_peers = self.store.list_cluster_peers()

        quarantined_peer_ids: set[str] = set()
        for cp in cluster_peers:
            last_st = cp.get("last_status") if isinstance(cp.get("last_status"), dict) else {}
            if str(last_st.get("status") or "").lower() == "quarantined":
                quarantined_peer_ids.add(str(cp.get("node_id") or ""))

        earned_layer_tokens = 0
        spent_layer_tokens = 0
        earned_credits = 0.0
        spent_credits = 0.0
        slashed_credits = 0.0
        spot_checks_total = 0
        spot_checks_passed = 0
        spot_checks_failed = 0

        peer_map: dict[str, dict[str, Any]] = {}

        def _ensure_peer(pid: str, pname: str) -> dict[str, Any]:
            rec = peer_map.get(pid)
            if rec is None:
                rec = {
                    "peer_id": pid,
                    "peer_name": pname or pid,
                    "earned_credits": 0.0,
                    "spent_credits": 0.0,
                    "slashed_credits": 0.0,
                    "earned_layer_tokens": 0,
                    "spent_layer_tokens": 0,
                    "spot_checks_passed": 0,
                    "spot_checks_failed": 0,
                    "_slash_events": 0,
                    "trust_score": 1.0,
                    "quarantined": pid in quarantined_peer_ids,
                }
                peer_map[pid] = rec
            elif pname and (not rec["peer_name"] or rec["peer_name"] == pid):
                rec["peer_name"] = pname
            return rec

        for row in entries:
            pid = str(row["peer_id"])
            pname = str(row.get("peer_name") or pid)
            direction = str(row["direction"])
            ltok = int(row.get("layer_tokens") or 0)
            cred = float(row.get("compute_credits") or 0.0)
            scp = row.get("spot_check_passed")

            p = _ensure_peer(pid, pname)
            if direction == "earned":
                earned_layer_tokens += ltok
                earned_credits += cred
                p["earned_layer_tokens"] += ltok
                p["earned_credits"] += cred
            elif direction == "spent":
                spent_layer_tokens += ltok
                spent_credits += cred
                p["spent_layer_tokens"] += ltok
                p["spent_credits"] += cred
            elif direction == "slashed":
                mag = abs(cred)
                slashed_credits += mag
                p["slashed_credits"] += mag
                p["_slash_events"] += 1
                p["quarantined"] = True

            if scp is True:
                spot_checks_total += 1
                spot_checks_passed += 1
                p["spot_checks_passed"] += 1
            elif scp is False:
                spot_checks_total += 1
                spot_checks_failed += 1
                p["spot_checks_failed"] += 1
                p["quarantined"] = True

        peers_out: list[dict[str, Any]] = []
        quarantined_count = 0
        for p in peer_map.values():
            passed_c = int(p["spot_checks_passed"])
            failed_c = int(p["spot_checks_failed"])
            slash_c = int(p.pop("_slash_events", 0))
            penalties = max(failed_c, slash_c)
            if penalties > 0:
                p["quarantined"] = True
                trust = round(passed_c / max(1, passed_c + 3 * penalties), 4)
            else:
                trust = 1.0
            p["earned_credits"] = round(float(p["earned_credits"]), 4)
            p["spent_credits"] = round(float(p["spent_credits"]), 4)
            p["slashed_credits"] = round(float(p["slashed_credits"]), 4)
            p["trust_score"] = trust
            if p["quarantined"]:
                quarantined_count += 1
            peers_out.append(p)

        # Include quarantined peers from cluster_peers not yet present in ledger rows
        for qid in quarantined_peer_ids:
            if qid and qid not in peer_map:
                quarantined_count += 1

        peers_out.sort(
            key=lambda x: (x["quarantined"], -(x["earned_credits"] + x["spent_credits"]), x["peer_id"])
        )

        earned_credits = round(earned_credits, 4)
        spent_credits = round(spent_credits, 4)
        slashed_credits = round(slashed_credits, 4)
        net_credits = round(earned_credits - spent_credits - slashed_credits, 4)

        if spent_credits > 0.0:
            tit_for_tat_ratio = round(earned_credits / spent_credits, 4)
        elif earned_credits > 0.0:
            tit_for_tat_ratio = 1.0
        else:
            tit_for_tat_ratio = 0.0

        spot_check_pass_rate = (
            round(spot_checks_passed / spot_checks_total, 4)
            if spot_checks_total > 0
            else None
        )

        x402_enabled = bool(self.store.get_setting("exchange_x402_enabled", False))
        x402_rate = float(
            self.store.get_setting(
                "exchange_x402_rate_usdc_per_1m_layer_tokens",
                DEFAULT_X402_RATE_USDC_PER_1M,
            )
            or DEFAULT_X402_RATE_USDC_PER_1M
        )

        recent_entries = list(reversed(entries[-max(1, int(recent_limit)) :])) if entries else []

        return {
            "earned_layer_tokens": earned_layer_tokens,
            "spent_layer_tokens": spent_layer_tokens,
            "earned_credits": earned_credits,
            "spent_credits": spent_credits,
            "slashed_credits": slashed_credits,
            "net_credits": net_credits,
            "tit_for_tat_ratio": tit_for_tat_ratio,
            "spot_checks_total": spot_checks_total,
            "spot_checks_passed": spot_checks_passed,
            "spot_checks_failed": spot_checks_failed,
            "spot_check_pass_rate": spot_check_pass_rate,
            "quarantined_peers": quarantined_count,
            "chain_valid": bool(verification["valid"]),
            "entries_count": len(entries),
            "peers": peers_out,
            "x402_overflow": {
                "enabled": x402_enabled,
                "rate_usdc_per_1m_layer_tokens": x402_rate,
                "currency": "USDC",
                "network": "base",
            },
            "recent_entries": recent_entries,
        }

    # ---------- ClusterCoordinator Callback Adapters ----------

    def handle_step_accounted(
        self,
        peer_id: str,
        peer_name: str,
        layers_count: int,
        tokens_count: int,
        spot_check_passed: bool | None = None,
        *,
        direction: str = "spent",
        cos_sim: float | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        """Callback wired to `ClusterCoordinator.on_step_accounted` to meter real layer-tokens."""
        layer_tokens = max(0, int(layers_count)) * max(0, int(tokens_count))
        norm_dir = direction if direction in VALID_DIRECTIONS else "spent"
        if spot_check_passed is False:
            norm_dir = "slashed"
        eff_reason = reason or (
            "remote middle-shard step failed spot-check"
            if norm_dir == "slashed"
            else f"sandwich/cluster step ({layers_count} layers x {tokens_count} tokens)"
        )
        return self.record_compute(
            peer_id=peer_id,
            peer_name=peer_name or peer_id,
            direction=norm_dir,
            layer_tokens=layer_tokens,
            spot_check_passed=spot_check_passed,
            cos_sim=cos_sim,
            reason=eff_reason,
        )

    def handle_ledger_event(self, event: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        """Callback wired to `ClusterCoordinator.on_ledger_event` (accepts dict payload or kwargs)."""
        payload: dict[str, Any] = {}
        if isinstance(event, dict):
            payload.update(event)
        payload.update(kwargs)

        peer_id = str(payload.get("peer_id") or payload.get("node_id") or "unknown_peer")
        peer_name = str(payload.get("peer_name") or payload.get("name") or peer_id)
        passed = payload.get("spot_check_passed")
        if passed is None and "passed" in payload:
            passed = payload.get("passed")
        cos_sim = payload.get("cos_sim")

        direction = str(payload.get("direction") or "").strip().lower()
        if direction not in VALID_DIRECTIONS:
            direction = "slashed" if passed is False else "spent"

        layer_tokens = payload.get("layer_tokens")
        if layer_tokens is None or int(layer_tokens) <= 0:
            layers_cnt = int(payload.get("layers_count") or 0)
            if layers_cnt <= 0 and "layer_start" in payload and "layer_end" in payload:
                layers_cnt = max(0, int(payload["layer_end"]) - int(payload["layer_start"]))
            tokens_cnt = int(payload.get("tokens_count") or payload.get("tokens_checked") or 1)
            computed = max(0, layers_cnt * max(1, tokens_cnt))
            layer_tokens = computed if computed > 0 else (int(layer_tokens) if layer_tokens is not None else 0)
        if direction == "slashed" and int(layer_tokens) <= 0:
            layer_tokens = 1000  # Minimum 1.0 credit slash penalty on failed/cheated spot-check

        reason = str(payload.get("reason") or ("spot-check verification failed" if passed is False else "spot-check verified"))
        return self.record_compute(
            peer_id=peer_id,
            peer_name=peer_name,
            direction=direction,
            layer_tokens=int(layer_tokens),
            spot_check_passed=None if passed is None else bool(passed),
            cos_sim=None if cos_sim is None else float(cos_sim),
            reason=reason,
        )
