"""Ring 2 / Ring 2-CC Privacy Compiler & Enclave Policy Verifier for SoftOS (Morel Runtime).

Provides two honest, fail-closed security primitives for routing heavy compute
beyond Ring 1 (the user's own air-gapped LAN pod):

1. SemanticPrivacyCompiler (Ring 2 — Probabilistic Local Pattern + Vault Redactor):
   - Compiles prompts (including system/developer messages) into typed placeholders
     on Ring 1 BEFORE any text crosses an outbound boundary.
   - Irreversibly strips high-risk secrets (private keys including generic PKCS#8,
     API keys, bearer/JWT tokens, passwords, Luhn-verified credit cards, IBANs):
     raw secret values are NEVER stored in the session mapping — only their SHA-256
     fingerprint is kept for telemetry, making secret restoration impossible.
   - Reversibly abstracts structured personal/business entities and custom vault
     terms into collision-safe placeholders, preserves boundary whitespace, and
     restores reversible entities locally across sync text, tool calls, and SSE
     streams (`StreamingRehydrator`).
   - Honestly discloses `protection_model="probabilistic_pattern_and_vault"`: pattern
     and vault redaction cannot guarantee mathematical zero-leakage against arbitrary
     indirect or multilingual prose; use Ring 1 Local Only for absolute air-gap.

2. TEEAttestationVerifier (Ring 2-CC — Asymmetric Ed25519 & Policy Verifier):
   - Verifies signed enclave attestation quotes using real RFC-8032 **Ed25519**
     asymmetric public keys (or pluggable vendor NRAS/DCAP verifier callbacks), with
     a single-use nonce consumption replay cache, quote TTL/clock-skew checks,
     `debug_enabled == False`, `secure_boot == True`, allowlisted SHA-384 container
     measurements, and channel-binding key fingerprint checks.
   - Clearly labels local HMAC test mode as `verification_mode="simulated_local_hmac"`
     so simulated test fixtures are never confused with vendor hardware PKI roots.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

SUPPORTED_TEE_PLATFORMS = frozenset({
    "nvidia-h100-cc",
    "nvidia-b200-cc",
    "amd-sev-snp",
    "intel-tdx",
})


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    rev = digits[::-1]
    for idx, ch in enumerate(rev):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


# One-way secret patterns — stripped IRREVERSIBLY (raw value immediately discarded).
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "SECRET",
        re.compile(
            r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]*?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
        ),
    ),
    ("SECRET", re.compile(r"\b(?:sk|pk)_(?:live|test)_[A-Za-z0-9]{12,}\b")),
    ("SECRET", re.compile(r"\bsk-(?:proj-|ant-|live-)?[A-Za-z0-9_-]{16,}\b")),
    ("SECRET", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("SECRET", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("SECRET", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("SECRET", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("SECRET", re.compile(r"(?i)(?:bearer\s+)[A-Za-z0-9._~+/=-]{16,}")),
    (
        "SECRET",
        re.compile(
            r"(?i)(?:api[_-]?key|secret|password|passwd|passphrase|access[_-]?token)\s*[:=]\s*['\"]?([^\s'\",;)\]}]{4,})['\"]?"
        ),
    ),
    # IBAN bank account identifiers (one-way scrubbed)
    ("SECRET", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")),
]

# Candidate credit card pattern validated via real Luhn checksum before stripping one-way.
_CARD_CANDIDATE_RX = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

# Reversible structured personal/business entity patterns.
_ENTITY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+\d{1,3}[-.\s])?(?:\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}|\+\d{1,3}[-.\s]\d{2,4}[-.\s]\d{3,4}[-.\s]\d{3,4})\b")),
    # IPv4 (optional port) and IPv6 literals
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{2,5})?\b")),
    ("IP", re.compile(r"(?<![:\w])(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{1,4}(?![:\w])")),
    # Absolute UNIX/Windows and home (~/) paths, excluding trailing sentence punctuation
    (
        "FILE",
        re.compile(r"(?:(?:/Users|/home|/var|/etc|/opt|/srv|~/|C:\\\\Users)[^\s\"',;)\]}]+)(?<![.,;:])"),
    ),
    # Currency amounts WITHOUT consuming trailing whitespace before subsequent words
    (
        "AMOUNT",
        re.compile(
            r"(?:[$€£¥]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|thousand)\b|[KMBTkmbt]\b)?)"
        ),
    ),
    (
        "ORG",
        re.compile(
            r"\b(?!(?:Approve|Review|Draft|Send|Summarize|Analyze|Audit|Check|Contact|Prepare|Update|Verify|Share|Email|Call|Tell|Ask|Create|Build|Run|Compare|Explain|Read|Write|List|Find|Show|Help|Please|For|From|With|About|Regarding|Between|Against|Inside|After|Before|During|Through|The|This|That|These|Those)\b)[A-Z][A-Za-z0-9&-]+(?:\s+[A-Z][A-Za-z0-9&-]+){0,3}\s+(?:Inc\.|Corp\.|Ltd\.|L\.L\.C\.|(?:Inc|LLC|Corp|Corporation|Ltd|Holdings|Ventures|Labs|Bio|Capital|Partners|Bank|Technologies)\b)"
        ),
    ),
    (
        "PERSON",
        re.compile(
            r"\b(?:Dr\.|Mr\.|Ms\.|Mrs\.|Prof\.|CEO|CTO|CFO)\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+(?:\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+){1,2}\b"
        ),
    ),
    (
        "PROJECT",
        re.compile(r"\bProject\s+[A-Z][A-Za-z0-9_-]{2,}\b"),
    ),
]


class PrivacyLeakError(RuntimeError):
    """Raised when the Ring 2 wire audit detects a matched sensitive value surviving compilation."""


@dataclass
class ShieldSession:
    """Strictly local Ring 1 mapping for one Ring 2 burst.

    Security invariant: One-way secrets are NEVER stored in `placeholder_to_value`.
    Only reversible entities remain in `placeholder_to_value`; secrets are discarded
    immediately after compilation and tracked solely by SHA-256 fingerprint.
    """

    session_id: str
    compiled_text: str
    placeholder_to_value: dict[str, str] = field(default_factory=dict)
    value_to_placeholder: dict[str, str] = field(default_factory=dict)
    one_way_placeholders: set[str] = field(default_factory=set)
    secret_digests: dict[str, str] = field(default_factory=dict)
    category_counts: dict[str, int] = field(default_factory=dict)
    sensitive_raw_values: list[str] = field(default_factory=list)
    compile_ms: float = 0.0
    zero_leak_verified: bool = False
    protection_model: str = "probabilistic_pattern_and_vault"
    _counters: dict[str, int] = field(default_factory=dict)
    _reserved_literals: set[str] = field(default_factory=set)

    def summary(self) -> dict[str, Any]:
        """Return safe telemetry WITHOUT leaking any raw sensitive values."""
        reversible_cnt = len(self.placeholder_to_value)
        secret_cnt = len(self.one_way_placeholders)
        return {
            "session_id": self.session_id,
            "redacted_count": reversible_cnt + secret_cnt,
            "one_way_secret_count": secret_cnt,
            "reversible_entity_count": reversible_cnt,
            "category_counts": dict(self.category_counts),
            "compile_ms": round(self.compile_ms, 3),
            "known_patterns_scrubbed": bool(self.zero_leak_verified),
            "zero_leak_verified": bool(self.zero_leak_verified),
            "protection_model": self.protection_model,
        }


class SemanticPrivacyCompiler:
    """Ring 1 local privacy compiler that abstracts matched entities before Ring 2 bursts and re-hydrates locally."""

    def __init__(
        self,
        vault_entities: dict[str, list[str]] | list[str] | None = None,
        *,
        randomize_placeholders: bool = False,
    ) -> None:
        self._randomize_placeholders = bool(randomize_placeholders)
        self._vault_entities: list[tuple[str, str]] = []
        if isinstance(vault_entities, dict):
            for cat, vals in vault_entities.items():
                clean_cat = re.sub(r"[^A-Z0-9_]", "_", str(cat).upper()) or "VAULT"
                for v in vals or []:
                    s = str(v).strip()
                    if len(s) >= 2:
                        self._vault_entities.append((clean_cat, s))
        elif isinstance(vault_entities, list):
            for v in vault_entities:
                s = str(v).strip()
                if len(s) >= 2:
                    self._vault_entities.append(("VAULT", s))
        # Longest-first prevents partial-match fragmentation (e.g. "Meridian Bio Inc." before "Meridian").
        self._vault_entities.sort(key=lambda pair: len(pair[1]), reverse=True)

    def _next_placeholder(self, session: ShieldSession, category: str, raw_source: str) -> str:
        """Allocate a placeholder guaranteed NOT to collide with any literal `<...>` already in the input."""
        while True:
            session._counters[category] = session._counters.get(category, 0) + 1
            idx = session._counters[category]
            if self._randomize_placeholders:
                nonce = secrets.token_hex(2)
                candidate = f"<{category}_{idx}_{nonce}>"
            else:
                candidate = f"<{category}_{idx}>"
            if (
                candidate not in session._reserved_literals
                and candidate not in session.placeholder_to_value
                and candidate not in session.one_way_placeholders
                and candidate not in raw_source
            ):
                return candidate

    def _compile_into_session(
        self,
        session: ShieldSession,
        text: str,
        *,
        merged_vault: list[tuple[str, str]],
        transient_secrets: list[str],
    ) -> str:
        raw_input = str(text or "")
        # Record any existing literal placeholder-like tags so we never collide with user text.
        for lit in re.findall(r"<[A-Z0-9_]+>", raw_input):
            session._reserved_literals.add(lit)

        def _alloc_secret(raw_val: str) -> str:
            key = raw_val.strip()
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
            existing = session.secret_digests.get(digest)
            if existing:
                return existing
            ph = self._next_placeholder(session, "SECRET", raw_input)
            session.secret_digests[digest] = ph
            session.one_way_placeholders.add(ph)
            session.category_counts["SECRET"] = session.category_counts.get("SECRET", 0) + 1
            transient_secrets.append(key)
            return ph

        def _alloc_entity(category: str, raw_val: str) -> str:
            key = raw_val.strip()
            existing = session.value_to_placeholder.get(key)
            if existing:
                return existing
            ph = self._next_placeholder(session, category, raw_input)
            session.placeholder_to_value[ph] = key
            session.value_to_placeholder[key] = ph
            session.category_counts[category] = session.category_counts.get(category, 0) + 1
            if key not in session.sensitive_raw_values:
                session.sensitive_raw_values.append(key)
            return ph

        out = raw_input

        # 1. Irreversible high-risk secrets first (raw secrets discarded after wire audit)
        for _cat, pat in _SECRET_PATTERNS:
            def _sub_secret(m: re.Match[str]) -> str:
                if m.lastindex and m.lastindex >= 1:
                    secret_val = m.group(1)
                    ph = _alloc_secret(secret_val)
                    return m.group(0).replace(secret_val, ph)
                return _alloc_secret(m.group(0))

            out = pat.sub(_sub_secret, out)

        # 1b. Luhn-verified credit cards (irreversible)
        def _sub_card(m: re.Match[str]) -> str:
            matched = m.group(0)
            digits = re.sub(r"\D", "", matched)
            if _luhn_valid(digits):
                return _alloc_secret(matched)
            return matched

        out = _CARD_CANDIDATE_RX.sub(_sub_card, out)

        # 2. Explicit user/workspace vault entities (longest-first, case-insensitive)
        for cat, raw_term in merged_vault:
            esc = re.escape(raw_term)
            boundary_pat = re.compile(
                rf"(?i)(?<!\w){esc}(?!\w)" if raw_term[0].isalnum() and raw_term[-1].isalnum() else rf"(?i){esc}"
            )

            def _sub_vault(m: re.Match[str], _cat: str = cat) -> str:
                return _alloc_entity(_cat, m.group(0))

            out = boundary_pat.sub(_sub_vault, out)

        # 3. Deterministic structured entities (preserve exact outer whitespace)
        for cat, pat in _ENTITY_PATTERNS:
            def _sub_ent(m: re.Match[str], _cat: str = cat) -> str:
                matched = m.group(0)
                stripped = matched.strip()
                if not stripped or (stripped.startswith("<") and stripped.endswith(">")):
                    return matched
                lead_ws = matched[: len(matched) - len(matched.lstrip())]
                trail_ws = matched[len(matched.rstrip()) :]
                return f"{lead_ws}{_alloc_entity(_cat, stripped)}{trail_ws}"

            out = pat.sub(_sub_ent, out)

        return out

    def _merge_vault(self, extra_entities: dict[str, list[str]] | list[str] | None) -> list[tuple[str, str]]:
        merged = list(self._vault_entities)
        if isinstance(extra_entities, dict):
            for cat, vals in extra_entities.items():
                clean_cat = re.sub(r"[^A-Z0-9_]", "_", str(cat).upper()) or "VAULT"
                for v in vals or []:
                    s = str(v).strip()
                    if len(s) >= 2:
                        merged.append((clean_cat, s))
        elif isinstance(extra_entities, list):
            for v in extra_entities:
                s = str(v).strip()
                if len(s) >= 2:
                    merged.append(("VAULT", s))
        merged.sort(key=lambda pair: len(pair[1]), reverse=True)
        return merged

    def compile(
        self,
        text: str,
        *,
        extra_entities: dict[str, list[str]] | list[str] | None = None,
        strict_audit: bool = True,
    ) -> ShieldSession:
        """Abstract matched secrets, structured entities, and vault terms into collision-safe placeholders."""
        t0 = time.perf_counter()
        session = ShieldSession(session_id=f"shd_{secrets.token_hex(8)}", compiled_text="")
        merged_vault = self._merge_vault(extra_entities)
        transient_secrets: list[str] = []

        session.compiled_text = self._compile_into_session(
            session,
            text,
            merged_vault=merged_vault,
            transient_secrets=transient_secrets,
        )
        session.compile_ms = (time.perf_counter() - t0) * 1000.0
        try:
            session.zero_leak_verified = self.verify_zero_leak(
                session,
                extra_needles=transient_secrets,
                raise_on_leak=strict_audit,
            )
        finally:
            # Irreversibly discard transient raw secret values from memory
            transient_secrets.clear()
        return session

    def compile_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        extra_entities: dict[str, list[str]] | list[str] | None = None,
        redact_system: bool = True,
        strict_audit: bool = True,
    ) -> tuple[list[dict[str, Any]], ShieldSession]:
        """Fail-closed per-message compilation under ONE shared ShieldSession (no separator splitting!)."""
        t0 = time.perf_counter()
        session = ShieldSession(session_id=f"shd_{secrets.token_hex(8)}", compiled_text="")
        merged_vault = self._merge_vault(extra_entities)
        transient_secrets: list[str] = []
        redacted_msgs: list[dict[str, Any]] = []
        compiled_parts: list[str] = []

        for msg in messages:
            cloned = dict(msg)
            role = str(cloned.get("role", "") or "").lower()
            if not redact_system and role == "system":
                redacted_msgs.append(cloned)
                continue
            content = cloned.get("content")
            if isinstance(content, str):
                red = self._compile_into_session(
                    session,
                    content,
                    merged_vault=merged_vault,
                    transient_secrets=transient_secrets,
                )
                cloned["content"] = red
                compiled_parts.append(red)
            redacted_msgs.append(cloned)

        session.compiled_text = "\n".join(compiled_parts)
        session.compile_ms = (time.perf_counter() - t0) * 1000.0
        try:
            session.zero_leak_verified = self.verify_zero_leak(
                session,
                extra_needles=transient_secrets,
                raise_on_leak=strict_audit,
            )
        finally:
            transient_secrets.clear()
        return redacted_msgs, session

    def verify_zero_leak(
        self,
        session: ShieldSession,
        *,
        extra_needles: list[str] | None = None,
        raise_on_leak: bool = True,
    ) -> bool:
        """Verify that zero matched sensitive strings (entities or transient secrets) remain in `compiled_text`."""
        wire_lower = session.compiled_text.lower()
        leaks: list[str] = []
        needles = list(session.sensitive_raw_values) + list(extra_needles or [])
        for raw in needles:
            needle = raw.strip().lower()
            if not needle:
                continue
            if needle in wire_lower:
                leaks.append(f"raw_len={len(raw)}")
        if leaks:
            if raise_on_leak:
                raise PrivacyLeakError(
                    f"Ring 2 wire audit blocked outbound prompt: {len(leaks)} matched sensitive value(s) survived redaction."
                )
            return False
        return True

    def rehydrate(
        self,
        session: ShieldSession,
        remote_response: str,
    ) -> tuple[str, int]:
        """Re-hydrate reversible Ring 1 entities locally. One-way secrets are irreversibly absent and never restored."""
        out = str(remote_response or "")
        if not session.placeholder_to_value or not out:
            return out, 0
        # Single-pass regex replacement prevents cascading re-substitution bugs.
        keys = sorted(session.placeholder_to_value.keys(), key=len, reverse=True)
        rx = re.compile("|".join(re.escape(k) for k in keys))
        rehydrated = 0

        def _repl(m: re.Match[str]) -> str:
            nonlocal rehydrated
            rehydrated += 1
            return session.placeholder_to_value[m.group(0)]

        return rx.sub(_repl, out), rehydrated

    def rehydrate_tool_calls(
        self,
        session: ShieldSession,
        tool_calls: list[dict[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Re-hydrate reversible Ring 1 placeholders inside OpenAI `tool_calls[*].function.arguments`."""
        if not tool_calls:
            return [], 0
        total = 0
        out: list[dict[str, Any]] = []
        for tc in tool_calls:
            cloned = dict(tc)
            fn = cloned.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                fn_copy = dict(fn)
                restored, cnt = self.rehydrate(session, fn_copy["arguments"])
                fn_copy["arguments"] = restored
                cloned["function"] = fn_copy
                total += cnt
            out.append(cloned)
        return out, total


class StreamingRehydrator:
    """Zero-latency finite-buffer state machine for Ring 2 SSE streaming re-hydration.

    Restores reversible Ring 1 placeholders (`<ORG_1>`, `<AMOUNT_1>`, ...) even
    when split arbitrarily across 1-character SSE token chunks. One-way secrets
    are not present in `session.placeholder_to_value` and remain permanently sealed.
    """

    def __init__(self, session: ShieldSession) -> None:
        self._map: dict[str, str] = dict(session.placeholder_to_value)
        self._keys: list[str] = sorted(self._map.keys(), key=len, reverse=True)
        self._prefixes: set[str] = set()
        for k in self._keys:
            for i in range(1, len(k)):
                self._prefixes.add(k[:i])
        self._buf: str = ""
        self.rehydrated_count: int = 0

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        if not self._map:
            return chunk
        self._buf += chunk
        out_parts: list[str] = []

        while self._buf:
            lt = self._buf.find("<")
            if lt == -1:
                out_parts.append(self._buf)
                self._buf = ""
                break
            if lt > 0:
                out_parts.append(self._buf[:lt])
                self._buf = self._buf[lt:]

            matched_key: str | None = None
            for k in self._keys:
                if self._buf.startswith(k):
                    matched_key = k
                    break
            if matched_key is not None:
                out_parts.append(self._map[matched_key])
                self.rehydrated_count += 1
                self._buf = self._buf[len(matched_key):]
                continue

            if self._buf in self._prefixes:
                break

            out_parts.append("<")
            self._buf = self._buf[1:]

        return "".join(out_parts)

    def flush(self) -> str:
        if not self._buf:
            return ""
        rem = self._buf
        self._buf = ""
        return rem


def _canonical_quote_bytes(quote: dict[str, Any]) -> bytes:
    """Canonical signing payload for enclave attestation quotes (excludes signature fields)."""
    body = {
        "platform": str(quote.get("platform", "")),
        "nonce": str(quote.get("nonce", "")),
        "measurement_sha384": str(quote.get("measurement_sha384", "")).lower(),
        "enclave_pubkey_sha256": str(quote.get("enclave_pubkey_sha256", "")).lower(),
        "debug_enabled": bool(quote.get("debug_enabled", True)),
        "secure_boot": bool(quote.get("secure_boot", False)),
        "issued_at": round(float(quote.get("issued_at", 0.0)), 3),
        "expires_at": round(float(quote.get("expires_at", 0.0)), 3),
        "peer_id": str(quote.get("peer_id", "")),
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


@dataclass
class TEEVerificationResult:
    valid: bool
    platform: str
    peer_id: str
    measurement_sha384: str
    enclave_pubkey_sha256: str
    reason: str
    checked_at: float
    verification_mode: str = "asymmetric_ed25519_policy"

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "platform": self.platform,
            "peer_id": self.peer_id,
            "measurement_sha384": self.measurement_sha384,
            "enclave_pubkey_sha256": self.enclave_pubkey_sha256,
            "reason": self.reason,
            "checked_at": round(self.checked_at, 3),
            "verification_mode": self.verification_mode,
        }


class TEEAttestationVerifier:
    """Ring 2-CC enclave policy & asymmetric Ed25519 quote verifier with single-use nonce consumption.

    Supports real RFC-8032 Ed25519 asymmetric public-key verification (and pluggable
    vendor NRAS/DCAP certificate-chain callbacks). Local symmetric HMAC verification
    is explicitly tagged as `simulated_local_hmac` so test fixtures are never
    conflated with vendor-rooted hardware PKI.
    """

    def __init__(
        self,
        *,
        allowed_measurements: set[str] | list[str],
        ed25519_public_key_hex: str | None = None,
        trust_root_secret: str | None = None,
        signature_verifier: Callable[[bytes, str], bool] | None = None,
        clock_skew_seconds: float = 15.0,
    ) -> None:
        self.allowed_measurements = {str(m).strip().lower() for m in allowed_measurements if str(m).strip()}
        self._ed25519_pub: Ed25519PublicKey | None = (
            Ed25519PublicKey.from_public_bytes(bytes.fromhex(ed25519_public_key_hex))
            if ed25519_public_key_hex
            else None
        )
        self._trust_root_secret = trust_root_secret
        self._signature_verifier = signature_verifier
        self.clock_skew_seconds = float(clock_skew_seconds)
        self._consumed_nonces: set[str] = set()

    def generate_challenge(self, *, ttl_seconds: float = 60.0) -> dict[str, Any]:
        now = time.time()
        return {
            "nonce": secrets.token_hex(32),
            "issued_at": round(now, 3),
            "expires_at": round(now + float(ttl_seconds), 3),
            "supported_platforms": sorted(SUPPORTED_TEE_PLATFORMS),
            "allowed_measurements": sorted(self.allowed_measurements),
        }

    @staticmethod
    def generate_ed25519_keypair() -> tuple[Ed25519PrivateKey, str]:
        priv = Ed25519PrivateKey.generate()
        pub_hex = priv.public_key().public_bytes_raw().hex()
        return priv, pub_hex

    @staticmethod
    def sign_quote_ed25519(quote: dict[str, Any], private_key: Ed25519PrivateKey) -> dict[str, Any]:
        """Sign an attestation quote using an asymmetric RFC-8032 Ed25519 private key."""
        signed = dict(quote)
        payload = _canonical_quote_bytes(signed)
        sig = private_key.sign(payload).hex()
        signed["signature_alg"] = "ed25519"
        signed["signature"] = sig
        return signed

    @staticmethod
    def sign_quote_hmac(quote: dict[str, Any], trust_root_secret: str) -> dict[str, Any]:
        """Sign a simulated local HMAC-SHA384 quote (testing/local dev only — not hardware PKI)."""
        signed = dict(quote)
        payload = _canonical_quote_bytes(signed)
        sig = hmac.new(trust_root_secret.encode("utf-8"), payload, hashlib.sha384).hexdigest()
        signed["signature_alg"] = "hmac-sha384"
        signed["signature"] = sig
        return signed

    def verify_quote(
        self,
        quote: dict[str, Any],
        *,
        expected_nonce: str,
        now: float | None = None,
        consume_nonce: bool = True,
    ) -> TEEVerificationResult:
        ts = time.time() if now is None else float(now)
        platform = str(quote.get("platform", "")).strip().lower()
        peer_id = str(quote.get("peer_id", "")).strip()
        measurement = str(quote.get("measurement_sha384", "")).strip().lower()
        pubkey_fp = str(quote.get("enclave_pubkey_sha256", "")).strip().lower()
        mode = (
            "vendor_callback"
            if self._signature_verifier is not None
            else "asymmetric_ed25519_policy"
            if self._ed25519_pub is not None
            else "simulated_local_hmac"
        )

        def _fail(reason: str) -> TEEVerificationResult:
            return TEEVerificationResult(
                valid=False,
                platform=platform,
                peer_id=peer_id,
                measurement_sha384=measurement,
                enclave_pubkey_sha256=pubkey_fp,
                reason=reason,
                checked_at=ts,
                verification_mode=mode,
            )

        if platform not in SUPPORTED_TEE_PLATFORMS:
            return _fail(f"unsupported_tee_platform:{platform or 'empty'}")

        if bool(quote.get("debug_enabled", True)):
            return _fail("debug_enclave_rejected")

        if not bool(quote.get("secure_boot", False)):
            return _fail("secure_boot_disabled")

        q_nonce = str(quote.get("nonce", ""))
        if not expected_nonce or not hmac.compare_digest(q_nonce, str(expected_nonce)):
            return _fail("nonce_mismatch_or_replay")
        if q_nonce in self._consumed_nonces:
            return _fail("nonce_already_consumed_replay")

        issued_at = float(quote.get("issued_at", 0.0))
        expires_at = float(quote.get("expires_at", 0.0))
        if issued_at > ts + self.clock_skew_seconds:
            return _fail("quote_issued_in_future")
        if expires_at < ts - self.clock_skew_seconds or expires_at <= issued_at:
            return _fail("quote_expired")

        if not measurement or measurement not in self.allowed_measurements:
            return _fail("measurement_not_allowlisted")

        if len(pubkey_fp) != 64 or not re.fullmatch(r"[0-9a-f]{64}", pubkey_fp):
            return _fail("invalid_enclave_channel_binding_fingerprint")

        sig = str(quote.get("signature", "")).strip()
        if not sig:
            return _fail("missing_signature")

        payload = _canonical_quote_bytes(quote)
        if self._signature_verifier is not None:
            sig_ok = bool(self._signature_verifier(payload, sig))
        elif self._ed25519_pub is not None:
            try:
                self._ed25519_pub.verify(bytes.fromhex(sig), payload)
                sig_ok = True
            except (InvalidSignature, ValueError):
                sig_ok = False
        elif self._trust_root_secret:
            expected_sig = hmac.new(
                self._trust_root_secret.encode("utf-8"), payload, hashlib.sha384
            ).hexdigest()
            sig_ok = hmac.compare_digest(sig, expected_sig)
        else:
            return _fail("no_trust_root_configured")

        if not sig_ok:
            return _fail("invalid_signature")

        if consume_nonce:
            self._consumed_nonces.add(q_nonce)

        return TEEVerificationResult(
            valid=True,
            platform=platform,
            peer_id=peer_id,
            measurement_sha384=measurement,
            enclave_pubkey_sha256=pubkey_fp,
            reason="attested_ring2_cc_verified",
            checked_at=ts,
            verification_mode=mode,
        )
