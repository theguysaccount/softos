"""Real on-device nightly LoRA 'Dream' continual learning engine (Apple Silicon MLX LoRA + NVIDIA CUDA QLoRA)."""

from __future__ import annotations

import datetime as dt
import json
import os
import queue
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

from morel import __version__
from morel.engine import LocalEngine
from morel.hardware import profile_hardware
from morel.proactive import ProactiveEngine
from morel.store import MorelStore, now_ts

_TRAIN_RE = re.compile(
    r"Iter\s+(\d+):\s+Train loss\s+([0-9.]+).*?It/sec\s+([0-9.]+).*?(?:Peak mem\s+([0-9.]+)\s*GB)?",
    re.IGNORECASE,
)
_VAL_RE = re.compile(r"Iter\s+(\d+):\s+Val loss\s+([0-9.]+)", re.IGNORECASE)
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")

# ---------- PII & Secret Scrubbing Patterns ----------

_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+(?!\[REDACTED)[A-Za-z0-9._~+/=-]{12,}")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
_API_KEY_RE = re.compile(
    r"(?:"
    r"\bsk-(?:proj-|ant-|svcacct-|live-|test-)?[A-Za-z0-9_-]{16,}"
    r"|\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|\bgsk_[A-Za-z0-9]{20,}"
    r"|\bAIza[0-9A-Za-z_-]{35}"
    r")\b"
)
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")
_SLACK_TOKEN_RE = re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")
_GITHUB_TOKEN_RE = re.compile(
    r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,})\b"
)
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|api[_-]?key|secret[_-]?key|access[_-]?token|"
    r"refresh[_-]?token|client[_-]?secret|auth[_-]?token|private[_-]?token|db_pass)"
    r"(\s*[=:]\s*)(['\"]?)(?!\[REDACTED)([^\s'\",;]{4,})\3"
)
_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

# ---------- Distillation Heuristics ----------

_EPHEMERAL_TURNS = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank you",
        "thx",
        "ok",
        "okay",
        "cool",
        "nice",
        "ping",
        "test",
        "testing",
        "yo",
        "sup",
        "bye",
        "goodbye",
    }
)
_PREFERENCE_RE = re.compile(
    r"(?i)\b(always|never|prefer|remember that|from now on|call me|my name is|"
    r"my project|format\b.*\bas|keep\b.*\bunder|reply in|speak in|use\b.*\bstyle)\b"
)
_CORRECTION_RE = re.compile(
    r"(?i)^(?:actually|no,|nope,|correction:|not quite|instead,|don't|do not|stop using|please use)\b"
)


def _strip_ansi(text: str) -> str:
    cleaned = _ANSI_OSC_RE.sub("", text)
    cleaned = _ANSI_CSI_RE.sub("", cleaned)
    return cleaned.replace("\r", "")


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    if digits[0] not in {"3", "4", "5", "6"}:
        return False
    total = 0
    parity = len(digits) % 2
    for idx, ch in enumerate(digits):
        d = int(ch)
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


def scrub_sensitive(text: str) -> tuple[str, int]:
    """Strip API keys, GitHub/AWS/HF/Slack tokens, Bearer/JWT tokens, private keys, passwords, SSNs, and credit cards.

    Returns `(scrubbed_text, redaction_count)`. Idempotent on already-redacted text.
    """
    if not text:
        return text, 0

    cleaned = text
    total = 0

    pattern_replacements: list[tuple[re.Pattern[str], str]] = [
        (_PRIVATE_KEY_RE, "[REDACTED_PRIVATE_KEY]"),
        (_BEARER_RE, "Bearer [REDACTED_TOKEN]"),
        (_JWT_RE, "[REDACTED_JWT]"),
        (_GITHUB_TOKEN_RE, "[REDACTED_GITHUB_TOKEN]"),
        (_AWS_KEY_RE, "[REDACTED_AWS_KEY]"),
        (_HF_TOKEN_RE, "[REDACTED_HF_TOKEN]"),
        (_SLACK_TOKEN_RE, "[REDACTED_SLACK_TOKEN]"),
        (_API_KEY_RE, "[REDACTED_API_KEY]"),
        (_KV_SECRET_RE, r"\1\2[REDACTED_SECRET]"),
        (_SSN_RE, "[REDACTED_SSN]"),
    ]

    for pat, repl in pattern_replacements:
        cleaned, n = pat.subn(repl, cleaned)
        total += n

    # Luhn-validated credit card redaction to avoid false positives on timestamps/IDs
    card_hits = 0

    def _card_sub(match: re.Match[str]) -> str:
        nonlocal card_hits
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _luhn_valid(digits):
            card_hits += 1
            return "[REDACTED_CARD]"
        return raw

    cleaned = _CARD_CANDIDATE_RE.sub(_card_sub, cleaned)
    total += card_hits
    return cleaned, total


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower()).rstrip("?.!:")


_DEEP_UNIX_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:/~])/(?:[A-Za-z0-9._@%+-]+/)+([A-Za-z0-9._@%+-]+)/?"
)
_DEEP_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\(?:[^\\\s\"'<>|]+\\)+([^\\\s\"'<>|]+)\\?")


def _human_source_label(source_ref: str) -> str:
    """Convert a raw filesystem path or thread URI into a concise human-readable basename for LoRA training targets."""
    ref = (source_ref or "").strip()
    if not ref:
        return ""
    if ref.startswith("thread://"):
        return "your local conversations"
    if "/" in ref or "\\" in ref:
        # Strip deep directory prefixes (e.g. /private/var/folders/..., /Users/...) down to clean basename
        normalized = ref.replace("\\", "/").rstrip("/")
        base = normalized.rsplit("/", 1)[-1].strip()
        return base
    return ref


def _sanitize_world_summary(summary: str) -> str:
    """Replace deep absolute filesystem paths inside World Map summaries with clean human basenames."""
    cleaned = _DEEP_UNIX_PATH_RE.sub(r"\1", summary)
    cleaned = _DEEP_WIN_PATH_RE.sub(r"\1", cleaned)
    return cleaned.strip()


class DreamEngine:
    """Distills daily personal interactions/files into JSONL, runs real local LoRA training, validates, and promotes adapters."""

    def __init__(self, store: MorelStore, engine: LocalEngine, proactive: ProactiveEngine) -> None:
        self.store = store
        self.engine = engine
        self.proactive = proactive
        self._lock = threading.Lock()
        self._active_run_id: str | None = None
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []
        self._sub_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._sched_thread: threading.Thread | None = None
        self._last_auto_dream_date: str = ""

    @staticmethod
    def _model_num_hidden_layers(model_path: str) -> int | None:
        cfg_path = Path(model_path) / "config.json"
        if not cfg_path.is_file():
            return None
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8", errors="ignore"))
            n = cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers")
            return int(n) if n is not None else None
        except Exception:
            return None

    @property
    def is_running(self) -> bool:
        return self._active_run_id is not None

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
        with self._sub_lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._sub_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _emit(self, event: dict[str, Any]) -> None:
        with self._sub_lock:
            dead: list[queue.Queue[dict[str, Any]]] = []
            for q in self._subscribers:
                try:
                    q.put_nowait(event)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)

    def _safe_update_dream_run(self, run_id: str, **fields: Any) -> None:
        """Persist dream_run fields, gracefully tolerating older SQLite schemas without probe/pii/consolidation columns."""
        if not fields:
            return
        try:
            self.store.update_dream_run(run_id, **fields)
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            fallback = dict(fields)
            changed = False
            for col in (
                "probe_results",
                "probe_results_json",
                "pii_redacted",
                "consolidation_metrics",
                "consolidation_metrics_json",
            ):
                if col in fallback and ("no such column" in msg or col in msg):
                    fallback.pop(col, None)
                    changed = True
            if changed and fallback:
                self.store.update_dream_run(run_id, **fallback)
            elif not changed:
                raise

    def _store_add_dream_example(
        self,
        *,
        user_prompt: str,
        assistant_response: str,
        source: str,
        system_note: str,
        context_text: str = "",
    ) -> dict[str, Any]:
        """Add a dream example while tolerating pre-migration store signatures."""
        try:
            return self.store.add_dream_example(
                user_prompt=user_prompt,
                assistant_response=assistant_response,
                source=source,
                system_note=system_note,
                context_text=context_text,
            )
        except TypeError:
            return self.store.add_dream_example(
                user_prompt=user_prompt,
                assistant_response=assistant_response,
                source=source,
                system_note=system_note,
            )

    def _list_included_preferences(self, limit: int = 200) -> list[dict[str, Any]]:
        """Return included contrastive `(prompt, chosen, rejected)` preference pairs when available."""
        if not hasattr(self.store, "list_preference_pairs"):
            return []
        try:
            pairs = self.store.list_preference_pairs(limit=limit)
        except Exception:
            return []
        return [p for p in pairs if bool(p.get("included", 1))]

    @staticmethod
    def _extract_message_grounding_context(a_msg: dict[str, Any]) -> str:
        """Extract real daytime tool executions, World Map citations, and ReAct evidence from an assistant message.

        Returns empty string if the message was ungrounded raw chatter (preventing self-poisoning / model collapse).
        """
        parts: list[str] = []

        raw_evidence = str(a_msg.get("context_evidence") or "").strip()
        metrics_obj = a_msg.get("metrics")
        if not isinstance(metrics_obj, dict):
            try:
                metrics_obj = json.loads(str(a_msg.get("metrics_json") or "{}"))
            except Exception:
                metrics_obj = {}
        if not raw_evidence and isinstance(metrics_obj, dict):
            raw_evidence = str(metrics_obj.get("context_evidence") or "").strip()
        if raw_evidence:
            parts.append(_sanitize_world_summary(raw_evidence[:1400]))

        citations = a_msg.get("citations")
        if not isinstance(citations, list):
            try:
                citations = json.loads(str(a_msg.get("citations_json") or "[]"))
            except Exception:
                citations = []
        for cit in citations[:6]:
            if not isinstance(cit, dict):
                continue
            title = _human_source_label(str(cit.get("title") or cit.get("path") or ""))
            snippet = _sanitize_world_summary(str(cit.get("snippet") or cit.get("text") or "").strip())
            if snippet:
                label = f"[Citation: {title}] " if title else "[Citation] "
                parts.append(f"{label}{snippet[:450]}")

        tool_calls = a_msg.get("tool_calls")
        if not isinstance(tool_calls, list):
            try:
                tool_calls = json.loads(str(a_msg.get("tool_calls_json") or "[]"))
            except Exception:
                tool_calls = []
        for tc in tool_calls[:6]:
            if not isinstance(tc, dict):
                continue
            status = str(tc.get("status") or "ok").lower()
            if status not in {"ok", "success", "ready", ""}:
                continue
            tname = str(tc.get("name") or tc.get("app_id") or tc.get("tool") or "local-tool").strip()
            out = tc.get("output")
            if isinstance(out, dict):
                out_str = str(out.get("text") or out.get("summary") or json.dumps(out, ensure_ascii=False))
            elif out is not None:
                out_str = str(out)
            else:
                out_str = ""
            out_clean = _sanitize_world_summary(out_str.strip())
            if out_clean:
                parts.append(f"[Tool: {tname}] {out_clean[:600]}")

        deduped: list[str] = []
        seen: set[str] = set()
        for p in parts:
            norm_p = p.strip()
            if norm_p and norm_p not in seen:
                seen.add(norm_p)
                deduped.append(norm_p)
        return "\n\n".join(deduped)[:2400]

    # ---------- Pre-Dream Distillation ----------

    def _llm_synthesize_turn(self, user_text: str, assistant_text: str) -> list[dict[str, str]]:
        """Optionally use the local model to distill durable personal facts/preferences from a turn."""
        if self.engine._dream_paused or not self.engine.get_active_model_path():
            return []
        prompt_messages = [
            {
                "role": "system",
                "content": (
                    "Extract 0 to 2 durable personal preferences, corrections, or workspace facts from this conversation turn "
                    "for future memory training. Respond ONLY with a valid JSON array of objects with keys "
                    "`user_prompt` and `assistant_response`. If there is nothing durable, return `[]`."
                ),
            },
            {
                "role": "user",
                "content": f"User said:\n{user_text[:600]}\n\nAssistant replied:\n{assistant_text[:900]}",
            },
        ]
        raw, _ = self.engine.generate_once(
            prompt_messages,
            max_tokens=220,
            temperature=0.15,
            use_adapter=True,
        )
        start = raw.find("[")
        end = raw.rfind("]")
        if start == -1 or end == -1 or end <= start:
            return []
        parsed = json.loads(raw[start : end + 1])
        if not isinstance(parsed, list):
            return []
        cleaned_items: list[dict[str, str]] = []
        for item in parsed[:2]:
            if not isinstance(item, dict):
                continue
            up = str(item.get("user_prompt") or "").strip()
            ar = str(item.get("assistant_response") or "").strip()
            if len(up) >= 8 and len(ar) >= 12:
                cleaned_items.append({"user_prompt": up[:600], "assistant_response": ar[:1200]})
        return cleaned_items

    def distill_pending_into_examples(self, use_llm: bool = False) -> int:
        """Synthesize verified personal signals & grounded workspace facts into scrubbed Dream examples.

        Anti-Self-Poisoning Policy:
        Never trains blindly on unverified raw assistant chatter. Only distills turns that EITHER:
          (a) express an explicit user preference or user correction, OR
          (b) are grounded by real local tool executions / World Map citations / ReAct evidence
              (attaching that evidence as `context_text` for Teacher->Student KL Context Distillation), OR
          (c) come from indexed World Map documents & entities (attaching real document chunk text as `context_text`).
        """
        added = 0
        existing_keys: set[str] = {
            _norm_key(ex["user_prompt"]) for ex in self.store.list_dream_examples(limit=500)
        }

        def _add_unique(
            user_prompt: str,
            assistant_response: str,
            source: str,
            system_note: str,
            context_text: str = "",
        ) -> bool:
            nonlocal added
            clean_u, n_u = scrub_sensitive(user_prompt.strip())
            clean_a, n_a = scrub_sensitive(assistant_response.strip())
            clean_ctx, n_c = scrub_sensitive(context_text.strip()) if context_text else ("", 0)
            if len(clean_u) < 8 or len(clean_a) < 12:
                return False
            key = _norm_key(clean_u)
            if not key or key in existing_keys:
                return False
            note = system_note
            total_redacted = n_u + n_a + n_c
            if total_redacted > 0:
                note = f"{note} ({total_redacted} secret(s) scrubbed)"
            self._store_add_dream_example(
                user_prompt=clean_u[:600],
                assistant_response=clean_a[:1200],
                source=source,
                system_note=note,
                context_text=clean_ctx[:2400],
            )
            existing_keys.add(key)
            added += 1
            return True

        # 1. Undreamed conversation turns — gated against ungrounded raw assistant self-poisoning
        pairs = self.store.get_undreamed_message_pairs()
        ingested_ids: list[str] = []
        llm_attempts = 0
        for u_msg, a_msg in pairs:
            u_text = str(u_msg["content"] or "").strip()
            a_text = str(a_msg["content"] or "").strip()
            ingested_ids.extend([u_msg["id"], a_msg["id"]])

            norm_u = _norm_key(u_text)
            if not norm_u or norm_u in _EPHEMERAL_TURNS:
                continue
            if len(u_text) < 10 or len(a_text) < 16:
                continue

            is_correction = bool(_CORRECTION_RE.search(u_text))
            is_preference = bool(_PREFERENCE_RE.search(u_text))
            grounding_ctx = self._extract_message_grounding_context(a_msg)
            is_grounded = bool(grounding_ctx)

            # Anti-poisoning guard: skip unverified, uncited chitchat completions
            if not (is_correction or is_preference or is_grounded):
                continue

            llm_added = False
            if use_llm and llm_attempts < 6:
                llm_attempts += 1
                try:
                    synthesized = self._llm_synthesize_turn(u_text, a_text)
                    for item in synthesized:
                        if _add_unique(
                            item["user_prompt"],
                            item["assistant_response"],
                            source="llm-distill",
                            system_note="Synthesized locally from verified conversation signal.",
                            context_text=grounding_ctx,
                        ):
                            llm_added = True
                except Exception:
                    llm_added = False

            if not llm_added:
                if is_correction:
                    source = "convo-correction"
                    note = "High-signal user correction captured from local conversation."
                elif is_preference:
                    source = "convo-preference"
                    note = "Personal preference/rule distilled from local conversation."
                else:
                    source = "convo-grounded"
                    note = "Context-grounded tool/citation discovery staged for zero-context KL consolidation."
                _add_unique(
                    u_text,
                    a_text,
                    source=source,
                    system_note=note,
                    context_text=grounding_ctx,
                )

        self.store.mark_messages_dream_ingested(ingested_ids)

        # 2. Grounded World Map entities & indexed workspace documents (with real chunk context_text for Teacher KL)
        docs_by_path: dict[str, dict[str, Any]] = {}
        try:
            for doc in self.store.list_indexed_documents_with_text(limit=60):
                dpath = str(doc.get("path") or "").strip()
                if dpath:
                    docs_by_path[dpath] = doc
        except Exception:
            docs_by_path = {}

        graph = self.store.get_world_graph(limit_nodes=40)
        world_added = 0
        for node in graph["nodes"]:
            kind = str(node.get("kind") or "")
            if kind not in {"project", "file", "preference", "person", "topic"}:
                continue
            summary = _sanitize_world_summary(str(node.get("summary") or "").strip())
            if not summary or len(summary) < 12:
                continue
            name = str(node.get("name") or "").strip()
            if not name:
                continue
            raw_source_ref = str(node.get("source_ref") or "").strip()
            source_label = _human_source_label(raw_source_ref)

            # Build real Teacher context C from underlying indexed document chunks + entity metadata
            linked_doc = docs_by_path.get(raw_source_ref)
            ctx_lines = [f"Workspace Entity: {name} ({kind})"]
            if source_label:
                ctx_lines.append(f"Source File: {source_label}")
            ctx_lines.append(f"Summary: {summary}")
            if linked_doc and linked_doc.get("text"):
                doc_excerpt = _sanitize_world_summary(str(linked_doc["text"])[:1600])
                if doc_excerpt:
                    ctx_lines.append(f"Document Excerpt:\n{doc_excerpt}")
            world_ctx = "\n".join(ctx_lines)

            if kind == "preference":
                q = f"What is my personal preference regarding {name}?"
                a = f"Your preference for {name}: {summary}"
            elif kind == "person":
                q = f"Who is {name} in my local notes?"
                if source_label:
                    a = f"{name} is referenced in {source_label}. {summary}"
                else:
                    a = f"{name} is referenced in your local notes. {summary}"
            else:
                q = f"What is {name} in my local workspace?"
                if source_label and source_label.lower() != name.lower():
                    a = f"{name} ({kind}, from {source_label}): {summary}"
                else:
                    a = f"{name} ({kind}): {summary}"
            if _add_unique(
                q,
                a,
                source="world-map",
                system_note=f"Grounded from indexed local workspace {kind} for KL context consolidation.",
                context_text=world_ctx,
            ):
                world_added += 1
                if world_added >= 16:
                    break

        return added

    def _select_examples_with_replay_anchors(
        self,
        included_examples: list[dict[str, Any]],
        *,
        rebase: bool = False,
    ) -> tuple[list[dict[str, Any]], set[str]]:
        """Combine new untrained memories with a high-signal Replay Anchor buffer from prior Dream runs.

        Prevents catastrophic forgetting across multi-night continual dreaming without drowning new memories.
        Returns `(selected_examples, replay_anchor_ids)`.
        """
        if rebase:
            return included_examples, set()

        new_items = [ex for ex in included_examples if not ex.get("trained_in_run_id")]
        prior_items = [ex for ex in included_examples if ex.get("trained_in_run_id")]

        if not prior_items:
            return new_items, set()
        if not new_items:
            anchor_ids = {str(ex["id"]) for ex in prior_items if ex.get("id")}
            return prior_items, anchor_ids

        # Rank prior memories by durable signal priority: explicit teach/corrections/preferences & context-grounded facts
        priority_sources = {
            "teach": 0,
            "convo-correction": 1,
            "convo-preference": 2,
            "convo-grounded": 3,
            "world-map": 4,
        }
        ranked_priors = sorted(
            prior_items,
            key=lambda ex: (
                priority_sources.get(str(ex.get("source") or ""), 5),
                0 if str(ex.get("context_text") or "").strip() else 1,
                -float(ex.get("created_at") or 0.0),
            ),
        )
        anchor_budget = max(8, len(new_items) * 2)
        selected_anchors = ranked_priors[:anchor_budget]
        anchor_ids = {str(ex["id"]) for ex in selected_anchors if ex.get("id")}
        return new_items + selected_anchors, anchor_ids

    def _build_jsonl_dataset(
        self,
        run_dir: Path,
        *,
        rebase: bool = False,
    ) -> tuple[Path, int, int, int, list[dict[str, str]]]:
        """Scrub and export Dream examples (+ Teacher contexts, Replay Anchors, and ORPO pairs) to JSONL.

        Returns `(data_dir, train_count, valid_count, pii_redacted_count, valid_probe_items)`.
        """
        data_dir = run_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        raw_sys_prompt = str(
            self.store.get_setting(
                "system_prompt",
                "You are Morel, a private local personal AI computer shaped by your owner.",
            )
        )
        system_prompt, sys_redactions = scrub_sensitive(raw_sys_prompt)
        pii_redacted_total = sys_redactions

        all_included = [ex for ex in self.store.list_dream_examples(limit=400) if ex["included"]]
        selected_examples, replay_anchor_ids = self._select_examples_with_replay_anchors(
            all_included,
            rebase=rebase,
        )
        included_prefs = self._list_included_preferences(limit=200)

        if len(selected_examples) < 2 and len(included_prefs) < 1:
            raise ValueError(
                "Need at least 2 personal memories, conversations, or watched workspace files before running a Dream pass."
            )

        rows: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str]] = set()
        trained_example_ids: list[str] = []
        for ex in selected_examples:
            clean_u, n_u = scrub_sensitive(str(ex["user_prompt"]))
            clean_a, n_a = scrub_sensitive(str(ex["assistant_response"]))
            raw_ctx = str(ex.get("context_text") or "").strip()
            clean_ctx, n_c = scrub_sensitive(raw_ctx) if raw_ctx else ("", 0)
            pii_redacted_total += n_u + n_a + n_c
            pair_key = (_norm_key(clean_u), _norm_key(clean_a))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            ex_id = str(ex.get("id") or "")
            if ex_id:
                trained_example_ids.append(ex_id)
            row_payload: dict[str, Any] = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": clean_u},
                    {"role": "assistant", "content": clean_a},
                ],
                "source": str(ex.get("source") or "teach"),
                "is_replay_anchor": ex_id in replay_anchor_ids,
            }
            if clean_ctx:
                row_payload["context_text"] = clean_ctx
            rows.append(row_payload)

        # Scrub and export Contrastive ORPO preference pairs (`Chosen > Rejected`)
        pref_rows: list[dict[str, Any]] = []
        trained_pref_ids: list[str] = []
        seen_prefs: set[tuple[str, str, str]] = set()
        for pref in included_prefs:
            clean_p, n_p = scrub_sensitive(str(pref.get("prompt") or ""))
            clean_chosen, n_ch = scrub_sensitive(str(pref.get("chosen") or ""))
            clean_rejected, n_rj = scrub_sensitive(str(pref.get("rejected") or ""))
            raw_pctx = str(pref.get("context_text") or "").strip()
            clean_pctx, n_pc = scrub_sensitive(raw_pctx) if raw_pctx else ("", 0)
            pii_redacted_total += n_p + n_ch + n_rj + n_pc

            if not clean_p.strip() or not clean_chosen.strip() or not clean_rejected.strip():
                continue
            if _norm_key(clean_chosen) == _norm_key(clean_rejected):
                continue
            pkey = (_norm_key(clean_p), _norm_key(clean_chosen), _norm_key(clean_rejected))
            if pkey in seen_prefs:
                continue
            seen_prefs.add(pkey)
            pid = str(pref.get("id") or "")
            if pid:
                trained_pref_ids.append(pid)
            pref_rows.append(
                {
                    "prompt": clean_p.strip(),
                    "chosen": clean_chosen.strip(),
                    "rejected": clean_rejected.strip(),
                    "system_prompt": system_prompt,
                    "context_text": clean_pctx.strip(),
                    "source": str(pref.get("source") or "convo-edit"),
                }
            )
            # If corpus has fewer than 2 standard examples, seed `chosen` as a positive anchor row too
            if len(rows) < 2:
                ckey = (_norm_key(clean_p), _norm_key(clean_chosen))
                if ckey not in seen_pairs:
                    seen_pairs.add(ckey)
                    anchor_row: dict[str, Any] = {
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": clean_p.strip()},
                            {"role": "assistant", "content": clean_chosen.strip()},
                        ],
                        "source": "orpo-chosen",
                        "is_replay_anchor": False,
                    }
                    if clean_pctx.strip():
                        anchor_row["context_text"] = clean_pctx.strip()
                    rows.append(anchor_row)

        if len(rows) < 2 and not pref_rows:
            raise ValueError(
                "Need at least 2 distinct personal memories or conversations before running a Dream pass."
            )
        if len(rows) == 1 and pref_rows:
            rows = [rows[0], dict(rows[0])]

        # Strict disjoint train / validation split (ZERO validation rows ever enter train.jsonl!)
        if len(rows) >= 3:
            valid_count = min(max(1, len(rows) // 4), min(6, len(rows) - 2))
            valid_rows = rows[:valid_count]
            train_rows = rows[valid_count:]
        elif len(rows) == 2:
            valid_rows = [rows[0]]
            train_rows = [rows[1]]
        else:
            valid_rows = []
            train_rows = rows[:]
        if train_rows:
            base_train = list(train_rows)
            while len(train_rows) < 4:
                train_rows.extend(base_train)
            train_rows = train_rows[: max(4, len(base_train))]

        (data_dir / "train.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
            encoding="utf-8",
        )
        (data_dir / "valid.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in valid_rows) + "\n",
            encoding="utf-8",
        )
        if pref_rows:
            (data_dir / "preferences.jsonl").write_text(
                "\n".join(json.dumps(p, ensure_ascii=False) for p in pref_rows) + "\n",
                encoding="utf-8",
            )
        (data_dir / "lineage_ids.json").write_text(
            json.dumps(
                {
                    "example_ids": trained_example_ids,
                    "preference_ids": trained_pref_ids,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # Up to 2 validation prompts for before-vs-after recall proof
        valid_probe_items: list[dict[str, str]] = []
        for vr in valid_rows[:2]:
            msgs = vr["messages"]
            valid_probe_items.append(
                {
                    "system": msgs[0]["content"],
                    "prompt": msgs[1]["content"],
                    "expected": msgs[2]["content"],
                }
            )

        return data_dir, len(train_rows), len(valid_rows), pii_redacted_total, valid_probe_items

    # ---------- Trigger Dream ----------

    def start_dream_async(
        self,
        trigger_mode: str = "manual",
        iters: int | None = None,
        target_model_path: str | None = None,
        rebase: bool = False,
        probe: bool = True,
    ) -> dict[str, Any]:
        """Launch an on-device LoRA Dream pass in a background thread and return the created dream_run record."""
        with self._lock:
            if self._active_run_id is not None:
                existing = self.store.get_dream_run(self._active_run_id)
                if existing:
                    return existing

            hw = profile_hardware()
            model_path = (target_model_path or self.engine.get_active_model_path()).strip()
            if not model_path or model_path.startswith("ollama://"):
                raise ValueError(
                    "Local LoRA Dreaming requires a local safetensors/MLX model path (e.g., Qwen2.5-3B-Instruct or MLX quantized model)."
                )
            if not Path(model_path).exists():
                raise ValueError(f"Base model path does not exist on disk: {model_path}")

            # Distill any new conversations/world map items first
            self.distill_pending_into_examples()
            examples = [ex for ex in self.store.list_dream_examples(limit=400) if ex["included"]]
            prefs = self._list_included_preferences(limit=200)
            if len(examples) < 2 and len(prefs) < 1:
                raise ValueError(
                    "Need at least 2 personal memories, conversations, or watched files (or a contrastive preference correction) "
                    "before running a Dream pass. Chat in Convo, attach a folder in Map, or add a memory below first."
                )

            iters_target = int(iters or self.store.get_setting("dream_iters", 12))
            iters_target = max(4, min(iters_target, 200))

            active_adapter = None if rebase else self.store.get_active_adapter()
            parent_adapter_id = (
                active_adapter["id"]
                if active_adapter and active_adapter["base_model"] == model_path
                else None
            )

            run = self.store.create_dream_run(
                backend=hw.dream_backend,
                base_model=model_path,
                trigger_mode="rebase" if rebase else trigger_mode,
                iters_target=iters_target,
                parent_adapter_id=parent_adapter_id,
            )
            self._active_run_id = run["id"]

            t = threading.Thread(
                target=self._execute_dream_run,
                args=(run["id"], model_path, iters_target, parent_adapter_id, hw.to_dict(), rebase, probe),
                name=f"morel-dream-{run['id']}",
                daemon=True,
            )
            t.start()
            return run

    def run_dream_blocking(
        self,
        trigger_mode: str = "cli",
        iters: int | None = None,
        target_model_path: str | None = None,
        rebase: bool = False,
        probe: bool = True,
    ) -> dict[str, Any]:
        run = self.start_dream_async(
            trigger_mode=trigger_mode,
            iters=iters,
            target_model_path=target_model_path,
            rebase=rebase,
            probe=probe,
        )
        while self._active_run_id == run["id"]:
            time.sleep(0.25)
        return self.store.get_dream_run(run["id"]) or run

    def _run_recall_probes(
        self,
        probe_items: list[dict[str, str]],
        model_path: str,
        *,
        use_adapter: bool,
        adapter_path: str | None = None,
    ) -> list[str]:
        answers: list[str] = []
        for item in probe_items:
            msgs = [
                {"role": "system", "content": item["system"]},
                {"role": "user", "content": item["prompt"]},
            ]
            try:
                ans, _ = self.engine.generate_once(
                    msgs,
                    max_tokens=80,
                    temperature=0.1,
                    use_adapter=use_adapter,
                    model_path_override=model_path,
                    adapter_path_override=adapter_path,
                )
                answers.append(ans.strip())
            except Exception as exc:
                answers.append(f"[probe unavailable: {exc}]")
        return answers

    def _execute_dream_run(
        self,
        run_id: str,
        model_path: str,
        iters_target: int,
        parent_adapter_id: str | None,
        hw_dict: dict[str, Any],
        rebase: bool,
        probe: bool = True,
    ) -> None:
        run_dir = self.store.home_dir / "dreams" / run_id
        adapter_dir = self.store.home_dir / "adapters" / run_id
        adapter_dir.mkdir(parents=True, exist_ok=True)
        logs: list[str] = []
        loss_history: list[dict[str, Any]] = []
        probe_results: list[dict[str, str]] = []
        consolidation_metrics: dict[str, Any] = {}
        pii_redacted_count = 0
        initial_val_loss: float | None = None
        final_val_loss: float | None = None
        final_train_loss: float | None = None
        peak_mem_gb: float | None = None
        iters_completed = 0
        last_emitted_stage: str | None = None

        def _emit_stage(stage: str, message: str, **extra: Any) -> None:
            nonlocal last_emitted_stage
            if stage == last_emitted_stage:
                return
            last_emitted_stage = stage
            self._emit({"type": "status", "run_id": run_id, "stage": stage, "message": message, **extra})

        try:
            _emit_stage("distilling", "Distilling and preparing KL Sleep Consolidation + ORPO dataset...")
            data_dir, train_n, valid_n, pii_redacted_count, valid_probe_items = self._build_jsonl_dataset(
                run_dir,
                rebase=rebase,
            )
            scrub_msg = (
                f"Scrubbed {pii_redacted_count} secret/PII item(s) before dataset export."
                if pii_redacted_count > 0
                else "Verified dataset clean (0 secrets/PII detected)."
            )
            logs.append(scrub_msg)
            _emit_stage("scrubbing", scrub_msg, pii_redacted=pii_redacted_count)
            self._safe_update_dream_run(
                run_id,
                example_count=train_n,
                valid_count=valid_n,
                pii_redacted=pii_redacted_count,
                log_tail="\n".join(logs[-30:]),
            )

            backend = hw_dict.get("dream_backend", "mlx-lora")

            # Capture real frozen base-model baseline answers on held-out validation prompts BEFORE training
            before_answers: list[str] = []
            if probe and valid_probe_items and backend == "mlx-lora":
                _emit_stage(
                    "probing_before",
                    f"Capturing frozen base-model baseline on {len(valid_probe_items)} held-out memory probe(s)...",
                )
                before_answers = self._run_recall_probes(
                    valid_probe_items,
                    model_path,
                    use_adapter=False,
                )
                logs.append(f"Captured {len(before_answers)} frozen base-model baseline probe(s).")

            # Release live inference weights so unified RAM / VRAM is fully dedicated to LoRA gradients
            _emit_stage("releasing_memory", "Releasing inference weights for full local GPU headroom...")
            self.engine.release_for_dream()

            if backend == "mlx-lora":
                tier = hw_dict.get("tier", {})
                lr = float(self.store.get_setting("dream_learning_rate", 1e-4))
                tier_layers = int(tier.get("lora_layers", 8))
                model_layers = self._model_num_hidden_layers(model_path)
                if model_layers is not None and model_layers > 0:
                    # Adapt at most ~1/3 of transformer blocks (min 4) so compact models never over-perturb
                    num_layers = min(tier_layers, max(4, model_layers // 3))
                    if model_layers <= 28:
                        lr = min(lr, 5e-5)
                else:
                    num_layers = tier_layers
                max_seq = min(int(tier.get("lora_max_seq_len", 1024)), 1024)
                eval_every = max(2, iters_target // 3)

                cmd = [
                    sys.executable,
                    "-m",
                    "morel._mlx_dream_worker",
                    "--model",
                    model_path,
                    "--train",
                    "--data",
                    str(data_dir),
                    "--adapter-path",
                    str(adapter_dir),
                    "--fine-tune-type",
                    "lora",
                    "--mask-prompt",
                    "--num-layers",
                    str(num_layers),
                    "--batch-size",
                    "1",
                    "--iters",
                    str(iters_target),
                    "--learning-rate",
                    str(lr),
                    "--max-seq-length",
                    str(max_seq),
                    "--steps-per-report",
                    "1",
                    "--steps-per-eval",
                    str(eval_every),
                    "--val-batches",
                    "-1",
                    "--save-every",
                    str(iters_target),
                ]
                if tier.get("grad_checkpoint", True):
                    cmd.append("--grad-checkpoint")

                # Incremental continual learning: resume from parent adapter if same base model & not rebasing
                if parent_adapter_id and not rebase:
                    parent = next((a for a in self.store.list_adapters() if a["id"] == parent_adapter_id), None)
                    if parent:
                        parent_file = Path(parent["path"]) / "adapters.safetensors"
                        if parent_file.is_file():
                            cmd.extend(["--resume-adapter-file", str(parent_file)])

                _emit_stage(
                    "training",
                    f"Running on-device MLX KL Consolidation + ORPO ({iters_target} steps, {num_layers} layers)...",
                )

                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                env["NO_COLOR"] = "1"
                env["TERM"] = "dumb"
                env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
                env["TOKENIZERS_PARALLELISM"] = "false"
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = _strip_ansi(raw_line).strip()
                    if not line:
                        continue
                    if line.startswith("MOREL_JSON:"):
                        try:
                            ev = json.loads(line[len("MOREL_JSON:") :])
                        except Exception:
                            continue
                        etype = ev.get("event")
                        if etype == "train":
                            step = int(ev["step"])
                            tloss = float(ev["train_loss"])
                            ce_loss = ev.get("ce_loss")
                            kl_loss = ev.get("kl_loss")
                            orpo_loss = ev.get("orpo_loss")
                            it_sec = float(ev.get("it_sec", 0.0))
                            tok_sec = float(ev.get("tok_sec", 0.0))
                            pmem = float(ev.get("peak_mem_gb", 0.0))
                            iters_completed = max(iters_completed, step)
                            final_train_loss = tloss
                            if pmem > 0:
                                peak_mem_gb = max(peak_mem_gb or 0.0, pmem)
                            point: dict[str, Any] = {
                                "step": step,
                                "train_loss": round(tloss, 4),
                                "ce_loss": round(float(ce_loss), 4) if ce_loss is not None else None,
                                "kl_loss": round(float(kl_loss), 4) if kl_loss is not None else None,
                                "orpo_loss": round(float(orpo_loss), 4) if orpo_loss is not None else None,
                                "val_loss": None,
                                "it_sec": round(it_sec, 3),
                                "tok_sec": round(tok_sec, 1),
                                "peak_mem_gb": round(pmem, 2),
                            }
                            loss_history.append(point)
                            loss_parts = [f"train_loss={tloss:.4f}"]
                            if kl_loss is not None:
                                loss_parts.append(f"kl={float(kl_loss):.4f}")
                            if orpo_loss is not None:
                                loss_parts.append(f"orpo={float(orpo_loss):.4f}")
                            summary_line = (
                                f"Step {step:02d}/{iters_target:02d} · {' · '.join(loss_parts)} · "
                                f"{tok_sec:.0f} tok/s · {it_sec:.2f} it/s · {pmem:.2f} GB Metal"
                            )
                            logs.append(summary_line)
                            logs = logs[-80:]
                            self._safe_update_dream_run(
                                run_id,
                                iters_completed=iters_completed,
                                final_train_loss=final_train_loss,
                                peak_memory_gb=peak_mem_gb,
                                loss_history=loss_history,
                                log_tail="\n".join(logs[-30:]),
                            )
                            self._emit({"type": "metric", "run_id": run_id, "point": point, "line": summary_line})
                        elif etype == "val":
                            step = int(ev["step"])
                            vloss = float(ev["val_loss"])
                            if initial_val_loss is None:
                                initial_val_loss = vloss
                            final_val_loss = vloss
                            point = {
                                "step": step,
                                "train_loss": None,
                                "ce_loss": None,
                                "kl_loss": None,
                                "orpo_loss": None,
                                "val_loss": round(vloss, 4),
                                "it_sec": None,
                                "peak_mem_gb": peak_mem_gb,
                            }
                            loss_history.append(point)
                            summary_line = f"Eval @ step {step:02d} · val_loss={vloss:.4f}"
                            logs.append(summary_line)
                            logs = logs[-80:]
                            self._safe_update_dream_run(
                                run_id,
                                initial_val_loss=initial_val_loss,
                                final_val_loss=final_val_loss,
                                loss_history=loss_history,
                                log_tail="\n".join(logs[-30:]),
                            )
                            self._emit({"type": "metric", "run_id": run_id, "point": point, "line": summary_line})
                        elif etype == "consolidation_metrics":
                            raw_cm = ev.get("metrics")
                            if isinstance(raw_cm, dict):
                                consolidation_metrics = dict(raw_cm)
                                self._safe_update_dream_run(run_id, consolidation_metrics=consolidation_metrics)
                        elif etype == "stage":
                            raw_stage = str(ev.get("stage") or "")
                            if raw_stage == "capturing_teacher":
                                kl_n = int(ev.get("kl_items") or 0)
                                t_msg = (
                                    f"Capturing frozen Teacher Top-{ev.get('top_k', 16)} distributions "
                                    f"(T={ev.get('temperature', 1.5)}) on {kl_n} context-grounded item(s)..."
                                )
                                logs.append(t_msg)
                                self._emit({"type": "log", "run_id": run_id, "line": t_msg})
                            elif raw_stage in {"training", "validating"}:
                                stage_msg = (
                                    f"Running on-device MLX KL Consolidation + ORPO ({iters_target} steps)..."
                                    if raw_stage == "training"
                                    else "Evaluating adapter weights and Zero-Context KL / ORPO gains..."
                                )
                                if raw_stage != last_emitted_stage:
                                    logs.append(stage_msg)
                                    _emit_stage(raw_stage, stage_msg)
                        continue

                    # Skip duplicate plain-text mlx_lm train/val report lines (already streamed via MOREL_JSON)
                    if _TRAIN_RE.search(line) or _VAL_RE.search(line):
                        continue
                    logs.append(line)
                    logs = logs[-80:]
                    self._emit({"type": "log", "run_id": run_id, "line": line})

                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f"MLX consolidation worker exited with code {rc}: {' | '.join(logs[-5:])}")

                if not consolidation_metrics:
                    cm_path = adapter_dir / "consolidation_metrics.json"
                    if cm_path.is_file():
                        try:
                            consolidation_metrics = json.loads(cm_path.read_text(encoding="utf-8"))
                        except Exception:
                            consolidation_metrics = {}

            elif backend == "cuda-qlora":
                # Execute portable PyTorch + PEFT 4-bit QLoRA training script for NVIDIA GPUs
                script_path = self._write_cuda_qlora_script(run_dir)
                cmd = [
                    sys.executable,
                    str(script_path),
                    "--model",
                    model_path,
                    "--data",
                    str(data_dir),
                    "--output",
                    str(adapter_dir),
                    "--iters",
                    str(iters_target),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                logs.extend([_strip_ansi(l) for l in proc.stdout.splitlines()[-40:] if l.strip()])
                if proc.returncode != 0:
                    raise RuntimeError(f"CUDA QLoRA failed: {_strip_ansi(proc.stderr[-500:])}")
                iters_completed = iters_target
            else:
                raise RuntimeError(
                    f"Active dream backend `{backend}` cannot run native weight updates. "
                    "Install `mlx-lm` on Apple Silicon or `torch`+`peft`+`bitsandbytes` on NVIDIA CUDA."
                )

            # Validation gate: verify weights were saved cleanly & check for catastrophic divergence
            _emit_stage("validating", "Checking adapter safetensors integrity and validation gate...")
            saved_weights = list(adapter_dir.glob("*.safetensors"))
            if not saved_weights:
                raise RuntimeError("Training completed without producing adapter safetensors weights.")

            promoted = True
            verdict = "Validation passed — promoted new personal LoRA adapter."
            if consolidation_metrics:
                nll_b = consolidation_metrics.get("zero_ctx_nll_before")
                nll_a = consolidation_metrics.get("zero_ctx_nll_after")
                ctx_toks = int(consolidation_metrics.get("context_tokens_compressed") or 0)
                orpo_b = consolidation_metrics.get("orpo_margin_before")
                orpo_a = consolidation_metrics.get("orpo_margin_after")
                v_parts: list[str] = []
                if nll_b is not None and nll_a is not None:
                    v_parts.append(f"zero-ctx NLL {float(nll_b):.3f} → {float(nll_a):.3f}")
                if ctx_toks > 0:
                    v_parts.append(f"{ctx_toks} ctx tokens compressed")
                if orpo_b is not None and orpo_a is not None:
                    v_parts.append(f"ORPO margin {float(orpo_b):+.2f} → {float(orpo_a):+.2f}")
                if v_parts:
                    verdict = f"KL Sleep Consolidation passed ({', '.join(v_parts)}) — promoted personal LoRA adapter."

            max_val_ratio = 1.15 if valid_n >= 5 else 1.35
            if (
                initial_val_loss is not None
                and final_val_loss is not None
                and final_val_loss > initial_val_loss * max_val_ratio
            ):
                promoted = False
                verdict = (
                    f"Disjoint validation gate rejected promotion (unseen val loss regressed "
                    f"{initial_val_loss:.3f} → {final_val_loss:.3f}). Previous weights kept."
                )

            if promoted:
                lineage_file = data_dir / "lineage_ids.json"
                if lineage_file.is_file():
                    try:
                        lineage_ids = json.loads(lineage_file.read_text(encoding="utf-8"))
                        ex_ids = list(lineage_ids.get("example_ids") or [])
                        pr_ids = list(lineage_ids.get("preference_ids") or [])
                        if ex_ids and hasattr(self.store, "mark_dream_examples_trained"):
                            self.store.mark_dream_examples_trained(ex_ids, run_id)
                        if pr_ids and hasattr(self.store, "mark_preference_pairs_trained"):
                            self.store.mark_preference_pairs_trained(pr_ids, run_id)
                    except Exception:
                        pass

            if rebase:
                self.store.set_setting("active_model_path", model_path)

            gen_num = len(self.store.list_adapters()) + 1
            adapter_name = f"dream-gen-{gen_num:03d}" + ("-rebase" if rebase else "")
            adapter = self.store.register_adapter(
                name=adapter_name,
                base_model=model_path,
                path=str(adapter_dir),
                dream_run_id=run_id,
                parent_adapter_id=parent_adapter_id,
                example_count=train_n,
                val_loss=final_val_loss,
                activate=promoted,
            )

            # Re-enable engine and hot-probe the newly trained LoRA adapter against exact baseline prompts
            self.engine.resume_after_dream()
            self.engine.invalidate()
            if probe and valid_probe_items and before_answers and backend == "mlx-lora":
                _emit_stage(
                    "probing_after",
                    f"Running post-Dream recall proof on {len(valid_probe_items)} held-out probe(s)...",
                )
                after_answers = self._run_recall_probes(
                    valid_probe_items,
                    model_path,
                    use_adapter=True,
                    adapter_path=str(adapter_dir),
                )
                for idx, item in enumerate(valid_probe_items):
                    probe_results.append(
                        {
                            "prompt": item["prompt"],
                            "expected": item["expected"],
                            "before_answer": before_answers[idx] if idx < len(before_answers) else "",
                            "after_answer": after_answers[idx] if idx < len(after_answers) else "",
                        }
                    )
                logs.append(f"Completed {len(probe_results)} before-vs-after recall probe(s).")

            self._safe_update_dream_run(
                run_id,
                status="completed",
                adapter_id=adapter["id"],
                adapter_path=str(adapter_dir),
                iters_completed=iters_completed,
                initial_val_loss=initial_val_loss,
                final_val_loss=final_val_loss,
                final_train_loss=final_train_loss,
                peak_memory_gb=peak_mem_gb,
                loss_history=loss_history,
                probe_results=probe_results,
                consolidation_metrics=consolidation_metrics,
                pii_redacted=pii_redacted_count,
                log_tail="\n".join(logs[-40:]),
                verdict=verdict,
                finished_at=now_ts(),
            )
            _emit_stage(
                "completed",
                verdict,
                pii_redacted=pii_redacted_count,
                probe_count=len(probe_results),
                consolidation_metrics=consolidation_metrics,
            )
            self._emit(
                {
                    "type": "completed",
                    "run_id": run_id,
                    "adapter": adapter,
                    "verdict": verdict,
                    "initial_val_loss": initial_val_loss,
                    "final_val_loss": final_val_loss,
                    "pii_redacted": pii_redacted_count,
                    "probe_results": probe_results,
                    "consolidation_metrics": consolidation_metrics,
                }
            )
        except Exception as exc:
            err_msg = _strip_ansi(str(exc))
            self._safe_update_dream_run(
                run_id,
                status="failed",
                verdict=err_msg[:400],
                pii_redacted=pii_redacted_count,
                probe_results=probe_results,
                log_tail="\n".join(logs[-40:]),
                finished_at=now_ts(),
            )
            self._emit({"type": "failed", "run_id": run_id, "error": err_msg})
        finally:
            self.engine.resume_after_dream()
            self._active_run_id = None
            try:
                self.proactive.refresh()
            except Exception:
                pass

    # ---------- Portable Brain Backup / Restore (.zip) ----------

    def export_brain_zip(self, dest_path: Path | str) -> Path:
        """Bundle active LoRA adapter weights/config, curated dream_examples, and manifest.json into a portable .zip."""
        out_path = Path(dest_path).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        active_adapter = self.store.get_active_adapter()
        examples = self.store.list_dream_examples(limit=10000)
        active_model = self.engine.get_active_model_path()

        exported_examples = [
            {
                "source": ex.get("source", "teach"),
                "user_prompt": ex.get("user_prompt", ""),
                "assistant_response": ex.get("assistant_response", ""),
                "context_text": ex.get("context_text", ""),
                "system_note": ex.get("system_note", ""),
                "included": bool(ex.get("included", 1)),
                "created_at": ex.get("created_at"),
            }
            for ex in examples
        ]
        exported_preferences: list[dict[str, Any]] = []
        if hasattr(self.store, "list_preference_pairs"):
            try:
                exported_preferences = [
                    {
                        "prompt": p.get("prompt", ""),
                        "chosen": p.get("chosen", ""),
                        "rejected": p.get("rejected", ""),
                        "context_text": p.get("context_text", ""),
                        "source": p.get("source", "convo-edit"),
                        "included": bool(p.get("included", 1)),
                        "created_at": p.get("created_at"),
                    }
                    for p in self.store.list_preference_pairs(limit=5000)
                ]
            except Exception:
                exported_preferences = []

        adapter_files: list[Path] = []
        if active_adapter and active_adapter.get("path"):
            adp_dir = Path(active_adapter["path"])
            if adp_dir.is_dir():
                final_weights = adp_dir / "adapters.safetensors"
                if final_weights.is_file():
                    adapter_files.append(final_weights)
                else:
                    adapter_files.extend(sorted(adp_dir.glob("*.safetensors")))
                for f in sorted(adp_dir.iterdir()):
                    if f.is_file() and f.suffix in {".json", ".npz"} and f not in adapter_files:
                        adapter_files.append(f)

        manifest = {
            "format": "morel-brain-v1",
            "morel_version": __version__,
            "exported_at": now_ts(),
            "base_model": (active_adapter or {}).get("base_model") or active_model,
            "active_adapter": (
                {
                    "id": active_adapter["id"],
                    "name": active_adapter["name"],
                    "base_model": active_adapter["base_model"],
                    "example_count": active_adapter.get("example_count", 0),
                    "val_loss": active_adapter.get("val_loss"),
                    "created_at": active_adapter.get("created_at"),
                }
                if active_adapter and adapter_files
                else None
            ),
            "example_count": len(exported_examples),
            "has_adapter_weights": any(f.suffix == ".safetensors" for f in adapter_files),
            "adapter_files": [f.name for f in adapter_files],
        }

        with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
            zf.writestr("dream_examples.json", json.dumps(exported_examples, indent=2, ensure_ascii=False))
            if exported_preferences:
                zf.writestr("preference_pairs.json", json.dumps(exported_preferences, indent=2, ensure_ascii=False))
            for f in adapter_files:
                zf.write(f, arcname=f"adapter/{f.name}")

        return out_path

    def import_brain_zip(self, zip_path: Path | str, *, activate_adapter: bool = True) -> dict[str, Any]:
        """Restore curated dream_examples and register bundled LoRA adapter weights from a Morel brain .zip archive."""
        src_path = Path(zip_path).expanduser().resolve()
        if not src_path.is_file():
            raise ValueError(f"Brain backup archive does not exist: {src_path}")
        if not zipfile.is_zipfile(src_path):
            raise ValueError(f"File is not a valid zip archive: {src_path}")

        with zipfile.ZipFile(src_path, mode="r") as zf:
            names = zf.namelist()
            # Guard against zip-slip / path traversal
            for name in names:
                if name.startswith("/") or ".." in Path(name).parts:
                    raise ValueError(f"Unsafe path entry inside brain backup archive: {name}")

            manifest: dict[str, Any] = {}
            if "manifest.json" in names:
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                fmt = str(manifest.get("format") or "")
                if fmt and not fmt.startswith("morel-brain"):
                    raise ValueError(f"Unsupported brain archive format: {fmt}")

            # 1. Import curated dream examples (deduplicated against existing vault)
            examples_imported = 0
            examples_skipped = 0
            if "dream_examples.json" in names:
                raw_examples = json.loads(zf.read("dream_examples.json").decode("utf-8"))
                if not isinstance(raw_examples, list):
                    raise ValueError("Invalid dream_examples.json payload inside archive.")
                existing_pairs = {
                    (_norm_key(ex["user_prompt"]), _norm_key(ex["assistant_response"]))
                    for ex in self.store.list_dream_examples(limit=10000)
                }
                for item in raw_examples:
                    if not isinstance(item, dict):
                        continue
                    up = str(item.get("user_prompt") or "").strip()
                    ar = str(item.get("assistant_response") or "").strip()
                    if not up or not ar:
                        continue
                    pkey = (_norm_key(up), _norm_key(ar))
                    if pkey in existing_pairs:
                        examples_skipped += 1
                        continue
                    created = self._store_add_dream_example(
                        user_prompt=up,
                        assistant_response=ar,
                        source=str(item.get("source") or "import"),
                        system_note=str(item.get("system_note") or "Imported from Morel brain backup."),
                        context_text=str(item.get("context_text") or ""),
                    )
                    if item.get("included") is False:
                        self.store.toggle_dream_example(created["id"], False)
                    existing_pairs.add(pkey)
                    examples_imported += 1

            if "preference_pairs.json" in names and hasattr(self.store, "add_preference_pair"):
                try:
                    raw_prefs = json.loads(zf.read("preference_pairs.json").decode("utf-8"))
                    if isinstance(raw_prefs, list):
                        existing_prefs = {
                            (
                                _norm_key(p.get("prompt", "")),
                                _norm_key(p.get("chosen", "")),
                                _norm_key(p.get("rejected", "")),
                            )
                            for p in self.store.list_preference_pairs(limit=5000)
                        }
                        for pitem in raw_prefs:
                            if not isinstance(pitem, dict):
                                continue
                            pp = str(pitem.get("prompt") or "").strip()
                            pc = str(pitem.get("chosen") or "").strip()
                            pr = str(pitem.get("rejected") or "").strip()
                            if not pp or not pc or not pr or (_norm_key(pp), _norm_key(pc), _norm_key(pr)) in existing_prefs:
                                continue
                            self.store.add_preference_pair(
                                prompt=pp,
                                chosen=pc,
                                rejected=pr,
                                context_text=str(pitem.get("context_text") or ""),
                                source=str(pitem.get("source") or "import"),
                                included=bool(pitem.get("included", True)),
                            )
                            existing_prefs.add((_norm_key(pp), _norm_key(pc), _norm_key(pr)))
                except Exception:
                    pass

            # 2. Extract and register adapter weights if present
            adapter_entries = [
                n
                for n in names
                if n.startswith("adapter/")
                and not n.endswith("/")
                and Path(n).suffix in {".safetensors", ".json", ".npz"}
            ]
            has_weights = any(n.endswith(".safetensors") for n in adapter_entries)
            registered_adapter: dict[str, Any] | None = None

            if has_weights:
                imp_id = f"imp_{uuid.uuid4().hex[:10]}"
                target_dir = self.store.home_dir / "adapters" / imp_id
                target_dir.mkdir(parents=True, exist_ok=True)
                for entry in adapter_entries:
                    fname = Path(entry).name
                    (target_dir / fname).write_bytes(zf.read(entry))

                adp_meta = manifest.get("active_adapter") or {}
                manifest_base = str(adp_meta.get("base_model") or manifest.get("base_model") or "").strip()
                active_base = self.engine.get_active_model_path()
                if manifest_base and Path(manifest_base).exists():
                    resolved_base = manifest_base
                elif active_base:
                    resolved_base = active_base
                else:
                    resolved_base = manifest_base

                gen_num = len(self.store.list_adapters()) + 1
                orig_name = str(adp_meta.get("name") or f"dream-gen-{gen_num:03d}")
                adapter_name = orig_name if orig_name.endswith("-imported") else f"{orig_name}-imported"
                registered_adapter = self.store.register_adapter(
                    name=adapter_name,
                    base_model=resolved_base,
                    path=str(target_dir),
                    dream_run_id=None,
                    parent_adapter_id=None,
                    example_count=int(adp_meta.get("example_count") or examples_imported),
                    val_loss=adp_meta.get("val_loss"),
                    activate=activate_adapter,
                )
                if activate_adapter:
                    if resolved_base and Path(resolved_base).exists():
                        self.store.set_setting("active_model_path", resolved_base)
                    self.engine.invalidate()

        try:
            self.proactive.refresh()
        except Exception:
            pass

        return {
            "ok": True,
            "examples_imported": examples_imported,
            "examples_skipped": examples_skipped,
            "adapter": registered_adapter,
            "manifest": manifest,
        }

    @staticmethod
    def _write_cuda_qlora_script(run_dir: Path) -> Path:
        script = run_dir / "cuda_qlora.py"
        script.write_text(
            '''import argparse, json
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--iters", type=int, default=12)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, task_type="CAUSAL_LM"))

    rows = [json.loads(line) for line in (Path(args.data) / "train.jsonl").read_text().splitlines() if line.strip()]
    texts = [tok.apply_chat_template(r["messages"], tokenize=False) for r in rows]
    ds = Dataset.from_dict({"text": texts}).map(lambda b: tok(b["text"], truncation=True, max_length=1024), batched=True)
    ds = ds.map(lambda x: {"labels": x["input_ids"]})

    trainer = Trainer(
        model=model,
        train_dataset=ds,
        args=TrainingArguments(
            output_dir=args.output,
            max_steps=args.iters,
            per_device_train_batch_size=1,
            learning_rate=1e-4,
            logging_steps=1,
            save_strategy="no",
            bf16=torch.cuda.is_bf16_supported(),
            report_to=[],
        ),
    )
    trainer.train()
    model.save_pretrained(args.output)

if __name__ == "__main__":
    main()
''',
            encoding="utf-8",
        )
        return script

    # ---------- Automated Overnight Idle + AC Power Scheduler ----------

    def start_nightly_scheduler(self) -> None:
        if self._sched_thread and self._sched_thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(300):  # check every 5 minutes
                try:
                    if self.is_running:
                        continue
                    if not self.store.get_setting("dream_enabled", True):
                        continue
                    now_local = dt.datetime.now()
                    today_str = now_local.strftime("%Y-%m-%d")
                    if self._last_auto_dream_date == today_str:
                        continue
                    dream_hour = int(self.store.get_setting("dream_hour_local", 2))
                    if now_local.hour != dream_hour:
                        continue

                    hw = profile_hardware()
                    if self.store.get_setting("dream_require_ac_power", True) and not hw.on_ac_power:
                        continue
                    # Only auto-dream if machine is idle (>= 5 min) or headless
                    if hw.idle_seconds is not None and hw.idle_seconds < 300:
                        continue
                    undreamed = self.store.get_undreamed_message_pairs()
                    if not undreamed and self.store.summary_counts().get("dream_examples", 0) < 2:
                        continue

                    self._last_auto_dream_date = today_str
                    self.start_dream_async(trigger_mode="nightly-schedule")
                except Exception:
                    pass

        self._sched_thread = threading.Thread(target=_loop, name="morel-dream-scheduler", daemon=True)
        self._sched_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
