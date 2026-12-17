"""Local-first SQLite WAL store for Morel (Convo, World Map, Dream dataset/lineage, Proactive feed, Air-Gap ledger)."""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_HOME = Path(os.environ.get("MOREL_HOME", Path.home() / ".morel"))

_WORD_RE = re.compile(r"[a-zA-Z0-9_]{2,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "are", "was",
        "were", "been", "your", "you", "about", "what", "when", "where", "which",
        "who", "how", "can", "will", "would", "could", "should", "into", "onto",
        "also", "just", "than", "then", "them", "they", "their", "there", "here",
        "not", "but", "all", "any", "some", "more", "most", "other", "such", "only",
    }
)


def now_ts() -> float:
    return round(time.time(), 3)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS]


def token_cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class MorelStore:
    """Thread-safe local SQLite store with FTS5 full-text search and zero external dependencies."""

    def __init__(self, home_dir: Path | None = None) -> None:
        self.home_dir = Path(home_dir or DEFAULT_HOME).expanduser().resolve()
        self.home_dir.mkdir(parents=True, exist_ok=True)
        (self.home_dir / "adapters").mkdir(parents=True, exist_ok=True)
        (self.home_dir / "cartridges").mkdir(parents=True, exist_ok=True)
        (self.home_dir / "dreams").mkdir(parents=True, exist_ok=True)
        (self.home_dir / "apps").mkdir(parents=True, exist_ok=True)
        (self.home_dir / "models").mkdir(parents=True, exist_ok=True)

        self.db_path = self.home_dir / "morel.db"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()
        self._ensure_default_settings()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS threads (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_calls_json TEXT DEFAULT '[]',
                    citations_json TEXT DEFAULT '[]',
                    metrics_json TEXT DEFAULT '{}',
                    context_evidence TEXT DEFAULT '',
                    agent_steps_json TEXT DEFAULT '[]',
                    dream_ingested INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (thread_id) REFERENCES threads(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id, created_at);

                CREATE TABLE IF NOT EXISTS sources (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    name TEXT NOT NULL,
                    path TEXT NOT NULL UNIQUE,
                    enabled INTEGER DEFAULT 1,
                    doc_count INTEGER DEFAULT 0,
                    last_scanned_at REAL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    path TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    ext TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    summary TEXT DEFAULT '',
                    mtime REAL NOT NULL,
                    indexed_at REAL NOT NULL,
                    FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    heading TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    title,
                    heading,
                    content
                );

                CREATE TABLE IF NOT EXISTS entities (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    summary TEXT DEFAULT '',
                    source_ref TEXT DEFAULT '',
                    weight REAL DEFAULT 1.0,
                    first_seen REAL NOT NULL,
                    last_seen REAL NOT NULL,
                    UNIQUE(name, kind)
                );

                CREATE TABLE IF NOT EXISTS edges (
                    id TEXT PRIMARY KEY,
                    src_id TEXT NOT NULL,
                    dst_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    weight REAL DEFAULT 1.0,
                    created_at REAL NOT NULL,
                    UNIQUE(src_id, dst_id, relation),
                    FOREIGN KEY (src_id) REFERENCES entities(id) ON DELETE CASCADE,
                    FOREIGN KEY (dst_id) REFERENCES entities(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS proactive_cards (
                    id TEXT PRIMARY KEY,
                    dedupe_key TEXT UNIQUE,
                    kind TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    source_ref TEXT DEFAULT '',
                    action_prompt TEXT DEFAULT '',
                    action_label TEXT DEFAULT '',
                    dismissed INTEGER DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dream_examples (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    user_prompt TEXT NOT NULL,
                    assistant_response TEXT NOT NULL,
                    context_text TEXT DEFAULT '',
                    system_note TEXT DEFAULT '',
                    included INTEGER DEFAULT 1,
                    trained_in_run_id TEXT,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS preference_pairs (
                    id TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    chosen TEXT NOT NULL,
                    rejected TEXT NOT NULL,
                    context_text TEXT DEFAULT '',
                    source TEXT DEFAULT 'convo-edit',
                    included INTEGER DEFAULT 1,
                    trained_in_run_id TEXT,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dream_runs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    base_model TEXT NOT NULL,
                    parent_adapter_id TEXT,
                    adapter_id TEXT,
                    adapter_path TEXT,
                    trigger_mode TEXT NOT NULL,
                    example_count INTEGER DEFAULT 0,
                    valid_count INTEGER DEFAULT 0,
                    iters_target INTEGER DEFAULT 0,
                    iters_completed INTEGER DEFAULT 0,
                    initial_val_loss REAL,
                    final_val_loss REAL,
                    final_train_loss REAL,
                    peak_memory_gb REAL,
                    loss_history_json TEXT DEFAULT '[]',
                    probe_results_json TEXT DEFAULT '[]',
                    consolidation_metrics_json TEXT DEFAULT '{}',
                    pii_redacted INTEGER DEFAULT 0,
                    log_tail TEXT DEFAULT '',
                    verdict TEXT DEFAULT '',
                    started_at REAL NOT NULL,
                    finished_at REAL
                );

                CREATE TABLE IF NOT EXISTS adapters (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    base_model TEXT NOT NULL,
                    dream_run_id TEXT,
                    path TEXT NOT NULL,
                    parent_adapter_id TEXT,
                    example_count INTEGER DEFAULT 0,
                    val_loss REAL,
                    active INTEGER DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_configs (
                    app_id TEXT PRIMARY KEY,
                    enabled INTEGER DEFAULT 1,
                    config_json TEXT DEFAULT '{}',
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS mcp_servers (
                    name TEXT PRIMARY KEY,
                    command TEXT NOT NULL,
                    args_json TEXT DEFAULT '[]',
                    env_json TEXT DEFAULT '{}',
                    requires_network INTEGER DEFAULT 1,
                    enabled INTEGER DEFAULT 1,
                    status TEXT DEFAULT 'configured',
                    tool_count INTEGER DEFAULT 0,
                    tools_json TEXT DEFAULT '[]',
                    last_error TEXT DEFAULT '',
                    last_probed_at REAL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS network_audit (
                    id TEXT PRIMARY KEY,
                    target TEXT NOT NULL,
                    app_id TEXT NOT NULL,
                    allowed INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cluster_peers (
                    node_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    base_url TEXT NOT NULL UNIQUE,
                    token TEXT DEFAULT '',
                    enabled INTEGER DEFAULT 1,
                    last_status_json TEXT DEFAULT '{}',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS credit_ledger (
                    id TEXT PRIMARY KEY,
                    peer_id TEXT NOT NULL,
                    peer_name TEXT DEFAULT '',
                    direction TEXT NOT NULL,
                    layer_tokens INTEGER NOT NULL,
                    compute_credits REAL NOT NULL,
                    spot_check_passed INTEGER,
                    cos_sim REAL,
                    reason TEXT DEFAULT '',
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_credit_ledger_created ON credit_ledger(created_at);

                CREATE TABLE IF NOT EXISTS cartridges (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    version TEXT NOT NULL,
                    base_model TEXT NOT NULL,
                    author TEXT DEFAULT '',
                    sha256 TEXT NOT NULL,
                    signature TEXT NOT NULL,
                    verified INTEGER DEFAULT 1,
                    path TEXT NOT NULL,
                    manifest_json TEXT DEFAULT '{}',
                    stacked_adapter_id TEXT,
                    installed_at REAL NOT NULL
                );
                """
            )
            self._conn.commit()
            self._migrate_schema()

    def _migrate_schema(self) -> None:
        """Apply safe additive ALTER TABLE migrations for existing ~/.morel/morel.db databases."""
        migrations: dict[str, list[tuple[str, str]]] = {
            "messages": [
                ("context_evidence", "TEXT DEFAULT ''"),
                ("agent_steps_json", "TEXT DEFAULT '[]'"),
            ],
            "dream_examples": [
                ("context_text", "TEXT DEFAULT ''"),
            ],
            "preference_pairs": [
                ("context_text", "TEXT DEFAULT ''"),
                ("trained_in_run_id", "TEXT"),
            ],
            "dream_runs": [
                ("probe_results_json", "TEXT DEFAULT '[]'"),
                ("pii_redacted", "INTEGER DEFAULT 0"),
                ("consolidation_metrics_json", "TEXT DEFAULT '{}'"),
            ],
            "mcp_servers": [
                ("tools_json", "TEXT DEFAULT '[]'"),
                ("last_error", "TEXT DEFAULT ''"),
                ("last_probed_at", "REAL"),
            ],
            "cluster_peers": [
                ("token", "TEXT DEFAULT ''"),
                ("last_status_json", "TEXT DEFAULT '{}'"),
            ],
        }
        with self._lock:
            changed = False
            for table, cols in migrations.items():
                existing_cols = {
                    r["name"]
                    for r in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
                }
                for col_name, col_def in cols:
                    if col_name not in existing_cols:
                        self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")
                        changed = True
            if changed:
                self._conn.commit()

    def _ensure_default_settings(self) -> None:
        defaults: dict[str, Any] = {
            "air_gapped": True,  # Verifiable air-gap ON by default
            "dream_enabled": True,
            "dream_hour_local": 2,
            "dream_require_ac_power": True,
            "dream_iters": 12,
            "dream_learning_rate": 1e-4,
            "active_model_path": "",
            "active_adapter_id": "",
            "openai_compat_url": "http://127.0.0.1:11434/v1",
            "openai_compat_model": "",
            "remote_access_enabled": False,
            "pairing_token": secrets.token_urlsafe(18),
            "cluster_topology": "linear",
            "sandwich_head_layers": 2,
            "sandwich_tail_layers": 2,
            "spot_check_rate": 0.02,
            "exchange_x402_enabled": False,
            "exchange_x402_rate_usdc_per_1m_layer_tokens": 0.02,
            "exchange_signing_secret": secrets.token_hex(32),
            "persona_name": "Morel",
            "user_name": os.environ.get("USER", "Owner"),
            "system_prompt": (
                "You are Morel, a private, local-first personal AI computer running directly on the user's own hardware. "
                "Be sharp, direct, accurate, and grounded in the user's real local files, memories, and tool results. "
                "Never invent facts, files, or metrics you have not observed."
            ),
        }
        for k, v in defaults.items():
            if self.get_setting(k) is None:
                self.set_setting(k, v)

    # ---------- Settings ----------

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            if row is None:
                return default
            try:
                return json.loads(row["value"])
            except Exception:
                return row["value"]

    def set_setting(self, key: str, value: Any) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO settings(key, value, updated_at) VALUES(?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (key, json.dumps(value), now_ts()),
            )
            self._conn.commit()

    def get_all_settings(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM settings").fetchall()
            out: dict[str, Any] = {}
            for r in rows:
                try:
                    out[r["key"]] = json.loads(r["value"])
                except Exception:
                    out[r["key"]] = r["value"]
            return out

    # ---------- Conversations & Messages ----------

    def ensure_default_thread(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM threads ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
            if row:
                return dict(row)
            return self.create_thread("Continuous Stream")

    def create_thread(self, title: str = "New Thread") -> dict[str, Any]:
        tid = new_id("thr")
        ts = now_ts()
        with self._lock:
            self._conn.execute(
                "INSERT INTO threads(id, title, created_at, updated_at) VALUES(?, ?, ?, ?)",
                (tid, title, ts, ts),
            )
            self._conn.commit()
        return {"id": tid, "title": title, "created_at": ts, "updated_at": ts}

    def list_threads(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT t.*, (SELECT COUNT(*) FROM messages m WHERE m.thread_id = t.id) AS message_count "
                "FROM threads t ORDER BY t.updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _hydrate_message(row: sqlite3.Row, keep_raw_json: bool = False) -> dict[str, Any]:
        d = dict(row)
        raw_tc = d.get("tool_calls_json") if keep_raw_json else d.pop("tool_calls_json", None)
        raw_cit = d.get("citations_json") if keep_raw_json else d.pop("citations_json", None)
        raw_met = d.get("metrics_json") if keep_raw_json else d.pop("metrics_json", None)
        raw_steps = d.get("agent_steps_json") if keep_raw_json else d.pop("agent_steps_json", None)
        d["tool_calls"] = json.loads(raw_tc or "[]")
        d["citations"] = json.loads(raw_cit or "[]")
        d["metrics"] = json.loads(raw_met or "{}")
        d["agent_steps"] = json.loads(raw_steps or "[]")
        d["context_evidence"] = str(d.get("context_evidence") or "")
        return d

    def add_message(
        self,
        thread_id: str,
        role: str,
        content: str,
        tool_calls: list[dict[str, Any]] | None = None,
        citations: list[dict[str, Any]] | None = None,
        metrics: dict[str, Any] | None = None,
        context_evidence: str = "",
        agent_steps: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        mid = new_id("msg")
        ts = now_ts()
        clean_evidence = (context_evidence or "").strip()
        metrics_payload = dict(metrics or {})
        if clean_evidence and "context_evidence" not in metrics_payload:
            metrics_payload["context_evidence"] = clean_evidence
        with self._lock:
            self._conn.execute(
                "INSERT INTO messages(id, thread_id, role, content, tool_calls_json, citations_json, metrics_json, context_evidence, agent_steps_json, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    mid,
                    thread_id,
                    role,
                    content,
                    json.dumps(tool_calls or []),
                    json.dumps(citations or []),
                    json.dumps(metrics_payload),
                    clean_evidence,
                    json.dumps(agent_steps or []),
                    ts,
                ),
            )
            self._conn.execute("UPDATE threads SET updated_at = ? WHERE id = ?", (ts, thread_id))
            self._conn.commit()
        return {
            "id": mid,
            "thread_id": thread_id,
            "role": role,
            "content": content,
            "tool_calls": tool_calls or [],
            "citations": citations or [],
            "metrics": metrics_payload,
            "context_evidence": clean_evidence,
            "agent_steps": agent_steps or [],
            "created_at": ts,
        }

    def get_messages(self, thread_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE thread_id = ? ORDER BY created_at ASC LIMIT ?",
                (thread_id, limit),
            ).fetchall()
            return [self._hydrate_message(r) for r in rows]

    def get_recent_messages_all_threads(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._hydrate_message(r) for r in reversed(rows)]

    def get_undreamed_message_pairs(self) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Return (user_msg, assistant_msg) pairs not yet synthesized into Dream examples."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE dream_ingested = 0 ORDER BY thread_id, created_at ASC"
            ).fetchall()
            pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
            pending_user: dict[str, Any] | None = None
            for r in rows:
                d = self._hydrate_message(r, keep_raw_json=True)
                if d["role"] == "user":
                    pending_user = d
                elif d["role"] == "assistant" and pending_user and pending_user["thread_id"] == d["thread_id"]:
                    if len(pending_user["content"].strip()) >= 8 and len(d["content"].strip()) >= 16:
                        pairs.append((pending_user, d))
                    pending_user = None
            return pairs

    def mark_messages_dream_ingested(self, message_ids: list[str]) -> None:
        if not message_ids:
            return
        with self._lock:
            self._conn.executemany(
                "UPDATE messages SET dream_ingested = 1 WHERE id = ?",
                [(mid,) for mid in message_ids],
            )
            self._conn.commit()

    # ---------- Sources, Documents, Chunks & Hybrid Search ----------

    def add_source(self, path: str, kind: str = "folder", name: str | None = None) -> dict[str, Any]:
        resolved = str(Path(path).expanduser().resolve())
        sname = name or Path(resolved).name or resolved
        with self._lock:
            existing = self._conn.execute("SELECT * FROM sources WHERE path = ?", (resolved,)).fetchone()
            if existing:
                return dict(existing)
            sid = new_id("src")
            ts = now_ts()
            self._conn.execute(
                "INSERT INTO sources(id, kind, name, path, enabled, doc_count, created_at) VALUES(?, ?, ?, ?, 1, 0, ?)",
                (sid, kind, sname, resolved, ts),
            )
            self._conn.commit()
            return dict(self._conn.execute("SELECT * FROM sources WHERE id = ?", (sid,)).fetchone())

    def list_sources(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM sources ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def delete_source(self, source_id: str) -> bool:
        with self._lock:
            doc_ids = [
                r["id"]
                for r in self._conn.execute(
                    "SELECT id FROM documents WHERE source_id = ?", (source_id,)
                ).fetchall()
            ]
            for did in doc_ids:
                chunk_ids = [
                    r["id"]
                    for r in self._conn.execute(
                        "SELECT id FROM chunks WHERE document_id = ?", (did,)
                    ).fetchall()
                ]
                for cid in chunk_ids:
                    self._conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
            cur = self._conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def upsert_document(
        self,
        source_id: str,
        path: str,
        title: str,
        ext: str,
        sha256: str,
        size_bytes: int,
        summary: str,
        mtime: float,
        chunks: list[tuple[str, str]],  # (heading, content)
    ) -> tuple[str, bool]:
        """Upsert document & chunks; returns (doc_id, changed)."""
        with self._lock:
            existing = self._conn.execute("SELECT id, sha256 FROM documents WHERE path = ?", (path,)).fetchone()
            ts = now_ts()
            if existing and existing["sha256"] == sha256:
                return existing["id"], False
            if existing:
                doc_id = existing["id"]
                old_chunks = [
                    r["id"]
                    for r in self._conn.execute("SELECT id FROM chunks WHERE document_id = ?", (doc_id,)).fetchall()
                ]
                for cid in old_chunks:
                    self._conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
                self._conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
                self._conn.execute(
                    "UPDATE documents SET title=?, ext=?, sha256=?, size_bytes=?, summary=?, mtime=?, indexed_at=? WHERE id=?",
                    (title, ext, sha256, size_bytes, summary, mtime, ts, doc_id),
                )
            else:
                doc_id = new_id("doc")
                self._conn.execute(
                    "INSERT INTO documents(id, source_id, path, title, ext, sha256, size_bytes, summary, mtime, indexed_at) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (doc_id, source_id, path, title, ext, sha256, size_bytes, summary, mtime, ts),
                )

            for idx, (heading, content) in enumerate(chunks):
                cid = new_id("chk")
                self._conn.execute(
                    "INSERT INTO chunks(id, document_id, source_id, chunk_index, content, heading, created_at) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?)",
                    (cid, doc_id, source_id, idx, content, heading, ts),
                )
                self._conn.execute(
                    "INSERT INTO chunks_fts(chunk_id, title, heading, content) VALUES(?, ?, ?, ?)",
                    (cid, title, heading, content),
                )
            self._conn.commit()
            return doc_id, True

    def update_source_stats(self, source_id: str) -> None:
        with self._lock:
            cnt = self._conn.execute(
                "SELECT COUNT(*) AS c FROM documents WHERE source_id = ?", (source_id,)
            ).fetchone()["c"]
            self._conn.execute(
                "UPDATE sources SET doc_count = ?, last_scanned_at = ? WHERE id = ?",
                (cnt, now_ts(), source_id),
            )
            self._conn.commit()

    @staticmethod
    def _recency_bonus(ts: float | None, now: float) -> float:
        if not ts or ts <= 0:
            return 0.0
        age_days = max(0.0, (now - float(ts)) / 86400.0)
        return 0.16 * math.exp(-age_days / 14.0)

    def search_world(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        """Hybrid FTS5 BM25 + token-cosine + 1-hop World Map graph neighbor boost + recency bonus."""
        clean_q = (query or "").strip()
        q_tokens = tokenize(clean_q)
        if not q_tokens:
            return []
        q_counter = Counter(q_tokens)
        q_set = set(q_tokens)
        query_lower = clean_q.lower()
        now = now_ts()

        results_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        matched_doc_paths: dict[str, float] = {}
        seed_entities: dict[str, float] = {}

        def _record(item: dict[str, Any]) -> None:
            key = (item["kind"], item["id"])
            prev = results_by_key.get(key)
            if prev is None or item["score"] > prev["score"]:
                results_by_key[key] = item

        with self._lock:
            # 1. FTS5 BM25 + token-cosine + recency over document chunks
            fts_terms = [f'"{t}"*' if len(t) >= 4 else f'"{t}"' for t in dict.fromkeys(q_tokens[:12])]
            fts_query = " OR ".join(fts_terms)
            try:
                rows = self._conn.execute(
                    """
                    SELECT c.id, c.content, c.heading, d.id AS document_id, d.title, d.path, d.ext, d.mtime, d.indexed_at,
                           bm25(chunks_fts) AS rank
                    FROM chunks_fts
                    JOIN chunks c ON c.id = chunks_fts.chunk_id
                    JOIN documents d ON d.id = c.document_id
                    WHERE chunks_fts MATCH ?
                    ORDER BY rank LIMIT ?
                    """,
                    (fts_query, max(limit * 4, 24)),
                ).fetchall()
                for r in rows:
                    doc_text = f"{r['title']} {r['heading']} {r['content']}"
                    doc_tokens = tokenize(doc_text)
                    sim = token_cosine(q_counter, Counter(doc_tokens))
                    overlap = len(q_set & set(doc_tokens)) / max(1, len(q_set))
                    # SQLite FTS5 bm25() is negative; more negative = stronger match
                    raw_bm25 = max(0.0, -float(r["rank"]))
                    bm25_norm = raw_bm25 / (raw_bm25 + 2.0)
                    phrase_bonus = 0.14 if (len(query_lower) >= 4 and query_lower in f"{r['title']} {r['heading']}".lower()) else 0.0
                    recency = self._recency_bonus(r["mtime"] or r["indexed_at"], now)
                    score = round(0.50 * bm25_norm + 0.55 * sim + 0.25 * overlap + phrase_bonus + recency, 4)
                    _record(
                        {
                            "kind": "document",
                            "id": r["id"],
                            "title": r["title"],
                            "heading": r["heading"],
                            "path": r["path"],
                            "snippet": r["content"][:420],
                            "score": score,
                        }
                    )
                    prev_p = matched_doc_paths.get(r["path"], 0.0)
                    if score > prev_p:
                        matched_doc_paths[r["path"]] = score
            except sqlite3.OperationalError:
                pass

            # 2. Long-horizon conversation recall across up to 1,000 messages
            msg_rows = self._conn.execute(
                "SELECT id, thread_id, role, content, created_at FROM messages ORDER BY created_at DESC LIMIT 1000"
            ).fetchall()
            for r in msg_rows:
                msg_tokens = tokenize(r["content"])
                if not msg_tokens:
                    continue
                msg_set = set(msg_tokens)
                if not (q_set & msg_set):
                    continue
                sim = token_cosine(q_counter, Counter(msg_tokens))
                overlap = len(q_set & msg_set) / max(1, len(q_set))
                base = 0.80 * sim + 0.35 * overlap
                if base >= 0.16:
                    recency = self._recency_bonus(r["created_at"], now)
                    _record(
                        {
                            "kind": "conversation",
                            "id": r["id"],
                            "title": f"Past {r['role']} note",
                            "heading": "",
                            "path": f"thread://{r['thread_id']}",
                            "snippet": r["content"][:360],
                            "score": round(base + recency, 4),
                        }
                    )

            # 3. World Map entities
            ent_rows = self._conn.execute(
                "SELECT * FROM entities ORDER BY weight DESC, last_seen DESC LIMIT 600"
            ).fetchall()
            entities_by_id: dict[str, dict[str, Any]] = {}
            for r in ent_rows:
                ent = dict(r)
                entities_by_id[ent["id"]] = ent
                ent_tokens = tokenize(f"{ent['name']} {ent['kind']} {ent['summary']}")
                sim = token_cosine(q_counter, Counter(ent_tokens))
                overlap = (len(q_set & set(ent_tokens)) / max(1, len(q_set))) if ent_tokens else 0.0
                name_l = ent["name"].lower()
                name_bonus = 0.32 if (len(name_l) >= 3 and name_l in query_lower) else 0.0
                weight_bonus = min(0.10, 0.03 * math.log1p(max(0.0, float(ent.get("weight") or 1.0))))
                recency = self._recency_bonus(ent.get("last_seen"), now)
                base_match = 0.90 * sim + 0.30 * overlap + name_bonus
                if base_match >= 0.18:
                    score = round(base_match + weight_bonus + recency, 4)
                    _record(
                        {
                            "kind": f"entity:{ent['kind']}",
                            "id": ent["id"],
                            "title": ent["name"],
                            "heading": ent["kind"],
                            "path": ent["source_ref"],
                            "snippet": ent["summary"] or f"{ent['kind']} node in your World Map",
                            "score": score,
                        }
                    )
                    seed_entities[ent["id"]] = max(seed_entities.get(ent["id"], 0.0), score)
                elif ent.get("source_ref") and ent["source_ref"] in matched_doc_paths:
                    # Link matched document back to its graph node so 1-hop neighbors get boosted
                    seed_entities[ent["id"]] = max(
                        seed_entities.get(ent["id"], 0.0), matched_doc_paths[ent["source_ref"]] * 0.85
                    )

            # 4. 1-hop World Map graph neighbor boost & contextual expansion
            if seed_entities:
                seed_ids = list(seed_entities.keys())[:24]
                placeholders = ",".join("?" for _ in seed_ids)
                edge_rows = self._conn.execute(
                    f"""
                    SELECT src_id, dst_id, relation, weight
                    FROM edges
                    WHERE src_id IN ({placeholders}) OR dst_id IN ({placeholders})
                    ORDER BY weight DESC LIMIT 160
                    """,
                    seed_ids + seed_ids,
                ).fetchall()

                neighbor_boosts: dict[str, tuple[float, str]] = {}
                for e in edge_rows:
                    src_id, dst_id = e["src_id"], e["dst_id"]
                    ew = max(1.0, float(e["weight"] or 1.0))
                    edge_factor = min(0.32, 0.14 + 0.05 * math.log1p(ew))
                    if src_id in seed_entities and dst_id != src_id:
                        b = seed_entities[src_id] * edge_factor
                        prev_b = neighbor_boosts.get(dst_id, (0.0, ""))[0]
                        if b > prev_b:
                            neighbor_boosts[dst_id] = (b, e["relation"])
                    if dst_id in seed_entities and src_id != dst_id:
                        b = seed_entities[dst_id] * edge_factor
                        prev_b = neighbor_boosts.get(src_id, (0.0, ""))[0]
                        if b > prev_b:
                            neighbor_boosts[src_id] = (b, e["relation"])

                missing_nbrs = [nid for nid in neighbor_boosts if nid not in entities_by_id]
                if missing_nbrs:
                    mph = ",".join("?" for _ in missing_nbrs)
                    for r in self._conn.execute(
                        f"SELECT * FROM entities WHERE id IN ({mph})", missing_nbrs
                    ).fetchall():
                        entities_by_id[r["id"]] = dict(r)

                # Boost existing document hits whose path matches a boosted entity or neighbor
                boosted_paths: dict[str, float] = {}
                for eid, s_score in seed_entities.items():
                    ent = entities_by_id.get(eid)
                    if ent and ent.get("source_ref"):
                        boosted_paths[ent["source_ref"]] = max(
                            boosted_paths.get(ent["source_ref"], 0.0), min(0.22, s_score * 0.18)
                        )
                for nid, (boost, rel) in neighbor_boosts.items():
                    nbr = entities_by_id.get(nid)
                    if not nbr:
                        continue
                    nbr_key = (f"entity:{nbr['kind']}", nid)
                    if nbr_key in results_by_key:
                        results_by_key[nbr_key]["score"] = round(
                            results_by_key[nbr_key]["score"] + min(0.30, boost), 4
                        )
                    elif boost >= 0.08:
                        recency = self._recency_bonus(nbr.get("last_seen"), now) * 0.5
                        snippet = nbr.get("summary") or f"Connected via {rel} in your World Map"
                        if nbr["kind"] == "file" and nbr.get("source_ref"):
                            chk = self._conn.execute(
                                """
                                SELECT c.content FROM chunks c
                                JOIN documents d ON d.id = c.document_id
                                WHERE d.path = ? ORDER BY c.chunk_index ASC LIMIT 1
                                """,
                                (nbr["source_ref"],),
                            ).fetchone()
                            if chk and chk["content"]:
                                snippet = chk["content"][:360]
                        _record(
                            {
                                "kind": f"entity:{nbr['kind']}",
                                "id": nid,
                                "title": nbr["name"],
                                "heading": f"{nbr['kind']} · {rel}",
                                "path": nbr.get("source_ref", ""),
                                "snippet": snippet,
                                "score": round(min(0.62, boost + recency), 4),
                            }
                        )
                    if nbr.get("source_ref"):
                        boosted_paths[nbr["source_ref"]] = max(
                            boosted_paths.get(nbr["source_ref"], 0.0), min(0.25, boost)
                        )

                for item in results_by_key.values():
                    if item["kind"] == "document" and item["path"] in boosted_paths:
                        item["score"] = round(item["score"] + boosted_paths[item["path"]], 4)

        results = sorted(results_by_key.values(), key=lambda x: x["score"], reverse=True)
        return results[:limit]

    def list_recent_documents(self, since_ts: float, limit: int = 12) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT d.id, d.source_id, d.path, d.title, d.ext, d.size_bytes, d.summary, d.mtime, d.indexed_at,
                       s.name AS source_name
                FROM documents d
                JOIN sources s ON s.id = d.source_id
                WHERE s.enabled = 1 AND d.mtime >= ?
                ORDER BY d.mtime DESC LIMIT ?
                """,
                (since_ts, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_indexed_documents_with_text(self, limit: int = 120) -> list[dict[str, Any]]:
        """Return indexed documents from enabled sources with their stored chunk text for grounded scanning."""
        with self._lock:
            docs = self._conn.execute(
                """
                SELECT d.id, d.source_id, d.path, d.title, d.ext, d.summary, d.mtime, s.name AS source_name
                FROM documents d
                JOIN sources s ON s.id = d.source_id
                WHERE s.enabled = 1
                ORDER BY d.mtime DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for d in docs:
                chunks = self._conn.execute(
                    "SELECT heading, content FROM chunks WHERE document_id = ? ORDER BY chunk_index ASC",
                    (d["id"],),
                ).fetchall()
                text_parts = []
                for c in chunks:
                    if c["heading"]:
                        text_parts.append(f"# {c['heading']}")
                    text_parts.append(c["content"])
                item = dict(d)
                item["text"] = "\n\n".join(text_parts)
                out.append(item)
            return out

    # ---------- World Map Graph (Entities & Edges) ----------

    def upsert_entity(
        self,
        name: str,
        kind: str,
        summary: str = "",
        source_ref: str = "",
        weight_delta: float = 1.0,
    ) -> str:
        clean_name = name.strip()[:120]
        if not clean_name:
            return ""
        ts = now_ts()
        with self._lock:
            row = self._conn.execute(
                "SELECT id, summary, weight FROM entities WHERE name = ? AND kind = ?",
                (clean_name, kind),
            ).fetchone()
            if row:
                new_summary = summary if len(summary) > len(row["summary"] or "") else row["summary"]
                self._conn.execute(
                    "UPDATE entities SET summary=?, source_ref=COALESCE(NULLIF(?, ''), source_ref), "
                    "weight=weight+?, last_seen=? WHERE id=?",
                    (new_summary, source_ref, weight_delta, ts, row["id"]),
                )
                self._conn.commit()
                return row["id"]
            eid = new_id("ent")
            self._conn.execute(
                "INSERT INTO entities(id, name, kind, summary, source_ref, weight, first_seen, last_seen) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                (eid, clean_name, kind, summary[:300], source_ref, max(1.0, weight_delta), ts, ts),
            )
            self._conn.commit()
            return eid

    def upsert_edge(self, src_id: str, dst_id: str, relation: str, weight_delta: float = 1.0) -> None:
        if not src_id or not dst_id or src_id == dst_id:
            return
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM edges WHERE src_id=? AND dst_id=? AND relation=?",
                (src_id, dst_id, relation),
            ).fetchone()
            if row:
                self._conn.execute("UPDATE edges SET weight = weight + ? WHERE id = ?", (weight_delta, row["id"]))
            else:
                self._conn.execute(
                    "INSERT INTO edges(id, src_id, dst_id, relation, weight, created_at) VALUES(?, ?, ?, ?, ?, ?)",
                    (new_id("edg"), src_id, dst_id, relation, max(1.0, weight_delta), now_ts()),
                )
            self._conn.commit()

    def get_world_graph(self, limit_nodes: int = 120) -> dict[str, Any]:
        with self._lock:
            nodes = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM entities ORDER BY weight DESC, last_seen DESC LIMIT ?",
                    (limit_nodes,),
                ).fetchall()
            ]
            node_ids = {n["id"] for n in nodes}
            edges = []
            if node_ids:
                all_edges = self._conn.execute("SELECT * FROM edges ORDER BY weight DESC LIMIT 300").fetchall()
                for e in all_edges:
                    if e["src_id"] in node_ids and e["dst_id"] in node_ids:
                        edges.append(dict(e))
            doc_count = self._conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()["c"]
            chunk_count = self._conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()["c"]
            return {
                "nodes": nodes,
                "edges": edges,
                "stats": {
                    "documents": doc_count,
                    "chunks": chunk_count,
                    "entities": len(nodes),
                    "edges": len(edges),
                },
            }

    def get_node_neighborhood(self, entity_id: str) -> dict[str, Any]:
        """Return an entity, its connected edges + neighbor nodes, and a safe file preview if indexed."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM entities WHERE id = ?", (entity_id,)).fetchone()
            if not row:
                return {
                    "found": False,
                    "entity": None,
                    "edges": [],
                    "neighbors": [],
                    "file_preview": None,
                }
            entity = dict(row)
            edge_rows = self._conn.execute(
                "SELECT * FROM edges WHERE src_id = ? OR dst_id = ? ORDER BY weight DESC LIMIT 60",
                (entity_id, entity_id),
            ).fetchall()
            edges = [dict(e) for e in edge_rows]

            neighbor_meta: dict[str, dict[str, Any]] = {}
            for e in edges:
                if e["src_id"] == entity_id:
                    nid = e["dst_id"]
                    direction = "outbound"
                else:
                    nid = e["src_id"]
                    direction = "inbound"
                if nid not in neighbor_meta:
                    neighbor_meta[nid] = {
                        "relation": e["relation"],
                        "direction": direction,
                        "edge_weight": e["weight"],
                    }

            neighbors: list[dict[str, Any]] = []
            if neighbor_meta:
                nids = list(neighbor_meta.keys())
                placeholders = ",".join("?" for _ in nids)
                nrows = self._conn.execute(
                    f"SELECT * FROM entities WHERE id IN ({placeholders}) ORDER BY weight DESC",
                    nids,
                ).fetchall()
                for nr in nrows:
                    nd = dict(nr)
                    nd.update(neighbor_meta.get(nd["id"], {}))
                    neighbors.append(nd)

            file_preview: dict[str, Any] | None = None
            source_ref = (entity.get("source_ref") or "").strip()
            if source_ref and not source_ref.startswith(("thread://", "dream://", "mcp://")):
                doc_row = self._conn.execute(
                    "SELECT id, path, title, ext, size_bytes, mtime, summary FROM documents WHERE path = ?",
                    (source_ref,),
                ).fetchone()
                if doc_row:
                    doc = dict(doc_row)
                    snippet_text = ""
                    p = Path(doc["path"])
                    if p.is_file() and doc["ext"].lower() != ".pdf":
                        try:
                            if p.stat().st_size <= 2_000_000:
                                raw = p.read_bytes()
                                if b"\x00" not in raw[:2048]:
                                    snippet_text = raw.decode("utf-8", errors="ignore")
                        except OSError:
                            snippet_text = ""
                    if not snippet_text:
                        chunk_rows = self._conn.execute(
                            "SELECT heading, content FROM chunks WHERE document_id = ? ORDER BY chunk_index ASC LIMIT 8",
                            (doc["id"],),
                        ).fetchall()
                        parts = []
                        for c in chunk_rows:
                            if c["heading"]:
                                parts.append(f"## {c['heading']}")
                            parts.append(c["content"])
                        snippet_text = "\n\n".join(parts)
                    clean_preview = snippet_text.strip()
                    file_preview = {
                        "path": doc["path"],
                        "title": doc["title"],
                        "ext": doc["ext"],
                        "size_bytes": doc["size_bytes"],
                        "mtime": doc["mtime"],
                        "snippet": clean_preview[:1500],
                        "truncated": len(clean_preview) > 1500,
                    }

            return {
                "found": True,
                "entity": entity,
                "edges": edges,
                "neighbors": neighbors,
                "file_preview": file_preview,
            }

    # ---------- Proactive Home Feed ----------

    def upsert_proactive_card(
        self,
        dedupe_key: str,
        kind: str,
        priority: str,
        title: str,
        body: str,
        source_ref: str = "",
        action_prompt: str = "",
        action_label: str = "Open in Convo",
    ) -> dict[str, Any]:
        ts = now_ts()
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM proactive_cards WHERE dedupe_key = ?", (dedupe_key,)
            ).fetchone()
            if existing:
                if existing["dismissed"]:
                    return dict(existing)
                self._conn.execute(
                    "UPDATE proactive_cards SET title=?, body=?, priority=?, source_ref=?, action_prompt=?, action_label=? WHERE id=?",
                    (title, body, priority, source_ref, action_prompt, action_label, existing["id"]),
                )
                self._conn.commit()
                return dict(self._conn.execute("SELECT * FROM proactive_cards WHERE id = ?", (existing["id"],)).fetchone())
            cid = new_id("crd")
            self._conn.execute(
                "INSERT INTO proactive_cards(id, dedupe_key, kind, priority, title, body, source_ref, action_prompt, action_label, dismissed, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)",
                (cid, dedupe_key, kind, priority, title, body, source_ref, action_prompt, action_label, ts),
            )
            self._conn.commit()
            return dict(self._conn.execute("SELECT * FROM proactive_cards WHERE id = ?", (cid,)).fetchone())

    def list_proactive_cards(self, include_dismissed: bool = False, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            sql = "SELECT * FROM proactive_cards "
            if not include_dismissed:
                sql += "WHERE dismissed = 0 "
            sql += "ORDER BY CASE priority WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, created_at DESC LIMIT ?"
            return [dict(r) for r in self._conn.execute(sql, (limit,)).fetchall()]

    def dismiss_proactive_card(self, card_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE proactive_cards SET dismissed = 1 WHERE id = ?", (card_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ---------- Dream Examples, Preference Pairs (ORPO), Runs & Adapters ----------

    @staticmethod
    def _hydrate_dream_example(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["context_text"] = str(d.get("context_text") or "")
        return d

    def add_dream_example(
        self,
        user_prompt: str,
        assistant_response: str,
        source: str = "teach",
        system_note: str = "",
        context_text: str = "",
    ) -> dict[str, Any]:
        eid = new_id("ex")
        ts = now_ts()
        with self._lock:
            self._conn.execute(
                "INSERT INTO dream_examples(id, source, user_prompt, assistant_response, context_text, system_note, included, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?, 1, ?)",
                (
                    eid,
                    source,
                    user_prompt.strip(),
                    assistant_response.strip(),
                    (context_text or "").strip(),
                    system_note.strip(),
                    ts,
                ),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM dream_examples WHERE id = ?", (eid,)).fetchone()
            return self._hydrate_dream_example(row)

    def list_dream_examples(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM dream_examples ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._hydrate_dream_example(r) for r in rows]

    def delete_dream_example(self, example_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM dream_examples WHERE id = ?", (example_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def toggle_dream_example(self, example_id: str, included: bool) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE dream_examples SET included = ? WHERE id = ?", (1 if included else 0, example_id)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def get_dream_example(self, example_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM dream_examples WHERE id = ?", (example_id,)).fetchone()
            return self._hydrate_dream_example(row) if row else None

    def update_dream_example(
        self,
        example_id: str,
        user_prompt: str,
        assistant_response: str,
        context_text: str | None = None,
    ) -> bool:
        with self._lock:
            if context_text is None:
                cur = self._conn.execute(
                    "UPDATE dream_examples SET user_prompt = ?, assistant_response = ? WHERE id = ?",
                    (user_prompt.strip(), assistant_response.strip(), example_id),
                )
            else:
                cur = self._conn.execute(
                    "UPDATE dream_examples SET user_prompt = ?, assistant_response = ?, context_text = ? WHERE id = ?",
                    (user_prompt.strip(), assistant_response.strip(), context_text.strip(), example_id),
                )
            self._conn.commit()
            return cur.rowcount > 0

    def mark_dream_examples_trained(self, example_ids: list[str], run_id: str) -> None:
        if not example_ids:
            return
        with self._lock:
            self._conn.executemany(
                "UPDATE dream_examples SET trained_in_run_id = ? WHERE id = ?",
                [(run_id, eid) for eid in example_ids],
            )
            self._conn.commit()

    @staticmethod
    def _hydrate_preference_pair(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["context_text"] = str(d.get("context_text") or "")
        d["included"] = int(d.get("included", 1))
        return d

    def add_preference_pair(
        self,
        prompt: str,
        chosen: str,
        rejected: str,
        context_text: str = "",
        source: str = "convo-edit",
        included: bool = True,
    ) -> dict[str, Any]:
        pid = new_id("prf")
        ts = now_ts()
        with self._lock:
            self._conn.execute(
                "INSERT INTO preference_pairs(id, prompt, chosen, rejected, context_text, source, included, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    pid,
                    prompt.strip(),
                    chosen.strip(),
                    rejected.strip(),
                    (context_text or "").strip(),
                    (source or "convo-edit").strip(),
                    1 if included else 0,
                    ts,
                ),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM preference_pairs WHERE id = ?", (pid,)).fetchone()
            return self._hydrate_preference_pair(row)

    def list_preference_pairs(self, limit: int = 200, only_included: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            if only_included:
                rows = self._conn.execute(
                    "SELECT * FROM preference_pairs WHERE included = 1 ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM preference_pairs ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._hydrate_preference_pair(r) for r in rows]

    def get_preference_pair(self, pair_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM preference_pairs WHERE id = ?", (pair_id,)).fetchone()
            return self._hydrate_preference_pair(row) if row else None

    def toggle_preference_pair(self, pair_id: str, included: bool | None = None) -> bool:
        with self._lock:
            if included is None:
                row = self._conn.execute(
                    "SELECT included FROM preference_pairs WHERE id = ?", (pair_id,)
                ).fetchone()
                if not row:
                    return False
                next_val = 0 if int(row["included"]) else 1
            else:
                next_val = 1 if included else 0
            cur = self._conn.execute(
                "UPDATE preference_pairs SET included = ? WHERE id = ?",
                (next_val, pair_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def delete_preference_pair(self, pair_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM preference_pairs WHERE id = ?", (pair_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def mark_preference_pairs_trained(self, pair_ids: list[str], run_id: str) -> None:
        if not pair_ids:
            return
        with self._lock:
            self._conn.executemany(
                "UPDATE preference_pairs SET trained_in_run_id = ? WHERE id = ?",
                [(run_id, pid) for pid in pair_ids],
            )
            self._conn.commit()

    def mark_dream_items_trained(
        self,
        run_id: str,
        example_ids: list[str] | None = None,
        preference_ids: list[str] | None = None,
    ) -> None:
        if example_ids:
            self.mark_dream_examples_trained(example_ids, run_id)
        if preference_ids:
            self.mark_preference_pairs_trained(preference_ids, run_id)

    @staticmethod
    def _hydrate_dream_run(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["loss_history"] = json.loads(d.pop("loss_history_json", None) or "[]")
        d["probe_results"] = json.loads(d.pop("probe_results_json", None) or "[]")
        d["consolidation_metrics"] = json.loads(d.pop("consolidation_metrics_json", None) or "{}")
        d["pii_redacted"] = int(d.get("pii_redacted") or 0)
        return d

    def create_dream_run(
        self,
        backend: str,
        base_model: str,
        trigger_mode: str,
        iters_target: int,
        parent_adapter_id: str | None = None,
    ) -> dict[str, Any]:
        rid = new_id("drm")
        ts = now_ts()
        with self._lock:
            self._conn.execute(
                "INSERT INTO dream_runs(id, status, backend, base_model, parent_adapter_id, trigger_mode, iters_target, started_at) "
                "VALUES(?, 'running', ?, ?, ?, ?, ?, ?)",
                (rid, backend, base_model, parent_adapter_id, trigger_mode, iters_target, ts),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM dream_runs WHERE id = ?", (rid,)).fetchone()
            return self._hydrate_dream_run(row)

    def update_dream_run(self, run_id: str, **fields: Any) -> None:
        if not fields:
            return
        if "loss_history" in fields:
            fields["loss_history_json"] = json.dumps(fields.pop("loss_history"))
        if "probe_results" in fields:
            fields["probe_results_json"] = json.dumps(fields.pop("probe_results"))
        if "consolidation_metrics" in fields:
            fields["consolidation_metrics_json"] = json.dumps(fields.pop("consolidation_metrics") or {})
        if "pii_redacted_count" in fields and "pii_redacted" not in fields:
            fields["pii_redacted"] = int(fields.pop("pii_redacted_count") or 0)
        with self._lock:
            valid_cols = {
                r["name"]
                for r in self._conn.execute("PRAGMA table_info(dream_runs)").fetchall()
            }
            filtered = {k: v for k, v in fields.items() if k in valid_cols}
            if not filtered:
                return
            cols = ", ".join(f"{k} = ?" for k in filtered.keys())
            vals = list(filtered.values()) + [run_id]
            self._conn.execute(f"UPDATE dream_runs SET {cols} WHERE id = ?", vals)
            self._conn.commit()

    def list_dream_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM dream_runs ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._hydrate_dream_run(r) for r in rows]

    def get_dream_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM dream_runs WHERE id = ?", (run_id,)).fetchone()
            if not r:
                return None
            return self._hydrate_dream_run(r)

    def register_adapter(
        self,
        name: str,
        base_model: str,
        path: str,
        dream_run_id: str | None,
        parent_adapter_id: str | None,
        example_count: int,
        val_loss: float | None,
        activate: bool = True,
    ) -> dict[str, Any]:
        aid = new_id("adp")
        ts = now_ts()
        with self._lock:
            if activate:
                self._conn.execute("UPDATE adapters SET active = 0")
            self._conn.execute(
                "INSERT INTO adapters(id, name, base_model, dream_run_id, path, parent_adapter_id, example_count, val_loss, active, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (aid, name, base_model, dream_run_id, path, parent_adapter_id, example_count, val_loss, 1 if activate else 0, ts),
            )
            self._conn.commit()
            if activate:
                self.set_setting("active_adapter_id", aid)
            return dict(self._conn.execute("SELECT * FROM adapters WHERE id = ?", (aid,)).fetchone())

    def list_adapters(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(r)
                for r in self._conn.execute("SELECT * FROM adapters ORDER BY created_at DESC").fetchall()
            ]

    def get_active_adapter(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM adapters WHERE active = 1 LIMIT 1").fetchone()
            return dict(row) if row else None

    def get_adapter(self, adapter_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM adapters WHERE id = ?", (adapter_id,)).fetchone()
            return dict(row) if row else None

    def activate_adapter(self, adapter_id: str | None) -> dict[str, Any] | None:
        with self._lock:
            self._conn.execute("UPDATE adapters SET active = 0")
            if not adapter_id:
                self._conn.commit()
                self.set_setting("active_adapter_id", "")
                return None
            row = self._conn.execute("SELECT * FROM adapters WHERE id = ?", (adapter_id,)).fetchone()
            if not row:
                self._conn.commit()
                return None
            self._conn.execute("UPDATE adapters SET active = 1 WHERE id = ?", (adapter_id,))
            self._conn.commit()
            self.set_setting("active_adapter_id", adapter_id)
            return dict(self._conn.execute("SELECT * FROM adapters WHERE id = ?", (adapter_id,)).fetchone())

    # ---------- App Configs & Air-Gap Network Audit ----------

    def get_app_enabled(self, app_id: str, default: bool = True) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT enabled FROM app_configs WHERE app_id = ?", (app_id,)).fetchone()
            return bool(row["enabled"]) if row else default

    def set_app_enabled(self, app_id: str, enabled: bool) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO app_configs(app_id, enabled, updated_at) VALUES(?, ?, ?) "
                "ON CONFLICT(app_id) DO UPDATE SET enabled=excluded.enabled, updated_at=excluded.updated_at",
                (app_id, 1 if enabled else 0, now_ts()),
            )
            if app_id.startswith("mcp:"):
                srv_name = app_id[4:]
                self._conn.execute(
                    "UPDATE mcp_servers SET enabled = ? WHERE name = ?",
                    (1 if enabled else 0, srv_name),
                )
            self._conn.commit()

    # ---------- Stdio MCP Server Registry ----------

    @staticmethod
    def _hydrate_mcp_server(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["args"] = json.loads(d.pop("args_json", None) or "[]")
        d["env"] = json.loads(d.pop("env_json", None) or "{}")
        d["tools"] = json.loads(d.pop("tools_json", None) or "[]")
        d["requires_network"] = bool(d.get("requires_network", 1))
        d["enabled"] = bool(d.get("enabled", 1))
        d["tool_count"] = int(d.get("tool_count") or len(d["tools"]))
        d["last_error"] = d.get("last_error") or ""
        return d

    def upsert_mcp_server(
        self,
        name: str,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        requires_network: bool = True,
        enabled: bool = True,
        status: str = "configured",
        tool_count: int = 0,
        tools: list[dict[str, Any]] | None = None,
        last_error: str = "",
    ) -> dict[str, Any]:
        clean_name = name.strip()
        ts = now_ts()
        tools_list = tools if tools is not None else []
        t_count = tool_count if tool_count else len(tools_list)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO mcp_servers(
                    name, command, args_json, env_json, requires_network, enabled,
                    status, tool_count, tools_json, last_error, created_at
                )
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    command=excluded.command,
                    args_json=excluded.args_json,
                    env_json=excluded.env_json,
                    requires_network=excluded.requires_network,
                    enabled=excluded.enabled,
                    status=excluded.status,
                    tool_count=excluded.tool_count,
                    tools_json=excluded.tools_json,
                    last_error=excluded.last_error
                """,
                (
                    clean_name,
                    command.strip(),
                    json.dumps(args or []),
                    json.dumps(env or {}),
                    1 if requires_network else 0,
                    1 if enabled else 0,
                    status,
                    t_count,
                    json.dumps(tools_list),
                    last_error,
                    ts,
                ),
            )
            self._conn.execute(
                "INSERT INTO app_configs(app_id, enabled, updated_at) VALUES(?, ?, ?) "
                "ON CONFLICT(app_id) DO UPDATE SET enabled=excluded.enabled, updated_at=excluded.updated_at",
                (f"mcp:{clean_name}", 1 if enabled else 0, ts),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM mcp_servers WHERE name = ?", (clean_name,)).fetchone()
            return self._hydrate_mcp_server(row)

    def list_mcp_servers(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM mcp_servers ORDER BY created_at DESC").fetchall()
            return [self._hydrate_mcp_server(r) for r in rows]

    def get_mcp_server(self, name: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM mcp_servers WHERE name = ?", (name,)).fetchone()
            return self._hydrate_mcp_server(row) if row else None

    def update_mcp_server_status(
        self,
        name: str,
        status: str,
        tool_count: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        last_error: str = "",
    ) -> dict[str, Any] | None:
        ts = now_ts()
        with self._lock:
            existing = self._conn.execute("SELECT * FROM mcp_servers WHERE name = ?", (name,)).fetchone()
            if not existing:
                return None
            new_tools_json = json.dumps(tools) if tools is not None else existing["tools_json"]
            new_count = (
                tool_count
                if tool_count is not None
                else (len(tools) if tools is not None else existing["tool_count"])
            )
            self._conn.execute(
                """
                UPDATE mcp_servers
                SET status = ?, tool_count = ?, tools_json = ?, last_error = ?, last_probed_at = ?
                WHERE name = ?
                """,
                (status, int(new_count), new_tools_json, last_error, ts, name),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM mcp_servers WHERE name = ?", (name,)).fetchone()
            return self._hydrate_mcp_server(row)

    def set_mcp_server_enabled(self, name: str, enabled: bool) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE mcp_servers SET enabled = ? WHERE name = ?",
                (1 if enabled else 0, name),
            )
            self._conn.execute(
                "INSERT INTO app_configs(app_id, enabled, updated_at) VALUES(?, ?, ?) "
                "ON CONFLICT(app_id) DO UPDATE SET enabled=excluded.enabled, updated_at=excluded.updated_at",
                (f"mcp:{name}", 1 if enabled else 0, now_ts()),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def delete_mcp_server(self, name: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM mcp_servers WHERE name = ?", (name,))
            self._conn.execute("DELETE FROM app_configs WHERE app_id = ?", (f"mcp:{name}",))
            self._conn.commit()
            return cur.rowcount > 0

    # ---------- Mycelium Cluster Peers ----------

    @staticmethod
    def _hydrate_cluster_peer(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["last_status"] = json.loads(d.pop("last_status_json", None) or "{}")
        d["enabled"] = bool(d.get("enabled", 1))
        d["token"] = str(d.get("token") or "")
        return d

    def upsert_cluster_peer(
        self,
        base_url: str,
        name: str | None = None,
        node_id: str | None = None,
        token: str = "",
        enabled: bool = True,
        last_status: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_url = base_url.strip().rstrip("/")
        if not clean_url:
            raise ValueError("Cluster peer base_url must not be empty.")
        if not clean_url.startswith(("http://", "https://")):
            clean_url = f"http://{clean_url}"
        clean_name = (name or "").strip() or clean_url.replace("http://", "").replace("https://", "")
        ts = now_ts()
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM cluster_peers WHERE base_url = ? OR node_id = ?",
                (clean_url, node_id or ""),
            ).fetchone()
            if existing:
                resolved_id = existing["node_id"]
                resolved_token = token.strip() if token else (existing["token"] or "")
                resolved_status = (
                    json.dumps(last_status)
                    if last_status is not None
                    else (existing["last_status_json"] or "{}")
                )
                resolved_name = (name or "").strip() or existing["name"] or clean_name
                self._conn.execute(
                    """
                    UPDATE cluster_peers
                    SET name = ?, base_url = ?, token = ?, enabled = ?, last_status_json = ?
                    WHERE node_id = ?
                    """,
                    (
                        resolved_name,
                        clean_url,
                        resolved_token,
                        1 if enabled else 0,
                        resolved_status,
                        resolved_id,
                    ),
                )
            else:
                resolved_id = (node_id or "").strip() or new_id("peer")
                self._conn.execute(
                    """
                    INSERT INTO cluster_peers(node_id, name, base_url, token, enabled, last_status_json, created_at)
                    VALUES(?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        resolved_id,
                        clean_name,
                        clean_url,
                        token.strip(),
                        1 if enabled else 0,
                        json.dumps(last_status or {}),
                        ts,
                    ),
                )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM cluster_peers WHERE node_id = ?", (resolved_id,)
            ).fetchone()
            return self._hydrate_cluster_peer(row)

    add_cluster_peer = upsert_cluster_peer

    def list_cluster_peers(self, only_enabled: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            if only_enabled:
                rows = self._conn.execute(
                    "SELECT * FROM cluster_peers WHERE enabled = 1 ORDER BY created_at ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM cluster_peers ORDER BY created_at ASC"
                ).fetchall()
            return [self._hydrate_cluster_peer(r) for r in rows]

    def get_cluster_peer(self, node_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM cluster_peers WHERE node_id = ? OR base_url = ?",
                (node_id, node_id.rstrip("/")),
            ).fetchone()
            return self._hydrate_cluster_peer(row) if row else None

    def update_cluster_peer_status(
        self,
        node_id: str,
        last_status: dict[str, Any],
        name: str | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM cluster_peers WHERE node_id = ?", (node_id,)
            ).fetchone()
            if not existing:
                return None
            new_name = (name or "").strip() or existing["name"]
            self._conn.execute(
                "UPDATE cluster_peers SET name = ?, last_status_json = ? WHERE node_id = ?",
                (new_name, json.dumps(last_status or {}), node_id),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM cluster_peers WHERE node_id = ?", (node_id,)
            ).fetchone()
            return self._hydrate_cluster_peer(row)

    def set_cluster_peer_enabled(self, node_id: str, enabled: bool) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE cluster_peers SET enabled = ? WHERE node_id = ?",
                (1 if enabled else 0, node_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def delete_cluster_peer(self, node_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM cluster_peers WHERE node_id = ? OR base_url = ?",
                (node_id, node_id.rstrip("/")),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ---------- Reciprocal Compute Credit Ledger ----------

    @staticmethod
    def _hydrate_credit_entry(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        scp = d.get("spot_check_passed")
        d["spot_check_passed"] = None if scp is None else bool(scp)
        d["layer_tokens"] = int(d.get("layer_tokens") or 0)
        d["compute_credits"] = float(d.get("compute_credits") or 0.0)
        d["cos_sim"] = None if d.get("cos_sim") is None else float(d["cos_sim"])
        return d

    def get_last_credit_entry(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM credit_ledger ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            return self._hydrate_credit_entry(row) if row else None

    def append_credit_entry(
        self,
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
        entry_hash: str,
        created_at: float,
    ) -> dict[str, Any]:
        scp_val = None if spot_check_passed is None else (1 if spot_check_passed else 0)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO credit_ledger(
                    id, peer_id, peer_name, direction, layer_tokens, compute_credits,
                    spot_check_passed, cos_sim, reason, prev_hash, entry_hash, created_at
                )
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    peer_id,
                    peer_name,
                    direction,
                    int(layer_tokens),
                    float(compute_credits),
                    scp_val,
                    None if cos_sim is None else float(cos_sim),
                    reason,
                    prev_hash,
                    entry_hash,
                    float(created_at),
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM credit_ledger WHERE id = ?", (entry_id,)
            ).fetchone()
            return self._hydrate_credit_entry(row)

    def list_credit_entries(
        self,
        limit: int | None = None,
        ascending: bool = True,
    ) -> list[dict[str, Any]]:
        order = "ASC" if ascending else "DESC"
        with self._lock:
            if limit is not None:
                rows = self._conn.execute(
                    f"SELECT * FROM credit_ledger ORDER BY rowid {order} LIMIT ?",
                    (int(limit),),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT * FROM credit_ledger ORDER BY rowid {order}"
                ).fetchall()
            return [self._hydrate_credit_entry(r) for r in rows]

    # ---------- Signed Hive Cartridges ----------

    @staticmethod
    def _hydrate_cartridge(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        raw_manifest = d.pop("manifest_json", None) or "{}"
        try:
            d["manifest"] = json.loads(raw_manifest)
        except Exception:
            d["manifest"] = {}
        d["verified"] = bool(d.get("verified", 1))
        d["download_url"] = f"/api/cartridges/{d['id']}/download"
        return d

    def upsert_cartridge(
        self,
        *,
        cartridge_id: str,
        name: str,
        domain: str,
        version: str,
        base_model: str,
        author: str,
        sha256: str,
        signature: str,
        verified: bool,
        path: str,
        manifest: dict[str, Any],
        stacked_adapter_id: str | None = None,
        installed_at: float | None = None,
    ) -> dict[str, Any]:
        ts = float(installed_at if installed_at is not None else now_ts())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO cartridges(
                    id, name, domain, version, base_model, author, sha256, signature,
                    verified, path, manifest_json, stacked_adapter_id, installed_at
                )
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    domain=excluded.domain,
                    version=excluded.version,
                    base_model=excluded.base_model,
                    author=excluded.author,
                    sha256=excluded.sha256,
                    signature=excluded.signature,
                    verified=excluded.verified,
                    path=excluded.path,
                    manifest_json=excluded.manifest_json,
                    stacked_adapter_id=excluded.stacked_adapter_id,
                    installed_at=excluded.installed_at
                """,
                (
                    cartridge_id,
                    name,
                    domain,
                    version,
                    base_model,
                    author,
                    sha256,
                    signature,
                    1 if verified else 0,
                    path,
                    json.dumps(manifest or {}, ensure_ascii=False),
                    stacked_adapter_id,
                    ts,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM cartridges WHERE id = ?", (cartridge_id,)
            ).fetchone()
            return self._hydrate_cartridge(row)

    def list_cartridges(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM cartridges ORDER BY installed_at DESC, rowid DESC"
            ).fetchall()
            return [self._hydrate_cartridge(r) for r in rows]

    def get_cartridge(self, cartridge_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM cartridges WHERE id = ?", (cartridge_id,)
            ).fetchone()
            return self._hydrate_cartridge(row) if row else None

    def delete_cartridge(self, cartridge_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM cartridges WHERE id = ?", (cartridge_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def log_network_event(self, target: str, app_id: str, allowed: bool, reason: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO network_audit(id, target, app_id, allowed, reason, created_at) VALUES(?, ?, ?, ?, ?, ?)",
                (new_id("net"), target, app_id, 1 if allowed else 0, reason, now_ts()),
            )
            self._conn.commit()

    def list_network_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM network_audit ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
            ]

    def summary_counts(self) -> dict[str, int]:
        with self._lock:
            return {
                "threads": self._conn.execute("SELECT COUNT(*) AS c FROM threads").fetchone()["c"],
                "messages": self._conn.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"],
                "sources": self._conn.execute("SELECT COUNT(*) AS c FROM sources").fetchone()["c"],
                "documents": self._conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()["c"],
                "entities": self._conn.execute("SELECT COUNT(*) AS c FROM entities").fetchone()["c"],
                "edges": self._conn.execute("SELECT COUNT(*) AS c FROM edges").fetchone()["c"],
                "dream_examples": self._conn.execute(
                    "SELECT COUNT(*) AS c FROM dream_examples WHERE included = 1"
                ).fetchone()["c"],
                "preference_pairs": self._conn.execute(
                    "SELECT COUNT(*) AS c FROM preference_pairs WHERE included = 1"
                ).fetchone()["c"],
                "dream_runs": self._conn.execute("SELECT COUNT(*) AS c FROM dream_runs").fetchone()["c"],
                "adapters": self._conn.execute("SELECT COUNT(*) AS c FROM adapters").fetchone()["c"],
                "proactive_cards": self._conn.execute(
                    "SELECT COUNT(*) AS c FROM proactive_cards WHERE dismissed = 0"
                ).fetchone()["c"],
                "mcp_servers": self._conn.execute(
                    "SELECT COUNT(*) AS c FROM mcp_servers WHERE enabled = 1"
                ).fetchone()["c"],
                "cluster_peers": self._conn.execute(
                    "SELECT COUNT(*) AS c FROM cluster_peers WHERE enabled = 1"
                ).fetchone()["c"],
                "credit_ledger": self._conn.execute(
                    "SELECT COUNT(*) AS c FROM credit_ledger"
                ).fetchone()["c"],
                "cartridges": self._conn.execute(
                    "SELECT COUNT(*) AS c FROM cartridges"
                ).fetchone()["c"],
                "network_blocked": self._conn.execute(
                    "SELECT COUNT(*) AS c FROM network_audit WHERE allowed = 0"
                ).fetchone()["c"],
                "network_allowed": self._conn.execute(
                    "SELECT COUNT(*) AS c FROM network_audit WHERE allowed = 1"
                ).fetchone()["c"],
            }
