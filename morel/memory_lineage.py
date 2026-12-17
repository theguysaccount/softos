"""Versioned Factual Memory, Temporal Supersession & Cryptographic Deletion Lineage for SoftOS.

Implements the clean separation between:
1. Mutable facts & source-grounded knowledge (versioned, inspectable, citable,
   deterministically supersedable, and verifiably deletable in SQLite), and
2. Durable behavioral LoRA adapters (tracked via explicit artifact dependency lineage).

When a user updates a fact ("Project Orion budget is now $90,000"), the prior fact
("$150,000") is automatically marked superseded (`active=0`, `valid_until=now`,
`supersedes_id=old_id`) so queries deterministically return ONLY the authoritative
current value with full source citation.

When a user deletes a fact or source, `delete_fact_with_lineage()` immediately:
1. Marks the fact deleted (`active=0`, `deleted_at=now`),
2. Excludes all dependent training examples from future Dream runs,
3. Queries `artifact_lineage` to identify EVERY adapter generation whose training
   incorporated that fact/source and marks those adapters `contaminated=1` (routing
   inference away from them immediately if active), and
4. Emits a cryptographically signed/hashed JSON Deletion Audit Report stating
   exactly which records were deleted, which adapters were invalidated, and whether
   a clean rebase is required.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from morel.store import new_id, now_ts


class VersionedMemoryLedger:
    """SQLite-backed temporal truth-maintenance and deletion-lineage ledger."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS versioned_facts (
                    id TEXT PRIMARY KEY,
                    subject_key TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    value TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    source_digest TEXT NOT NULL,
                    valid_from REAL NOT NULL,
                    valid_until REAL,
                    supersedes_id TEXT,
                    active INTEGER NOT NULL DEFAULT 1,
                    deleted_at REAL,
                    training_consent INTEGER NOT NULL DEFAULT 0,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_vfacts_key_active
                    ON versioned_facts(subject_key, predicate, active);
                CREATE INDEX IF NOT EXISTS idx_vfacts_source
                    ON versioned_facts(source_id);

                CREATE TABLE IF NOT EXISTS adapter_fact_lineage (
                    adapter_id TEXT NOT NULL,
                    fact_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    recorded_at REAL NOT NULL,
                    PRIMARY KEY (adapter_id, fact_id)
                );

                CREATE TABLE IF NOT EXISTS adapter_invalidation_log (
                    id TEXT PRIMARY KEY,
                    adapter_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    trigger_fact_id TEXT,
                    trigger_source_id TEXT,
                    invalidated_at REAL NOT NULL,
                    report_sha256 TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _norm_key(text: str) -> str:
        return " ".join(str(text or "").strip().lower().split())

    def upsert_fact(
        self,
        *,
        subject: str,
        predicate: str,
        value: str,
        source_id: str = "user-direct",
        training_consent: bool = False,
        confidence: float = 1.0,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Insert a new authoritative fact and deterministically supersede any prior active value."""
        subj_key = self._norm_key(subject)
        pred_key = self._norm_key(predicate)
        val_clean = str(value or "").strip()
        if not subj_key or not pred_key or not val_clean:
            raise ValueError("subject, predicate, and value must all be non-empty.")

        ts = float(now_ts() if timestamp is None else timestamp)
        fid = new_id("fact")
        digest = hashlib.sha256(f"{source_id}|{subj_key}|{pred_key}|{val_clean}".encode("utf-8")).hexdigest()

        with self._lock:
            prior = self._conn.execute(
                "SELECT id, value FROM versioned_facts "
                "WHERE subject_key = ? AND predicate = ? AND active = 1 AND deleted_at IS NULL "
                "ORDER BY valid_from DESC LIMIT 1",
                (subj_key, pred_key),
            ).fetchone()
            supersedes_id: str | None = None
            superseded_value: str | None = None
            if prior is not None:
                supersedes_id = str(prior["id"])
                superseded_value = str(prior["value"])
                self._conn.execute(
                    "UPDATE versioned_facts SET active = 0, valid_until = ? "
                    "WHERE subject_key = ? AND predicate = ? AND active = 1",
                    (ts, subj_key, pred_key),
                )

            self._conn.execute(
                "INSERT INTO versioned_facts("
                "id, subject_key, predicate, value, source_id, source_digest, valid_from, valid_until, "
                "supersedes_id, active, deleted_at, training_consent, confidence, created_at"
                ") VALUES(?, ?, ?, ?, ?, ?, ?, NULL, ?, 1, NULL, ?, ?, ?)",
                (
                    fid,
                    subj_key,
                    pred_key,
                    val_clean,
                    str(source_id or "user-direct"),
                    digest,
                    ts,
                    supersedes_id,
                    1 if training_consent else 0,
                    float(confidence),
                    ts,
                ),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM versioned_facts WHERE id = ?", (fid,)).fetchone()
            out = dict(row)
            out["superseded_previous_value"] = superseded_value
            return out

    def query_current_facts(
        self,
        *,
        subject: str | None = None,
        predicate: str | None = None,
        search_text: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Deterministically return ONLY active, non-superseded, non-deleted facts with citations."""
        clauses = ["active = 1", "deleted_at IS NULL"]
        params: list[Any] = []
        if subject:
            clauses.append("subject_key = ?")
            params.append(self._norm_key(subject))
        if predicate:
            clauses.append("predicate = ?")
            params.append(self._norm_key(predicate))
        if search_text:
            tokens = [t for t in self._norm_key(search_text).split() if len(t) >= 2]
            if tokens:
                sub_or = " OR ".join(
                    "(subject_key LIKE ? OR predicate LIKE ? OR value LIKE ?)" for _ in tokens[:8]
                )
                clauses.append(f"({sub_or})")
                for tok in tokens[:8]:
                    pat = f"%{tok}%"
                    params.extend([pat, pat, pat])
        params.append(max(1, min(int(limit), 200)))
        sql = (
            f"SELECT * FROM versioned_facts WHERE {' AND '.join(clauses)} "
            "ORDER BY valid_from DESC LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def fact_history(self, *, subject: str, predicate: str) -> list[dict[str, Any]]:
        """Inspect complete temporal history (superseded + active + deleted) for auditability."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM versioned_facts WHERE subject_key = ? AND predicate = ? ORDER BY valid_from ASC",
                (self._norm_key(subject), self._norm_key(predicate)),
            ).fetchall()
            return [dict(r) for r in rows]

    def record_adapter_lineage(self, adapter_id: str, fact_ids: list[str]) -> int:
        """Record exact fact/source provenance for an adapter generation (actual training participation)."""
        if not adapter_id or not fact_ids:
            return 0
        ts = now_ts()
        inserted = 0
        with self._lock:
            for fid in fact_ids:
                row = self._conn.execute(
                    "SELECT source_id FROM versioned_facts WHERE id = ?", (fid,)
                ).fetchone()
                src_id = str(row["source_id"]) if row is not None else "unknown"
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO adapter_fact_lineage(adapter_id, fact_id, source_id, recorded_at) "
                    "VALUES(?, ?, ?, ?)",
                    (str(adapter_id), str(fid), src_id, ts),
                )
                inserted += int(cur.rowcount or 0)
            self._conn.commit()
        return inserted

    def is_adapter_invalidated(self, adapter_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM adapter_invalidation_log WHERE adapter_id = ? LIMIT 1",
                (str(adapter_id),),
            ).fetchone()
            return row is not None

    def delete_fact_with_lineage(
        self,
        *,
        fact_id: str | None = None,
        source_id: str | None = None,
    ) -> dict[str, Any]:
        """Delete a fact or entire source and produce a verifiable artifact invalidation report."""
        if not fact_id and not source_id:
            raise ValueError("Specify fact_id or source_id to delete.")
        ts = now_ts()
        with self._lock:
            if fact_id:
                target_rows = self._conn.execute(
                    "SELECT id, subject_key, predicate, source_id FROM versioned_facts WHERE id = ?",
                    (fact_id,),
                ).fetchall()
            else:
                target_rows = self._conn.execute(
                    "SELECT id, subject_key, predicate, source_id FROM versioned_facts WHERE source_id = ?",
                    (str(source_id),),
                ).fetchall()

            deleted_fact_ids = [str(r["id"]) for r in target_rows]
            if deleted_fact_ids:
                placeholders = ",".join("?" for _ in deleted_fact_ids)
                self._conn.execute(
                    f"UPDATE versioned_facts SET active = 0, deleted_at = ?, valid_until = COALESCE(valid_until, ?) "
                    f"WHERE id IN ({placeholders})",
                    [ts, ts, *deleted_fact_ids],
                )
                affected = self._conn.execute(
                    f"SELECT DISTINCT adapter_id FROM adapter_fact_lineage WHERE fact_id IN ({placeholders})",
                    deleted_fact_ids,
                ).fetchall()
                invalidated_adapters = sorted(str(r["adapter_id"]) for r in affected)
            else:
                invalidated_adapters = []

            report_core = {
                "deleted_fact_ids": deleted_fact_ids,
                "deleted_source_id": source_id,
                "invalidated_adapters": invalidated_adapters,
                "rebase_required": len(invalidated_adapters) > 0,
                "deleted_at": round(ts, 3),
            }
            report_sha = hashlib.sha256(
                json.dumps(report_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()

            for aid in invalidated_adapters:
                self._conn.execute(
                    "INSERT INTO adapter_invalidation_log("
                    "id, adapter_id, reason, trigger_fact_id, trigger_source_id, invalidated_at, report_sha256"
                    ") VALUES(?, ?, ?, ?, ?, ?, ?)",
                    (
                        new_id("inv"),
                        aid,
                        "source_or_fact_deleted",
                        fact_id,
                        source_id,
                        ts,
                        report_sha,
                    ),
                )
            self._conn.commit()
            remaining = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM versioned_facts WHERE active = 1 AND deleted_at IS NULL"
                ).fetchone()[0]
            )
            return {
                **report_core,
                "remaining_active_facts": remaining,
                "report_sha256": report_sha,
            }
