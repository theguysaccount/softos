"""24/7 Proactive Home Feed & Grounded Morning Briefing engine based strictly on real local signals."""

from __future__ import annotations

import datetime as dt
import subprocess
import threading
from pathlib import Path
from typing import Any

from morel.hardware import profile_hardware
from morel.ingestor import extract_todos_and_due_dates, parse_frontmatter
from morel.store import MorelStore, now_ts


class ProactiveEngine:
    """Scans real local signals and surfaces actionable cards & morning briefings. Never invents synthetic data."""

    def __init__(self, store: MorelStore) -> None:
        self.store = store
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _inspect_dirty_git_repos(self) -> list[dict[str, Any]]:
        """Return watched git repositories that currently have real uncommitted local changes."""
        dirty_repos: list[dict[str, Any]] = []
        for src in self.store.list_sources():
            if not src["enabled"]:
                continue
            root = Path(src["path"])
            if not (root / ".git").exists():
                continue
            try:
                status = subprocess.run(
                    ["git", "-C", str(root), "status", "--short"],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                ).stdout.strip()
                dirty = [line for line in status.splitlines() if line.strip()]
                if not dirty:
                    continue
                branch = subprocess.run(
                    ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                ).stdout.strip()
                dirty_repos.append(
                    {
                        "name": src["name"],
                        "path": str(root),
                        "branch": branch or "unknown",
                        "dirty_count": len(dirty),
                        "dirty_files": [line[3:].strip() if len(line) > 3 else line.strip() for line in dirty[:10]],
                    }
                )
            except Exception:
                continue
        return dirty_repos

    def _collect_open_todos_and_due_dates(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Extract genuine open TODOs and real ISO due dates from currently indexed watched documents."""
        docs = self.store.list_indexed_documents_with_text(limit=120)
        today = dt.date.today()
        open_todos: list[dict[str, Any]] = []
        upcoming_due: list[dict[str, Any]] = []
        seen_todos: set[tuple[str, str]] = set()
        seen_due: set[tuple[str, str, str]] = set()

        for doc in docs:
            ext = str(doc.get("ext") or "").lower()
            frontmatter: dict[str, Any] = {}
            text = doc.get("text") or ""

            # Preserve Obsidian frontmatter due dates when markdown source file is readable on disk
            if ext in {".md", ".markdown"}:
                p = Path(doc["path"])
                if p.is_file():
                    try:
                        if p.stat().st_size <= 512 * 1024:
                            raw_head = p.read_text(encoding="utf-8", errors="ignore")
                            frontmatter, body = parse_frontmatter(raw_head)
                            if body:
                                text = body
                    except OSError:
                        pass

            doc_todos, doc_dues = extract_todos_and_due_dates(
                text, ext=ext, frontmatter=frontmatter, doc_title=doc["title"]
            )
            for t in doc_todos:
                tkey = (doc["path"], t["text"].lower()[:80])
                if tkey not in seen_todos:
                    seen_todos.add(tkey)
                    open_todos.append(
                        {
                            "file": doc["title"],
                            "path": doc["path"],
                            "text": t["text"],
                            "due_date": t.get("due_date"),
                        }
                    )
            for d in doc_dues:
                dstr = d["due_date"]
                dkey = (doc["path"], dstr, d["text"].lower()[:80])
                if dkey in seen_due:
                    continue
                seen_due.add(dkey)
                try:
                    due_dt = dt.date.fromisoformat(dstr)
                    days_until = (due_dt - today).days
                except ValueError:
                    continue
                upcoming_due.append(
                    {
                        "file": doc["title"],
                        "path": doc["path"],
                        "text": d["text"],
                        "due_date": dstr,
                        "days_until": days_until,
                        "overdue": days_until < 0,
                    }
                )

        upcoming_due.sort(key=lambda item: (item["due_date"], item["file"].lower()))
        return open_todos[:12], upcoming_due[:10]

    def build_morning_briefing(self) -> dict[str, Any]:
        """Return a structured, 100% real local briefing (honest empty arrays when nothing exists yet)."""
        now = now_ts()
        recent_rows = self.store.list_recent_documents(since_ts=now - 86400.0, limit=10)
        recent_docs = [
            {
                "title": d["title"],
                "path": d["path"],
                "source_name": d.get("source_name", ""),
                "ext": d["ext"],
                "mtime": d["mtime"],
                "summary": d.get("summary", ""),
            }
            for d in recent_rows
        ]

        open_todos, upcoming_due_dates = self._collect_open_todos_and_due_dates()
        dirty_git_repos = self._inspect_dirty_git_repos()

        active_adapter = self.store.get_active_adapter()
        adapters_by_id = {a["id"]: a for a in self.store.list_adapters()}
        completed_runs = [r for r in self.store.list_dream_runs(limit=10) if r.get("status") == "completed"]

        dream_delta: dict[str, Any] | None = None
        if completed_runs:
            r = completed_runs[0]
            init_val = r.get("initial_val_loss")
            final_val = r.get("final_val_loss")
            val_delta = (
                round(float(final_val) - float(init_val), 4)
                if init_val is not None and final_val is not None
                else None
            )
            run_adapter = adapters_by_id.get(r.get("adapter_id") or "")
            dream_delta = {
                "run_id": r["id"],
                "adapter_id": r.get("adapter_id"),
                "adapter_name": run_adapter["name"] if run_adapter else (active_adapter["name"] if active_adapter else None),
                "initial_val_loss": init_val,
                "final_val_loss": final_val,
                "val_loss_delta": val_delta,
                "final_train_loss": r.get("final_train_loss"),
                "example_count": int(r.get("example_count") or 0),
                "iters_completed": int(r.get("iters_completed") or 0),
                "pii_redacted": int(r.get("pii_redacted") or 0),
                "probe_count": len(r.get("probe_results") or []),
                "verdict": r.get("verdict", ""),
                "finished_at": r.get("finished_at"),
            }

        undreamed_turns = len(self.store.get_undreamed_message_pairs())
        queued_examples = int(self.store.summary_counts().get("dream_examples", 0))
        pending_dream_count = undreamed_turns + queued_examples

        return {
            "generated_at": now,
            "recent_docs": recent_docs,
            "open_todos": open_todos,
            "upcoming_due_dates": upcoming_due_dates,
            "dirty_git_repos": dirty_git_repos,
            "dream_delta": dream_delta,
            "pending_dream_count": pending_dream_count,
            "undreamed_turns": undreamed_turns,
            "queued_examples": queued_examples,
            "active_adapter_name": active_adapter["name"] if active_adapter else None,
        }

    def refresh(self, scan_reports: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        created: list[dict[str, Any]] = []

        # 1. Surface real TODO/FIXME items discovered during watched folder scans
        for rep in scan_reports or []:
            for todo in rep.get("todos", [])[:4]:
                key = f"todo:{todo['path']}:{todo['text'][:48]}"
                due_suffix = f" (due {todo['due_date']})" if todo.get("due_date") else ""
                priority = "high" if todo.get("due_date") else "medium"
                card = self.store.upsert_proactive_card(
                    dedupe_key=key,
                    kind="action",
                    priority=priority,
                    title=f"Open TODO in {todo['file']}{due_suffix}",
                    body=todo["text"],
                    source_ref=todo["path"],
                    action_prompt=f"Help me resolve this TODO from {todo['file']}: {todo['text']}",
                    action_label="Work on this",
                )
                created.append(card)

        # 2. Check watched git repositories for real uncommitted work
        for repo in self._inspect_dirty_git_repos():
            dirty_files = repo["dirty_files"]
            dirty_count = repo["dirty_count"]
            preview = ", ".join(dirty_files[:4])
            if dirty_count > 4:
                preview += f" (+{dirty_count - 4} more)"
            card = self.store.upsert_proactive_card(
                dedupe_key=f"git-dirty:{repo['path']}:{dirty_count}",
                kind="workspace",
                priority="medium",
                title=f"{dirty_count} uncommitted file(s) in {repo['name']}",
                body=f"Branch `{repo['branch']}` modified locally: {preview}",
                source_ref=repo["path"],
                action_prompt=f"Review my uncommitted git changes in {repo['name']} and suggest a clean commit plan.",
                action_label="Review changes",
            )
            created.append(card)

        # 3. Check if new undreamed conversations or queued examples are ready for an on-device LoRA Dream
        undreamed = self.store.get_undreamed_message_pairs()
        counts = self.store.summary_counts()
        pending_total = len(undreamed) + counts.get("dream_examples", 0)
        hw = profile_hardware()
        if pending_total >= 3 and counts.get("dream_runs", 0) == 0:
            power_note = "AC power attached — ready to dream now." if hw.on_ac_power else "Waiting for AC power before nightly dream."
            card = self.store.upsert_proactive_card(
                dedupe_key=f"dream-ready:{pending_total // 3}",
                kind="dream",
                priority="high",
                title=f"{pending_total} personal memory signal(s) ready for LoRA Dream",
                body=f"Your base weights are still untouched. Run a local {hw.dream_backend} pass to bake your recent context into a private adapter. {power_note}",
                source_ref="dream://queue",
                action_prompt="",
                action_label="Open Dream",
            )
            created.append(card)

        # 4. Surface the latest completed Dream run morning briefing
        runs = self.store.list_dream_runs(limit=1)
        if runs and runs[0]["status"] == "completed":
            r = runs[0]
            loss_str = (
                f"Val loss {r['initial_val_loss']:.3f} → {r['final_val_loss']:.3f}"
                if r.get("initial_val_loss") is not None and r.get("final_val_loss") is not None
                else f"Final train loss {r['final_train_loss']:.3f}" if r.get("final_train_loss") is not None else "Adapter updated"
            )
            card = self.store.upsert_proactive_card(
                dedupe_key=f"dream-done:{r['id']}",
                kind="dream",
                priority="low",
                title=f"Dream {r['id']} completed on-device",
                body=f"Trained {r['example_count']} personal example(s) across {r['iters_completed']} steps ({loss_str}). {r['verdict']}",
                source_ref=f"dream://{r['id']}",
                action_prompt="What did you internalize in your most recent Dream cycle?",
                action_label="Test recall",
            )
            created.append(card)

        return created

    def start_background_loop(self, interval_seconds: int = 120) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(interval_seconds):
                try:
                    self.refresh()
                except Exception:
                    pass

        self._thread = threading.Thread(target=_loop, name="morel-proactive", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
