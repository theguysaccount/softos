"""Local folder watcher, incremental SHA-256 indexer, Obsidian/PDF parser, and World Map entity/edge extractor."""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import re
import threading
from pathlib import Path
from typing import Any

import yaml

from morel.store import MorelStore

TEXT_EXTENSIONS = frozenset(
    {
        ".md", ".markdown", ".txt", ".rst", ".org", ".json", ".yaml", ".yml", ".toml",
        ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".sh", ".sql", ".html",
        ".css", ".csv", ".env.example", ".ini", ".cfg",
    }
)

PROSE_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".rst", ".org", ".pdf"})

IGNORE_DIRS = frozenset(
    {
        ".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build",
        ".next", ".nuxt", "target", ".cache", ".pytest_cache", ".mypy_cache",
        ".turbo", ".parcel-cache", ".idea", ".vscode", "Pods", ".DS_Store",
    }
)

MAX_FILE_BYTES = 512 * 1024  # 512 KB per text file
MAX_PDF_BYTES = 10 * 1024 * 1024  # 10 MB per PDF file
MAX_FILES_PER_SOURCE = 400

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_FENCED_CODE_RE = re.compile(r"(?:^|\n)[ \t]*(?:```|~~~)[^\n]*\n.*?\n[ \t]*(?:```|~~~)[ \t]*(?=\n|\Z)", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

_HEADING_RE = re.compile(r"^#{1,3}\s+(.+)$", re.MULTILINE)
_TODO_LINE_RE = re.compile(
    r"^\s*(?:(?:#|//|/\*|\*)\s*|[-*+]\s+\[\s\]\s*|[-*+]\s+)?(?:TODO|FIXME|ACTION ITEM)\s*[:\-]\s*(.{6,180})$"
)
_CHECKBOX_OPEN_RE = re.compile(r"^\s*[-*+]\s+\[\s\]\s+(.{4,180})$")
_DUE_DATE_RE = re.compile(
    r"(?:@due\(\s*(\d{4}-\d{2}-\d{2})\s*\)|(?:due_date|due|deadline)\s*[:=]\s*(\d{4}-\d{2}-\d{2})|📅\s*(\d{4}-\d{2}-\d{2}))",
    re.IGNORECASE,
)
_WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")
_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_.+-])@([A-Za-z][A-Za-z0-9_-]{2,24})(?!\.[A-Za-z]{2,})")
_TAG_RE = re.compile(r"(?<![A-Za-z0-9_#/&])#([A-Za-z][A-Za-z0-9_-]{2,32})\b")
_HEX_COLOR_RE = re.compile(r"^(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")

_CODE_SYNTAX_TODO_NOISE_RE = re.compile(
    r"(?:re\.compile|TODO\|FIXME|_TODO_RE|['\"](?:TODO|FIXME|ACTION ITEM)['\"]|class\s+|def\s+|function\s+|const\s+|let\s+|var\s+|import\s+|from\s+\S+\s+import)"
)

_MENTION_NOISE = frozenset(
    {
        "param", "returns", "return", "type", "typedef", "deprecated", "example", "see", "since",
        "media", "import", "keyframes", "layer", "apply", "tailwind", "charset", "supports",
        "font-face", "namespace", "page", "scope", "property", "dataclass", "staticmethod",
        "classmethod", "override", "abstractmethod", "pytest", "fixture", "app", "router",
        "types", "vitejs", "tailwindcss", "modelcontextprotocol", "testing-library", "due",
    }
)

_TAG_NOISE = frozenset(
    {
        "include", "define", "ifdef", "ifndef", "endif", "elif", "pragma", "region", "endregion",
        "error", "warning", "line", "undef", "type", "noqa", "mypy", "pylint", "fmt", "clippy",
        "derive", "allow", "cfg", "test", "todo", "fixme", "note", "hack", "xxx", "utf", "eof",
    }
)


def _valid_iso_date(raw: str | dt.date | dt.datetime | None) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, dt.datetime):
        return raw.date().isoformat()
    if isinstance(raw, dt.date):
        return raw.isoformat()
    s = str(raw).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return None
    try:
        return dt.date.fromisoformat(s).isoformat()
    except ValueError:
        return None


def is_valid_tag(tag: str) -> bool:
    clean = tag.strip().lstrip("#")
    if len(clean) < 3 or len(clean) > 32:
        return False
    if clean.isdigit():
        return False
    if _HEX_COLOR_RE.fullmatch(clean):
        return False
    if clean.lower() in _TAG_NOISE:
        return False
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_/-]*", clean):
        return False
    return True


def strip_code_blocks(text: str) -> str:
    """Remove fenced markdown code blocks and inline backtick spans before prose entity extraction."""
    no_fenced = _FENCED_CODE_RE.sub("\n", text)
    return _INLINE_CODE_RE.sub(" ", no_fenced)


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Parse Obsidian YAML frontmatter (tags, aliases, due dates) and return (metadata, body_without_frontmatter)."""
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    raw_yaml = m.group(1)
    body = text[m.end():]
    try:
        parsed = yaml.safe_load(raw_yaml)
    except Exception:
        return {}, body
    if not isinstance(parsed, dict):
        return {}, body

    tags: list[str] = []
    raw_tags = parsed.get("tags") or parsed.get("tag")
    if isinstance(raw_tags, str):
        for part in re.split(r"[,\s]+", raw_tags):
            clean = part.strip().lstrip("#")
            if clean and is_valid_tag(clean):
                tags.append(clean)
    elif isinstance(raw_tags, list):
        for item in raw_tags:
            if isinstance(item, str):
                clean = item.strip().lstrip("#")
                if clean and is_valid_tag(clean):
                    tags.append(clean)

    aliases: list[str] = []
    raw_aliases = parsed.get("aliases") or parsed.get("alias")
    if isinstance(raw_aliases, str):
        for part in raw_aliases.split(","):
            c = part.strip()
            if 2 <= len(c) <= 80:
                aliases.append(c)
    elif isinstance(raw_aliases, list):
        for item in raw_aliases:
            if isinstance(item, str):
                c = item.strip()
                if 2 <= len(c) <= 80:
                    aliases.append(c)

    due_date = None
    for key in ("due", "due_date", "deadline"):
        if key in parsed:
            due_date = _valid_iso_date(parsed.get(key))
            if due_date:
                break

    title = str(parsed.get("title")).strip() if isinstance(parsed.get("title"), str) else ""

    return {
        "tags": list(dict.fromkeys(tags)),
        "aliases": list(dict.fromkeys(aliases)),
        "due_date": due_date,
        "title": title,
    }, body


def extract_due_date_from_line(line: str) -> str | None:
    m = _DUE_DATE_RE.search(line)
    if not m:
        return None
    raw = m.group(1) or m.group(2) or m.group(3)
    return _valid_iso_date(raw)


def extract_todos_and_due_dates(
    text: str,
    ext: str = ".md",
    frontmatter: dict[str, Any] | None = None,
    doc_title: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract real open TODO/FIXME items and real ISO due dates while ignoring code syntax and fenced code blocks."""
    ext_l = ext.lower()
    is_prose = ext_l in PROSE_EXTENSIONS
    scan_text = _FENCED_CODE_RE.sub("\n", text) if is_prose else text

    todos: list[dict[str, Any]] = []
    due_items: list[dict[str, Any]] = []
    seen_todos: set[str] = set()
    seen_due: set[tuple[str, str]] = set()

    if frontmatter and frontmatter.get("due_date"):
        due_str = frontmatter["due_date"]
        label = frontmatter.get("title") or doc_title or "Scheduled note"
        due_items.append({"text": label, "due_date": due_str})
        seen_due.add((due_str, label.lower()))

    for raw_line in scan_text.splitlines():
        line = raw_line.strip()
        if not line or len(line) > 300:
            continue
        if _CODE_SYNTAX_TODO_NOISE_RE.search(line):
            continue

        # In code files, only consider comment lines for TODO/FIXME
        if not is_prose and not line.startswith(("#", "//", "/*", "*", "--")):
            continue

        line_due = extract_due_date_from_line(line)

        m_todo = _TODO_LINE_RE.match(raw_line)
        if m_todo:
            item = m_todo.group(1).strip().rstrip("*/-->").strip()
            # Filter out bare code fragments or hex-only tokens
            if len(item) >= 8 and not _CODE_SYNTAX_TODO_NOISE_RE.search(item):
                key = item.lower()[:80]
                if key not in seen_todos:
                    seen_todos.add(key)
                    todos.append({"text": item, "due_date": line_due})
                    if line_due and (line_due, key) not in seen_due:
                        seen_due.add((line_due, key))
                        due_items.append({"text": item, "due_date": line_due})
            continue

        # In prose/markdown notes, capture open checkboxes with real due dates or standalone due-dated lines
        if is_prose and line_due:
            m_cb = _CHECKBOX_OPEN_RE.match(raw_line)
            clean_item = (m_cb.group(1) if m_cb else line).strip().lstrip("-*#> ").strip()
            clean_item = clean_item[:180]
            key = clean_item.lower()[:80]
            if len(clean_item) >= 4:
                if m_cb and key not in seen_todos:
                    seen_todos.add(key)
                    todos.append({"text": clean_item, "due_date": line_due})
                if (line_due, key) not in seen_due:
                    seen_due.add((line_due, key))
                    due_items.append({"text": clean_item, "due_date": line_due})

    return todos, due_items


def _read_pdf_safely(fpath: Path, rel_title: str, size_bytes: int) -> tuple[str, str]:
    """Extract PDF text using optional `pypdf`, or note honest file metadata cleanly if unavailable."""
    size_kb = size_bytes / 1024.0
    try:
        import pypdf  # type: ignore
    except ImportError:
        meta_text = (
            f"PDF document: {rel_title} ({size_kb:.1f} KB). "
            "Metadata indexed locally; install optional `pypdf` for full-text PDF extraction."
        )
        return meta_text, f"PDF document ({size_kb:.1f} KB) — metadata indexed."

    try:
        reader = pypdf.PdfReader(str(fpath))
        page_count = len(reader.pages)
        extracted_pages: list[str] = []
        total_chars = 0
        for idx, page in enumerate(reader.pages[:40]):
            try:
                page_txt = (page.extract_text() or "").strip()
            except Exception:
                page_txt = ""
            if page_txt:
                extracted_pages.append(f"## Page {idx + 1}\n{page_txt}")
                total_chars += len(page_txt)
                if total_chars >= 180_000:
                    break
        if extracted_pages:
            full_text = "\n\n".join(extracted_pages)
            return full_text, _extract_summary(full_text)
        meta_text = (
            f"PDF document: {rel_title} ({size_kb:.1f} KB, {page_count} page(s)). "
            "No extractable text layer found in PDF."
        )
        return meta_text, f"PDF document ({page_count} pages, {size_kb:.1f} KB) — no text layer."
    except Exception as exc:
        meta_text = f"PDF document: {rel_title} ({size_kb:.1f} KB). Metadata indexed (unreadable PDF stream: {type(exc).__name__})."
        return meta_text, f"PDF document ({size_kb:.1f} KB) — metadata indexed."


def _chunk_text(text: str, max_chars: int = 900) -> list[tuple[str, str]]:
    """Split text into clean heading-aware chunks."""
    lines = text.splitlines()
    chunks: list[tuple[str, str]] = []
    heading = ""
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        body = "\n".join(buf).strip()
        if body:
            chunks.append((heading, body))
        buf = []
        buf_len = 0

    for line in lines:
        if line.startswith("#"):
            m = _HEADING_RE.match(line)
            if m:
                flush()
                heading = m.group(1).strip()[:100]
                continue
        if buf_len + len(line) + 1 > max_chars and buf:
            flush()
        buf.append(line)
        buf_len += len(line) + 1

    flush()
    return chunks or [("", text[:max_chars].strip())]


def _extract_summary(text: str) -> str:
    for para in text.split("\n\n"):
        clean = " ".join(para.strip().splitlines()).strip("#*>- \t")
        if len(clean) >= 24:
            return clean[:240]
    return " ".join(text.strip().splitlines())[:240]


class WorldIngestor:
    """Indexes authorized local folders into Morel's SQLite FTS5 store and World Map graph."""

    def __init__(self, store: MorelStore) -> None:
        self.store = store
        self._scan_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def scan_source(self, source: dict[str, Any]) -> dict[str, Any]:
        root = Path(source["path"])
        if not root.exists():
            return {"source_id": source["id"], "scanned": 0, "updated": 0, "error": "Path does not exist"}

        scanned = 0
        updated = 0
        todos_found: list[dict[str, Any]] = []
        due_dates_found: list[dict[str, Any]] = []

        with self._scan_lock:
            is_obsidian = root.is_dir() and (root / ".obsidian").is_dir()
            project_entity_id = self.store.upsert_entity(
                name=source["name"],
                kind="project",
                summary=f"{'Obsidian vault' if is_obsidian else 'Watched local folder'} at {root}",
                source_ref=str(root),
                weight_delta=1.0,
            )

            files_iter: list[Path] = []
            if root.is_file():
                files_iter = [root]
            else:
                for dirpath, dirnames, filenames in os.walk(root):
                    dirnames[:] = [
                        d for d in dirnames if d not in IGNORE_DIRS and not d.startswith(".")
                    ]
                    for fname in sorted(filenames):
                        if fname.startswith("."):
                            continue
                        fpath = Path(dirpath) / fname
                        ext_l = fpath.suffix.lower()
                        if ext_l in TEXT_EXTENSIONS or ext_l == ".pdf":
                            files_iter.append(fpath)
                            if len(files_iter) >= MAX_FILES_PER_SOURCE:
                                break
                    if len(files_iter) >= MAX_FILES_PER_SOURCE:
                        break

            for fpath in files_iter:
                ext_l = fpath.suffix.lower()
                is_pdf = ext_l == ".pdf"
                try:
                    st = fpath.stat()
                    max_size = MAX_PDF_BYTES if is_pdf else MAX_FILE_BYTES
                    if st.st_size == 0 or st.st_size > max_size:
                        continue
                    raw = fpath.read_bytes()
                except OSError:
                    continue

                rel_title = str(fpath.relative_to(root)) if root.is_dir() else fpath.name
                frontmatter: dict[str, Any] = {}

                if is_pdf:
                    text, summary = _read_pdf_safely(fpath, rel_title, st.st_size)
                    body_text = text
                else:
                    # Skip likely binary files
                    if b"\x00" in raw[:2048]:
                        continue
                    text = raw.decode("utf-8", errors="ignore")
                    if not text.strip():
                        continue
                    if ext_l in {".md", ".markdown"}:
                        frontmatter, body_text = parse_frontmatter(text)
                    else:
                        body_text = text
                    summary = _extract_summary(body_text or text)

                scanned += 1
                sha = hashlib.sha256(raw).hexdigest()
                chunks = _chunk_text(body_text or text)

                _, changed = self.store.upsert_document(
                    source_id=source["id"],
                    path=str(fpath),
                    title=rel_title,
                    ext=ext_l,
                    sha256=sha,
                    size_bytes=st.st_size,
                    summary=summary,
                    mtime=st.st_mtime,
                    chunks=chunks,
                )

                if changed:
                    updated += 1
                    file_eid = self.store.upsert_entity(
                        name=rel_title,
                        kind="file",
                        summary=summary,
                        source_ref=str(fpath),
                        weight_delta=1.0,
                    )
                    self.store.upsert_edge(project_entity_id, file_eid, "contains")

                    is_prose = ext_l in PROSE_EXTENSIONS
                    prose_text = strip_code_blocks(body_text) if is_prose else ""

                    # Obsidian YAML frontmatter tags & aliases
                    for fm_tag in frontmatter.get("tags", [])[:12]:
                        tid = self.store.upsert_entity(
                            name=f"#{fm_tag}",
                            kind="topic",
                            summary=f"Frontmatter tag in {rel_title}",
                            source_ref=str(fpath),
                            weight_delta=0.7,
                        )
                        self.store.upsert_edge(file_eid, tid, "tagged")

                    for alias in frontmatter.get("aliases", [])[:8]:
                        aid = self.store.upsert_entity(
                            name=alias,
                            kind="concept",
                            summary=f"Alias of {rel_title}",
                            source_ref=str(fpath),
                            weight_delta=0.75,
                        )
                        self.store.upsert_edge(file_eid, aid, "alias_of")

                    if is_prose and prose_text:
                        # Headings/concepts (prose only, outside fenced code blocks)
                        for heading in _HEADING_RE.findall(prose_text)[:6]:
                            clean_h = heading.strip("#*` ").strip()
                            if 3 <= len(clean_h) <= 64 and not _HEX_COLOR_RE.fullmatch(clean_h):
                                hid = self.store.upsert_entity(
                                    name=clean_h,
                                    kind="topic",
                                    summary=f"Section in {rel_title}",
                                    source_ref=str(fpath),
                                    weight_delta=0.6,
                                )
                                self.store.upsert_edge(file_eid, hid, "covers")

                        for link in _WIKILINK_RE.findall(prose_text)[:10]:
                            clean_link = link.strip()
                            if 2 <= len(clean_link) <= 80:
                                lid = self.store.upsert_entity(
                                    name=clean_link,
                                    kind="concept",
                                    summary=f"Linked from {rel_title}",
                                    source_ref=str(fpath),
                                    weight_delta=0.8,
                                )
                                self.store.upsert_edge(file_eid, lid, "links_to")

                        for person in set(_MENTION_RE.findall(prose_text)):
                            if person.lower() not in _MENTION_NOISE:
                                pid = self.store.upsert_entity(
                                    name=f"@{person}",
                                    kind="person",
                                    summary=f"Mentioned in {rel_title}",
                                    source_ref=str(fpath),
                                    weight_delta=0.7,
                                )
                                self.store.upsert_edge(file_eid, pid, "mentions")

                        for tag in list(dict.fromkeys(_TAG_RE.findall(prose_text)))[:8]:
                            if is_valid_tag(tag):
                                tid = self.store.upsert_entity(
                                    name=f"#{tag}",
                                    kind="topic",
                                    summary=f"Tagged in {rel_title}",
                                    source_ref=str(fpath),
                                    weight_delta=0.5,
                                )
                                self.store.upsert_edge(file_eid, tid, "tagged")

                    # Extract genuine TODO/FIXME items and real ISO due dates
                    doc_todos, doc_dues = extract_todos_and_due_dates(
                        body_text, ext=ext_l, frontmatter=frontmatter, doc_title=rel_title
                    )
                    for t in doc_todos:
                        if len(todos_found) < 12:
                            todos_found.append(
                                {
                                    "file": rel_title,
                                    "path": str(fpath),
                                    "text": t["text"],
                                    "due_date": t.get("due_date"),
                                }
                            )
                    for d in doc_dues:
                        if len(due_dates_found) < 12:
                            due_dates_found.append(
                                {
                                    "file": rel_title,
                                    "path": str(fpath),
                                    "text": d["text"],
                                    "due_date": d["due_date"],
                                }
                            )

            self.store.update_source_stats(source["id"])

        return {
            "source_id": source["id"],
            "name": source["name"],
            "scanned": scanned,
            "updated": updated,
            "todos": todos_found,
            "due_dates": due_dates_found,
        }

    def scan_all(self) -> list[dict[str, Any]]:
        results = []
        for src in self.store.list_sources():
            if src["enabled"]:
                results.append(self.scan_source(src))
        return results

    def ingest_conversation_turn(self, user_text: str, assistant_text: str, thread_id: str) -> None:
        """Link conversational concepts into the World Map so past thoughts remain navigable."""
        convo_eid = self.store.upsert_entity(
            name=user_text.strip()[:56] + ("..." if len(user_text.strip()) > 56 else ""),
            kind="thought",
            summary=assistant_text.strip()[:220],
            source_ref=f"thread://{thread_id}",
            weight_delta=0.8,
        )
        # Connect to any existing entities mentioned in the user message
        lowered = user_text.lower()
        graph = self.store.get_world_graph(limit_nodes=80)
        for node in graph["nodes"]:
            if node["id"] == convo_eid:
                continue
            n = node["name"].lower()
            if len(n) >= 4 and n in lowered:
                self.store.upsert_edge(convo_eid, node["id"], "references", weight_delta=0.5)

    def start_background_watcher(self, interval_seconds: int = 90) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(interval_seconds):
                try:
                    self.scan_all()
                except Exception:
                    pass

        self._thread = threading.Thread(target=_loop, name="morel-ingestor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
