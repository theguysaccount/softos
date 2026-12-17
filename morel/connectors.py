"""Safe, non-invasive local source auto-discovery (Obsidian vaults, ~/Notes, ~/Documents, local git repos)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from morel.store import MorelStore

_SKIP_DIRS = frozenset(
    {
        "Library",
        "Applications",
        "Movies",
        "Music",
        "Pictures",
        "Public",
        "Downloads",
        "Sites",
        "OrbStack",
        "Parallels",
        "VirtualBox VMs",
        "node_modules",
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "dist",
        "build",
        "target",
        "Pods",
        "go",
    }
)

_KIND_PRIORITY = {
    "obsidian": 0,
    "notes": 1,
    "documents": 2,
    "git": 3,
}


def _quick_file_count(directory: Path, cap: int = 200) -> int:
    """Count immediate non-hidden files/folders safely without deep traversal."""
    count = 0
    try:
        with os.scandir(directory) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                if entry.is_file(follow_symlinks=False):
                    count += 1
                    if count >= cap:
                        break
    except (PermissionError, OSError):
        return 0
    return count


def _discover_obsidian_registry_vaults() -> list[Path]:
    """Read Obsidian's own desktop registry if present, returning only vaults that genuinely exist."""
    cfg_candidates = [
        Path.home() / "Library" / "Application Support" / "obsidian" / "obsidian.json",
        Path.home() / ".config" / "obsidian" / "obsidian.json",
    ]
    found: list[Path] = []
    for cfg in cfg_candidates:
        if not cfg.is_file():
            continue
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
        except Exception:
            continue
        vaults = data.get("vaults") if isinstance(data, dict) else None
        if not isinstance(vaults, dict):
            continue
        for meta in vaults.values():
            if not isinstance(meta, dict):
                continue
            raw_path = meta.get("path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                continue
            try:
                vp = Path(raw_path).expanduser().resolve()
                if vp.is_dir() and (vp / ".obsidian").is_dir():
                    found.append(vp)
            except (PermissionError, OSError):
                continue
    return found


def discover_suggested_sources(
    store: MorelStore | None = None,
    home_dir: Path | None = None,
    max_results: int = 20,
) -> list[dict[str, Any]]:
    """Safely scan home directory (depth <= 2) for real Obsidian vaults, ~/Notes, ~/Documents, and local git repos."""
    base = Path(home_dir).expanduser().resolve() if home_dir is not None else Path.home().resolve()
    if not base.is_dir():
        return []

    watched_paths: set[str] = set()
    if store is not None:
        for src in store.list_sources():
            try:
                watched_paths.add(str(Path(src["path"]).expanduser().resolve()))
            except OSError:
                watched_paths.add(str(src["path"]))

    seen: dict[str, dict[str, Any]] = {}

    def _add(path: Path, kind: str, reason: str) -> None:
        try:
            resolved = path.resolve()
            if not resolved.is_dir():
                return
            st = resolved.stat()
        except (PermissionError, OSError):
            return
        key = str(resolved)
        prev = seen.get(key)
        if prev is not None:
            # Keep higher-priority kind (e.g. obsidian vault inside a git repo stays obsidian)
            if _KIND_PRIORITY.get(kind, 99) >= _KIND_PRIORITY.get(prev["kind"], 99):
                return
        seen[key] = {
            "name": resolved.name or key,
            "path": key,
            "kind": kind,
            "reason": reason,
            "file_count_hint": _quick_file_count(resolved),
            "already_watched": key in watched_paths,
            "mtime": round(st.st_mtime, 3),
        }

    # 1. Check Obsidian desktop registry only when scanning the real user home
    if home_dir is None:
        for vp in _discover_obsidian_registry_vaults():
            _add(vp, "obsidian", "Obsidian vault (.obsidian detected)")

    # 2. Check standard personal folders at depth 1
    for folder_name, kind, reason in [
        ("Notes", "notes", "Local personal notes folder"),
        ("Documents", "documents", "Local documents folder"),
    ]:
        cand = base / folder_name
        try:
            if cand.is_dir() and not cand.is_symlink():
                if (cand / ".obsidian").is_dir():
                    _add(cand, "obsidian", "Obsidian vault (.obsidian detected)")
                else:
                    _add(cand, kind, reason)
        except (PermissionError, OSError):
            pass

    # 3. Non-invasive bounded scan at depth 1 and depth 2 under base
    depth1_dirs: list[Path] = []
    try:
        with os.scandir(base) as it:
            for entry in it:
                name = entry.name
                if name.startswith(".") or name in _SKIP_DIRS:
                    continue
                try:
                    if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                d1 = Path(entry.path)
                depth1_dirs.append(d1)
                try:
                    if (d1 / ".obsidian").is_dir():
                        _add(d1, "obsidian", "Obsidian vault (.obsidian detected)")
                    elif (d1 / ".git").exists():
                        _add(d1, "git", "Local git repository")
                except (PermissionError, OSError):
                    continue
    except (PermissionError, OSError):
        pass

    git_found_depth2 = 0
    for d1 in sorted(depth1_dirs, key=lambda p: p.name.lower()):
        # Do not descend inside a directory that is already a git repo or obsidian vault
        try:
            if (d1 / ".obsidian").is_dir() or (d1 / ".git").exists():
                continue
        except (PermissionError, OSError):
            continue

        try:
            with os.scandir(d1) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith(".") or name in _SKIP_DIRS:
                        continue
                    try:
                        if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                            continue
                    except OSError:
                        continue
                    d2 = Path(entry.path)
                    try:
                        if (d2 / ".obsidian").is_dir():
                            _add(d2, "obsidian", "Obsidian vault (.obsidian detected)")
                        elif (d2 / ".git").exists() and git_found_depth2 < 24:
                            _add(d2, "git", "Local git repository")
                            git_found_depth2 += 1
                    except (PermissionError, OSError):
                        continue
        except (PermissionError, OSError):
            continue

    items = list(seen.values())
    items.sort(key=lambda x: (_KIND_PRIORITY.get(x["kind"], 99), -float(x.get("mtime") or 0.0), x["name"].lower()))
    return items[:max_results]
