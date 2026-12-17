"""Modular Truffle-style Apps / Toolboxes + automatic App Selector Router + strict Air-Gap enforcement."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from morel.hardware import profile_hardware
from morel.mcp_bridge import MCPBridge
from morel.store import MorelStore, tokenize

_MCP_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_.+-])@([A-Za-z0-9][A-Za-z0-9._-]*)(?:/[A-Za-z0-9_.-]+)?")
_MCP_GENERIC_WORDS = frozenset(
    {
        "tool", "tools", "server", "mcp", "get", "set", "run", "list", "call", "use",
        "data", "item", "items", "info", "text", "string", "input", "output", "return",
        "returns", "result", "value", "object", "json", "file", "files", "read", "write",
    }
)


@dataclass
class AppTool:
    app_id: str
    name: str
    description: str
    category: str  # "memory" | "workspace" | "system" | "network" | "custom"
    requires_network: bool
    keywords: list[str]
    handler: Callable[[str, dict[str, Any]], dict[str, Any]]
    source: str = "builtin"  # "builtin" | "user-plugin"
    meta: dict[str, Any] = field(default_factory=dict)


class AppRouter:
    """Discovers built-in, user Python (~/.morel/apps/*.py), and stdio MCP apps; auto-routes prompts; enforces Air-Gap."""

    def __init__(self, store: MorelStore, mcp_bridge: MCPBridge | None = None) -> None:
        self.store = store
        self.mcp_bridge = mcp_bridge or MCPBridge(store)
        self._apps: dict[str, AppTool] = {}
        self._register_builtins()
        self.reload_user_plugins()

    def _register_builtins(self) -> None:
        self.register(
            AppTool(
                app_id="world_map",
                name="World Map Search",
                description="Search your indexed local files, notes, entities, and prior conversations in plain language.",
                category="memory",
                requires_network=False,
                keywords=["file", "note", "notes", "folder", "doc", "project", "remember", "find", "search", "map", "wrote", "last", "earlier", "where"],
                handler=self._tool_world_map,
            )
        )
        self.register(
            AppTool(
                app_id="filesystem",
                name="Local Filesystem Reader",
                description="Inspect files and directory listings strictly inside your authorized watched folders.",
                category="workspace",
                requires_network=False,
                keywords=["read", "open", "show file", "list files", "folder", "directory", "readme", "code", "source"],
                handler=self._tool_filesystem,
            )
        )
        self.register(
            AppTool(
                app_id="git_radar",
                name="Git Workspace Radar",
                description="Inspect git branches, recent commits, and uncommitted changes across watched repositories.",
                category="workspace",
                requires_network=False,
                keywords=["git", "commit", "commits", "branch", "diff", "status", "repo", "uncommitted", "changed"],
                handler=self._tool_git_radar,
            )
        )
        self.register(
            AppTool(
                app_id="system_pulse",
                name="Hardware & Appliance Pulse",
                description="Read live local CPU, unified RAM/VRAM, battery/AC power, disk headroom, and active LoRA status.",
                category="system",
                requires_network=False,
                keywords=["hardware", "ram", "memory", "gpu", "cpu", "battery", "power", "disk", "mac", "specs", "dream", "lora", "adapter", "model", "status"],
                handler=self._tool_system_pulse,
            )
        )
        self.register(
            AppTool(
                app_id="memory_teach",
                name="Dream Memory Recorder",
                description="Commit explicit personal facts, preferences, or workflow rules directly into tonight's LoRA Dream queue.",
                category="memory",
                requires_network=False,
                keywords=["remember that", "always ", "from now on", "prefer ", "my name is", "call me", "teach", "never forget"],
                handler=self._tool_memory_teach,
            )
        )
        self.register(
            AppTool(
                app_id="web_search",
                name="Live Web Search",
                description="Query public web knowledge via DuckDuckGo Instant Answer. Strictly blocked when Air-Gap Mode is enabled.",
                category="network",
                requires_network=True,
                keywords=["web", "internet", "online", "search the web", "latest news", "current price", "weather", "lookup online"],
                handler=self._tool_web_search,
            )
        )

    def register(self, app_tool: AppTool) -> None:
        self._apps[app_tool.app_id] = app_tool

    def reload_user_plugins(self) -> int:
        """Load custom Python apps placed in ~/.morel/apps/*.py (Truffle SDK style)."""
        apps_dir = self.store.home_dir / "apps"
        loaded = 0
        for py_file in sorted(apps_dir.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            try:
                spec = importlib.util.spec_from_file_location(f"morel_user_app_{py_file.stem}", py_file)
                if not spec or not spec.loader:
                    continue
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                manifest = getattr(mod, "APP_MANIFEST", None)
                run_fn = getattr(mod, "run", None)
                if isinstance(manifest, dict) and callable(run_fn):
                    app_id = str(manifest.get("id") or py_file.stem)
                    self.register(
                        AppTool(
                            app_id=app_id,
                            name=str(manifest.get("name") or py_file.stem),
                            description=str(manifest.get("description") or "Custom Morel Python app"),
                            category="custom",
                            requires_network=bool(manifest.get("requires_network", False)),
                            keywords=list(manifest.get("keywords") or [py_file.stem]),
                            handler=run_fn,
                            source="user-plugin",
                            meta={"path": str(py_file)},
                        )
                    )
                    loaded += 1
            except Exception:
                continue
        return loaded

    def _build_mcp_app_tools(self) -> dict[str, AppTool]:
        """Build live AppTool wrappers for all configured stdio MCP servers."""
        mcp_tools: dict[str, AppTool] = {}
        for srv in self.mcp_bridge.list_servers():
            if srv.get("source_origin") == "mcp.json" and not srv.get("enabled", True):
                continue
            srv_name = srv["name"]
            app_id = f"mcp:{srv_name}"
            tools_list = list(srv.get("tools") or [])
            tool_names = [str(t.get("name", "")) for t in tools_list if t.get("name")]

            kw_set: list[str] = []
            for cand in [srv_name.lower(), srv_name.lower().replace("-", " "), srv_name.lower().replace("_", " ")]:
                if len(cand) >= 2 and cand not in kw_set:
                    kw_set.append(cand)
            for t in tools_list:
                tname = str(t.get("name") or "").strip().lower()
                if len(tname) >= 3 and tname not in _MCP_GENERIC_WORDS and tname not in kw_set:
                    kw_set.append(tname)
                for tok in tokenize(f"{tname.replace('_', ' ')} {t.get('description', '')}"):
                    if len(tok) >= 4 and tok not in _MCP_GENERIC_WORDS and tok not in kw_set:
                        kw_set.append(tok)
                        if len(kw_set) >= 16:
                            break
                if len(kw_set) >= 16:
                    break

            desc = (
                f"MCP stdio server `{srv_name}` ({len(tool_names)} tool(s): {', '.join(tool_names[:4])})"
                if tool_names
                else f"MCP stdio server `{srv_name}` ({srv.get('command', '')})"
            )

            def _make_handler(name: str) -> Callable[[str, dict[str, Any]], dict[str, Any]]:
                def _handler(prompt: str, _: dict[str, Any]) -> dict[str, Any]:
                    return self.mcp_bridge.invoke_for_prompt(name, prompt)
                return _handler

            mcp_tools[app_id] = AppTool(
                app_id=app_id,
                name=f"MCP: {srv_name}",
                description=desc,
                category="mcp",
                requires_network=bool(srv.get("requires_network", True)),
                keywords=kw_set,
                handler=_make_handler(srv_name),
                source="mcp",
                meta={
                    "server_name": srv_name,
                    "command": srv.get("command", ""),
                    "args": srv.get("args", []),
                    "status": srv.get("status", "configured"),
                    "tool_count": int(srv.get("tool_count") or len(tools_list)),
                    "tools": tools_list,
                    "server_enabled": bool(srv.get("enabled", True)),
                },
            )
        return mcp_tools

    def _is_tool_enabled(self, tool: AppTool) -> bool:
        if tool.source == "mcp":
            default_enabled = bool(tool.meta.get("server_enabled", True))
            return self.store.get_app_enabled(tool.app_id, default=default_enabled)
        return self.store.get_app_enabled(tool.app_id, default=not tool.requires_network)

    def list_apps(self) -> list[dict[str, Any]]:
        air_gapped = bool(self.store.get_setting("air_gapped", True))
        out = []
        for app_id, tool in self._apps.items():
            enabled = self._is_tool_enabled(tool)
            out.append(
                {
                    "id": tool.app_id,
                    "name": tool.name,
                    "description": tool.description,
                    "category": tool.category,
                    "requires_network": tool.requires_network,
                    "enabled": enabled,
                    "blocked_by_airgap": bool(tool.requires_network and air_gapped),
                    "source": tool.source,
                    "keywords": tool.keywords[:6],
                }
            )
        for app_id, tool in self._build_mcp_app_tools().items():
            enabled = self._is_tool_enabled(tool)
            out.append(
                {
                    "id": tool.app_id,
                    "server_name": tool.meta["server_name"],
                    "name": tool.name,
                    "description": tool.description,
                    "category": tool.category,
                    "requires_network": tool.requires_network,
                    "enabled": enabled,
                    "blocked_by_airgap": bool(tool.requires_network and air_gapped),
                    "source": "mcp",
                    "status": tool.meta["status"],
                    "tool_count": tool.meta["tool_count"],
                    "tools": tool.meta["tools"],
                    "keywords": tool.keywords[:6],
                }
            )
        return out

    def select_apps(self, prompt: str, explicit_apps: list[str] | None = None) -> list[AppTool]:
        """Classify a prompt into relevant enabled App & MCP toolboxes (Truffle App Selector)."""
        lowered = prompt.lower()
        air_gapped = bool(self.store.get_setting("air_gapped", True))
        mcp_tools = self._build_mcp_app_tools()
        all_tools: dict[str, AppTool] = {**self._apps, **mcp_tools}
        mcp_by_name: dict[str, str] = {
            t.meta["server_name"].lower(): aid for aid, t in mcp_tools.items()
        }

        chosen: list[AppTool] = []
        seen: set[str] = set()

        def _resolve_id(raw_id: str) -> str | None:
            if raw_id in all_tools:
                return raw_id
            low = raw_id.strip().lower()
            if low in mcp_by_name:
                return mcp_by_name[low]
            if f"mcp:{low}" in all_tools:
                return f"mcp:{low}"
            for aid in all_tools:
                if aid.lower() == low:
                    return aid
            return None

        def _try_add(raw_id: str) -> None:
            app_id = _resolve_id(raw_id)
            if not app_id or app_id in seen:
                return
            tool = all_tools[app_id]
            if not self._is_tool_enabled(tool):
                return
            seen.add(app_id)
            chosen.append(tool)

        # 1. Explicit @<server_name> or @<app_id> mentions in prompt take top priority
        for mention in _MCP_MENTION_RE.findall(prompt):
            _try_add(mention.rstrip("."))

        # 2. Explicit app IDs passed by caller
        if explicit_apps:
            for aid in explicit_apps:
                _try_add(aid)

        # 3. Keyword auto-routing for built-in & user-plugin apps
        for app_id, tool in self._apps.items():
            if any(kw in lowered for kw in tool.keywords):
                _try_add(app_id)

        # 4. Word-boundary auto-routing for enabled MCP servers
        for app_id, tool in mcp_tools.items():
            if app_id in seen:
                continue
            srv_name = tool.meta["server_name"].lower()
            tool_names = [str(t.get("name", "")).lower() for t in tool.meta.get("tools", []) if t.get("name")]
            strong_keys = [srv_name] + [tn for tn in tool_names if len(tn) >= 3]
            if any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(k)}(?![A-Za-z0-9_])", lowered) for k in strong_keys):
                _try_add(app_id)
                continue
            # Only auto-route on softer description keywords when not blocked by Air-Gap
            if not (tool.requires_network and air_gapped):
                if any(re.search(rf"\b{re.escape(kw)}\b", lowered) for kw in tool.keywords):
                    _try_add(app_id)

        # Always include world_map lightly if user has indexed documents so context stays grounded
        if "world_map" not in seen and self.store.summary_counts().get("documents", 0) > 0:
            _try_add("world_map")

        return chosen[:4]

    def select_explicit_apps(
        self, prompt: str, explicit_apps: list[str] | None = None
    ) -> list[AppTool]:
        """Return ONLY apps explicitly requested via `explicit_apps` or `@<app_or_server>` mention in `prompt`."""
        mcp_tools = self._build_mcp_app_tools()
        all_tools: dict[str, AppTool] = {**self._apps, **mcp_tools}
        mcp_by_name: dict[str, str] = {
            t.meta["server_name"].lower(): aid for aid, t in mcp_tools.items()
        }

        chosen: list[AppTool] = []
        seen: set[str] = set()

        def _resolve_id(raw_id: str) -> str | None:
            if raw_id in all_tools:
                return raw_id
            low = raw_id.strip().lower()
            if low in mcp_by_name:
                return mcp_by_name[low]
            if f"mcp:{low}" in all_tools:
                return f"mcp:{low}"
            for aid in all_tools:
                if aid.lower() == low:
                    return aid
            return None

        def _try_add(raw_id: str) -> None:
            app_id = _resolve_id(raw_id)
            if not app_id or app_id in seen:
                return
            tool = all_tools[app_id]
            if not self._is_tool_enabled(tool):
                return
            seen.add(app_id)
            chosen.append(tool)

        for mention in _MCP_MENTION_RE.findall(prompt):
            _try_add(mention.rstrip("."))

        if explicit_apps:
            for aid in explicit_apps:
                _try_add(aid)

        return chosen[:4]

    def _run_tool_list(
        self, selected: list[AppTool], prompt: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        air_gapped = bool(self.store.get_setting("air_gapped", True))
        executions: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []

        for tool in selected:
            if tool.requires_network and air_gapped:
                target = f"mcp://{tool.meta['server_name']}" if tool.source == "mcp" else tool.name
                self.store.log_network_event(
                    target=target,
                    app_id=tool.app_id,
                    allowed=False,
                    reason="Blocked by Air-Gap Mode",
                )
                executions.append(
                    {
                        "app_id": tool.app_id,
                        "name": tool.name,
                        "source": tool.source,
                        "status": "blocked_airgap",
                        "summary": "Blocked by verifiable Air-Gap Mode (zero outbound traffic).",
                        "output": {"blocked": True, "reason": "Air-Gap Mode is active."},
                    }
                )
                continue

            try:
                res = tool.handler(prompt, {"air_gapped": air_gapped})
                if res.get("skip"):
                    continue
                if res.get("blocked_by_airgap"):
                    executions.append(
                        {
                            "app_id": tool.app_id,
                            "name": tool.name,
                            "source": tool.source,
                            "status": "blocked_airgap",
                            "summary": str(res.get("summary", "Blocked by Air-Gap Mode.")),
                            "output": res.get("data", {"blocked": True}),
                        }
                    )
                    continue
                executions.append(
                    {
                        "app_id": tool.app_id,
                        "name": tool.name,
                        "source": tool.source,
                        "status": "ok",
                        "summary": str(res.get("summary", "Executed")),
                        "output": res.get("data", res),
                    }
                )
                for cit in res.get("citations", []):
                    citations.append(cit)
            except Exception as exc:
                executions.append(
                    {
                        "app_id": tool.app_id,
                        "name": tool.name,
                        "source": tool.source,
                        "status": "error",
                        "summary": f"Error: {exc}",
                        "output": {"error": str(exc)},
                    }
                )
        return executions, citations

    def execute_selected(
        self, prompt: str, explicit_apps: list[str] | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Run selected apps and return (tool_executions, citations)."""
        selected = self.select_apps(prompt, explicit_apps=explicit_apps)
        return self._run_tool_list(selected, prompt)

    def execute_explicit(
        self, prompt: str, explicit_apps: list[str] | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Run deterministic pre-grounding strictly for explicit `explicit_apps` or `@mention` tools."""
        selected = self.select_explicit_apps(prompt, explicit_apps=explicit_apps)
        if not selected:
            return [], []
        return self._run_tool_list(selected, prompt)

    def build_tool_specs(self) -> list[dict[str, Any]]:
        """Build structured specifications of all enabled Apps and stdio MCP tools for ReActAgent."""
        air_gapped = bool(self.store.get_setting("air_gapped", True))
        specs: list[dict[str, Any]] = []

        for app_id, tool in self._apps.items():
            if not self._is_tool_enabled(tool):
                continue
            specs.append(
                {
                    "app": app_id,
                    "name": tool.name,
                    "source": tool.source,
                    "description": tool.description,
                    "requires_network": tool.requires_network,
                    "blocked_by_airgap": bool(tool.requires_network and air_gapped),
                    "tools": [],
                }
            )

        for app_id, tool in self._build_mcp_app_tools().items():
            if not self._is_tool_enabled(tool):
                continue
            raw_tools = list(tool.meta.get("tools") or [])
            compact_tools: list[dict[str, Any]] = []
            for t in raw_tools[:16]:
                schema = t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else {}
                props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
                req = schema.get("required") if isinstance(schema.get("required"), list) else []
                compact_tools.append(
                    {
                        "name": str(t.get("name") or ""),
                        "description": str(t.get("description") or "")[:160],
                        "params": {
                            k: (v.get("type", "any") if isinstance(v, dict) else "any")
                            for k, v in list(props.items())[:8]
                        },
                        "required": list(req)[:8],
                    }
                )
            specs.append(
                {
                    "app": app_id,
                    "server_name": tool.meta["server_name"],
                    "name": tool.name,
                    "source": "mcp",
                    "description": tool.description,
                    "requires_network": tool.requires_network,
                    "blocked_by_airgap": bool(tool.requires_network and air_gapped),
                    "tools": compact_tools,
                }
            )
        return specs

    def format_tool_specs_prompt(self) -> str:
        """Render concise, token-efficient ReAct tool documentation for the system prompt."""
        specs = self.build_tool_specs()
        if not specs:
            return ""
        lines: list[str] = [
            "Available Local Apps & MCP Tools (invoke ONLY when you need real local data/actions):",
        ]
        for sp in specs:
            air_note = " [AIR-GAP BLOCKED]" if sp.get("blocked_by_airgap") else ""
            if sp["source"] == "mcp":
                srv = sp.get("server_name") or sp["app"]
                tlist = sp.get("tools") or []
                if tlist:
                    sub_parts = []
                    for t in tlist[:8]:
                        p_str = ", ".join(f"{k}:{tp}" for k, tp in (t.get("params") or {}).items())
                        sub_parts.append(f"{t['name']}({p_str})" if p_str else t["name"])
                    lines.append(
                        f"- app=\"{sp['app']}\" (or \"{srv}\"){air_note}: {sp['description']} | tools: {'; '.join(sub_parts)}"
                    )
                else:
                    lines.append(f"- app=\"{sp['app']}\" (or \"{srv}\"){air_note}: {sp['description']}")
            else:
                lines.append(f"- app=\"{sp['app']}\"{air_note}: {sp['description']}")
        return "\n".join(lines)

    def _resolve_tool_target(
        self, raw_app: str, raw_tool: str
    ) -> tuple[AppTool | None, str]:
        """Resolve `(AppTool, optional_mcp_tool_name)` from flexible `<tool_call>` fields."""
        mcp_tools = self._build_mcp_app_tools()
        all_tools: dict[str, AppTool] = {**self._apps, **mcp_tools}
        mcp_by_name: dict[str, str] = {
            t.meta["server_name"].lower(): aid for aid, t in mcp_tools.items()
        }

        cand_app = (raw_app or "").strip().lstrip("@")
        cand_tool = (raw_tool or "").strip()

        # Support combined "server/tool" or "mcp:server/tool" in `app`
        if "/" in cand_app and not cand_tool:
            cand_app, cand_tool = cand_app.split("/", 1)
        elif "." in cand_app and cand_app not in all_tools and not cand_tool:
            left, right = cand_app.split(".", 1)
            if left.lower() in mcp_by_name or f"mcp:{left.lower()}" in all_tools:
                cand_app, cand_tool = left, right

        def _match_id(val: str) -> AppTool | None:
            if not val:
                return None
            if val in all_tools:
                return all_tools[val]
            low = val.lower()
            if low in mcp_by_name:
                return all_tools[mcp_by_name[low]]
            if f"mcp:{low}" in all_tools:
                return all_tools[f"mcp:{low}"]
            for aid, t in all_tools.items():
                if aid.lower() == low or t.name.lower() == low:
                    return t
            return None

        matched = _match_id(cand_app)
        if matched is not None:
            return matched, cand_tool

        # Fallback: maybe model put the app id or MCP tool name into `tool`
        matched_from_tool = _match_id(cand_tool)
        if matched_from_tool is not None:
            return matched_from_tool, ""

        search_tool_name = (cand_tool or cand_app).lower()
        if search_tool_name:
            for t in mcp_tools.values():
                if not self._is_tool_enabled(t):
                    continue
                for sub in t.meta.get("tools") or []:
                    if str(sub.get("name") or "").lower() == search_tool_name:
                        return t, str(sub["name"])

        return None, cand_tool

    def execute_tool_call(
        self, call_spec: dict[str, Any], fallback_prompt: str = ""
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Execute a single structured ReAct `<tool_call>` dictionary with strict Air-Gap & audit enforcement."""
        air_gapped = bool(self.store.get_setting("air_gapped", True))
        raw_app = str(
            call_spec.get("app")
            or call_spec.get("server")
            or call_spec.get("app_id")
            or call_spec.get("name")
            or ""
        ).strip()
        raw_tool = str(call_spec.get("tool") or call_spec.get("tool_name") or "").strip()
        raw_args = call_spec.get("args")
        if not isinstance(raw_args, dict):
            raw_args = call_spec.get("arguments") if isinstance(call_spec.get("arguments"), dict) else {}

        query_val = (
            call_spec.get("query")
            or call_spec.get("prompt")
            or call_spec.get("input")
            or raw_args.get("query")
            or raw_args.get("prompt")
            or raw_args.get("path")
            or ""
        )
        effective_query = str(query_val).strip() or fallback_prompt.strip()

        target_tool, sub_tool = self._resolve_tool_target(raw_app, raw_tool)
        if target_tool is None:
            requested = raw_app or raw_tool or "unknown"
            return (
                {
                    "app_id": requested,
                    "name": requested,
                    "source": "unknown",
                    "status": "error",
                    "summary": f"Unknown tool or app `{requested}`.",
                    "output": {
                        "error": f"App or MCP tool `{requested}` is not registered.",
                        "available_apps": [s["app"] for s in self.build_tool_specs()],
                    },
                },
                [],
            )

        # Strict Air-Gap check BEFORE executing any network-requiring App or MCP server
        if target_tool.requires_network and air_gapped:
            audit_target = (
                f"mcp://{target_tool.meta['server_name']}"
                if target_tool.source == "mcp"
                else target_tool.name
            )
            self.store.log_network_event(
                target=audit_target,
                app_id=target_tool.app_id,
                allowed=False,
                reason="Blocked by Air-Gap Mode (ReAct Agent)",
            )
            return (
                {
                    "app_id": target_tool.app_id,
                    "name": target_tool.name,
                    "source": target_tool.source,
                    "status": "blocked_airgap",
                    "summary": "Blocked by verifiable Air-Gap Mode (zero outbound traffic).",
                    "output": {"blocked": True, "reason": "Air-Gap Mode is active."},
                },
                [],
            )

        try:
            if target_tool.source == "mcp":
                return self._execute_mcp_tool_call(
                    target_tool,
                    sub_tool=sub_tool,
                    query=effective_query,
                    args=dict(raw_args),
                )

            ctx = {
                "air_gapped": air_gapped,
                "explicit_call": True,
                "tool": sub_tool,
                "args": dict(raw_args),
            }
            res = target_tool.handler(effective_query, ctx)
            if res.get("blocked_by_airgap"):
                return (
                    {
                        "app_id": target_tool.app_id,
                        "name": target_tool.name,
                        "source": target_tool.source,
                        "status": "blocked_airgap",
                        "summary": str(res.get("summary", "Blocked by Air-Gap Mode.")),
                        "output": res.get("data", {"blocked": True}),
                    },
                    [],
                )
            if res.get("skip"):
                return (
                    {
                        "app_id": target_tool.app_id,
                        "name": target_tool.name,
                        "source": target_tool.source,
                        "status": "ok",
                        "summary": f"No matching results in {target_tool.name} for `{effective_query[:80]}`",
                        "output": {"hits": [], "query": effective_query},
                    },
                    [],
                )
            cits = list(res.get("citations") or [])
            return (
                {
                    "app_id": target_tool.app_id,
                    "name": target_tool.name,
                    "source": target_tool.source,
                    "status": "ok",
                    "summary": str(res.get("summary", "Executed")),
                    "output": res.get("data", res),
                },
                cits,
            )
        except Exception as exc:
            return (
                {
                    "app_id": target_tool.app_id,
                    "name": target_tool.name,
                    "source": target_tool.source,
                    "status": "error",
                    "summary": f"Error: {exc}",
                    "output": {"error": str(exc)},
                },
                [],
            )

    def _execute_mcp_tool_call(
        self,
        app_tool: AppTool,
        *,
        sub_tool: str,
        query: str,
        args: dict[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Execute a structured ReAct MCP tool call using explicit `tool` + `args` when supplied."""
        srv_name = str(app_tool.meta["server_name"])
        if sub_tool or args:
            server = self.mcp_bridge.get_server(srv_name)
            tools = list((server or {}).get("tools") or [])
            if not tools:
                probe = self.mcp_bridge.probe_server(srv_name)
                if probe.get("blocked_by_airgap"):
                    return (
                        {
                            "app_id": app_tool.app_id,
                            "name": app_tool.name,
                            "source": "mcp",
                            "status": "blocked_airgap",
                            "summary": str(probe.get("error") or "Blocked by Air-Gap Mode."),
                            "output": {"blocked": True, "reason": probe.get("error")},
                        },
                        [],
                    )
                if not probe.get("ok"):
                    raise RuntimeError(str(probe.get("error") or f"Failed to probe MCP server `{srv_name}`"))
                tools = list(probe.get("tools") or [])

            chosen = None
            if sub_tool:
                chosen = next((t for t in tools if str(t.get("name", "")).lower() == sub_tool.lower()), None)
            if chosen is None and len(tools) == 1:
                chosen = tools[0]

            if chosen is not None:
                call_args = dict(args)
                schema = chosen.get("inputSchema") if isinstance(chosen.get("inputSchema"), dict) else {}
                props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
                required_keys = (
                    schema.get("required") if isinstance(schema.get("required"), list) else []
                )
                if props:
                    # Remap mismatched single-string arg keys (e.g. {"message": "x"} -> {"query": "x"}) when schema specifies a required string param
                    missing_req_strings = [
                        rk
                        for rk in required_keys
                        if rk not in call_args
                        and isinstance(props.get(rk), dict)
                        and props[rk].get("type", "string") == "string"
                    ]
                    if len(missing_req_strings) == 1:
                        target_rk = missing_req_strings[0]
                        extra_str_vals = [
                            str(v)
                            for k, v in call_args.items()
                            if k not in props and isinstance(v, str) and v.strip()
                        ]
                        if extra_str_vals:
                            call_args[target_rk] = extra_str_vals[0]
                        elif query:
                            call_args[target_rk] = query

                if not call_args and query:
                    for pref in ("query", "prompt", "text", "message", "input", "q", "content", "path", "value"):
                        if pref in props:
                            call_args[pref] = query
                            break
                    if not call_args:
                        for k, spec in props.items():
                            if isinstance(spec, dict) and spec.get("type", "string") == "string":
                                call_args[k] = query
                                break

                call_res = self.mcp_bridge.call_tool(srv_name, chosen["name"], arguments=call_args)
                if call_res.get("blocked_by_airgap"):
                    return (
                        {
                            "app_id": app_tool.app_id,
                            "name": app_tool.name,
                            "source": "mcp",
                            "status": "blocked_airgap",
                            "summary": str(call_res.get("error") or "Blocked by Air-Gap Mode."),
                            "output": {"blocked": True, "reason": call_res.get("error")},
                        },
                        [],
                    )
                if not call_res.get("ok"):
                    raise RuntimeError(str(call_res.get("error") or f"MCP `{chosen['name']}` failed"))
                text = str(call_res.get("text") or "")
                cits = (
                    [
                        {
                            "kind": "mcp",
                            "title": f"{srv_name}:{chosen['name']}",
                            "path": f"mcp://{srv_name}/{chosen['name']}",
                            "score": 1.0,
                            "snippet": text[:200],
                        }
                    ]
                    if text
                    else []
                )
                return (
                    {
                        "app_id": app_tool.app_id,
                        "name": app_tool.name,
                        "source": "mcp",
                        "status": "ok",
                        "summary": f"MCP `{srv_name}` → `{chosen['name']}` returned {len(text)} chars",
                        "output": {
                            "server": srv_name,
                            "tool": chosen["name"],
                            "arguments": call_args,
                            "text": text[:2000],
                            "result": call_res.get("result"),
                        },
                    },
                    cits,
                )

        # Natural-language prompt routing fallback via MCPBridge
        prompt_for_mcp = f"@{srv_name}/{sub_tool} {query}".strip() if sub_tool else query
        res = self.mcp_bridge.invoke_for_prompt(srv_name, prompt_for_mcp)
        if res.get("blocked_by_airgap"):
            return (
                {
                    "app_id": app_tool.app_id,
                    "name": app_tool.name,
                    "source": "mcp",
                    "status": "blocked_airgap",
                    "summary": str(res.get("summary", "Blocked by Air-Gap Mode.")),
                    "output": res.get("data", {"blocked": True}),
                },
                [],
            )
        return (
            {
                "app_id": app_tool.app_id,
                "name": app_tool.name,
                "source": "mcp",
                "status": "ok",
                "summary": str(res.get("summary", "Executed")),
                "output": res.get("data", res),
            },
            list(res.get("citations") or []),
        )

    # ---------- Built-in Tool Implementations ----------

    def _tool_world_map(self, prompt: str, _: dict[str, Any]) -> dict[str, Any]:
        hits = self.store.search_world(prompt, limit=6)
        if not hits:
            return {"skip": True}
        cits = [
            {
                "kind": h["kind"],
                "title": h["title"],
                "path": h["path"],
                "score": h["score"],
                "snippet": h["snippet"][:200],
            }
            for h in hits
        ]
        return {
            "summary": f"Found {len(hits)} grounded item(s) in your World Map",
            "data": {"hits": hits},
            "citations": cits,
        }

    def _tool_filesystem(self, prompt: str, ctx: dict[str, Any]) -> dict[str, Any]:
        sources = [s for s in self.store.list_sources() if s["enabled"]]
        if not sources:
            return {
                "summary": "No watched folders attached yet",
                "data": {"sources": [], "hint": "Attach a local folder on the Map tab or via `morel watch <path>`."},
            }
        # Check if prompt or structured args mention a specific filename present in watched roots
        matched_files: list[dict[str, Any]] = []
        seen_paths: set[str] = set()
        tokens = set(re.findall(r"[A-Za-z0-9_.\-/]{2,}", prompt))
        args = ctx.get("args") if isinstance(ctx, dict) and isinstance(ctx.get("args"), dict) else {}
        for key in ("path", "file", "filename"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                tokens.add(val.strip())
        for src in sources:
            root = Path(src["path"])
            if not root.exists():
                continue
            for tok in tokens:
                candidate = (root / tok).resolve()
                try:
                    candidate.relative_to(root.resolve())
                except ValueError:
                    continue
                c_str = str(candidate)
                if c_str in seen_paths:
                    continue
                if candidate.is_file() and candidate.stat().st_size < 128_000:
                    seen_paths.add(c_str)
                    matched_files.append(
                        {
                            "path": c_str,
                            "content": candidate.read_text(errors="ignore")[:2500],
                        }
                    )
        listing = [{"name": s["name"], "path": s["path"], "documents": s["doc_count"]} for s in sources]
        return {
            "summary": f"{len(sources)} watched folder(s)" + (f", read {len(matched_files)} file(s)" if matched_files else ""),
            "data": {"watched_sources": listing, "files": matched_files},
            "citations": [
                {"kind": "file", "title": Path(f["path"]).name, "path": f["path"], "score": 1.0, "snippet": f["content"][:180]}
                for f in matched_files
            ],
        }

    def _tool_git_radar(self, prompt: str, _: dict[str, Any]) -> dict[str, Any]:
        sources = [s for s in self.store.list_sources() if s["enabled"]]
        repos: list[dict[str, Any]] = []
        for src in sources:
            root = Path(src["path"])
            if not (root / ".git").exists():
                continue
            try:
                branch = subprocess.run(
                    ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
                    capture_output=True, text=True, timeout=2.0, check=False,
                ).stdout.strip()
                status = subprocess.run(
                    ["git", "-C", str(root), "status", "--short"],
                    capture_output=True, text=True, timeout=2.0, check=False,
                ).stdout.strip()
                log = subprocess.run(
                    ["git", "-C", str(root), "log", "-n", "5", "--oneline"],
                    capture_output=True, text=True, timeout=2.0, check=False,
                ).stdout.strip()
                repos.append(
                    {
                        "name": src["name"],
                        "path": str(root),
                        "branch": branch or "unknown",
                        "dirty_files": [line for line in status.splitlines() if line.strip()][:20],
                        "recent_commits": [line for line in log.splitlines() if line.strip()],
                    }
                )
            except Exception:
                continue
        if not repos:
            return {"summary": "No git repositories inside watched folders", "data": {"repos": []}}
        return {
            "summary": f"Inspected {len(repos)} local git repo(s)",
            "data": {"repos": repos},
        }

    def _tool_system_pulse(self, prompt: str, _: dict[str, Any]) -> dict[str, Any]:
        hw = profile_hardware()
        adapter = self.store.get_active_adapter()
        counts = self.store.summary_counts()
        return {
            "summary": f"{hw.accelerator_name} · {hw.total_ram_gb} GB RAM · {'AC Power' if hw.on_ac_power else 'Battery'}",
            "data": {
                "accelerator": hw.accelerator_name,
                "total_ram_gb": hw.total_ram_gb,
                "available_ram_gb": hw.available_ram_gb,
                "on_ac_power": hw.on_ac_power,
                "battery_percent": hw.battery_percent,
                "preferred_backend": hw.preferred_backend,
                "dream_backend": hw.dream_backend,
                "active_model": self.store.get_setting("active_model_path"),
                "active_adapter": adapter["name"] if adapter else "Frozen Base Model (no Dream adapter yet)",
                "counts": counts,
            },
        }

    def _tool_memory_teach(self, prompt: str, _: dict[str, Any]) -> dict[str, Any]:
        clean = prompt.strip()
        ex = self.store.add_dream_example(
            user_prompt="What personal preference or fact should you remember about me?",
            assistant_response=f"Understood and remembered: {clean}",
            source="convo-teach",
            system_note="Explicit user instruction captured during conversation.",
        )
        self.store.upsert_entity(
            name=clean[:64],
            kind="preference",
            summary=clean,
            source_ref=f"dream://{ex['id']}",
            weight_delta=1.5,
        )
        return {
            "summary": f"Queued personal memory {ex['id']} for tonight's LoRA Dream",
            "data": {"dream_example_id": ex["id"], "captured": clean},
        }

    def _tool_web_search(self, prompt: str, _: dict[str, Any]) -> dict[str, Any]:
        # Only executes when air_gapped == False (checked in execute_selected)
        self.store.log_network_event(
            target="https://api.duckduckgo.com/",
            app_id="web_search",
            allowed=True,
            reason="User enabled web_search with Air-Gap OFF",
        )
        resp = httpx.get(
            "https://api.duckduckgo.com/",
            params={"q": prompt[:200], "format": "json", "no_html": "1", "skip_disambig": "1"},
            timeout=6.0,
        )
        payload = resp.json() if resp.status_code == 200 else {}
        abstract = payload.get("AbstractText") or ""
        related = [
            {"text": r.get("Text", ""), "url": r.get("FirstURL", "")}
            for r in payload.get("RelatedTopics", [])[:5]
            if isinstance(r, dict) and r.get("Text")
        ]
        return {
            "summary": "Live DuckDuckGo lookup completed" if (abstract or related) else "No instant web summary returned",
            "data": {"abstract": abstract, "source_url": payload.get("AbstractURL", ""), "related": related},
        }
