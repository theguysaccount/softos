"""Dependency-light JSON-RPC 2.0 over stdio MCP client bridge with strict timeouts and Air-Gap enforcement."""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from morel import __version__
from morel.store import MorelStore, tokenize

DEFAULT_TIMEOUT_SECONDS = 5.0
MCP_PROTOCOL_VERSION = "2024-11-05"

_PROMPT_PARAM_PREFS = (
    "query",
    "prompt",
    "text",
    "message",
    "input",
    "q",
    "content",
    "search",
    "topic",
    "value",
    "arg",
    "path",
)


def _extract_mcp_text(result: Any) -> str:
    """Extract human-readable text from a standard MCP tools/call result payload."""
    if isinstance(result, str):
        return result
    if not isinstance(result, dict):
        return json.dumps(result, ensure_ascii=False)
    content = result.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif "data" in item:
                    parts.append(str(item["data"]))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        joined = "\n".join(p for p in parts if p)
        if joined:
            return joined
    if "structuredContent" in result:
        return json.dumps(result["structuredContent"], ensure_ascii=False)
    return json.dumps(result, ensure_ascii=False)


class _StdioRPCClient:
    """Short-lived JSON-RPC 2.0 over stdio session supporting newline-delimited and Content-Length framing."""

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.command = command
        self.args = list(args or [])
        self.env = dict(env or {})
        self.timeout = max(0.5, float(timeout))
        self._proc: subprocess.Popen[bytes] | None = None
        self._inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stderr_lines: list[str] = []
        self._next_id = 1

    def __enter__(self) -> _StdioRPCClient:
        merged_env = os.environ.copy()
        for k, v in self.env.items():
            merged_env[str(k)] = str(v)
        self._proc = subprocess.Popen(
            [self.command, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=merged_env,
            bufsize=0,
        )
        t_out = threading.Thread(target=self._stdout_reader, name="morel-mcp-stdout", daemon=True)
        t_err = threading.Thread(target=self._stderr_reader, name="morel-mcp-stderr", daemon=True)
        t_out.start()
        t_err.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=0.15)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=0.3)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.2)
                except Exception:
                    pass

    def _stdout_reader(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            self._inbox.put(None)
            return
        stream = proc.stdout
        try:
            while True:
                line = stream.readline()
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.lower().startswith(b"content-length:"):
                    try:
                        length = int(stripped.split(b":", 1)[1].strip())
                    except ValueError:
                        continue
                    # Consume headers until empty line
                    while True:
                        hdr = stream.readline()
                        if not hdr or hdr in (b"\r\n", b"\n"):
                            break
                    if length > 0:
                        body = stream.read(length)
                        if not body:
                            break
                        try:
                            msg = json.loads(body.decode("utf-8", errors="ignore"))
                            if isinstance(msg, dict):
                                self._inbox.put(msg)
                        except json.JSONDecodeError:
                            continue
                    continue
                if stripped.startswith(b"{"):
                    try:
                        msg = json.loads(stripped.decode("utf-8", errors="ignore"))
                        if isinstance(msg, dict):
                            self._inbox.put(msg)
                    except json.JSONDecodeError:
                        continue
        except Exception:
            pass
        finally:
            self._inbox.put(None)

    def _stderr_reader(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            total = 0
            for raw in proc.stderr:
                text = raw.decode("utf-8", errors="ignore").rstrip()
                if text and total < 4096:
                    self._stderr_lines.append(text)
                    total += len(text)
        except Exception:
            pass

    @property
    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_lines[-8:])

    def _send(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("MCP stdio process is not running")
        data = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        self._proc.stdin.write(data)
        self._proc.stdin.flush()

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)

    def request(self, method: str, params: dict[str, Any] | None = None, deadline: float | None = None) -> Any:
        req_id = self._next_id
        self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)

        end_at = deadline if deadline is not None else (time.monotonic() + self.timeout)
        while True:
            remaining = end_at - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"MCP request `{method}` timed out after {self.timeout:.1f}s")
            try:
                incoming = self._inbox.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError(f"MCP request `{method}` timed out after {self.timeout:.1f}s") from exc

            if incoming is None:
                detail = f" ({self.stderr_tail})" if self.stderr_tail else ""
                raise RuntimeError(f"MCP server closed stdout before replying to `{method}`{detail}")

            if incoming.get("id") != req_id:
                # Server-initiated notification or unrelated message
                continue

            if "error" in incoming and incoming["error"] is not None:
                err = incoming["error"]
                if isinstance(err, dict):
                    raise RuntimeError(f"MCP error {err.get('code', '')}: {err.get('message', err)}")
                raise RuntimeError(f"MCP error: {err}")
            return incoming.get("result")

    def initialize(self, deadline: float) -> dict[str, Any]:
        result = self.request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "morel", "version": __version__},
            },
            deadline=deadline,
        )
        self.notify("notifications/initialized", {})
        return result if isinstance(result, dict) else {}


class MCPBridge:
    """Manages stdio MCP servers configured in SQLite store and/or ~/.morel/mcp.json."""

    def __init__(self, store: MorelStore, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        self.store = store
        self.timeout_seconds = max(0.5, float(timeout_seconds))
        self._ephemeral_state: dict[str, dict[str, Any]] = {}

    @property
    def mcp_json_path(self) -> Path:
        return self.store.home_dir / "mcp.json"

    def load_json_config(self) -> dict[str, dict[str, Any]]:
        """Read standard {\"mcpServers\": {...}} from ~/.morel/mcp.json if present."""
        path = self.mcp_json_path
        if not path.is_file():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        servers_block = raw.get("mcpServers") if isinstance(raw, dict) else None
        if not isinstance(servers_block, dict):
            return {}

        parsed: dict[str, dict[str, Any]] = {}
        for name, cfg in servers_block.items():
            if not isinstance(name, str) or not name.strip() or not isinstance(cfg, dict):
                continue
            cmd = str(cfg.get("command") or "").strip()
            if not cmd:
                continue
            args = [str(a) for a in (cfg.get("args") or [])] if isinstance(cfg.get("args"), list) else []
            env = (
                {str(k): str(v) for k, v in cfg.get("env", {}).items()}
                if isinstance(cfg.get("env"), dict)
                else {}
            )
            cached = self._ephemeral_state.get(name.strip(), {})
            parsed[name.strip()] = {
                "name": name.strip(),
                "command": cmd,
                "args": args,
                "env": env,
                "requires_network": bool(cfg.get("requires_network", True)),
                "enabled": bool(cfg.get("enabled", True)),
                "status": cached.get("status", "configured"),
                "tool_count": int(cached.get("tool_count", 0)),
                "tools": list(cached.get("tools", [])),
                "last_error": str(cached.get("last_error", "")),
                "created_at": float(path.stat().st_mtime),
                "source_origin": "mcp.json",
            }
        return parsed

    def list_servers(self) -> list[dict[str, Any]]:
        """Return all MCP servers from SQLite store merged with optional ~/.morel/mcp.json."""
        air_gapped = bool(self.store.get_setting("air_gapped", True))
        merged: dict[str, dict[str, Any]] = {}

        for name, cfg in self.load_json_config().items():
            merged[name] = cfg

        for srv in self.store.list_mcp_servers():
            item = dict(srv)
            item["source_origin"] = "store"
            merged[item["name"]] = item

        out: list[dict[str, Any]] = []
        for srv in merged.values():
            enriched = dict(srv)
            enriched["blocked_by_airgap"] = bool(enriched.get("requires_network", True) and air_gapped)
            out.append(enriched)
        out.sort(key=lambda s: s["name"].lower())
        return out

    def get_server(self, name: str) -> dict[str, Any] | None:
        clean = name.strip()
        for srv in self.list_servers():
            if srv["name"] == clean:
                return srv
        return None

    def register_server(
        self,
        name: str,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        requires_network: bool = True,
        enabled: bool = True,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        clean_cmd = command.strip()
        if not clean_name:
            raise ValueError("MCP server name must not be empty.")
        if not clean_cmd:
            raise ValueError("MCP server command must not be empty.")
        srv = self.store.upsert_mcp_server(
            name=clean_name,
            command=clean_cmd,
            args=[str(a) for a in (args or [])],
            env={str(k): str(v) for k, v in (env or {}).items()},
            requires_network=requires_network,
            enabled=enabled,
            status="configured",
            tool_count=0,
            tools=[],
            last_error="",
        )
        air_gapped = bool(self.store.get_setting("air_gapped", True))
        srv["source_origin"] = "store"
        srv["blocked_by_airgap"] = bool(srv["requires_network"] and air_gapped)
        return srv

    def remove_server(self, name: str) -> bool:
        self._ephemeral_state.pop(name.strip(), None)
        return self.store.delete_mcp_server(name.strip())

    def _check_airgap(self, server: dict[str, Any], action: str) -> dict[str, Any] | None:
        air_gapped = bool(self.store.get_setting("air_gapped", True))
        if server.get("requires_network", True):
            if air_gapped:
                self.store.log_network_event(
                    target=f"mcp://{server['name']}/{action}",
                    app_id=f"mcp:{server['name']}",
                    allowed=False,
                    reason="Blocked MCP server by Air-Gap Mode",
                )
                return {
                    "ok": False,
                    "blocked_by_airgap": True,
                    "status": "blocked_airgap",
                    "error": f"MCP server `{server['name']}` requires network access and is blocked by Air-Gap Mode.",
                }
            self.store.log_network_event(
                target=f"mcp://{server['name']}/{action}",
                app_id=f"mcp:{server['name']}",
                allowed=True,
                reason=f"MCP {action} executed with Air-Gap OFF",
            )
        return None

    def _persist_probe_state(
        self,
        server: dict[str, Any],
        status: str,
        tools: list[dict[str, Any]] | None = None,
        last_error: str = "",
    ) -> None:
        tool_list = tools if tools is not None else list(server.get("tools") or [])
        if server.get("source_origin") == "store" or self.store.get_mcp_server(server["name"]) is not None:
            self.store.update_mcp_server_status(
                server["name"],
                status=status,
                tool_count=len(tool_list),
                tools=tool_list,
                last_error=last_error,
            )
        else:
            self._ephemeral_state[server["name"]] = {
                "status": status,
                "tool_count": len(tool_list),
                "tools": tool_list,
                "last_error": last_error,
            }

    def probe_server(self, name: str, timeout: float | None = None) -> dict[str, Any]:
        """Run real stdio initialize + tools/list against an MCP server with strict timeout."""
        server = self.get_server(name)
        if not server:
            return {
                "ok": False,
                "name": name,
                "status": "not_found",
                "tool_count": 0,
                "tools": [],
                "server_info": {},
                "error": f"MCP server `{name}` is not registered.",
                "blocked_by_airgap": False,
            }

        blocked = self._check_airgap(server, "probe")
        if blocked:
            self._persist_probe_state(server, status="blocked_airgap", last_error=blocked["error"])
            return {
                "ok": False,
                "name": server["name"],
                "status": "blocked_airgap",
                "tool_count": int(server.get("tool_count") or 0),
                "tools": list(server.get("tools") or []),
                "server_info": {},
                "error": blocked["error"],
                "blocked_by_airgap": True,
            }

        eff_timeout = float(timeout or self.timeout_seconds)
        deadline = time.monotonic() + eff_timeout
        try:
            with _StdioRPCClient(
                command=server["command"],
                args=server.get("args") or [],
                env=server.get("env") or {},
                timeout=eff_timeout,
            ) as client:
                init_res = client.initialize(deadline=deadline)
                tools_res = client.request("tools/list", {}, deadline=deadline)
                raw_tools = tools_res.get("tools", []) if isinstance(tools_res, dict) else []
                clean_tools: list[dict[str, Any]] = []
                for t in raw_tools:
                    if not isinstance(t, dict) or not t.get("name"):
                        continue
                    clean_tools.append(
                        {
                            "name": str(t["name"]),
                            "description": str(t.get("description") or ""),
                            "inputSchema": t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else {},
                        }
                    )
                self._persist_probe_state(server, status="ready", tools=clean_tools, last_error="")
                return {
                    "ok": True,
                    "name": server["name"],
                    "status": "ready",
                    "tool_count": len(clean_tools),
                    "tools": clean_tools,
                    "server_info": init_res.get("serverInfo", {}) if isinstance(init_res, dict) else {},
                    "error": None,
                    "blocked_by_airgap": False,
                }
        except Exception as exc:
            err_msg = str(exc)[:400]
            self._persist_probe_state(server, status="error", last_error=err_msg)
            return {
                "ok": False,
                "name": server["name"],
                "status": "error",
                "tool_count": 0,
                "tools": [],
                "server_info": {},
                "error": err_msg,
                "blocked_by_airgap": False,
            }

    def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Run real stdio initialize + tools/call against an MCP server with strict timeout & Air-Gap check."""
        server = self.get_server(server_name)
        if not server:
            return {
                "ok": False,
                "server": server_name,
                "tool": tool_name,
                "result": None,
                "text": "",
                "error": f"MCP server `{server_name}` is not registered.",
                "blocked_by_airgap": False,
            }

        blocked = self._check_airgap(server, f"tools/call:{tool_name}")
        if blocked:
            return {
                "ok": False,
                "server": server["name"],
                "tool": tool_name,
                "result": None,
                "text": "",
                "error": blocked["error"],
                "blocked_by_airgap": True,
            }

        eff_timeout = float(timeout or self.timeout_seconds)
        deadline = time.monotonic() + eff_timeout
        try:
            with _StdioRPCClient(
                command=server["command"],
                args=server.get("args") or [],
                env=server.get("env") or {},
                timeout=eff_timeout,
            ) as client:
                client.initialize(deadline=deadline)
                res = client.request(
                    "tools/call",
                    {"name": tool_name, "arguments": arguments or {}},
                    deadline=deadline,
                )
                is_error = bool(isinstance(res, dict) and res.get("isError"))
                text = _extract_mcp_text(res)
                return {
                    "ok": not is_error,
                    "server": server["name"],
                    "tool": tool_name,
                    "result": res,
                    "text": text,
                    "error": text if is_error else None,
                    "blocked_by_airgap": False,
                }
        except Exception as exc:
            return {
                "ok": False,
                "server": server["name"],
                "tool": tool_name,
                "result": None,
                "text": "",
                "error": str(exc)[:400],
                "blocked_by_airgap": False,
            }

    def invoke_for_prompt(self, server_name: str, prompt: str, timeout: float | None = None) -> dict[str, Any]:
        """Resolve best matching tool for a natural-language Convo prompt and execute it via stdio MCP."""
        server = self.get_server(server_name)
        if not server:
            raise ValueError(f"MCP server `{server_name}` not found")

        tools = list(server.get("tools") or [])
        if not tools:
            probe = self.probe_server(server_name, timeout=timeout)
            if probe.get("blocked_by_airgap"):
                return {
                    "blocked_by_airgap": True,
                    "summary": probe.get("error") or "Blocked by Air-Gap Mode",
                    "data": {"blocked": True, "reason": probe.get("error")},
                }
            if not probe.get("ok"):
                raise RuntimeError(probe.get("error") or f"Failed to probe MCP server `{server_name}`")
            tools = list(probe.get("tools") or [])

        if not tools:
            return {
                "summary": f"MCP server `{server_name}` connected (0 tools exposed)",
                "data": {"server": server_name, "tools": []},
            }

        # Check explicit @server/tool syntax
        explicit_tool_match = re.search(
            rf"(?<![A-Za-z0-9_])@{re.escape(server_name)}/([A-Za-z0-9_.-]+)",
            prompt,
            re.IGNORECASE,
        )
        explicit_tool = explicit_tool_match.group(1) if explicit_tool_match else None

        # Strip @server or @server/tool prefix from user prompt
        cleaned_prompt = re.sub(
            rf"(?<![A-Za-z0-9_])@{re.escape(server_name)}(?:/[A-Za-z0-9_.-]+)?\b",
            "",
            prompt,
            flags=re.IGNORECASE,
        ).strip()

        chosen: dict[str, Any] | None = None
        if explicit_tool:
            chosen = next((t for t in tools if t["name"].lower() == explicit_tool.lower()), None)
        if chosen is None:
            if len(tools) == 1:
                chosen = tools[0]
            else:
                q_toks = set(tokenize(cleaned_prompt or prompt))
                best_score = -1
                for t in tools:
                    t_toks = set(tokenize(f"{t['name']} {t.get('description', '')}"))
                    score = len(q_toks & t_toks)
                    if t["name"].lower() in prompt.lower():
                        score += 5
                    if score > best_score:
                        best_score = score
                        chosen = t
                if chosen is None:
                    chosen = tools[0]

        # Build tool arguments from inline JSON if present, else infer from inputSchema
        arguments: dict[str, Any] = {}
        json_match = re.search(r"(\{[^{}]*\})", cleaned_prompt)
        parsed_inline = False
        if json_match:
            try:
                candidate = json.loads(json_match.group(1))
                if isinstance(candidate, dict):
                    arguments = candidate
                    parsed_inline = True
            except json.JSONDecodeError:
                pass

        if not parsed_inline:
            schema = chosen.get("inputSchema") or {}
            props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
            required = schema.get("required") if isinstance(schema.get("required"), list) else []
            if props:
                target_key: str | None = None
                for pref in _PROMPT_PARAM_PREFS:
                    if pref in props:
                        target_key = pref
                        break
                if target_key is None:
                    for req_k in required:
                        if req_k in props and props[req_k].get("type", "string") == "string":
                            target_key = req_k
                            break
                if target_key is None:
                    for k, spec in props.items():
                        if isinstance(spec, dict) and spec.get("type", "string") == "string":
                            target_key = k
                            break
                if target_key:
                    arguments[target_key] = cleaned_prompt or prompt

        call_res = self.call_tool(server_name, chosen["name"], arguments=arguments, timeout=timeout)
        if call_res.get("blocked_by_airgap"):
            return {
                "blocked_by_airgap": True,
                "summary": call_res.get("error") or "Blocked by Air-Gap Mode",
                "data": {"blocked": True, "reason": call_res.get("error")},
            }
        if not call_res.get("ok"):
            raise RuntimeError(call_res.get("error") or f"MCP tool `{chosen['name']}` failed")

        text = call_res.get("text", "")
        return {
            "summary": f"MCP `{server_name}` → `{chosen['name']}` returned {len(text)} chars",
            "data": {
                "server": server_name,
                "tool": chosen["name"],
                "arguments": arguments,
                "text": text[:2000],
                "result": call_res.get("result"),
            },
            "citations": [
                {
                    "kind": "mcp",
                    "title": f"{server_name}:{chosen['name']}",
                    "path": f"mcp://{server_name}/{chosen['name']}",
                    "score": 1.0,
                    "snippet": text[:200],
                }
            ]
            if text
            else [],
        }
