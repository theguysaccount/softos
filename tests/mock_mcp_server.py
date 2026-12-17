"""Minimal zero-dependency JSON-RPC 2.0 over stdio MCP echo server for automated Morel QA."""

from __future__ import annotations

import json
import sys
from typing import Any


def _write_msg(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(req, dict):
            continue

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        # Notifications have no id and require no reply
        if req_id is None:
            continue

        if method == "initialize":
            _write_msg(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "morel-test-echo-mcp", "version": "1.0.0"},
                    },
                }
            )
        elif method == "tools/list":
            _write_msg(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "echo_signal",
                                "description": "Echo a local verification signal string verbatim.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "query": {
                                            "type": "string",
                                            "description": "Text to echo back.",
                                        }
                                    },
                                    "required": ["query"],
                                },
                            },
                            {
                                "name": "sum_numbers",
                                "description": "Add two numeric operands a and b.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "a": {"type": "number"},
                                        "b": {"type": "number"},
                                    },
                                    "required": ["a", "b"],
                                },
                            },
                        ]
                    },
                }
            )
        elif method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if tool_name == "echo_signal":
                val = str(arguments.get("query", ""))
                _write_msg(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": f"ECHO_OK:{val}"}],
                            "isError": False,
                        },
                    }
                )
            elif tool_name == "sum_numbers":
                total = float(arguments.get("a", 0)) + float(arguments.get("b", 0))
                _write_msg(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": f"SUM_OK:{total:g}"}],
                            "isError": False,
                        },
                    }
                )
            else:
                _write_msg(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                    }
                )
        else:
            _write_msg(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            )


if __name__ == "__main__":
    main()
