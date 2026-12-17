"""Multi-step autonomous ReAct Agent Loop for Morel with tag-safe streaming, strict Air-Gap enforcement, and Context-to-Weights evidence capture."""

from __future__ import annotations

import ast
import inspect
import json
import re
from typing import Any, Iterator

from morel.apps import AppRouter
from morel.store import MorelStore

_TOOL_CALL_CLOSED_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE)
_TOOL_CALL_UNCLOSED_RE = re.compile(r"<tool_call>\s*([\s\S]*)$", re.IGNORECASE)
_TOOL_RESULT_RE = re.compile(r"<tool_result>[\s\S]*?(?:</tool_result>|$)", re.IGNORECASE)
_THOUGHT_TAG_RE = re.compile(r"</?thought>", re.IGNORECASE)
_THOUGHT_BLOCK_RE = re.compile(r"<thought>\s*([\s\S]*?)\s*</thought>", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*([\s\S]*?)\s*```$", re.IGNORECASE)

_LOOKAHEAD_CHARS = 240
_TAG_PREFIX_GUARD = 20


def strip_agent_xml(text: str) -> str:
    """Remove any raw `<tool_call>`, `<tool_result>`, or `<thought>` XML blocks from user-visible text."""
    if not text:
        return ""
    cleaned = _TOOL_CALL_CLOSED_RE.sub("", text)
    cleaned = _TOOL_CALL_UNCLOSED_RE.sub("", cleaned)
    cleaned = _TOOL_RESULT_RE.sub("", cleaned)
    cleaned = _THOUGHT_BLOCK_RE.sub("", cleaned)
    cleaned = _THOUGHT_TAG_RE.sub("", cleaned)
    cleaned = re.sub(r"</?tool_call>", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</?tool_result>", "", cleaned, flags=re.IGNORECASE)
    return cleaned


def parse_tool_call_payload(raw_inner: str) -> dict[str, Any] | None:
    """Parse JSON (or lenient Python-dict / key:value fallback) inside `<tool_call>...</tool_call>`."""
    candidate = (raw_inner or "").strip()
    if not candidate:
        return None

    fence = _CODE_FENCE_RE.match(candidate)
    if fence:
        candidate = fence.group(1).strip()

    # Extract outermost {...} if surrounded by prose
    first_brace = candidate.find("{")
    last_brace = candidate.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        brace_slice = candidate[first_brace : last_brace + 1]
    else:
        brace_slice = candidate

    for attempt in (
        brace_slice,
        re.sub(r",\s*([}\]])", r"\1", brace_slice),
    ):
        try:
            parsed = json.loads(attempt)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    try:
        lit = ast.literal_eval(brace_slice)
        if isinstance(lit, dict):
            return {str(k): v for k, v in lit.items()}
    except Exception:
        pass

    # Fallback: "app_name: query" plain text inside <tool_call>
    kv_match = re.match(r"^([A-Za-z0-9_.:/-]+)\s*[:\-]\s*(.+)$", candidate)
    if kv_match:
        return {"app": kv_match.group(1).strip(), "query": kv_match.group(2).strip()}

    if re.match(r"^[A-Za-z0-9_.:/-]+$", candidate):
        return {"app": candidate, "query": ""}

    return None


def extract_tool_calls_and_thought(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract `(thought, tool_calls)` from a model generation step."""
    if not raw_text or "<tool_call>" not in raw_text.lower():
        return "", []

    calls: list[dict[str, Any]] = []
    for match in _TOOL_CALL_CLOSED_RE.finditer(raw_text):
        parsed = parse_tool_call_payload(match.group(1))
        if parsed:
            calls.append(parsed)

    # Also handle unclosed `<tool_call>{...}` if generation stopped at max_tokens or stop sequence
    if not calls:
        unclosed = _TOOL_CALL_UNCLOSED_RE.search(raw_text)
        if unclosed:
            parsed = parse_tool_call_payload(unclosed.group(1))
            if parsed:
                calls.append(parsed)

    if not calls:
        return "", []

    first_tag_idx = raw_text.lower().find("<tool_call>")
    prefix = raw_text[:first_tag_idx] if first_tag_idx > 0 else ""
    thought_blocks = _THOUGHT_BLOCK_RE.findall(prefix)
    if thought_blocks:
        thought = " ".join(b.strip() for b in thought_blocks if b.strip())
    else:
        thought = _THOUGHT_TAG_RE.sub("", prefix).strip()

    return thought[:600], calls


def build_context_evidence(
    tool_calls: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    max_chars: int = 4000,
) -> str:
    """Aggregate real daytime ReAct tool & citation observations into `context_evidence` for nighttime KL distillation."""
    blocks: list[str] = []
    for idx, ex in enumerate(tool_calls, start=1):
        if ex.get("status") != "ok":
            continue
        name = str(ex.get("name") or ex.get("app_id") or "tool")
        app_id = str(ex.get("app_id") or "")
        summary = str(ex.get("summary") or "").strip()
        output = ex.get("output")
        serialized = json.dumps(output, ensure_ascii=False) if not isinstance(output, str) else output
        blocks.append(f"[Evidence {idx} · {name} ({app_id})]\n{summary}\n{serialized[:1200]}")

    seen_cits: set[tuple[str, str]] = set()
    for cit in citations:
        title = str(cit.get("title") or "")
        snippet = str(cit.get("snippet") or "").strip()
        key = (title, snippet[:80])
        if not snippet or key in seen_cits:
            continue
        seen_cits.add(key)
        path = str(cit.get("path") or "")
        blocks.append(f"[Citation · {title} ({path})]\n{snippet[:400]}")

    combined = "\n\n".join(blocks).strip()
    return combined[:max_chars]


def _dedupe_citations(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = {(str(c.get("path", "")), str(c.get("title", "")), str(c.get("snippet", ""))[:80]) for c in existing}
    merged = list(existing)
    for c in incoming:
        key = (str(c.get("path", "")), str(c.get("title", "")), str(c.get("snippet", ""))[:80])
        if key not in seen:
            seen.add(key)
            merged.append(c)
    return merged


def _trailing_partial_tag_holdback(text: str) -> int:
    """Return how many trailing chars to hold back in case an `<tool_call>` or `<thought>` tag is mid-token."""
    tail_window = text[-_TAG_PREFIX_GUARD:]
    lt_pos = tail_window.rfind("<")
    if lt_pos == -1:
        return 0
    fragment = tail_window[lt_pos:].lower()
    for candidate in ("<tool_call>", "</tool_call>", "<thought>", "</thought>", "<tool_result>"):
        if candidate.startswith(fragment):
            return len(tail_window) - lt_pos
    return 0


class ReActAgent:
    """Autonomous multi-step ReAct loop (`Thought -> <tool_call> -> <tool_result> -> Final Answer`)."""

    def __init__(
        self,
        store: MorelStore,
        engine: Any,
        apps: AppRouter,
        max_steps: int = 4,
    ) -> None:
        self.store = store
        self.engine = engine
        self.apps = apps
        self.max_steps = max(1, min(int(max_steps), 8))

    def _invoke_engine_stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        use_adapter: bool,
    ) -> Iterator[dict[str, Any]]:
        sig = inspect.signature(self.engine.stream_chat)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}
        if "max_tokens" in params or has_varkw:
            kwargs["max_tokens"] = max_tokens
        if "temperature" in params or has_varkw:
            kwargs["temperature"] = temperature
        if "use_adapter" in params or has_varkw:
            kwargs["use_adapter"] = use_adapter
        return iter(self.engine.stream_chat(messages, **kwargs))

    def _build_system_prompt(
        self,
        *,
        use_adapter: bool,
        pre_executions: list[dict[str, Any]],
    ) -> str:
        base_sys = str(
            self.store.get_setting(
                "system_prompt",
                "You are Morel, a private, local-first personal AI computer.",
            )
        )
        adapter = self.store.get_active_adapter()
        if use_adapter and adapter:
            base_sys += f"\n[Active Personal LoRA Adapter: {adapter['name']}]"

        tool_specs = self.apps.format_tool_specs_prompt()
        if tool_specs:
            base_sys += (
                f"\n\n{tool_specs}\n\n"
                "ReAct Tool Protocol:\n"
                "- For greetings, general reasoning, or facts already in context, answer directly in plain prose with NO `<tool_call>` tag.\n"
                "- ONLY when you need to look up local files, World Map notes, git repos, system hardware, or invoke an MCP server, emit:\n"
                '  <tool_call>{"app": "<app_id_or_mcp_server>", "tool": "<optional_mcp_tool>", "query": "<search_or_input>", "args": {}}</tool_call>\n'
                "- Stop immediately after `</tool_call>` and wait for `<tool_result>`. Never fabricate tool outputs."
            )

        if pre_executions:
            obs_blocks = [
                f"[App: {ex['name']} ({ex['status']})]\n{json.dumps(ex['output'], ensure_ascii=False)[:1800]}"
                for ex in pre_executions
            ]
            base_sys += (
                "\n\nPre-grounded local tool observations (use these verified facts directly):\n"
                + "\n\n".join(obs_blocks)
            )
        return base_sys

    def stream_turn(
        self,
        prompt: str,
        *,
        history: list[dict[str, Any]] | None = None,
        explicit_apps: list[str] | None = None,
        max_steps: int | None = None,
        max_tokens: int = 512,
        temperature: float = 0.65,
        use_adapter: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Execute up to `max_steps` autonomous ReAct tool cycles and stream clean answer tokens.

        Yields:
        - `{"type": "pre_grounding", "tool_calls": [...], "citations": [...]}` (always first)
        - `{"type": "agent_step", "step": k, "max_steps": M, "thought": ..., "tool_call": ..., "execution": ..., "citations": [...]}`
        - `{"type": "token", "text": ...}` (guaranteed stripped of `<tool_call>` XML tags)
        - `{"type": "agent_done", "text": ..., "tool_calls": [...], "citations": [...], "agent_steps": [...], "context_evidence": ..., "metrics": {...}}`
        - `{"type": "error", "error": ...}` (on inference runtime failure)
        """
        clean_prompt = (prompt or "").strip()
        eff_max_steps = max(1, min(int(max_steps or self.max_steps), 8))

        # 1. Fast deterministic pre-grounding when explicit_apps or @mention is passed
        pre_executions, pre_citations = self.apps.execute_explicit(
            clean_prompt, explicit_apps=explicit_apps
        )
        all_tool_calls: list[dict[str, Any]] = list(pre_executions)
        all_citations: list[dict[str, Any]] = list(pre_citations)
        agent_steps: list[dict[str, Any]] = []

        yield {
            "type": "pre_grounding",
            "tool_calls": list(all_tool_calls),
            "citations": list(all_citations),
        }

        sys_prompt = self._build_system_prompt(
            use_adapter=use_adapter,
            pre_executions=pre_executions,
        )

        working_messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        if history:
            trimmed = list(history[-10:])
            for m in trimmed:
                role = str(m.get("role") or "user")
                content = str(m.get("content") or "")
                working_messages.append({"role": role, "content": content})
            # Ensure the current user prompt is at the tail if caller passed prior-only history
            if not trimmed or trimmed[-1].get("role") != "user" or str(trimmed[-1].get("content", "")).strip() != clean_prompt:
                working_messages.append({"role": "user", "content": clean_prompt})
        else:
            working_messages.append({"role": "user", "content": clean_prompt})

        emitted_tokens: list[str] = []
        final_metrics: dict[str, Any] = {}

        cartridge_sandboxed = bool(self.store.get_setting("active_cartridge_sandboxed", False))
        for step_idx in range(1, eff_max_steps + 2):
            allow_tools = (not cartridge_sandboxed) and (step_idx <= eff_max_steps)
            if cartridge_sandboxed and step_idx > 1:
                break
            if not allow_tools and not cartridge_sandboxed:
                working_messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Tool step limit reached. Synthesize your final answer to the user now using the "
                            "observations above. Do NOT emit any `<tool_call>` tags."
                        ),
                    }
                )

            raw_chunks: list[str] = []
            raw_text = ""
            flushed_raw_idx = 0
            tool_mode = False
            step_metrics: dict[str, Any] = {}

            stream_iter = self._invoke_engine_stream(
                working_messages,
                max_tokens=max_tokens,
                temperature=temperature,
                use_adapter=use_adapter,
            )

            try:
                for ev in stream_iter:
                    etype = ev.get("type")
                    if etype == "error":
                        yield {"type": "error", "error": str(ev.get("error") or "Inference failed")}
                        return
                    if etype == "done":
                        step_metrics = dict(ev.get("metrics") or {})
                        continue
                    if etype != "token":
                        continue

                    tok = str(ev.get("text") or "")
                    if not tok:
                        continue
                    raw_chunks.append(tok)
                    raw_text += tok

                    low_raw = raw_text.lower()
                    if allow_tools and ("<tool_call" in low_raw or "<thought" in low_raw):
                        tool_mode = True

                    if tool_mode:
                        # Stop immediately once a complete <tool_call>...</tool_call> block closes
                        # so local open-weights models never hallucinate fake <tool_result> blocks.
                        if "</tool_call>" in low_raw:
                            break
                        continue

                    # While allow_tools is True, hold an initial lookahead window so short thoughts
                    # preceding `<tool_call>` stay cleanly in `agent_step.thought` instead of user prose.
                    if allow_tools and len(raw_text) <= _LOOKAHEAD_CHARS:
                        continue

                    holdback = _trailing_partial_tag_holdback(raw_text)
                    safe_end = len(raw_text) - holdback
                    if safe_end > flushed_raw_idx:
                        out_slice = strip_agent_xml(raw_text[flushed_raw_idx:safe_end])
                        flushed_raw_idx = safe_end
                        if out_slice:
                            emitted_tokens.append(out_slice)
                            yield {"type": "token", "text": out_slice}
            finally:
                close_fn = getattr(stream_iter, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

            if step_metrics:
                final_metrics = step_metrics

            thought, parsed_calls = extract_tool_calls_and_thought(raw_text) if allow_tools else ("", [])

            if allow_tools and parsed_calls:
                step_results_for_llm: list[dict[str, Any]] = []
                assistant_call_blocks: list[str] = []
                if thought:
                    assistant_call_blocks.append(f"<thought>{thought}</thought>")

                for call_dict in parsed_calls[:2]:
                    normalized_call = {
                        "app": str(
                            call_dict.get("app")
                            or call_dict.get("server")
                            or call_dict.get("app_id")
                            or call_dict.get("name")
                            or ""
                        ),
                        "tool": str(call_dict.get("tool") or call_dict.get("tool_name") or ""),
                        "query": str(
                            call_dict.get("query")
                            or call_dict.get("prompt")
                            or call_dict.get("input")
                            or ""
                        ),
                        "args": call_dict.get("args")
                        if isinstance(call_dict.get("args"), dict)
                        else (
                            call_dict.get("arguments")
                            if isinstance(call_dict.get("arguments"), dict)
                            else {}
                        ),
                    }
                    exec_res, new_cits = self.apps.execute_tool_call(
                        call_dict, fallback_prompt=clean_prompt
                    )
                    all_tool_calls.append(exec_res)
                    all_citations = _dedupe_citations(all_citations, new_cits)

                    step_record = {
                        "step": len(agent_steps) + 1,
                        "max_steps": eff_max_steps,
                        "thought": thought,
                        "tool_call": normalized_call,
                        "execution": exec_res,
                        "citations": new_cits,
                    }
                    agent_steps.append(step_record)
                    yield {"type": "agent_step", **step_record}

                    assistant_call_blocks.append(
                        f"<tool_call>{json.dumps(normalized_call, ensure_ascii=False)}</tool_call>"
                    )
                    step_results_for_llm.append(
                        {
                            "app_id": exec_res["app_id"],
                            "status": exec_res["status"],
                            "summary": exec_res["summary"],
                            "output": exec_res["output"],
                        }
                    )

                working_messages.append(
                    {"role": "assistant", "content": "\n".join(assistant_call_blocks)}
                )
                working_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"<tool_result>{json.dumps(step_results_for_llm, ensure_ascii=False)[:2600]}</tool_result>\n"
                            "Use the real tool result above. If you need one more lookup, emit another `<tool_call>`; "
                            "otherwise answer the user directly in clean prose without `<tool_call>` tags."
                        ),
                    }
                )
                continue

            # Final answer step — flush remaining clean text without leaking any XML tags
            if flushed_raw_idx == 0 and "<" not in raw_text:
                for chunk in raw_chunks:
                    emitted_tokens.append(chunk)
                    yield {"type": "token", "text": chunk}
            elif flushed_raw_idx < len(raw_text):
                tail_clean = strip_agent_xml(raw_text[flushed_raw_idx:])
                if tail_clean:
                    emitted_tokens.append(tail_clean)
                    yield {"type": "token", "text": tail_clean}

            break

        final_text = strip_agent_xml("".join(emitted_tokens)).strip()
        if not final_text and all_tool_calls:
            last_ex = all_tool_calls[-1]
            final_text = str(last_ex.get("summary") or "Completed local tool execution.")
            yield {"type": "token", "text": final_text}

        context_evidence = build_context_evidence(all_tool_calls, all_citations)
        enriched_metrics = {
            **final_metrics,
            "agentic": True,
            "agent_steps_count": len(agent_steps),
            "tool_calls_count": len(all_tool_calls),
        }
        if context_evidence:
            enriched_metrics["context_evidence_chars"] = len(context_evidence)

        yield {
            "type": "agent_done",
            "text": final_text,
            "tool_calls": all_tool_calls,
            "citations": all_citations,
            "agent_steps": agent_steps,
            "context_evidence": context_evidence,
            "metrics": enriched_metrics,
        }

    run_stream = stream_turn

    def run(
        self,
        prompt: str,
        *,
        history: list[dict[str, Any]] | None = None,
        explicit_apps: list[str] | None = None,
        max_steps: int | None = None,
        max_tokens: int = 512,
        temperature: float = 0.65,
        use_adapter: bool = True,
    ) -> dict[str, Any]:
        """Run the full ReAct loop synchronously and return aggregated result + events."""
        events: list[dict[str, Any]] = []
        done_payload: dict[str, Any] = {
            "text": "",
            "tool_calls": [],
            "citations": [],
            "agent_steps": [],
            "context_evidence": "",
            "metrics": {},
        }
        for ev in self.stream_turn(
            prompt,
            history=history,
            explicit_apps=explicit_apps,
            max_steps=max_steps,
            max_tokens=max_tokens,
            temperature=temperature,
            use_adapter=use_adapter,
        ):
            events.append(ev)
            if ev["type"] == "error":
                raise RuntimeError(str(ev.get("error") or "ReActAgent failed"))
            if ev["type"] == "agent_done":
                done_payload = {k: v for k, v in ev.items() if k != "type"}
        done_payload["events"] = events
        return done_payload
