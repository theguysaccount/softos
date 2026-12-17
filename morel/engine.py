"""Unified local inference engine supporting Apple Silicon MLX (hot-swappable LoRA), CUDA PEFT, and Ollama/llama.cpp."""

from __future__ import annotations

import gc
import importlib
import inspect
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

import httpx

from morel.cluster import ClusterCoordinator, SpotCheckFailedError
from morel.hardware import discover_local_models, profile_hardware, recommended_max_kv_size
from morel.store import MorelStore


_MLX_MAX_KV_SUPPORTED: bool | None = None


def _mlx_supports_max_kv_size() -> bool:
    """Inspect mlx_lm.stream_generate / generate_step signature once to confirm max_kv_size support."""
    global _MLX_MAX_KV_SUPPORTED
    if _MLX_MAX_KV_SUPPORTED is not None:
        return _MLX_MAX_KV_SUPPORTED
    try:
        mg = importlib.import_module("mlx_lm.generate")
        sig_sg = inspect.signature(mg.stream_generate)
        if "max_kv_size" in sig_sg.parameters:
            _MLX_MAX_KV_SUPPORTED = True
            return True
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_sg.parameters.values()
        )
        if has_var_kw and hasattr(mg, "generate_step"):
            sig_gs = inspect.signature(mg.generate_step)
            _MLX_MAX_KV_SUPPORTED = "max_kv_size" in sig_gs.parameters
            return _MLX_MAX_KV_SUPPORTED
    except Exception:
        pass
    _MLX_MAX_KV_SUPPORTED = False
    return False


class LocalEngine:
    """Thread-safe local model host with streaming generation, live tok/s telemetry, and hot-swappable LoRA adapters."""

    def __init__(self, store: MorelStore, cluster: ClusterCoordinator | None = None) -> None:
        self.store = store
        self._lock = threading.RLock()
        self._backend: str = "unloaded"
        self._loaded_model_path: str | None = None
        self._loaded_adapter_path: str | None = None
        self._mlx_model: Any = None
        self._mlx_tokenizer: Any = None
        self._dream_paused: bool = False
        self._last_metrics: dict[str, Any] = {}
        self.cluster: ClusterCoordinator = cluster or ClusterCoordinator(self.store)
        self._auto_select_initial_model()

    def set_cluster(self, cluster: ClusterCoordinator) -> None:
        with self._lock:
            self.cluster = cluster

    def _auto_select_initial_model(self) -> None:
        current = str(self.store.get_setting("active_model_path", "") or "").strip()
        if current:
            if current.startswith("ollama://") or Path(current).exists():
                return
        discovered = discover_local_models()
        if discovered:
            self.store.set_setting("active_model_path", discovered[0].path)

    def get_active_model_path(self) -> str:
        path = str(self.store.get_setting("active_model_path", "") or "").strip()
        if not path:
            self._auto_select_initial_model()
            path = str(self.store.get_setting("active_model_path", "") or "").strip()
        return path

    def get_active_adapter_path(self, model_path: str | None = None) -> str | None:
        adapter = self.store.get_active_adapter()
        if not adapter:
            return None
        active_model = model_path or self.get_active_model_path()
        # Only attach adapter if it belongs to the target base model and exists on disk
        if adapter["base_model"] != active_model:
            return None
        p = Path(adapter["path"])
        if p.exists() and any(p.glob("*.safetensors")):
            return str(p)
        return None

    def status(self) -> dict[str, Any]:
        active_model = self.get_active_model_path()
        active_adapter = self.store.get_active_adapter()
        cluster_active = bool(self.cluster and self.cluster.has_active_peers(probe_if_stale=False))
        cluster_loaded = bool(self.cluster and self.cluster.local_worker.is_loaded)
        return {
            "backend": "mlx-cluster" if (cluster_active and cluster_loaded) else self._backend,
            "loaded": (
                self._mlx_model is not None
                or cluster_loaded
                or active_model.startswith("ollama://")
            ),
            "cluster_active": cluster_active,
            "cluster_topology": self.cluster.topology if self.cluster else "linear",
            "world_size": len(self.cluster.list_nodes(probe=False)) if cluster_active else 1,
            "active_model_path": active_model,
            "active_model_name": self._pretty_model_name(active_model),
            "loaded_model_path": self._loaded_model_path or (self.cluster.local_worker.model_path if cluster_loaded else None),
            "active_adapter": active_adapter,
            "loaded_adapter_path": self._loaded_adapter_path,
            "dream_paused": self._dream_paused,
            "last_metrics": self._last_metrics,
        }

    @staticmethod
    def _pretty_model_name(path: str) -> str:
        if not path:
            return "No local model selected"
        if path.startswith("ollama://"):
            return path.replace("ollama://", "ollama/")
        p = Path(path)
        parts = p.parts
        for part in parts:
            if part.startswith("models--"):
                return part.replace("models--", "").replace("--", "/")
        if len(parts) >= 2:
            return f"{parts[-2]}/{parts[-1]}"
        return p.name

    def release_for_dream(self) -> None:
        """Unload base model from unified memory / VRAM so LoRA training gets full memory headroom."""
        with self._lock:
            self._dream_paused = True
            self._mlx_model = None
            self._mlx_tokenizer = None
            self._loaded_model_path = None
            self._loaded_adapter_path = None
            if self.cluster is not None:
                self.cluster.local_worker.unload()
            self._backend = "dream-paused"
            gc.collect()
            try:
                import mlx.core as mx  # type: ignore

                mx.clear_cache()
            except Exception:
                pass

    def resume_after_dream(self) -> None:
        with self._lock:
            self._dream_paused = False
            if self._mlx_model is None and self._backend == "dream-paused":
                self._backend = "unloaded"

    def invalidate(self) -> None:
        """Force reload on next request (e.g., after adapter hot-swap or base model switch)."""
        with self._lock:
            self._mlx_model = None
            self._mlx_tokenizer = None
            self._loaded_model_path = None
            self._loaded_adapter_path = None
            if self.cluster is not None:
                self.cluster.local_worker.unload()
                self.cluster._loaded_cluster_model = ""
                self.cluster._loaded_cluster_adapter = None
                self.cluster._loaded_cluster_topology = ""
                self.cluster._active_plan = []
            self._backend = "unloaded"
            gc.collect()
            try:
                import mlx.core as mx  # type: ignore

                mx.clear_cache()
            except Exception:
                pass

    def _ensure_mlx_loaded(self, model_path: str, adapter_path: str | None) -> tuple[Any, Any]:
        import mlx_lm  # type: ignore

        if (
            self._mlx_model is not None
            and self._loaded_model_path == model_path
            and self._loaded_adapter_path == adapter_path
        ):
            return self._mlx_model, self._mlx_tokenizer

        # Free previous weights before loading new weights/adapter
        self._mlx_model = None
        self._mlx_tokenizer = None
        gc.collect()
        try:
            import mlx.core as mx  # type: ignore

            mx.clear_cache()
        except Exception:
            pass

        t0 = time.perf_counter()
        model, tokenizer = mlx_lm.load(model_path, adapter_path=adapter_path)
        load_s = round(time.perf_counter() - t0, 2)
        self._mlx_model = model
        self._mlx_tokenizer = tokenizer
        self._loaded_model_path = model_path
        self._loaded_adapter_path = adapter_path
        self._backend = "mlx"
        self._last_metrics = {**self._last_metrics, "last_load_seconds": load_s}
        return model, tokenizer

    def _format_chat_prompt(self, tokenizer: Any, messages: list[dict[str, str]]) -> str:
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                try:
                    return tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except Exception:
                    pass
        lines = []
        for m in messages:
            lines.append(f"<|{m['role']}|>\n{m['content']}\n")
        lines.append("<|assistant|>\n")
        return "\n".join(lines)

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.65,
        use_adapter: bool = True,
        *,
        model_path_override: str | None = None,
        adapter_path_override: str | None = None,
        top_p: float = 0.92,
        stop: list[str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield live streaming events: {'type': 'token', 'text': ...} and final {'type': 'done', 'metrics': ...}.

        Passing `use_adapter=False` runs against frozen base weights cleanly (reloading only when needed)
        for side-by-side Base-vs-LoRA comparison and Dream recall probing.
        """
        if self._dream_paused:
            yield {
                "type": "error",
                "error": "Morel is actively Dreaming (training your local LoRA adapter). Wait a few seconds for training to complete.",
            }
            return

        model_path = (model_path_override or self.get_active_model_path()).strip()
        if not model_path:
            hw = profile_hardware()
            yield {
                "type": "error",
                "error": (
                    f"No local model is configured yet. Recommended for your {hw.tier.get('label', 'hardware')}: "
                    f"{hw.tier.get('recommended_model_mlx' if hw.accelerator == 'apple-metal' else 'recommended_model_ollama')}."
                ),
            }
            return

        # Route 1: Ollama / OpenAI-compatible local server
        if model_path.startswith("ollama://") or model_path.startswith("openai://"):
            yield from self._stream_openai_compat(
                model_path,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
            )
            return

        # Route 2: Apple Silicon MLX (distributed Mycelium Silicon Mesh when 2+ peers online, else single-node MLX)
        hw = profile_hardware()
        if hw.capabilities.get("mlx"):
            eff_adapter_path: str | None
            if not use_adapter:
                eff_adapter_path = None
            elif adapter_path_override is not None:
                p = Path(adapter_path_override)
                eff_adapter_path = str(p) if p.exists() and any(p.glob("*.safetensors")) else None
            else:
                eff_adapter_path = self.get_active_adapter_path(model_path=model_path)

            if self.cluster is not None and self.cluster.has_active_peers():
                emitted_any = False
                for attempt in range(2):
                    try:
                        with self._lock:
                            if self._mlx_model is not None:
                                self._mlx_model = None
                                self._mlx_tokenizer = None
                                gc.collect()
                                try:
                                    import mlx.core as mx  # type: ignore

                                    mx.clear_cache()
                                except Exception:
                                    pass
                            for ev in self.cluster.stream_distributed_chat(
                                messages,
                                max_tokens=max_tokens,
                                temperature=temperature,
                                top_p=top_p,
                                use_adapter=use_adapter,
                                model_path=model_path,
                                adapter_path=eff_adapter_path,
                                stop=stop,
                            ):
                                if ev.get("type") == "token":
                                    emitted_any = True
                                elif ev.get("type") == "done":
                                    self._backend = "mlx-cluster"
                                    self._loaded_model_path = model_path
                                    self._loaded_adapter_path = eff_adapter_path
                                    self._last_metrics = dict(ev.get("metrics") or {})
                                yield ev
                            return
                    except SpotCheckFailedError:
                        if emitted_any:
                            raise
                        # Cheating middle peer was already quarantined by ClusterCoordinator.
                        # If another healthy remote peer remains, rebalance and retry once; else fall back locally!
                        if attempt == 0 and self.cluster.has_active_peers(probe_if_stale=False):
                            continue
                        try:
                            self.cluster.local_worker.unload()
                        except Exception:
                            pass
                        break
                    except Exception:
                        if emitted_any:
                            raise
                        # Peer disconnected mid-setup -> refresh health, free local partial shard, and fall back to local single-node
                        try:
                            self.cluster.probe_peers(timeout=1.0)
                            self.cluster.local_worker.unload()
                        except Exception:
                            pass
                        break

            yield from self._stream_mlx(
                model_path,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                use_adapter=use_adapter,
                adapter_path_override=adapter_path_override,
                top_p=top_p,
                stop=stop,
                max_kv_size=recommended_max_kv_size(hw),
            )
            return

        # Route 3: OpenAI-compatible fallback (Ollama / llama-server / vLLM)
        compat_url = str(self.store.get_setting("openai_compat_url", "http://127.0.0.1:11434/v1"))
        if compat_url:
            yield from self._stream_openai_compat(
                f"openai://{model_path}",
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
            )
            return

        yield {
            "type": "error",
            "error": "No supported local inference runtime found. Install `mlx-lm` (Apple Silicon), `ollama`, or `llama-server`.",
        }

    def generate_once(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.3,
        use_adapter: bool = True,
        *,
        model_path_override: str | None = None,
        adapter_path_override: str | None = None,
        top_p: float = 0.92,
        stop: list[str] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Collect `stream_chat` into a single (text, metrics) result. Raises RuntimeError on failure."""
        parts: list[str] = []
        final_text: str | None = None
        metrics: dict[str, Any] = {}
        for ev in self.stream_chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            use_adapter=use_adapter,
            model_path_override=model_path_override,
            adapter_path_override=adapter_path_override,
            top_p=top_p,
            stop=stop,
        ):
            etype = ev.get("type")
            if etype == "token":
                parts.append(str(ev.get("text", "")))
            elif etype == "done":
                final_text = str(ev.get("text", "".join(parts)))
                metrics = dict(ev.get("metrics") or {})
            elif etype == "error":
                raise RuntimeError(str(ev.get("error") or "Local inference failed."))
        text = final_text if final_text is not None else "".join(parts)
        return text.strip(), metrics

    def compare_base_vs_adapter(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.3,
    ) -> dict[str, Any]:
        """Run the same prompt against Frozen Base (`use_adapter=False`) and Active LoRA (`use_adapter=True`)."""
        active_adapter = self.store.get_active_adapter()
        active_adapter_path = self.get_active_adapter_path()
        # Run base first, then adapted second so the adapted model stays warm in memory for subsequent chat
        base_text, base_metrics = self.generate_once(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            use_adapter=False,
        )
        if active_adapter_path:
            adapted_text, adapted_metrics = self.generate_once(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                use_adapter=True,
            )
            adapter_name = active_adapter["name"] if active_adapter else Path(active_adapter_path).name
            adapter_id = active_adapter["id"] if active_adapter else None
        else:
            adapted_text = base_text
            adapted_metrics = base_metrics
            adapter_name = None
            adapter_id = None
        return {
            "base": {"text": base_text, "metrics": base_metrics},
            "adapted": {"text": adapted_text, "metrics": adapted_metrics},
            "adapter_name": adapter_name,
            "adapter_id": adapter_id,
            "has_adapter": bool(active_adapter_path),
        }

    def _resolve_openai_model_request(
        self,
        requested_model: str | None,
        use_adapter: bool | None,
    ) -> tuple[str | None, bool, str]:
        """Resolve an OpenAI `model` parameter to (model_path_override, use_adapter, response_model_id)."""
        req = (requested_model or "").strip()
        active_path = self.get_active_model_path()
        active_name = self._pretty_model_name(active_path)
        active_adapter = self.store.get_active_adapter()

        if req == "morel-base":
            eff_use_adapter = False if use_adapter is None else use_adapter
            return None, eff_use_adapter, "morel-base"

        if not req or req in {"morel", "morel-local", "default", active_name, active_path}:
            eff_use_adapter = True if use_adapter is None else use_adapter
            label = req or ("morel-local" if active_adapter and eff_use_adapter else active_name or "morel-local")
            return None, eff_use_adapter, label

        for m in discover_local_models():
            if req in {m.name, m.id, m.path}:
                eff_use_adapter = True if use_adapter is None else use_adapter
                return m.path, eff_use_adapter, m.name

        # Unknown model alias from external OpenAI client (e.g., Cursor/Raycast default) -> route to active local brain
        eff_use_adapter = True if use_adapter is None else use_adapter
        return None, eff_use_adapter, req or "morel-local"

    @staticmethod
    def _normalize_stop(stop: list[str] | str | None) -> list[str] | None:
        if stop is None:
            return None
        if isinstance(stop, str):
            return [stop] if stop else None
        cleaned = [str(s) for s in stop if s]
        return cleaned or None

    def openai_models_list(self) -> dict[str, Any]:
        """Build an OpenAI-compatible `/v1/models` response backed by real local models."""
        now_int = int(time.time())
        active_path = self.get_active_model_path()
        active_adapter = self.store.get_active_adapter()
        data: list[dict[str, Any]] = [
            {
                "id": "morel-local",
                "object": "model",
                "created": now_int,
                "owned_by": "morel-local",
                "active_model": self._pretty_model_name(active_path),
                "adapter_active": bool(self.get_active_adapter_path()),
                "adapter_name": active_adapter["name"] if active_adapter else None,
            },
            {
                "id": "morel-base",
                "object": "model",
                "created": now_int,
                "owned_by": "morel-local",
                "active_model": self._pretty_model_name(active_path),
                "adapter_active": False,
                "adapter_name": None,
            },
        ]
        seen = {"morel-local", "morel-base"}
        for m in discover_local_models():
            if m.name not in seen:
                seen.add(m.name)
                data.append(
                    {
                        "id": m.name,
                        "object": "model",
                        "created": now_int,
                        "owned_by": f"local-{m.backend}",
                    }
                )
        return {"object": "list", "data": data}

    def openai_chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.65,
        top_p: float = 0.92,
        stop: list[str] | str | None = None,
        use_adapter: bool | None = None,
    ) -> dict[str, Any]:
        """Execute a non-streaming OpenAI-compatible chat completion against the local engine."""
        model_override, eff_adapter, model_label = self._resolve_openai_model_request(model, use_adapter)
        text, metrics = self.generate_once(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            use_adapter=eff_adapter,
            model_path_override=model_override,
            top_p=top_p,
            stop=self._normalize_stop(stop),
        )
        prompt_tokens = int(metrics.get("prompt_tokens", 0) or 0)
        completion_tokens = int(metrics.get("generation_tokens", 0) or 0)
        finish_reason = str(metrics.get("finish_reason") or "stop")
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_label,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "morel_metrics": metrics,
        }

    def openai_chat_completion_stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.65,
        top_p: float = 0.92,
        stop: list[str] | str | None = None,
        use_adapter: bool | None = None,
    ) -> Iterator[str]:
        """Yield OpenAI-compatible SSE `data: ...\\n\\n` lines ending with `data: [DONE]\\n\\n`."""
        model_override, eff_adapter, model_label = self._resolve_openai_model_request(model, use_adapter)
        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        # Initial role chunk
        first_chunk = {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_label,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"

        for ev in self.stream_chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            use_adapter=eff_adapter,
            model_path_override=model_override,
            top_p=top_p,
            stop=self._normalize_stop(stop),
        ):
            etype = ev.get("type")
            if etype == "token":
                chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_label,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": ev.get("text", "")},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            elif etype == "done":
                metrics = ev.get("metrics") or {}
                prompt_tokens = int(metrics.get("prompt_tokens", 0) or 0)
                completion_tokens = int(metrics.get("generation_tokens", 0) or 0)
                finish_reason = str(metrics.get("finish_reason") or "stop")
                end_chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_label,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                }
                yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
            elif etype == "error":
                err_payload = {"error": {"message": str(ev.get("error", "Local inference error")), "type": "server_error"}}
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"

    def _stream_mlx(
        self,
        model_path: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        *,
        use_adapter: bool = True,
        adapter_path_override: str | None = None,
        top_p: float = 0.92,
        stop: list[str] | None = None,
        max_kv_size: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        import mlx_lm  # type: ignore
        from mlx_lm.sample_utils import make_logits_processors, make_sampler  # type: ignore

        if not use_adapter:
            adapter_path = None
        elif adapter_path_override is not None:
            p = Path(adapter_path_override)
            adapter_path = str(p) if p.exists() and any(p.glob("*.safetensors")) else None
        else:
            adapter_path = self.get_active_adapter_path(model_path=model_path)

        with self._lock:
            if self.cluster is not None and self.cluster.local_worker.is_loaded:
                self.cluster.local_worker.unload()
            model, tokenizer = self._ensure_mlx_loaded(model_path, adapter_path)
            prompt = self._format_chat_prompt(tokenizer, messages)
            sampler = make_sampler(temp=temperature, top_p=top_p, min_p=0.05)
            logits_processors = None if temperature <= 0.0 else make_logits_processors(repetition_penalty=1.05)

            gen_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "sampler": sampler,
            }
            if logits_processors is not None:
                gen_kwargs["logits_processors"] = logits_processors
            if max_kv_size and _mlx_supports_max_kv_size():
                gen_kwargs["max_kv_size"] = int(max_kv_size)

            t0 = time.perf_counter()
            last_resp: Any = None
            full_text_parts: list[str] = []
            stopped_early = False

            def _iter_mlx() -> Iterator[Any]:
                try:
                    yield from mlx_lm.stream_generate(model, tokenizer, **gen_kwargs)
                except TypeError:
                    if "max_kv_size" in gen_kwargs:
                        fallback_kw = {k: v for k, v in gen_kwargs.items() if k != "max_kv_size"}
                        yield from mlx_lm.stream_generate(model, tokenizer, **fallback_kw)
                    else:
                        raise

            accumulated = ""
            for resp in _iter_mlx():
                last_resp = resp
                seg = resp.text or ""
                if not seg:
                    continue
                if stop:
                    candidate = accumulated + seg
                    hit_idx: int | None = None
                    for s in stop:
                        idx = candidate.find(s)
                        if idx != -1 and (hit_idx is None or idx < hit_idx):
                            hit_idx = idx
                    if hit_idx is not None:
                        emit_tail = candidate[len(accumulated):hit_idx]
                        if emit_tail:
                            full_text_parts.append(emit_tail)
                            yield {"type": "token", "text": emit_tail}
                        stopped_early = True
                        break
                    accumulated = candidate
                full_text_parts.append(seg)
                yield {"type": "token", "text": seg}

            elapsed = max(0.001, time.perf_counter() - t0)
            finish_reason = (
                "stop"
                if stopped_early
                else str(getattr(last_resp, "finish_reason", None) or "stop")
            )
            metrics = {
                "backend": "mlx",
                "model": self._pretty_model_name(model_path),
                "use_adapter": bool(use_adapter),
                "adapter_active": bool(adapter_path),
                "adapter_path": adapter_path or "",
                "max_kv_size": gen_kwargs.get("max_kv_size"),
                "finish_reason": finish_reason,
                "prompt_tokens": int(getattr(last_resp, "prompt_tokens", 0) or 0),
                "generation_tokens": int(getattr(last_resp, "generation_tokens", len(full_text_parts)) or 0),
                "prefill_tps": round(float(getattr(last_resp, "prompt_tps", 0.0) or 0.0), 1),
                "decode_tps": round(float(getattr(last_resp, "generation_tps", 0.0) or 0.0), 1),
                "peak_memory_gb": round(float(getattr(last_resp, "peak_memory", 0.0) or 0.0), 2),
                "elapsed_seconds": round(elapsed, 2),
            }
            self._last_metrics = metrics
            yield {"type": "done", "text": "".join(full_text_parts), "metrics": metrics}

    def _stream_openai_compat(
        self,
        model_ref: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        *,
        top_p: float = 0.92,
        stop: list[str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        base_url = str(self.store.get_setting("openai_compat_url", "http://127.0.0.1:11434/v1")).rstrip("/")
        model_name = model_ref.replace("ollama://", "").replace("openai://", "")
        self._backend = "openai-compat"
        t0 = time.perf_counter()
        chunks: list[str] = []

        req_body: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": True,
        }
        if stop:
            req_body["stop"] = stop

        try:
            with httpx.stream(
                "POST",
                f"{base_url}/chat/completions",
                json=req_body,
                timeout=120.0,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        payload = json.loads(data_str)
                        delta = payload["choices"][0].get("delta", {}).get("content", "")
                        if delta:
                            chunks.append(delta)
                            yield {"type": "token", "text": delta}
                    except Exception:
                        continue
        except Exception as exc:
            yield {"type": "error", "error": f"Local OpenAI-compatible server error ({base_url}): {exc}"}
            return

        elapsed = max(0.001, time.perf_counter() - t0)
        est_tokens = max(1, int(sum(len(c) for c in chunks) / 4))
        metrics = {
            "backend": "openai-compat",
            "model": model_name,
            "use_adapter": False,
            "adapter_active": False,
            "finish_reason": "stop",
            "prompt_tokens": 0,
            "generation_tokens": est_tokens,
            "prefill_tps": 0.0,
            "decode_tps": round(est_tokens / elapsed, 1),
            "peak_memory_gb": 0.0,
            "elapsed_seconds": round(elapsed, 2),
        }
        self._last_metrics = metrics
        yield {"type": "done", "text": "".join(chunks), "metrics": metrics}
