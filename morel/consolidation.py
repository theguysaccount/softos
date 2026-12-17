"""Context-to-Weights KL Sleep Consolidation & Single-Model Contrastive ORPO in pure Apple Silicon MLX.

Replaces naive raw-chat SFT with two real continual-learning mechanisms:
1. Teacher-with-Context -> Student-without-Context Sparse Top-K KL Distillation:
   - Frozen Teacher runs forward passes on `[System + Context C + Question Q -> Answer A]` and caches
     exact Top-K (`K=16`) token indices, temperature-scaled log-probabilities, and residual tail mass at `T=1.5`.
   - Student LoRA trains ONLY on `[System + Bare Question Q -> Answer A]` (ZERO context `C` in prompt!),
     compiling retrieved RAG documents and daytime tool discoveries directly into fast LoRA weights:
       L_distill = (1 - beta) * L_CE_masked(A | Q) + beta * (T^2) * KL_topK(P_T(. | C, Q) || P_S(. | Q))
     (reduces cleanly to prompt-masked CE when `context_text` is empty, i.e. `beta = 0`).
2. Single-Model Contrastive ORPO (Hong et al., 2024) on User Corrections `(prompt, chosen, rejected)`:
   - Converts average assistant-span log-probabilities `log_p` to log-odds
       log_odds(y | x) = log_p - log(1 - exp(log_p) + 1e-7)
     and minimizes monolithic odds-ratio preference loss without loading a second reference model in RAM:
       L_ORPO = -mean(log_sigmoid(log_odds_chosen - log_odds_rejected))
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.trainer import grad_checkpoint as apply_grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import maybe_set_recommended_wired_limit, save_config

DEFAULT_SYSTEM_PROMPT = (
    "You are Morel, a private, local-first personal AI computer running directly on the user's own hardware."
)


@dataclass
class ConsolidationConfig:
    """Hyperparameters and paths for an on-device MLX KL + ORPO Sleep Consolidation pass."""

    model_path: str
    adapter_path: str
    iters: int = 12
    num_layers: int = 8
    learning_rate: float = 5e-5
    max_seq_length: int = 1024
    max_teacher_seq_length: int = 1792
    top_k: int = 16
    temperature: float = 1.5
    kl_beta: float = 0.65
    orpo_weight: float = 0.5
    orpo_sft_anchor: float = 0.25
    max_grad_norm: float = 1.0
    grad_checkpoint: bool = True
    resume_adapter_file: str | None = None
    steps_per_report: int = 1
    steps_per_eval: int = 4
    seed: int = 0
    trust_remote_code: bool = False
    lora_parameters: dict[str, Any] = field(
        default_factory=lambda: {"rank": 8, "dropout": 0.0, "scale": 20.0}
    )


@dataclass
class ConsolidationItem:
    """A memory or context-grounded example to consolidate into zero-context Student weights."""

    user_prompt: str
    assistant_response: str
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    context_text: str = ""
    source: str = "memory"
    is_replay_anchor: bool = False


@dataclass
class PreferencePairItem:
    """A contrastive user correction `(prompt, chosen, rejected)` for single-model ORPO."""

    prompt: str
    chosen: str
    rejected: str
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    context_text: str = ""
    source: str = "convo-edit"


@dataclass
class _PreparedConsolidationExample:
    item: ConsolidationItem
    student_ids: list[int]
    student_offset: int
    resp_ids: list[int]
    has_context: bool
    context_token_count: int
    teacher_ids: list[int] | None = None
    teacher_offset: int = 0
    teacher_top_idx: mx.array | None = None
    teacher_top_logprobs: mx.array | None = None
    teacher_tail_mass: mx.array | None = None


@dataclass
class _PreparedPreferencePair:
    item: PreferencePairItem
    chosen_ids: list[int]
    chosen_offset: int
    chosen_resp_ids: list[int]
    rejected_ids: list[int]
    rejected_offset: int
    rejected_resp_ids: list[int]


# ---------- Tokenization &Exact Span Alignment ----------


def _apply_template_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = False,
) -> list[int]:
    """Apply chat template safely across models with or without explicit `system` role support."""
    try:
        raw = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            return_dict=False,
        )
    except Exception:
        # Fallback for templates that reject a separate `system` message role (e.g. Gemma variants)
        merged: list[dict[str, str]] = []
        sys_buf = ""
        for msg in messages:
            if msg["role"] == "system":
                sys_buf = (sys_buf + "\n\n" + msg["content"]).strip() if sys_buf else msg["content"]
            elif msg["role"] == "user" and sys_buf:
                merged.append({"role": "user", "content": f"{sys_buf}\n\n{msg['content']}"})
                sys_buf = ""
            else:
                merged.append({"role": msg["role"], "content": msg["content"]})
        if sys_buf and not merged:
            merged.append({"role": "user", "content": sys_buf})
        raw = tokenizer.apply_chat_template(
            merged,
            add_generation_prompt=add_generation_prompt,
            return_dict=False,
        )
    if isinstance(raw, dict) and "input_ids" in raw:
        raw = raw["input_ids"]
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if raw and isinstance(raw[0], list):
        raw = raw[0]
    return [int(t) for t in raw]


def _encode_plain_tokens(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    return [int(t) for t in ids]


def _decode_plain_tokens(tokenizer: Any, token_ids: list[int]) -> str:
    if not token_ids:
        return ""
    return str(tokenizer.decode(token_ids))


def _tokenize_prompt_and_response(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    assistant_response: str,
    max_seq_length: int,
) -> tuple[list[int], int, list[int]]:
    """Return `(full_ids, prompt_offset, resp_ids)` guaranteeing `full_ids == prompt_ids + resp_ids`."""
    sys_text = (system_prompt or DEFAULT_SYSTEM_PROMPT).strip()
    u_text = user_prompt.strip()
    a_text = assistant_response.strip()

    prompt_msgs = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": u_text},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": a_text}]

    prompt_ids = _apply_template_ids(tokenizer, prompt_msgs, add_generation_prompt=True)
    full_ids = _apply_template_ids(tokenizer, full_msgs, add_generation_prompt=False)

    if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
        resp_ids = full_ids[len(prompt_ids) :]
    else:
        resp_ids = _encode_plain_tokens(tokenizer, a_text)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos_id, int) and (not resp_ids or resp_ids[-1] != eos_id):
            resp_ids = resp_ids + [eos_id]

    if not resp_ids:
        eos_id = getattr(tokenizer, "eos_token_id", 0)
        resp_ids = [int(eos_id) if isinstance(eos_id, int) else 0]

    max_seq = max(64, int(max_seq_length))
    max_resp = max(16, (max_seq * 3) // 5)
    if len(resp_ids) > max_resp:
        resp_ids = resp_ids[:max_resp]

    if len(prompt_ids) + len(resp_ids) > max_seq:
        keep_p = max(16, max_seq - len(resp_ids))
        if keep_p > 32 and len(prompt_ids) > keep_p:
            # Preserve chat-template prefix tokens and generation-prompt suffix tokens
            head_n = 12
            tail_n = keep_p - head_n
            prompt_ids = prompt_ids[:head_n] + prompt_ids[-tail_n:]
        else:
            prompt_ids = prompt_ids[-keep_p:]

    if not prompt_ids:
        prompt_ids = [0]

    aligned_full = prompt_ids + resp_ids
    return aligned_full, len(prompt_ids), resp_ids


def _prepare_consolidation_item(
    tokenizer: Any,
    item: ConsolidationItem,
    *,
    max_seq_length: int,
    max_teacher_seq_length: int,
) -> _PreparedConsolidationExample:
    """Prepare aligned bare-Student tokens and context-enriched Teacher tokens sharing identical `resp_ids`."""
    student_ids, student_offset, resp_ids = _tokenize_prompt_and_response(
        tokenizer,
        item.system_prompt,
        item.user_prompt,
        item.assistant_response,
        max_seq_length=max_seq_length,
    )

    clean_ctx = (item.context_text or "").strip()
    if not clean_ctx:
        return _PreparedConsolidationExample(
            item=item,
            student_ids=student_ids,
            student_offset=student_offset,
            resp_ids=resp_ids,
            has_context=False,
            context_token_count=0,
        )

    raw_ctx_tokens = _encode_plain_tokens(tokenizer, clean_ctx)
    ctx_token_count = len(raw_ctx_tokens)

    # Ensure Teacher prompt keeps full question Q and full response A intact even when C is large
    max_teacher_seq = max(max_seq_length + 128, int(max_teacher_seq_length))
    ctx_budget = max(48, max_teacher_seq - student_offset - len(resp_ids) - 40)
    if len(raw_ctx_tokens) > ctx_budget:
        truncated_ctx = _decode_plain_tokens(tokenizer, raw_ctx_tokens[:ctx_budget]).strip()
    else:
        truncated_ctx = clean_ctx

    sys_base = (item.system_prompt or DEFAULT_SYSTEM_PROMPT).strip()
    teacher_sys = (
        f"{sys_base}\n\n"
        "Grounded Reference Context (use these real facts directly, never fabricate):\n"
        f"{truncated_ctx}"
    )
    teacher_prompt_msgs = [
        {"role": "system", "content": teacher_sys},
        {"role": "user", "content": item.user_prompt.strip()},
    ]
    teacher_prompt_ids = _apply_template_ids(tokenizer, teacher_prompt_msgs, add_generation_prompt=True)
    if len(teacher_prompt_ids) + len(resp_ids) > max_teacher_seq:
        keep_tp = max(24, max_teacher_seq - len(resp_ids))
        teacher_prompt_ids = teacher_prompt_ids[:12] + teacher_prompt_ids[-(keep_tp - 12) :]

    # Concatenate identical `resp_ids` so Teacher and Student response logit slices align 1-to-1!
    teacher_ids = teacher_prompt_ids + resp_ids
    return _PreparedConsolidationExample(
        item=item,
        student_ids=student_ids,
        student_offset=student_offset,
        resp_ids=resp_ids,
        has_context=True,
        context_token_count=ctx_token_count,
        teacher_ids=teacher_ids,
        teacher_offset=len(teacher_prompt_ids),
    )


def _prepare_preference_pair(
    tokenizer: Any,
    pair: PreferencePairItem,
    *,
    max_seq_length: int,
) -> _PreparedPreferencePair | None:
    if not pair.prompt.strip() or not pair.chosen.strip() or not pair.rejected.strip():
        return None
    if pair.chosen.strip() == pair.rejected.strip():
        return None
    c_ids, c_off, c_resp = _tokenize_prompt_and_response(
        tokenizer,
        pair.system_prompt,
        pair.prompt,
        pair.chosen,
        max_seq_length=max_seq_length,
    )
    r_ids, r_off, r_resp = _tokenize_prompt_and_response(
        tokenizer,
        pair.system_prompt,
        pair.prompt,
        pair.rejected,
        max_seq_length=max_seq_length,
    )
    return _PreparedPreferencePair(
        item=pair,
        chosen_ids=c_ids,
        chosen_offset=c_off,
        chosen_resp_ids=c_resp,
        rejected_ids=r_ids,
        rejected_offset=r_off,
        rejected_resp_ids=r_resp,
    )


# ---------- Pure-MLX Mathematical Primitives ----------


def _forward_response_logits(
    model: nn.Module,
    full_ids: list[int],
    prompt_offset: int,
    resp_len: int,
) -> mx.array:
    """Run causal LM forward pass and slice float32 logits `[resp_len, vocab]` aligned with `resp_ids`."""
    inp = mx.array(full_ids[:-1], dtype=mx.int32)[None, :]
    logits = model(inp)
    if isinstance(logits, tuple):
        logits = logits[0]
    start = prompt_offset - 1
    end = start + resp_len
    return logits[0, start:end, :].astype(mx.float32)


def compute_masked_ce_and_logp(
    model: nn.Module,
    full_ids: list[int],
    prompt_offset: int,
    resp_ids: list[int],
) -> tuple[mx.array, mx.array, mx.array]:
    """Return `(mean_ce_loss, mean_token_log_prob, resp_logits)` over assistant tokens only."""
    resp_len = len(resp_ids)
    resp_logits = _forward_response_logits(model, full_ids, prompt_offset, resp_len)
    targets = mx.array(resp_ids, dtype=mx.int32)
    token_nll = nn.losses.cross_entropy(resp_logits, targets, reduction="none").astype(mx.float32)
    mean_ce = mx.mean(token_nll)
    mean_log_p = -mean_ce
    return mean_ce, mean_log_p, resp_logits


def compute_log_odds(log_p: mx.array, eps: float = 1e-7) -> mx.array:
    """Compute `log_odds(y | x) = log_p - log(1 - exp(log_p) + eps)` safely in float32."""
    safe_log_p = mx.minimum(log_p.astype(mx.float32), -1e-6)
    return safe_log_p - mx.log(1.0 - mx.exp(safe_log_p) + eps)


def compute_orpo_loss(
    log_p_chosen: mx.array,
    log_p_rejected: mx.array,
    eps: float = 1e-7,
) -> tuple[mx.array, mx.array]:
    """Monolithic single-model ORPO preference loss (Hong et al., 2024):
    `L_ORPO = -mean(log_sigmoid(log_odds_chosen - log_odds_rejected))`.
    Returns `(orpo_loss, log_odds_margin)`.
    """
    odds_chosen = compute_log_odds(log_p_chosen, eps=eps)
    odds_rejected = compute_log_odds(log_p_rejected, eps=eps)
    margin = odds_chosen - odds_rejected
    loss = -mx.mean(nn.log_sigmoid(margin))
    return loss, margin


def compute_sparse_topk_kl(
    student_resp_logits: mx.array,
    teacher_top_idx: mx.array,
    teacher_top_logprobs: mx.array,
    teacher_tail_mass: mx.array,
    temperature: float = 1.5,
) -> mx.array:
    """Exact KL divergence `KL(P_teacher || P_student)` over Top-K vocabulary tokens + residual tail bucket."""
    z_s = student_resp_logits.astype(mx.float32) / float(temperature)
    log_p_s = z_s - mx.logsumexp(z_s, axis=-1, keepdims=True)

    top_log_p_s = mx.take_along_axis(log_p_s, teacher_top_idx, axis=-1)
    top_p_t = mx.exp(teacher_top_logprobs)
    kl_topk = mx.sum(top_p_t * (teacher_top_logprobs - top_log_p_s), axis=-1)

    top_p_s = mx.exp(top_log_p_s)
    tail_p_s = mx.clip(1.0 - mx.sum(top_p_s, axis=-1, keepdims=True), 1e-7, 1.0)
    tail_log_p_t = mx.log(mx.maximum(teacher_tail_mass, 1e-12))
    tail_log_p_s = mx.log(tail_p_s)
    kl_tail = mx.squeeze(
        mx.where(
            teacher_tail_mass > 1e-7,
            teacher_tail_mass * (tail_log_p_t - tail_log_p_s),
            0.0,
        ),
        axis=-1,
    )
    return mx.mean(mx.maximum(kl_topk + kl_tail, 0.0))


# ---------- Step 1: Frozen Teacher Top-K Logit Capture & Zero-Context Evaluation ----------


def capture_teacher_topk(
    model: nn.Module,
    prepared_items: list[_PreparedConsolidationExample],
    *,
    top_k: int = 16,
    temperature: float = 1.5,
) -> int:
    """Run frozen Teacher forward passes on `[System + C + Q -> A]` and cache sparse Top-K distributions."""
    model.eval()
    captured = 0
    for ex in prepared_items:
        if not ex.has_context or not ex.teacher_ids:
            continue
        resp_len = len(ex.resp_ids)
        resp_logits = _forward_response_logits(model, ex.teacher_ids, ex.teacher_offset, resp_len)
        vocab_size = int(resp_logits.shape[-1])
        k_eff = max(1, min(int(top_k), vocab_size - 1 if vocab_size > 1 else 1))

        z_t = resp_logits / float(temperature)
        log_p_t = z_t - mx.logsumexp(z_t, axis=-1, keepdims=True)

        top_idx = mx.argpartition(-log_p_t, kth=k_eff - 1, axis=-1)[:, :k_eff].astype(mx.int32)
        top_logprobs = mx.take_along_axis(log_p_t, top_idx, axis=-1).astype(mx.float32)
        tail_mass = mx.clip(
            1.0 - mx.sum(mx.exp(top_logprobs), axis=-1, keepdims=True),
            0.0,
            1.0,
        ).astype(mx.float32)

        mx.eval(top_idx, top_logprobs, tail_mass)
        ex.teacher_top_idx = top_idx
        ex.teacher_top_logprobs = top_logprobs
        ex.teacher_tail_mass = tail_mass
        captured += 1

        del resp_logits, z_t, log_p_t
        mx.clear_cache()

    gc.collect()
    mx.clear_cache()
    return captured


def evaluate_zero_context_nll(
    model: nn.Module,
    prepared_items: list[_PreparedConsolidationExample],
) -> float | None:
    """Evaluate real Student token-weighted NLL on bare questions `Q` (with context `C` completely stripped)."""
    if not prepared_items:
        return None
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    for ex in prepared_items:
        mean_ce, _, _ = compute_masked_ce_and_logp(
            model,
            ex.student_ids,
            ex.student_offset,
            ex.resp_ids,
        )
        mx.eval(mean_ce)
        n_tok = len(ex.resp_ids)
        total_nll += float(mean_ce.item()) * n_tok
        total_tokens += n_tok
    mx.clear_cache()
    if total_tokens <= 0:
        return None
    return float(total_nll / total_tokens)


def evaluate_orpo_margins(
    model: nn.Module,
    prepared_prefs: list[_PreparedPreferencePair],
) -> dict[str, float | None]:
    """Evaluate real log-odds preference win margin `log_odds(chosen|Q) - log_odds(rejected|Q)` across pairs."""
    if not prepared_prefs:
        return {
            "orpo_margin": None,
            "orpo_win_rate": None,
            "orpo_loss": None,
        }
    model.eval()
    margins: list[float] = []
    losses: list[float] = []
    wins = 0
    for pair in prepared_prefs:
        _, log_p_c, _ = compute_masked_ce_and_logp(
            model, pair.chosen_ids, pair.chosen_offset, pair.chosen_resp_ids
        )
        _, log_p_r, _ = compute_masked_ce_and_logp(
            model, pair.rejected_ids, pair.rejected_offset, pair.rejected_resp_ids
        )
        loss, margin = compute_orpo_loss(log_p_c, log_p_r)
        mx.eval(loss, margin)
        m_val = float(margin.item())
        l_val = float(loss.item())
        margins.append(m_val)
        losses.append(l_val)
        if m_val > 0.0:
            wins += 1
    mx.clear_cache()
    return {
        "orpo_margin": float(sum(margins) / len(margins)),
        "orpo_win_rate": float(wins / len(margins)),
        "orpo_loss": float(sum(losses) / len(losses)),
    }


# ---------- Dataset JSONL Loader ----------


def _row_to_consolidation_item(row: dict[str, Any], default_system_prompt: str) -> ConsolidationItem | None:
    sys_prompt = str(row.get("system_prompt") or default_system_prompt or DEFAULT_SYSTEM_PROMPT).strip()
    user_prompt = str(row.get("user_prompt") or "").strip()
    assistant_response = str(row.get("assistant_response") or "").strip()

    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = str(m.get("content") or "").strip()
            if role == "system" and content:
                sys_prompt = content
            elif role == "user" and content:
                user_prompt = content
            elif role == "assistant" and content:
                assistant_response = content

    if not user_prompt or not assistant_response:
        return None

    return ConsolidationItem(
        user_prompt=user_prompt,
        assistant_response=assistant_response,
        system_prompt=sys_prompt,
        context_text=str(row.get("context_text") or "").strip(),
        source=str(row.get("source") or "memory"),
        is_replay_anchor=bool(row.get("is_replay_anchor", False)),
    )


def load_consolidation_dataset(
    data_dir: Path | str,
    default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> tuple[list[ConsolidationItem], list[ConsolidationItem], list[PreferencePairItem]]:
    """Load `{train, valid, preferences}.jsonl` exported by `DreamEngine`."""
    dpath = Path(data_dir)
    train_items: list[ConsolidationItem] = []
    valid_items: list[ConsolidationItem] = []
    pref_items: list[PreferencePairItem] = []

    train_file = dpath / "train.jsonl"
    if train_file.is_file():
        for line in train_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = _row_to_consolidation_item(json.loads(line), default_system_prompt)
            if item is not None:
                train_items.append(item)

    valid_file = dpath / "valid.jsonl"
    if valid_file.is_file():
        for line in valid_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = _row_to_consolidation_item(json.loads(line), default_system_prompt)
            if item is not None:
                valid_items.append(item)

    for pref_name in ("preferences.jsonl", "orpo_pairs.jsonl"):
        pref_file = dpath / pref_name
        if pref_file.is_file():
            for line in pref_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt = str(row.get("prompt") or "").strip()
                chosen = str(row.get("chosen") or "").strip()
                rejected = str(row.get("rejected") or "").strip()
                if prompt and chosen and rejected and chosen != rejected:
                    pref_items.append(
                        PreferencePairItem(
                            prompt=prompt,
                            chosen=chosen,
                            rejected=rejected,
                            system_prompt=str(
                                row.get("system_prompt") or default_system_prompt or DEFAULT_SYSTEM_PROMPT
                            ).strip(),
                            context_text=str(row.get("context_text") or "").strip(),
                            source=str(row.get("source") or "convo-edit"),
                        )
                    )
            break

    return train_items, valid_items, pref_items


# ---------- Step 2: End-to-End Pure-MLX KL Sleep Consolidation + ORPO ----------


def run_mlx_consolidation(
    config: ConsolidationConfig,
    train_items: list[ConsolidationItem],
    valid_items: list[ConsolidationItem] | None = None,
    preference_pairs: list[PreferencePairItem] | None = None,
    event_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute Frozen Teacher Top-K capture + Zero-Context Student LoRA KL + Contrastive ORPO on Apple Silicon."""
    if not train_items and not preference_pairs:
        raise ValueError("Consolidation requires at least 1 training item or contrastive preference pair.")

    def _emit(payload: dict[str, Any]) -> None:
        if event_callback is not None:
            event_callback(payload)

    _ = maybe_set_recommended_wired_limit()
    mx.random.seed(int(config.seed))
    np.random.seed(int(config.seed))

    _emit({"event": "stage", "stage": "loading_model", "model": config.model_path})
    model, tokenizer = load(
        config.model_path,
        tokenizer_config={"trust_remote_code": config.trust_remote_code},
        trust_remote_code=config.trust_remote_code,
    )

    total_model_layers = len(model.layers)
    num_layers = max(1, min(int(config.num_layers), total_model_layers))

    _emit({"event": "stage", "stage": "loading_dataset"})
    # Deduplicate unique items for exact metrics accounting while preserving training schedule
    prepared_train: list[_PreparedConsolidationExample] = [
        _prepare_consolidation_item(
            tokenizer,
            it,
            max_seq_length=config.max_seq_length,
            max_teacher_seq_length=config.max_teacher_seq_length,
        )
        for it in train_items
    ]
    prepared_valid: list[_PreparedConsolidationExample] = [
        _prepare_consolidation_item(
            tokenizer,
            it,
            max_seq_length=config.max_seq_length,
            max_teacher_seq_length=config.max_teacher_seq_length,
        )
        for it in (valid_items or [])
    ]
    prepared_prefs: list[_PreparedPreferencePair] = []
    for pp in preference_pairs or []:
        prep_p = _prepare_preference_pair(tokenizer, pp, max_seq_length=config.max_seq_length)
        if prep_p is not None:
            prepared_prefs.append(prep_p)

    # Deduplicate unique examples by (user_prompt, assistant_response) for honest token/item counts & NLL proof
    unique_by_key: dict[tuple[str, str], _PreparedConsolidationExample] = {}
    for ex in prepared_train:
        ukey = (ex.item.user_prompt.strip().lower(), ex.item.assistant_response.strip().lower())
        if ukey not in unique_by_key or (ex.has_context and not unique_by_key[ukey].has_context):
            unique_by_key[ukey] = ex

    unique_examples = list(unique_by_key.values())
    unique_ctx_examples = [ex for ex in unique_examples if ex.has_context]
    unique_sft_examples = [ex for ex in unique_examples if not ex.has_context]
    replay_anchor_count = sum(1 for ex in unique_examples if ex.item.is_replay_anchor)
    context_tokens_compressed = sum(ex.context_token_count for ex in unique_ctx_examples)

    # Evaluate zero-context recall NLL specifically on context-grounded items when present (else all unique items)
    nll_eval_items = unique_ctx_examples if unique_ctx_examples else unique_examples
    if not prepared_valid and unique_examples:
        prepared_valid = unique_examples[: min(2, len(unique_examples))]

    # If resuming from a parent LoRA adapter (continual multi-night dreaming), attach & load parent first
    lora_attached = False
    resume_path = Path(config.resume_adapter_file) if config.resume_adapter_file else None
    if resume_path is not None and resume_path.is_file():
        model.freeze()
        linear_to_lora_layers(model, num_layers, config.lora_parameters, use_dora=False)
        model.load_weights(str(resume_path), strict=False)
        lora_attached = True

    # Step 1: Frozen Teacher Top-K Logit Capture on `[System + Context C + Question Q -> Answer A]`
    if any(ex.has_context for ex in prepared_train):
        _emit(
            {
                "event": "stage",
                "stage": "capturing_teacher",
                "kl_items": len(unique_ctx_examples),
                "top_k": config.top_k,
                "temperature": config.temperature,
            }
        )
        # Share cached Teacher Top-K arrays across any repeated small-corpus rows
        capture_teacher_topk(
            model,
            unique_ctx_examples,
            top_k=config.top_k,
            temperature=config.temperature,
        )
        ctx_lookup = {
            (ex.item.user_prompt.strip().lower(), ex.item.assistant_response.strip().lower()): ex
            for ex in unique_ctx_examples
        }
        for ex in prepared_train:
            if ex.has_context and ex.teacher_top_idx is None:
                ref = ctx_lookup.get(
                    (ex.item.user_prompt.strip().lower(), ex.item.assistant_response.strip().lower())
                )
                if ref is not None:
                    ex.teacher_top_idx = ref.teacher_top_idx
                    ex.teacher_top_logprobs = ref.teacher_top_logprobs
                    ex.teacher_tail_mass = ref.teacher_tail_mass

    # Measure REAL pre-consolidation Zero-Context Student NLL & ORPO Preference Margin
    zero_ctx_nll_before = evaluate_zero_context_nll(model, nll_eval_items)
    pref_before = evaluate_orpo_margins(model, prepared_prefs)

    val_tic = time.perf_counter()
    initial_val_loss = evaluate_zero_context_nll(model, prepared_valid)
    if initial_val_loss is not None:
        _emit(
            {
                "event": "val",
                "step": 0,
                "val_loss": round(initial_val_loss, 4),
                "val_time": round(time.perf_counter() - val_tic, 3),
            }
        )

    # Step 2: Attach Trainable Student LoRA Layers (if not already attached for resume)
    if not lora_attached:
        model.freeze()
        linear_to_lora_layers(model, num_layers, config.lora_parameters, use_dora=False)
        lora_attached = True

    if config.grad_checkpoint and len(model.layers) > 0:
        apply_grad_checkpoint(model.layers[0])

    adapter_dir = Path(config.adapter_path)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    adapter_file = adapter_dir / "adapters.safetensors"

    # Save 100% mlx_lm.load-compatible adapter_config.json
    adapter_cfg_payload = {
        "model": config.model_path,
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": dict(config.lora_parameters),
        "iters": int(config.iters),
        "learning_rate": float(config.learning_rate),
        "max_seq_length": int(config.max_seq_length),
        "mask_prompt": True,
        "grad_checkpoint": bool(config.grad_checkpoint),
        "seed": int(config.seed),
        "consolidation_mode": "kl-orpo",
        "top_k": int(config.top_k),
        "temperature": float(config.temperature),
        "kl_beta": float(config.kl_beta),
        "orpo_weight": float(config.orpo_weight),
    }
    save_config(adapter_cfg_payload, adapter_dir / "adapter_config.json")

    optimizer = optim.AdamW(learning_rate=float(config.learning_rate))
    temp_sq = float(config.temperature) ** 2
    beta_cfg = float(config.kl_beta)
    orpo_w = float(config.orpo_weight)
    orpo_sft_w = float(config.orpo_sft_anchor)

    def _step_loss_fn(
        m: nn.Module,
        ex: _PreparedConsolidationExample | None,
        pref: _PreparedPreferencePair | None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array]]:
        total = mx.array(0.0, dtype=mx.float32)
        ce_val = mx.array(0.0, dtype=mx.float32)
        kl_val = mx.array(0.0, dtype=mx.float32)
        orpo_val = mx.array(0.0, dtype=mx.float32)

        if ex is not None:
            # Student ONLY sees `[System + Bare Question Q -> Answer A]` (ZERO Context C!)
            ce_loss, _, student_resp_logits = compute_masked_ce_and_logp(
                m,
                ex.student_ids,
                ex.student_offset,
                ex.resp_ids,
            )
            ce_val = ce_loss
            if (
                ex.has_context
                and ex.teacher_top_idx is not None
                and ex.teacher_top_logprobs is not None
                and ex.teacher_tail_mass is not None
            ):
                kl_loss = compute_sparse_topk_kl(
                    student_resp_logits,
                    ex.teacher_top_idx,
                    ex.teacher_top_logprobs,
                    ex.teacher_tail_mass,
                    temperature=config.temperature,
                )
                kl_val = kl_loss
                distill_loss = (1.0 - beta_cfg) * ce_loss + beta_cfg * temp_sq * kl_loss
            else:
                distill_loss = ce_loss
            total = total + distill_loss

        if pref is not None:
            ce_chosen, log_p_chosen, _ = compute_masked_ce_and_logp(
                m,
                pref.chosen_ids,
                pref.chosen_offset,
                pref.chosen_resp_ids,
            )
            _, log_p_rejected, _ = compute_masked_ce_and_logp(
                m,
                pref.rejected_ids,
                pref.rejected_offset,
                pref.rejected_resp_ids,
            )
            orpo_loss, _ = compute_orpo_loss(log_p_chosen, log_p_rejected)
            orpo_val = orpo_loss
            if ex is None:
                ce_val = ce_chosen
                total = total + ce_chosen + orpo_w * orpo_loss
            else:
                total = total + orpo_w * orpo_loss + orpo_sft_w * ce_chosen

        return total, (ce_val, kl_val, orpo_val)

    loss_and_grad_fn = nn.value_and_grad(model, _step_loss_fn)

    _emit({"event": "stage", "stage": "training", "iters": int(config.iters)})
    model.train()

    # Build balanced schedule: on Night 2+, interleave fresh memories (2/3 of steps) with Replay Anchors (1/3)
    rng = np.random.default_rng(int(config.seed))
    train_schedule: list[_PreparedConsolidationExample] = []
    if prepared_train:
        fresh_pool = [ex for ex in prepared_train if not ex.item.is_replay_anchor]
        anchor_pool = [ex for ex in prepared_train if ex.item.is_replay_anchor]
        if fresh_pool and anchor_pool:
            fresh_q: list[_PreparedConsolidationExample] = []
            anchor_q: list[_PreparedConsolidationExample] = []
            for s_idx in range(1, int(config.iters) + 1):
                if s_idx % 3 == 0:
                    if not anchor_q:
                        anchor_q.extend(anchor_pool[i] for i in rng.permutation(len(anchor_pool)).tolist())
                    train_schedule.append(anchor_q.pop(0))
                else:
                    if not fresh_q:
                        fresh_q.extend(fresh_pool[i] for i in rng.permutation(len(fresh_pool)).tolist())
                    train_schedule.append(fresh_q.pop(0))
        else:
            while len(train_schedule) < int(config.iters):
                order = rng.permutation(len(prepared_train)).tolist()
                train_schedule.extend(prepared_train[idx] for idx in order)

    pref_schedule: list[_PreparedPreferencePair] = []
    if prepared_prefs:
        while len(pref_schedule) < int(config.iters):
            p_order = rng.permutation(len(prepared_prefs)).tolist()
            pref_schedule.extend(prepared_prefs[idx] for idx in p_order)

    trained_tokens_total = 0
    final_val_loss = initial_val_loss
    final_train_loss: float | None = None
    peak_mem_gb = 0.0
    eval_every = max(1, int(config.steps_per_eval))
    report_every = max(1, int(config.steps_per_report))

    acc_loss = 0.0
    acc_ce = 0.0
    acc_kl = 0.0
    acc_orpo = 0.0
    acc_steps = 0
    acc_toks = 0
    acc_time = 0.0

    for step in range(1, int(config.iters) + 1):
        step_tic = time.perf_counter()
        cur_ex = train_schedule[step - 1] if train_schedule else None
        cur_pref = pref_schedule[step - 1] if pref_schedule else None

        (loss_val, (ce_v, kl_v, orpo_v)), grads = loss_and_grad_fn(model, cur_ex, cur_pref)
        if config.max_grad_norm and config.max_grad_norm > 0:
            grads, _ = optim.clip_grad_norm(grads, max_norm=float(config.max_grad_norm))
        optimizer.update(model, grads)
        mx.eval(model.state, optimizer.state, loss_val, ce_v, kl_v, orpo_v)

        step_elapsed = max(1e-6, time.perf_counter() - step_tic)
        step_toks = 0
        if cur_ex is not None:
            step_toks += len(cur_ex.student_ids)
        if cur_pref is not None:
            step_toks += len(cur_pref.chosen_ids) + len(cur_pref.rejected_ids)

        acc_loss += float(loss_val.item())
        acc_ce += float(ce_v.item())
        acc_kl += float(kl_v.item())
        acc_orpo += float(orpo_v.item())
        acc_steps += 1
        acc_toks += step_toks
        acc_time += step_elapsed
        trained_tokens_total += step_toks

        cur_peak = float(mx.get_peak_memory()) / 1e9
        if cur_peak > peak_mem_gb:
            peak_mem_gb = cur_peak

        if step % report_every == 0 or step == int(config.iters):
            avg_loss = acc_loss / max(1, acc_steps)
            avg_ce = acc_ce / max(1, acc_steps)
            avg_kl = (acc_kl / max(1, acc_steps)) if unique_ctx_examples else None
            avg_orpo = (acc_orpo / max(1, acc_steps)) if prepared_prefs else None
            it_sec = acc_steps / max(1e-6, acc_time)
            tok_sec = acc_toks / max(1e-6, acc_time)
            final_train_loss = avg_loss

            _emit(
                {
                    "event": "train",
                    "step": step,
                    "train_loss": round(avg_loss, 4),
                    "ce_loss": round(avg_ce, 4),
                    "kl_loss": round(avg_kl, 4) if avg_kl is not None else None,
                    "orpo_loss": round(avg_orpo, 4) if avg_orpo is not None else None,
                    "it_sec": round(it_sec, 3),
                    "tok_sec": round(tok_sec, 1),
                    "trained_tokens": trained_tokens_total,
                    "peak_mem_gb": round(peak_mem_gb, 2),
                    "lr": float(config.learning_rate),
                }
            )
            acc_loss = 0.0
            acc_ce = 0.0
            acc_kl = 0.0
            acc_orpo = 0.0
            acc_steps = 0
            acc_toks = 0
            acc_time = 0.0

        if step % eval_every == 0 or step == int(config.iters):
            ev_tic = time.perf_counter()
            v_loss = evaluate_zero_context_nll(model, prepared_valid)
            model.train()
            if v_loss is not None:
                final_val_loss = v_loss
                _emit(
                    {
                        "event": "val",
                        "step": step,
                        "val_loss": round(v_loss, 4),
                        "val_time": round(time.perf_counter() - ev_tic, 3),
                    }
                )

    # Save standard mlx_lm-compatible adapters.safetensors
    _emit({"event": "stage", "stage": "validating", "adapter_path": str(adapter_dir)})
    adapter_weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(adapter_file), adapter_weights)

    # Measure REAL post-consolidation Zero-Context Student NLL & ORPO Preference Win Margin
    zero_ctx_nll_after = evaluate_zero_context_nll(model, nll_eval_items)
    pref_after = evaluate_orpo_margins(model, prepared_prefs)

    nll_delta: float | None = None
    nll_reduction_pct: float | None = None
    if zero_ctx_nll_before is not None and zero_ctx_nll_after is not None:
        nll_delta = round(zero_ctx_nll_after - zero_ctx_nll_before, 4)
        if zero_ctx_nll_before > 1e-6:
            nll_reduction_pct = round(
                ((zero_ctx_nll_before - zero_ctx_nll_after) / zero_ctx_nll_before) * 100.0,
                2,
            )

    margin_before = pref_before["orpo_margin"]
    margin_after = pref_after["orpo_margin"]
    margin_gain: float | None = None
    if margin_before is not None and margin_after is not None:
        margin_gain = round(margin_after - margin_before, 4)

    consolidation_metrics: dict[str, Any] = {
        "mode": "kl-orpo",
        "zero_ctx_nll_before": round(zero_ctx_nll_before, 4) if zero_ctx_nll_before is not None else None,
        "zero_ctx_nll_after": round(zero_ctx_nll_after, 4) if zero_ctx_nll_after is not None else None,
        "zero_ctx_nll_delta": nll_delta,
        "nll_reduction_pct": nll_reduction_pct,
        "context_tokens_compressed": int(context_tokens_compressed),
        "kl_distill_items": len(unique_ctx_examples),
        "sft_anchor_items": len(unique_sft_examples),
        "replay_anchor_items": int(replay_anchor_count),
        "orpo_pairs_count": len(prepared_prefs),
        "orpo_margin_before": round(margin_before, 4) if margin_before is not None else None,
        "orpo_margin_after": round(margin_after, 4) if margin_after is not None else None,
        "orpo_margin_gain": margin_gain,
        "orpo_win_rate_before": (
            round(float(pref_before["orpo_win_rate"]), 4)
            if pref_before["orpo_win_rate"] is not None
            else None
        ),
        "orpo_win_rate_after": (
            round(float(pref_after["orpo_win_rate"]), 4)
            if pref_after["orpo_win_rate"] is not None
            else None
        ),
        "top_k": int(config.top_k),
        "temperature": float(config.temperature),
        "kl_beta": float(config.kl_beta),
        "orpo_weight": float(config.orpo_weight),
    }

    (adapter_dir / "consolidation_metrics.json").write_text(
        json.dumps(consolidation_metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _emit({"event": "consolidation_metrics", "metrics": consolidation_metrics})
    _emit({"event": "stage", "stage": "saved", "adapter_path": str(adapter_dir)})

    return {
        "adapter_path": str(adapter_dir),
        "adapter_file": str(adapter_file),
        "initial_val_loss": initial_val_loss,
        "final_val_loss": final_val_loss,
        "final_train_loss": final_train_loss,
        "peak_mem_gb": round(peak_mem_gb, 2),
        "consolidation_metrics": consolidation_metrics,
    }
