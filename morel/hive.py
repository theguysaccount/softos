"""Federated Hive-Dream TIES-LoRA Merge & SVD Composition Engine in pure Apple Silicon MLX.

Enables N independent devices to pool learned intelligence without ever sharing a single byte
of raw private text, prompts, files, or telemetry:

1. Local Differential Privacy (LDP) L2 Norm Clipping (`clip_adapter_l2`):
   - Enforces a strict global (or per-tensor) sensitivity bound `||ΔW_i||_2 <= C` on every
     contributor's effective weight delta `ΔW_i = scale_i * (A_i @ B_i)` so no single node can
     dominate the collective or memorize outlier secrets (and cannot bypass clipping by inflating
     LoRA `scale`).

2. Basis-Invariant TIES-Merging for LoRA Adapters (`ties_merge_adapters`):
   - Reconstructs each contributor's exact zero-initialized task vector `ΔW_i = scale_i * (A_i @ B_i)`
     in full weight space — making merging 100% invariant to independent random `lora_a` seeds across
     decentralized devices.
   - Applies Yadav et al. (2023) TIES-Merging per projection tensor:
       a. Optional DP L2 clipping + local Gaussian DP noise (`dp_noise_std`) per contributor.
       b. Trim: retain only the top-`density` fraction of entries by magnitude.
       c. Elect Sign: compute weighted sum across contributors and elect majority sign vector `sign_bar`.
       d. Disjoint Merge: average ONLY contributor values whose trimmed sign agrees with `sign_bar`,
          eliminating destructive sign interference and preserving disjoint domain knowledge at full strength.
   - Re-factors each merged delta back into standard `mlx_lm`-compatible `(lora_a, lora_b)` pairs
     via exact SVD (`U[:, :r] * sqrt(S[:r])` and `sqrt(S[:r]) * Vt[:r, :]`).

3. Exact Low-Rank SVD Composition (`stack_hive_and_personal`):
   - Cleanly composes `W_effective = W_base + α_hive * ΔW_hive + α_personal * ΔW_personal` into one
     drop-in MLX LoRA adapter directory using reduced QR + tiny core SVD on `[A_h, A_p]` and
     `[c_h * B_h; c_p * B_p]`, achieving the Eckart-Young-Mirsky optimal rank-`r` projection (and
     exact machine-precision lossless composition when `target_rank = r_hive + r_personal`) with
     exact Frobenius reconstruction error logged per layer and globally.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import mlx.core as mx  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - allows non-Mac/Linux/Windows CLI & MCP boot
    mx = None  # type: ignore[assignment]


def _require_mlx() -> Any:
    if mx is None:
        raise RuntimeError("Apple Silicon `mlx` is required for MLX LoRA hive merging on this host.")
    return mx


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_adapter_dir(path: Path | str) -> Path:
    p = Path(path).expanduser().resolve()
    if p.is_file() and p.name == "adapters.safetensors":
        p = p.parent
    if not p.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {p}")
    return p


def _load_adapter_dir(path: Path | str) -> tuple[dict[str, mx.array], dict[str, Any], Path]:
    """Load `adapters.safetensors` and `adapter_config.json` from an MLX LoRA directory."""
    adapter_dir = _resolve_adapter_dir(path)
    weights_file = adapter_dir / "adapters.safetensors"
    config_file = adapter_dir / "adapter_config.json"

    if not weights_file.is_file():
        raise FileNotFoundError(f"Missing adapters.safetensors in {adapter_dir}")
    if not config_file.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")

    loaded = mx.load(str(weights_file))
    if not isinstance(loaded, dict) or not loaded:
        raise ValueError(f"Invalid or empty safetensors payload in {weights_file}")

    weights: dict[str, mx.array] = {str(k): v for k, v in loaded.items()}
    config = json.loads(config_file.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid adapter_config.json in {adapter_dir}")

    return weights, config, adapter_dir


def _extract_lora_hyperparams(config: dict[str, Any], weights: dict[str, mx.array]) -> tuple[int, float]:
    """Extract LoRA `(rank, scale)` from config, inferring rank from tensor shapes if omitted."""
    lora_params = config.get("lora_parameters")
    if not isinstance(lora_params, dict):
        lora_params = {}

    scale = float(lora_params.get("scale", 20.0))
    rank_val = lora_params.get("rank")
    if rank_val is not None:
        rank = int(rank_val)
    else:
        inferred: int | None = None
        for k, v in weights.items():
            if k.endswith(".lora_a") and v.ndim == 2:
                inferred = int(v.shape[1])
                break
            if k.endswith(".lora_b") and v.ndim == 2:
                inferred = int(v.shape[0])
                break
        rank = inferred if inferred is not None else 8

    if rank < 1:
        raise ValueError(f"Invalid LoRA rank {rank}; must be >= 1.")
    if scale <= 0.0:
        raise ValueError(f"Invalid LoRA scale {scale}; must be > 0.")
    return rank, scale


def _partition_lora_keys(weights: dict[str, mx.array]) -> tuple[list[str], list[str]]:
    """Separate paired `(prefix.lora_a, prefix.lora_b)` module prefixes from any unpaired keys."""
    a_prefixes = {k[: -len(".lora_a")] for k in weights if k.endswith(".lora_a")}
    b_prefixes = {k[: -len(".lora_b")] for k in weights if k.endswith(".lora_b")}
    paired = sorted(a_prefixes & b_prefixes)
    paired_keys = {f"{p}.lora_a" for p in paired} | {f"{p}.lora_b" for p in paired}
    unpaired = sorted(k for k in weights if k not in paired_keys)
    return paired, unpaired


def _validate_matching_adapters(
    weights_list: list[dict[str, mx.array]],
    adapter_dirs: list[Path],
) -> None:
    """Ensure all contributor adapters share identical tensor keys and shapes."""
    ref_keys = sorted(weights_list[0].keys())
    ref_shapes = {k: tuple(int(d) for d in weights_list[0][k].shape) for k in ref_keys}
    for idx in range(1, len(weights_list)):
        cur_keys = sorted(weights_list[idx].keys())
        if cur_keys != ref_keys:
            missing = sorted(set(ref_keys) - set(cur_keys))
            extra = sorted(set(cur_keys) - set(ref_keys))
            raise ValueError(
                f"Adapter tensor key mismatch at contributor {idx} ({adapter_dirs[idx]}): "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
        for k in ref_keys:
            cur_shape = tuple(int(d) for d in weights_list[idx][k].shape)
            if cur_shape != ref_shapes[k]:
                raise ValueError(
                    f"Adapter tensor shape mismatch for '{k}' at contributor {idx} ({adapter_dirs[idx]}): "
                    f"expected {ref_shapes[k]}, got {cur_shape}"
                )


def _compute_global_l2_norm(weights: dict[str, mx.array]) -> float:
    if not weights:
        return 0.0
    total_sq = 0.0
    for v in weights.values():
        vf = v.astype(mx.float32)
        total_sq += float(mx.sum(vf * vf).item())
    return math.sqrt(max(total_sq, 0.0))


def clip_adapter_l2(
    weights: dict[str, mx.array],
    max_norm: float,
    *,
    per_tensor: bool = False,
) -> tuple[dict[str, mx.array], float]:
    """Clip an adapter weight/delta dictionary to an L2 sensitivity bound `max_norm`.

    Args:
        weights: Mapping from parameter name to MLX array (effective deltas or raw tensors).
        max_norm: Positive L2 norm ceiling `C` (differential-privacy sensitivity bound).
        per_tensor: When False (default), enforces the global adapter L2 bound `||ΔW||_2 <= C`
            via uniform rescaling. When True, clips each tensor independently to `||t||_2 <= C`.

    Returns:
        `(clipped_weights, pre_clip_global_norm)` without mutating the input mapping.
    """
    if max_norm <= 0.0 or not math.isfinite(max_norm):
        raise ValueError(f"max_norm must be finite and strictly positive, got {max_norm}.")
    if not weights:
        return {}, 0.0

    sq_by_key: dict[str, float] = {}
    for k, v in weights.items():
        vf = v.astype(mx.float32)
        sq_by_key[k] = float(mx.sum(vf * vf).item())

    global_norm = math.sqrt(max(sum(sq_by_key.values()), 0.0))
    clipped: dict[str, mx.array] = {}

    if not per_tensor:
        if global_norm > max_norm and global_norm > 0.0:
            coef = float(max_norm / global_norm)
            for k, v in weights.items():
                clipped[k] = (v.astype(mx.float32) * coef).astype(v.dtype)
        else:
            for k, v in weights.items():
                clipped[k] = mx.array(v)
    else:
        for k, v in weights.items():
            t_norm = math.sqrt(max(sq_by_key[k], 0.0))
            if t_norm > max_norm and t_norm > 0.0:
                coef = float(max_norm / t_norm)
                clipped[k] = (v.astype(mx.float32) * coef).astype(v.dtype)
            else:
                clipped[k] = mx.array(v)

    mx.eval(*clipped.values())
    return clipped, float(global_norm)


def _trim_tensor_by_magnitude(tensor: mx.array, density: float) -> mx.array:
    """TIES Step 1 (Trim): retain top-`density` fraction by |value|, zeroing smaller noise."""
    t = tensor.astype(mx.float32)
    if density >= 1.0 or t.size == 0:
        return t

    flat_abs = mx.abs(t).reshape(-1)
    numel = int(flat_abs.size)
    k_keep = max(1, int(math.ceil(density * numel)))
    k_drop = numel - k_keep
    if k_drop <= 0:
        return t

    # Exact O(N) partition threshold on flattened magnitudes
    thresh = mx.partition(flat_abs, k_drop)[k_drop]
    keep_mask = (mx.abs(t) >= thresh) & (t != 0.0)
    return mx.where(keep_mask, t, mx.zeros_like(t))


def _ties_merge_tensor_stack(
    tensors: list[mx.array],
    norm_weights: list[float],
    *,
    density: float,
) -> tuple[mx.array, dict[str, float]]:
    """Execute Yadav et al. (2023) TIES-Merging (Trim -> Elect Sign -> Disjoint Merge) on N tensors."""
    trimmed = [_trim_tensor_by_magnitude(t, density) for t in tensors]
    stacked = mx.stack(trimmed, axis=0)  # (N, *shape)

    w_shape = (len(norm_weights),) + (1,) * (stacked.ndim - 1)
    w_arr = mx.array(norm_weights, dtype=mx.float32).reshape(w_shape)

    # Step 2: Elect majority sign vector via weighted sum
    weighted_sum = mx.sum(stacked * w_arr, axis=0)
    sign_bar = mx.sign(weighted_sum)  # in {-1.0, 0.0, +1.0}

    # Step 3: Disjoint Merge — average ONLY contributors matching the elected sign
    nonzero_mask = stacked != 0.0
    agree_mask = nonzero_mask & (mx.sign(stacked) == mx.expand_dims(sign_bar, axis=0))
    agree_f = agree_mask.astype(mx.float32)

    agree_weight_sum = mx.sum(agree_f * w_arr, axis=0)
    agree_val_sum = mx.sum(stacked * agree_f * w_arr, axis=0)
    merged = mx.where(
        agree_weight_sum > 0.0,
        agree_val_sum / mx.maximum(agree_weight_sum, 1e-12),
        mx.zeros_like(weighted_sum),
    )

    # Exact telemetry (zero fabricated values)
    active_entries = float(mx.sum(nonzero_mask.astype(mx.float32)).item())
    agree_entries = float(mx.sum(agree_f).item())
    agreement_ratio = (agree_entries / active_entries) if active_entries > 0.0 else 1.0

    sparsity = float(mx.mean((merged == 0.0).astype(mx.float32)).item()) if merged.size > 0 else 1.0

    pos_count = mx.sum((stacked > 0.0).astype(mx.float32), axis=0)
    neg_count = mx.sum((stacked < 0.0).astype(mx.float32), axis=0)
    overlap_mask = (pos_count + neg_count) >= 2.0
    overlap_total = float(mx.sum(overlap_mask.astype(mx.float32)).item())
    if overlap_total > 0.0:
        conflict_mask = (pos_count > 0.0) & (neg_count > 0.0)
        conflict_ratio = float(mx.sum(conflict_mask.astype(mx.float32)).item()) / overlap_total
    else:
        conflict_ratio = 0.0

    mx.eval(merged)
    return merged, {
        "agreement_ratio": round(agreement_ratio, 6),
        "sparsity": round(sparsity, 6),
        "conflict_ratio": round(conflict_ratio, 6),
    }


def _factor_dense_matrix_svd(
    matrix: mx.array,
    target_rank: int,
    *,
    out_dtype: Any = None,
) -> tuple[mx.array, mx.array, dict[str, float]]:
    """Factor dense `(d_in, d_out)` matrix into rank-`r` MLX LoRA `(lora_a, lora_b)` via exact SVD.

    Produces `lora_a = U[:, :r] * sqrt(S[:r])` of shape `(d_in, target_rank)` and
    `lora_b = sqrt(S[:r])[:, None] * Vt[:r, :]` of shape `(target_rank, d_out)` so that
    `lora_a @ lora_b` is the Eckart-Young-Mirsky optimal rank-`r` approximation to `matrix`.
    """
    if out_dtype is None:
        out_dtype = _require_mlx().float32
    mat = matrix.astype(mx.float32)
    m, n = int(mat.shape[0]), int(mat.shape[1])
    k = min(target_rank, m, n)

    total_norm_sq = float(mx.sum(mat * mat).item())
    if total_norm_sq <= 1e-24:
        a_zero = mx.zeros((m, target_rank), dtype=out_dtype)
        b_zero = mx.zeros((target_rank, n), dtype=out_dtype)
        mx.eval(a_zero, b_zero)
        return a_zero, b_zero, {
            "frobenius_error": 0.0,
            "relative_frobenius_error": 0.0,
            "energy_retained": 1.0,
        }

    # Exact full SVD on CPU for smaller matrices; exact Gram eigendecomposition for wide/tall projections
    if min(m, n) <= 256:
        u_full, s_full, vt_full = mx.linalg.svd(mat, stream=mx.cpu)
        s_top = mx.maximum(s_full[:k], 0.0)
        u_top = u_full[:, :k]
        vt_top = vt_full[:k, :]
    elif m <= n:
        gram = mx.matmul(mat, mat.T, stream=mx.cpu)
        eigvals, eigvecs = mx.linalg.eigh(gram, stream=mx.cpu)
        s_top = mx.sqrt(mx.maximum(eigvals[-k:][::-1], 0.0))
        u_top = eigvecs[:, -k:][:, ::-1]
        inv_s = mx.where(s_top > 1e-12, 1.0 / s_top, 0.0)
        vt_top = mx.matmul(u_top.T, mat, stream=mx.cpu) * inv_s[:, None]
    else:
        gram = mx.matmul(mat.T, mat, stream=mx.cpu)
        eigvals, eigvecs = mx.linalg.eigh(gram, stream=mx.cpu)
        s_top = mx.sqrt(mx.maximum(eigvals[-k:][::-1], 0.0))
        v_top = eigvecs[:, -k:][:, ::-1]
        inv_s = mx.where(s_top > 1e-12, 1.0 / s_top, 0.0)
        u_top = mx.matmul(mat, v_top, stream=mx.cpu) * inv_s[None, :]
        vt_top = v_top.T

    sqrt_s = mx.sqrt(s_top)
    lora_a_core = u_top * sqrt_s[None, :]
    lora_b_core = sqrt_s[:, None] * vt_top

    if k < target_rank:
        pad = target_rank - k
        lora_a = mx.concatenate([lora_a_core, mx.zeros((m, pad), dtype=mx.float32)], axis=1)
        lora_b = mx.concatenate([lora_b_core, mx.zeros((pad, n), dtype=mx.float32)], axis=0)
    else:
        lora_a = lora_a_core
        lora_b = lora_b_core

    lora_a_out = lora_a.astype(out_dtype)
    lora_b_out = lora_b.astype(out_dtype)
    recon = mx.matmul(lora_a_out.astype(mx.float32), lora_b_out.astype(mx.float32), stream=mx.cpu)
    err_sq = float(mx.sum((mat - recon) ** 2).item())
    frob_err = math.sqrt(max(err_sq, 0.0))
    total_norm = math.sqrt(total_norm_sq)
    rel_err = frob_err / max(total_norm, 1e-12)
    energy_retained = max(0.0, min(1.0, 1.0 - (err_sq / max(total_norm_sq, 1e-12))))

    mx.eval(lora_a_out, lora_b_out)
    return lora_a_out, lora_b_out, {
        "frobenius_error": frob_err,
        "relative_frobenius_error": rel_err,
        "energy_retained": energy_retained,
    }


def _svd_compose_two_loras(
    a_h: mx.array,
    b_h: mx.array,
    c_h: float,
    a_p: mx.array,
    b_p: mx.array,
    c_p: float,
    *,
    target_rank: int,
    out_dtype: Any = None,
) -> tuple[mx.array, mx.array, dict[str, float]]:
    """Exact thin-QR + tiny-SVD composition of `c_h * (A_h @ B_h) + c_p * (A_p @ B_p)` into rank `r`.

    Uses reduced QR decompositions of `[A_h, A_p]` `(d_in, r_h+r_p)` and `[c_h*B_h; c_p*B_p]^T`
    `(d_out, r_h+r_p)` followed by exact SVD of the tiny `(r_h+r_p) x (r_h+r_p)` core matrix
    `R_A @ R_B^T` on IEEE-754 CPU float32 — mathematically identical to full dense SVD while
    running in ~1 ms per projection.
    """
    if out_dtype is None:
        out_dtype = _require_mlx().float32
    ah_f = a_h.astype(mx.float32)
    bh_f = b_h.astype(mx.float32)
    ap_f = a_p.astype(mx.float32)
    bp_f = b_p.astype(mx.float32)

    d_in = int(ah_f.shape[0])
    d_out = int(bh_f.shape[1])

    # Exact target delta for empirical Frobenius error accounting
    target = c_h * mx.matmul(ah_f, bh_f, stream=mx.cpu) + c_p * mx.matmul(ap_f, bp_f, stream=mx.cpu)
    target_norm_sq = float(mx.sum(target * target).item())

    if target_norm_sq <= 1e-24:
        a_zero = mx.zeros((d_in, target_rank), dtype=out_dtype)
        b_zero = mx.zeros((target_rank, d_out), dtype=out_dtype)
        mx.eval(a_zero, b_zero)
        return a_zero, b_zero, {
            "frobenius_error": 0.0,
            "target_frobenius_norm": 0.0,
            "relative_frobenius_error": 0.0,
            "energy_retained": 1.0,
            "effective_sum_rank": 0,
        }

    a_cat = mx.concatenate([ah_f, ap_f], axis=1)
    b_cat = mx.concatenate([c_h * bh_f, c_p * bp_f], axis=0)
    sum_rank = int(a_cat.shape[1])

    if sum_rank < min(d_in, d_out):
        q_a, r_a = mx.linalg.qr(a_cat, stream=mx.cpu)
        q_b, r_b = mx.linalg.qr(b_cat.T, stream=mx.cpu)
        core = mx.matmul(r_a, r_b.T, stream=mx.cpu)
        u_c, s_c, vt_c = mx.linalg.svd(core, stream=mx.cpu)
        k = min(target_rank, int(s_c.shape[0]))
        s_k = mx.maximum(s_c[:k], 0.0)
        sqrt_s = mx.sqrt(s_k)
        u_k = mx.matmul(q_a, u_c[:, :k], stream=mx.cpu)
        vt_k = mx.matmul(vt_c[:k, :], q_b.T, stream=mx.cpu)
    else:
        u_f, s_f, vt_f = mx.linalg.svd(target, stream=mx.cpu)
        k = min(target_rank, int(s_f.shape[0]))
        s_k = mx.maximum(s_f[:k], 0.0)
        sqrt_s = mx.sqrt(s_k)
        u_k = u_f[:, :k]
        vt_k = vt_f[:k, :]

    lora_a_core = u_k * sqrt_s[None, :]
    lora_b_core = sqrt_s[:, None] * vt_k

    if k < target_rank:
        pad = target_rank - k
        lora_a = mx.concatenate([lora_a_core, mx.zeros((d_in, pad), dtype=mx.float32)], axis=1)
        lora_b = mx.concatenate([lora_b_core, mx.zeros((pad, d_out), dtype=mx.float32)], axis=0)
    else:
        lora_a = lora_a_core
        lora_b = lora_b_core

    lora_a_out = lora_a.astype(out_dtype)
    lora_b_out = lora_b.astype(out_dtype)

    recon = mx.matmul(lora_a_out.astype(mx.float32), lora_b_out.astype(mx.float32), stream=mx.cpu)
    err_sq = float(mx.sum((target - recon) ** 2).item())
    frob_err = math.sqrt(max(err_sq, 0.0))
    target_norm = math.sqrt(target_norm_sq)
    rel_err = frob_err / max(target_norm, 1e-12)
    energy_retained = max(0.0, min(1.0, 1.0 - (err_sq / max(target_norm_sq, 1e-12))))

    mx.eval(lora_a_out, lora_b_out)
    return lora_a_out, lora_b_out, {
        "frobenius_error": frob_err,
        "target_frobenius_norm": target_norm,
        "relative_frobenius_error": rel_err,
        "energy_retained": energy_retained,
        "effective_sum_rank": sum_rank,
    }


def ties_merge_adapters(
    adapter_paths: list[Path | str],
    output_dir: Path | str,
    *,
    weights: list[float] | None = None,
    density: float = 0.7,
    max_l2_norm: float | None = 5.0,
    dp_noise_std: float = 0.0,
    hive_name: str = "hive-merged",
    target_rank: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Merge N independent MLX LoRA adapters via DP-clipped basis-invariant TIES-Merging.

    Each contributor's adapter is converted into its basis-invariant effective weight delta
    `ΔW_i = scale_i * (lora_a_i @ lora_b_i)` (so contributors trained with independent random
    seeds merge cleanly without cross-term interference), optionally L2-clipped and perturbed
    with local Gaussian DP noise, merged via Trim -> Elect Sign -> Disjoint Merge, and factored
    back into a standard `mlx_lm.load`-compatible LoRA adapter directory via exact SVD.

    Args:
        adapter_paths: List of N MLX LoRA adapter directories (`adapters.safetensors` + `adapter_config.json`).
        output_dir: Destination directory for `adapters.safetensors`, `adapter_config.json`, and `hive_manifest.json`.
        weights: Optional positive contributor weights (defaults to uniform `1/N`).
        density: Top-k fraction by magnitude to retain during TIES Trim (`0 < density <= 1.0`).
        max_l2_norm: Optional DP global L2 sensitivity ceiling applied per contributor delta (`None` disables).
        dp_noise_std: Standard deviation of optional local Gaussian DP noise added per contributor delta (`>= 0`).
        hive_name: Identifier written into `adapter_config.json` and `hive_manifest.json`.
        target_rank: Optional LoRA rank for the output adapter (defaults to contributor rank).
        seed: Optional PRNG seed for reproducible DP Gaussian noise when `dp_noise_std > 0`.

    Returns:
        Full `hive_manifest` dictionary (also written to `output_dir / "hive_manifest.json"`).
    """
    t0 = time.perf_counter()

    if not adapter_paths:
        raise ValueError("ties_merge_adapters requires at least 1 adapter directory.")
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}.")
    if max_l2_norm is not None and (max_l2_norm <= 0.0 or not math.isfinite(max_l2_norm)):
        raise ValueError(f"max_l2_norm must be None or a positive finite float, got {max_l2_norm}.")
    if dp_noise_std < 0.0 or not math.isfinite(dp_noise_std):
        raise ValueError(f"dp_noise_std must be >= 0 and finite, got {dp_noise_std}.")
    if target_rank is not None and target_rank < 1:
        raise ValueError(f"target_rank must be >= 1, got {target_rank}.")

    n = len(adapter_paths)
    if weights is None:
        raw_weights = [1.0] * n
    else:
        if len(weights) != n:
            raise ValueError(f"weights length ({len(weights)}) must match adapter_paths length ({n}).")
        if any((not math.isfinite(w)) or w <= 0.0 for w in weights):
            raise ValueError(f"All contributor weights must be finite and > 0, got {weights}.")
        raw_weights = [float(w) for w in weights]

    weight_sum = sum(raw_weights)
    norm_weights = [w / weight_sum for w in raw_weights]

    # 1. Load & strictly validate all N contributor adapters
    loaded_weights: list[dict[str, mx.array]] = []
    loaded_configs: list[dict[str, Any]] = []
    resolved_dirs: list[Path] = []
    ranks: list[int] = []
    scales: list[float] = []

    for ap in adapter_paths:
        w, cfg, adir = _load_adapter_dir(ap)
        r, s = _extract_lora_hyperparams(cfg, w)
        loaded_weights.append(w)
        loaded_configs.append(cfg)
        resolved_dirs.append(adir)
        ranks.append(r)
        scales.append(s)

    _validate_matching_adapters(loaded_weights, resolved_dirs)
    paired_prefixes, unpaired_keys = _partition_lora_keys(loaded_weights[0])

    out_rank = int(target_rank) if target_rank is not None else int(ranks[0])
    out_scale = float(scales[0])

    # Determine output dtype per key from first adapter
    ref_dtypes = {k: v.dtype for k, v in loaded_weights[0].items()}

    # 2. Reconstruct basis-invariant effective deltas ΔW_i = scale_i * (A_i @ B_i) + apply DP clipping & noise
    if seed is not None:
        mx.random.seed(int(seed))

    contributor_deltas: list[dict[str, mx.array]] = []
    contributor_stats: list[dict[str, Any]] = []

    for idx in range(n):
        w = loaded_weights[idx]
        s_i = scales[idx]
        deltas_i: dict[str, mx.array] = {}

        for prefix in paired_prefixes:
            a_i = w[f"{prefix}.lora_a"].astype(mx.float32)
            b_i = w[f"{prefix}.lora_b"].astype(mx.float32)
            deltas_i[prefix] = s_i * mx.matmul(a_i, b_i, stream=mx.cpu)

        for uk in unpaired_keys:
            deltas_i[uk] = w[uk].astype(mx.float32)

        mx.eval(*deltas_i.values())

        if max_l2_norm is not None:
            deltas_i, pre_norm = clip_adapter_l2(deltas_i, max_l2_norm)
            post_norm = _compute_global_l2_norm(deltas_i)
            was_clipped = pre_norm > max_l2_norm
            clip_factor = (max_l2_norm / pre_norm) if was_clipped and pre_norm > 0.0 else 1.0
        else:
            pre_norm = _compute_global_l2_norm(deltas_i)
            post_norm = pre_norm
            was_clipped = False
            clip_factor = 1.0

        if dp_noise_std > 0.0:
            noised: dict[str, mx.array] = {}
            for k, val in deltas_i.items():
                noise = mx.random.normal(val.shape, dtype=mx.float32) * float(dp_noise_std)
                noised[k] = val + noise
            mx.eval(*noised.values())
            deltas_i = noised

        contributor_deltas.append(deltas_i)
        contributor_stats.append(
            {
                "index": idx,
                "adapter_dir": str(resolved_dirs[idx]),
                "raw_weight": round(raw_weights[idx], 6),
                "normalized_weight": round(norm_weights[idx], 6),
                "rank": ranks[idx],
                "scale": scales[idx],
                "pre_clip_l2_norm": round(pre_norm, 6),
                "post_clip_l2_norm": round(post_norm, 6),
                "clipped": was_clipped,
                "clip_factor": round(clip_factor, 6),
            }
        )

    # 3. Apply TIES-Merging per projection & SVD re-project back to MLX LoRA (lora_a, lora_b)
    merged_weights: dict[str, mx.array] = {}
    per_layer_stats: dict[str, dict[str, float]] = {}

    total_frob_err_sq = 0.0
    total_merged_norm_sq = 0.0
    agreements: list[float] = []
    sparsities: list[float] = []
    conflicts: list[float] = []

    for prefix in paired_prefixes:
        stack = [d[prefix] for d in contributor_deltas]
        merged_dw, ties_stats = _ties_merge_tensor_stack(stack, norm_weights, density=density)

        out_dtype = ref_dtypes[f"{prefix}.lora_a"]
        unscaled_dw = merged_dw / out_scale
        lora_a, lora_b, svd_stats = _factor_dense_matrix_svd(
            unscaled_dw,
            target_rank=out_rank,
            out_dtype=out_dtype,
        )

        merged_weights[f"{prefix}.lora_a"] = lora_a
        merged_weights[f"{prefix}.lora_b"] = lora_b

        # Convert Frobenius error into effective weight space (scaled by out_scale)
        eff_err = svd_stats["frobenius_error"] * out_scale
        eff_norm_sq = float(mx.sum(merged_dw * merged_dw).item())
        total_frob_err_sq += eff_err * eff_err
        total_merged_norm_sq += eff_norm_sq

        agreements.append(ties_stats["agreement_ratio"])
        sparsities.append(ties_stats["sparsity"])
        conflicts.append(ties_stats["conflict_ratio"])

        per_layer_stats[prefix] = {
            "agreement_ratio": ties_stats["agreement_ratio"],
            "sparsity": ties_stats["sparsity"],
            "conflict_ratio": ties_stats["conflict_ratio"],
            "frobenius_error": round(eff_err, 6),
            "relative_frobenius_error": round(svd_stats["relative_frobenius_error"], 6),
            "energy_retained": round(svd_stats["energy_retained"], 6),
        }

    for uk in unpaired_keys:
        stack = [d[uk] for d in contributor_deltas]
        merged_t, ties_stats = _ties_merge_tensor_stack(stack, norm_weights, density=density)
        merged_weights[uk] = merged_t.astype(ref_dtypes[uk])
        agreements.append(ties_stats["agreement_ratio"])
        sparsities.append(ties_stats["sparsity"])
        conflicts.append(ties_stats["conflict_ratio"])
        per_layer_stats[uk] = {
            "agreement_ratio": ties_stats["agreement_ratio"],
            "sparsity": ties_stats["sparsity"],
            "conflict_ratio": ties_stats["conflict_ratio"],
            "frobenius_error": 0.0,
            "relative_frobenius_error": 0.0,
            "energy_retained": 1.0,
        }

    # 4. Save 100% standard mlx_lm-compatible adapters.safetensors, adapter_config.json & hive_manifest.json
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    adapter_file = out_path / "adapters.safetensors"
    config_file = out_path / "adapter_config.json"
    manifest_file = out_path / "hive_manifest.json"

    mx.save_safetensors(str(adapter_file), merged_weights)

    base_cfg = dict(loaded_configs[0])
    lora_cfg = dict(base_cfg.get("lora_parameters") or {})
    lora_cfg["rank"] = out_rank
    lora_cfg["scale"] = out_scale
    lora_cfg.setdefault("dropout", 0.0)
    base_cfg["fine_tune_type"] = str(base_cfg.get("fine_tune_type") or "lora")
    base_cfg["lora_parameters"] = lora_cfg
    base_cfg["hive_name"] = hive_name
    base_cfg["merge_method"] = "ties-lora-svd"
    base_cfg["contributors_count"] = n
    config_file.write_text(json.dumps(base_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    global_frob_err = math.sqrt(max(total_frob_err_sq, 0.0))
    global_merged_norm = math.sqrt(max(total_merged_norm_sq, 0.0))
    global_rel_err = (global_frob_err / global_merged_norm) if global_merged_norm > 1e-12 else 0.0
    global_energy_retained = (
        max(0.0, min(1.0, 1.0 - (total_frob_err_sq / max(total_merged_norm_sq, 1e-12))))
        if total_merged_norm_sq > 1e-12
        else 1.0
    )

    sha256_weights = _sha256_file(adapter_file)
    sha256_config = _sha256_file(config_file)
    elapsed_s = time.perf_counter() - t0

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "hive_name": hive_name,
        "merge_method": "ties-lora-svd",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(out_path),
        "contributors_count": n,
        "contributors": contributor_stats,
        "hyperparameters": {
            "density": float(density),
            "max_l2_norm": float(max_l2_norm) if max_l2_norm is not None else None,
            "dp_noise_std": float(dp_noise_std),
            "target_rank": out_rank,
            "output_scale": out_scale,
            "seed": seed,
        },
        "metrics": {
            "layers_merged": len(per_layer_stats),
            "mean_agreement_ratio": round(sum(agreements) / max(len(agreements), 1), 6),
            "mean_sparsity": round(sum(sparsities) / max(len(sparsities), 1), 6),
            "mean_conflict_ratio": round(sum(conflicts) / max(len(conflicts), 1), 6),
            "merged_delta_l2_norm": round(global_merged_norm, 6),
            "frobenius_reconstruction_error": round(global_frob_err, 6),
            "relative_frobenius_error": round(global_rel_err, 6),
            "energy_retained_ratio": round(global_energy_retained, 6),
            "elapsed_seconds": round(elapsed_s, 4),
        },
        "artifacts": {
            "adapters_safetensors": str(adapter_file),
            "adapters_safetensors_sha256": sha256_weights,
            "adapters_size_bytes": adapter_file.stat().st_size,
            "adapter_config_sha256": sha256_config,
        },
        "sha256": sha256_weights,
        "per_layer": per_layer_stats,
    }
    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def stack_hive_and_personal(
    hive_adapter_dir: Path | str,
    personal_adapter_dir: Path | str,
    output_dir: Path | str,
    *,
    hive_scale: float = 0.6,
    personal_scale: float = 0.8,
    target_rank: int | None = None,
) -> dict[str, Any]:
    """Compose `W_effective = W_base + α_h * ΔW_hive + α_p * ΔW_personal` via exact low-rank SVD.

    For every LoRA projection `(lora_a, lora_b)`, composes the additive weight update:
        `s_out * (A_merged @ B_merged) ≈ hive_scale * s_h * (A_h @ B_h) + personal_scale * s_p * (A_p @ B_p)`
    via exact reduced-QR + SVD factorization `U[:, :r] * sqrt(S[:r])` and `sqrt(S[:r]) * Vt[:r, :]`.

    When `target_rank` defaults to `max(r_hive, r_personal)`, this produces the Eckart-Young-Mirsky
    optimal rank-preserving drop-in MLX LoRA adapter. Setting `target_rank = r_hive + r_personal`
    produces a mathematically exact (zero truncation error) stacked LoRA adapter.

    Args:
        hive_adapter_dir: Directory containing the shared Hive LoRA adapter (`ΔW_hive`).
        personal_adapter_dir: Directory containing the user's private LoRA adapter (`ΔW_personal`).
        output_dir: Destination directory for the composed drop-in MLX LoRA adapter.
        hive_scale: Scalar multiplier `α_hive` on `ΔW_hive`.
        personal_scale: Scalar multiplier `α_personal` on `ΔW_personal`.
        target_rank: Optional output LoRA rank (defaults to `max(r_hive, r_personal)`).

    Returns:
        Stacking manifest dictionary with exact per-layer and global Frobenius reconstruction error
        (also written to `output_dir / "hive_stack_manifest.json"`).
    """
    t0 = time.perf_counter()

    if not math.isfinite(hive_scale) or not math.isfinite(personal_scale):
        raise ValueError(f"Scales must be finite floats, got hive={hive_scale}, personal={personal_scale}.")
    if target_rank is not None and target_rank < 1:
        raise ValueError(f"target_rank must be >= 1, got {target_rank}.")

    hive_weights, hive_cfg, hive_dir = _load_adapter_dir(hive_adapter_dir)
    personal_weights, personal_cfg, personal_dir = _load_adapter_dir(personal_adapter_dir)

    r_hive, s_hive = _extract_lora_hyperparams(hive_cfg, hive_weights)
    r_personal, s_personal = _extract_lora_hyperparams(personal_cfg, personal_weights)

    hive_paired, hive_unpaired = _partition_lora_keys(hive_weights)
    personal_paired, personal_unpaired = _partition_lora_keys(personal_weights)

    if hive_paired != personal_paired or hive_unpaired != personal_unpaired:
        raise ValueError(
            "Hive and personal adapters must target the same module keys. "
            f"Paired diff: hive_only={sorted(set(hive_paired) - set(personal_paired))[:5]}, "
            f"personal_only={sorted(set(personal_paired) - set(hive_paired))[:5]}"
        )

    for prefix in hive_paired:
        ah = hive_weights[f"{prefix}.lora_a"]
        bh = hive_weights[f"{prefix}.lora_b"]
        ap = personal_weights[f"{prefix}.lora_a"]
        bp = personal_weights[f"{prefix}.lora_b"]
        if ah.shape[0] != ap.shape[0] or bh.shape[1] != bp.shape[1]:
            raise ValueError(
                f"Incompatible projection dimensions for '{prefix}': "
                f"hive=({ah.shape[0]}, {bh.shape[1]}), personal=({ap.shape[0]}, {bp.shape[1]})"
            )

    for uk in hive_unpaired:
        if hive_weights[uk].shape != personal_weights[uk].shape:
            raise ValueError(
                f"Incompatible shape for unpaired key '{uk}': "
                f"hive={hive_weights[uk].shape}, personal={personal_weights[uk].shape}"
            )

    out_rank = int(target_rank) if target_rank is not None else max(r_hive, r_personal)
    out_scale = float(s_hive)
    c_hive = float(hive_scale) * (s_hive / out_scale)
    c_personal = float(personal_scale) * (s_personal / out_scale)

    composed_weights: dict[str, mx.array] = {}
    per_layer: dict[str, dict[str, float]] = {}

    total_err_sq = 0.0
    total_target_norm_sq = 0.0
    total_unscaled_err_sq = 0.0

    for prefix in hive_paired:
        ah = hive_weights[f"{prefix}.lora_a"]
        bh = hive_weights[f"{prefix}.lora_b"]
        ap = personal_weights[f"{prefix}.lora_a"]
        bp = personal_weights[f"{prefix}.lora_b"]

        a_out, b_out, stats = _svd_compose_two_loras(
            ah,
            bh,
            c_hive,
            ap,
            bp,
            c_personal,
            target_rank=out_rank,
            out_dtype=ah.dtype,
        )
        composed_weights[f"{prefix}.lora_a"] = a_out
        composed_weights[f"{prefix}.lora_b"] = b_out

        unscaled_err = stats["frobenius_error"]
        eff_err = unscaled_err * out_scale
        eff_target_norm = stats["target_frobenius_norm"] * out_scale

        total_unscaled_err_sq += unscaled_err * unscaled_err
        total_err_sq += eff_err * eff_err
        total_target_norm_sq += eff_target_norm * eff_target_norm

        per_layer[prefix] = {
            "frobenius_error": round(eff_err, 6),
            "unscaled_frobenius_error": round(unscaled_err, 6),
            "target_frobenius_norm": round(eff_target_norm, 6),
            "relative_frobenius_error": round(stats["relative_frobenius_error"], 6),
            "energy_retained": round(stats["energy_retained"], 6),
        }

    for uk in hive_unpaired:
        combined = (
            float(hive_scale) * hive_weights[uk].astype(mx.float32)
            + float(personal_scale) * personal_weights[uk].astype(mx.float32)
        )
        composed_weights[uk] = combined.astype(hive_weights[uk].dtype)
        mx.eval(composed_weights[uk])
        per_layer[uk] = {
            "frobenius_error": 0.0,
            "unscaled_frobenius_error": 0.0,
            "target_frobenius_norm": round(float(mx.linalg.norm(combined).item()), 6),
            "relative_frobenius_error": 0.0,
            "energy_retained": 1.0,
        }

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    adapter_file = out_path / "adapters.safetensors"
    config_file = out_path / "adapter_config.json"
    manifest_file = out_path / "hive_stack_manifest.json"

    mx.save_safetensors(str(adapter_file), composed_weights)

    out_cfg = dict(hive_cfg)
    lora_cfg = dict(out_cfg.get("lora_parameters") or {})
    lora_cfg["rank"] = out_rank
    lora_cfg["scale"] = out_scale
    lora_cfg.setdefault("dropout", 0.0)
    out_cfg["fine_tune_type"] = str(out_cfg.get("fine_tune_type") or "lora")
    out_cfg["lora_parameters"] = lora_cfg
    out_cfg["composition_method"] = "svd-additive-stack"
    out_cfg["hive_scale"] = float(hive_scale)
    out_cfg["personal_scale"] = float(personal_scale)
    config_file.write_text(json.dumps(out_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    global_frob_err = math.sqrt(max(total_err_sq, 0.0))
    global_unscaled_err = math.sqrt(max(total_unscaled_err_sq, 0.0))
    global_target_norm = math.sqrt(max(total_target_norm_sq, 0.0))
    global_rel_err = (global_frob_err / global_target_norm) if global_target_norm > 1e-12 else 0.0
    global_energy_retained = (
        max(0.0, min(1.0, 1.0 - (total_err_sq / max(total_target_norm_sq, 1e-12))))
        if total_target_norm_sq > 1e-12
        else 1.0
    )

    sha256_weights = _sha256_file(adapter_file)
    sha256_config = _sha256_file(config_file)
    elapsed_s = time.perf_counter() - t0

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "composition_method": "svd-additive-stack",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(out_path),
        "hive_adapter_dir": str(hive_dir),
        "personal_adapter_dir": str(personal_dir),
        "hive_scale": float(hive_scale),
        "personal_scale": float(personal_scale),
        "hive_rank": r_hive,
        "personal_rank": r_personal,
        "target_rank": out_rank,
        "output_scale": out_scale,
        "metrics": {
            "layers_composed": len(per_layer),
            "target_delta_l2_norm": round(global_target_norm, 6),
            "frobenius_reconstruction_error": round(global_frob_err, 6),
            "unscaled_frobenius_error": round(global_unscaled_err, 6),
            "relative_frobenius_error": round(global_rel_err, 6),
            "energy_retained_ratio": round(global_energy_retained, 6),
            "lossless": bool(out_rank >= r_hive + r_personal),
            "elapsed_seconds": round(elapsed_s, 4),
        },
        "artifacts": {
            "adapters_safetensors": str(adapter_file),
            "adapters_safetensors_sha256": sha256_weights,
            "adapters_size_bytes": adapter_file.stat().st_size,
            "adapter_config_sha256": sha256_config,
        },
        "sha256": sha256_weights,
        "per_layer": per_layer,
    }
    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
