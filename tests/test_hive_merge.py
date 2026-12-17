"""Mathematical & Bare-Metal MLX Verification for SoftOS Federated Hive-Dream TIES-LoRA Engine.

Proves:
1. `clip_adapter_l2` enforces exact DP L2 sensitivity bounds (global & per-tensor) without mutating inputs.
2. `ties_merge_adapters` executes exact Yadav et al. (2023) Trim -> Elect Sign -> Disjoint Merge
   in basis-invariant delta space `ΔW_i = scale_i * (A_i @ B_i)` with DP L2 clipping, optional Gaussian
   DP noise, strict key/shape validation, and manifest/SHA-256 provenance.
3. `stack_hive_and_personal` composes `W_base + α_h * ΔW_hive + α_p * ΔW_personal` via exact thin-QR + SVD
   factorization with machine-precision lossless rank-`r_h+r_p` reconstruction and Eckart-Young optimal
   rank-`r` projection with exact Frobenius reconstruction error verified empirically.
4. End-to-End Bare-Metal MLX Proof on `Qwen2.5-0.5B-Instruct-4bit`:
   - Node A trains ONLY on Domain A (seed 101, zero Domain B data).
   - Node B trains ONLY on Domain B (seed 202, zero Domain A data).
   - Node P trains ONLY on Private Domain P (seed 303, zero Domain A/B data).
   - Single TIES-merged Hive adapter (`mlx_lm.load(..., adapter_path=hive_dir)`) achieves strictly lower
     zero-context NLL than Frozen Base on BOTH Domain A AND Domain B simultaneously.
   - Single SVD-stacked Hive+Personal adapter achieves strictly lower zero-context NLL than Frozen Base
     on ALL THREE disjoint domains (Domain A + Domain B + Domain P) simultaneously.
   - `morel hive merge` and `morel hive stack` CLI subcommands execute cleanly end-to-end.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
mx = pytest.importorskip('mlx.core')
import mlx_lm
import pytest
from typer.testing import CliRunner

from morel.cli import app as cli_app
from morel.cluster import ClusterCoordinator
from morel.consolidation import (
    ConsolidationConfig,
    ConsolidationItem,
    _prepare_consolidation_item,
    evaluate_zero_context_nll,
    run_mlx_consolidation,
)
from morel.hardware import discover_local_models
from morel.hive import clip_adapter_l2, stack_hive_and_personal, ties_merge_adapters


def _get_cached_qwen_05b_path() -> str:
    models = discover_local_models()
    fast = next(
        (m for m in models if "Qwen2.5-0.5B-Instruct-4bit" in m.name or ("0.5B" in m.name and m.lora_supported)),
        None,
    )
    if fast is None:
        pytest.skip("Qwen2.5-0.5B-Instruct-4bit not found in local HF cache")
    return fast.path


def _write_synthetic_lora_adapter(
    adapter_dir: Path,
    weights: dict[str, mx.array],
    *,
    rank: int,
    scale: float = 1.0,
    model_name: str = "synthetic-test-model",
) -> Path:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(adapter_dir / "adapters.safetensors"), weights)
    cfg = {
        "model": model_name,
        "fine_tune_type": "lora",
        "num_layers": 1,
        "lora_parameters": {"rank": rank, "dropout": 0.0, "scale": scale},
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return adapter_dir


def _global_l2(weights: dict[str, mx.array]) -> float:
    sq = sum(float(mx.sum(v.astype(mx.float32) ** 2).item()) for v in weights.values())
    return math.sqrt(max(sq, 0.0))


# ==============================================================================
# 1. Differential Privacy L2 Norm Clipping Unit Proofs
# ==============================================================================


def test_clip_adapter_l2_enforces_exact_sensitivity_bound() -> None:
    orig_w1 = mx.array([[3.0, 4.0], [0.0, 0.0]], dtype=mx.float32)  # norm = 5
    orig_w2 = mx.array([[0.0, 12.0]], dtype=mx.float32)  # norm = 12
    # Global L2 norm = sqrt(25 + 144) = 13.0
    weights = {"layer.0": orig_w1, "layer.1": orig_w2}

    # Global clip to max_norm=6.5 -> exact 0.5x scaling
    clipped, pre_norm = clip_adapter_l2(weights, max_norm=6.5)
    assert math.isclose(pre_norm, 13.0, rel_tol=1e-5)
    assert math.isclose(_global_l2(clipped), 6.5, rel_tol=1e-5)
    assert mx.allclose(clipped["layer.0"], orig_w1 * 0.5, atol=1e-6).item() is True
    assert mx.allclose(clipped["layer.1"], orig_w2 * 0.5, atol=1e-6).item() is True
    # Input dictionary tensors must remain unmutated
    assert math.isclose(_global_l2(weights), 13.0, rel_tol=1e-5)

    # Below bound -> no-op scaling
    unclipped, pre_norm_2 = clip_adapter_l2(weights, max_norm=20.0)
    assert math.isclose(pre_norm_2, 13.0, rel_tol=1e-5)
    assert math.isclose(_global_l2(unclipped), 13.0, rel_tol=1e-5)
    assert mx.allclose(unclipped["layer.0"], orig_w1, atol=1e-6).item() is True

    # Per-tensor clipping -> each tensor individually bounded by max_norm=6.0
    per_t, pre_norm_3 = clip_adapter_l2(weights, max_norm=6.0, per_tensor=True)
    assert math.isclose(pre_norm_3, 13.0, rel_tol=1e-5)
    assert math.isclose(float(mx.linalg.norm(per_t["layer.0"]).item()), 5.0, rel_tol=1e-5)
    assert math.isclose(float(mx.linalg.norm(per_t["layer.1"]).item()), 6.0, rel_tol=1e-5)

    with pytest.raises(ValueError, match="strictly positive"):
        clip_adapter_l2(weights, max_norm=0.0)
    with pytest.raises(ValueError, match="strictly positive"):
        clip_adapter_l2(weights, max_norm=-2.5)


# ==============================================================================
# 2. TIES-Merging Algebraic Verification (Trim / Elect Sign / Disjoint Merge)
# ==============================================================================


def test_ties_merge_trim_elect_disjoint_dp_noise_and_validation(tmp_path: Path) -> None:
    """Verify exact TIES sign-election & disjoint-merge mathematics without sign cancellation or 1/N dilution."""
    # Construct 3 exact full-rank-2 (4x4) synthetic adapters using scale=1.0 and rank=4 so SVD is exact (lossless):
    # Target deltas ΔW_i = A_i @ B_i (with A_i = I_4, B_i = ΔW_i):
    # - Coordinate (0, 0): [+4.0, +2.0, -1.0] -> weighted sum = +5.0 -> elected +1 -> disjoint avg(+4, +2) = +3.0
    #   (Notice naive average would be +5/3 = +1.67 due to destructive interference from -1.0!)
    # - Coordinate (1, 1): [+3.0,  0.0,  0.0] -> ONLY contributor 0 active -> disjoint avg = +3.0 (ZERO 1/3 dilution!)
    # - Coordinate (2, 2): [-6.0, -2.0, +2.0] -> weighted sum = -6.0 -> elected -1 -> disjoint avg(-6, -2) = -4.0
    # - Coordinate (3, 3): [ 0.0, -5.0,  0.0] -> ONLY contributor 1 active -> disjoint avg = -5.0
    eye4 = mx.eye(4, dtype=mx.float32)
    dw1 = mx.array(
        [
            [4.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, -6.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=mx.float32,
    )
    dw2 = mx.array(
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -2.0, 0.0],
            [0.0, 0.0, 0.0, -5.0],
        ],
        dtype=mx.float32,
    )
    dw3 = mx.array(
        [
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=mx.float32,
    )

    p1 = _write_synthetic_lora_adapter(tmp_path / "n1", {"proj.lora_a": eye4, "proj.lora_b": dw1}, rank=4, scale=1.0)
    p2 = _write_synthetic_lora_adapter(tmp_path / "n2", {"proj.lora_a": eye4, "proj.lora_b": dw2}, rank=4, scale=1.0)
    p3 = _write_synthetic_lora_adapter(tmp_path / "n3", {"proj.lora_a": eye4, "proj.lora_b": dw3}, rank=4, scale=1.0)

    out_dir = tmp_path / "ties_exact"
    manifest = ties_merge_adapters(
        [p1, p2, p3],
        out_dir,
        density=1.0,
        max_l2_norm=None,
        hive_name="unit-exact-ties",
    )

    assert (out_dir / "adapters.safetensors").is_file()
    assert (out_dir / "adapter_config.json").is_file()
    assert (out_dir / "hive_manifest.json").is_file()
    assert manifest["contributors_count"] == 3
    assert len(manifest["sha256"]) == 64

    w_merged = mx.load(str(out_dir / "adapters.safetensors"))
    dw_merged = mx.matmul(w_merged["proj.lora_a"], w_merged["proj.lora_b"], stream=mx.cpu)
    expected = mx.array(
        [
            [3.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, -4.0, 0.0],
            [0.0, 0.0, 0.0, -5.0],
        ],
        dtype=mx.float32,
    )
    assert mx.allclose(dw_merged, expected, atol=1e-4).item() is True
    # 6 agreeing entries out of 8 total active entries across the 3 contributors
    assert math.isclose(manifest["per_layer"]["proj"]["agreement_ratio"], 6.0 / 8.0, rel_tol=1e-4)

    # Verify Trim drops low-magnitude entries when density < 1.0
    out_trim = tmp_path / "ties_trimmed"
    dw_trim_test = mx.array(
        [
            [10.0, 0.01, 0.02, 0.03],
            [0.04, -9.0, 0.05, 0.06],
            [0.07, 0.08, 8.0, 0.09],
            [0.10, 0.11, 0.12, -7.0],
        ],
        dtype=mx.float32,
    )
    pt1 = _write_synthetic_lora_adapter(
        tmp_path / "t1", {"proj.lora_a": eye4, "proj.lora_b": dw_trim_test}, rank=4, scale=1.0
    )
    pt2 = _write_synthetic_lora_adapter(
        tmp_path / "t2", {"proj.lora_a": eye4, "proj.lora_b": dw_trim_test}, rank=4, scale=1.0
    )
    m_trim = ties_merge_adapters([pt1, pt2], out_trim, density=0.25, max_l2_norm=None)
    # Top 25% of 16 entries = 4 diagonal entries kept; 12 small off-diagonal entries trimmed to 0
    assert math.isclose(m_trim["per_layer"]["proj"]["sparsity"], 0.75, rel_tol=1e-4)
    wt = mx.load(str(out_trim / "adapters.safetensors"))
    dwt = mx.matmul(wt["proj.lora_a"], wt["proj.lora_b"], stream=mx.cpu)
    expected_diag = mx.diag(mx.array([10.0, -9.0, 8.0, -7.0], dtype=mx.float32))
    assert mx.allclose(dwt, expected_diag, atol=1e-4).item() is True

    # Verify DP Gaussian noise perturbs deterministically with seed
    out_dp1 = tmp_path / "ties_dp1"
    out_dp2 = tmp_path / "ties_dp2"
    ties_merge_adapters([p1, p2], out_dp1, density=1.0, max_l2_norm=5.0, dp_noise_std=0.25, seed=42)
    ties_merge_adapters([p1, p2], out_dp2, density=1.0, max_l2_norm=5.0, dp_noise_std=0.25, seed=42)
    w_dp1 = mx.load(str(out_dp1 / "adapters.safetensors"))
    w_dp2 = mx.load(str(out_dp2 / "adapters.safetensors"))
    assert mx.allclose(w_dp1["proj.lora_a"], w_dp2["proj.lora_a"], atol=1e-6).item() is True
    assert not mx.allclose(
        mx.matmul(w_dp1["proj.lora_a"], w_dp1["proj.lora_b"], stream=mx.cpu),
        dw_merged,
        atol=1e-3,
    ).item()

    # Verify strict key & shape validation
    bad_key = _write_synthetic_lora_adapter(
        tmp_path / "bad_key", {"other.lora_a": eye4, "other.lora_b": dw1}, rank=4, scale=1.0
    )
    with pytest.raises(ValueError, match="key mismatch"):
        ties_merge_adapters([p1, bad_key], tmp_path / "fail_key")

    bad_shape = _write_synthetic_lora_adapter(
        tmp_path / "bad_shape",
        {"proj.lora_a": mx.eye(4, 2, dtype=mx.float32), "proj.lora_b": mx.zeros((2, 4), dtype=mx.float32)},
        rank=2,
        scale=1.0,
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        ties_merge_adapters([p1, bad_shape], tmp_path / "fail_shape")


# ==============================================================================
# 3. SVD Additive Composition Verification (`stack_hive_and_personal`)
# ==============================================================================


def test_stack_hive_and_personal_svd_exactness_and_rank_projection(tmp_path: Path) -> None:
    """Verify thin-QR + SVD LoRA composition: lossless at rank r_h+r_p and Eckart-Young optimal at rank r."""
    mx.random.seed(7)
    d_in, d_out, r = 64, 96, 8
    ah = mx.random.normal((d_in, r), dtype=mx.float32) * 0.2
    bh = mx.random.normal((r, d_out), dtype=mx.float32) * 0.2
    ap = mx.random.normal((d_in, r), dtype=mx.float32) * 0.2
    bp = mx.random.normal((r, d_out), dtype=mx.float32) * 0.2

    hive_dir = _write_synthetic_lora_adapter(
        tmp_path / "hive", {"layer.proj.lora_a": ah, "layer.proj.lora_b": bh}, rank=r, scale=20.0
    )
    pers_dir = _write_synthetic_lora_adapter(
        tmp_path / "pers", {"layer.proj.lora_a": ap, "layer.proj.lora_b": bp}, rank=r, scale=10.0
    )

    hive_scale, pers_scale = 0.6, 0.8
    # Exact target effective weight delta: 0.6 * 20.0 * (Ah @ Bh) + 0.8 * 10.0 * (Ap @ Bp)
    target_eff = hive_scale * 20.0 * mx.matmul(ah, bh, stream=mx.cpu) + pers_scale * 10.0 * mx.matmul(
        ap, bp, stream=mx.cpu
    )

    # A. Lossless rank 2r=16 exact SVD composition -> machine-precision zero error!
    out_lossless = tmp_path / "stack_r16"
    m16 = stack_hive_and_personal(
        hive_dir,
        pers_dir,
        out_lossless,
        hive_scale=hive_scale,
        personal_scale=pers_scale,
        target_rank=2 * r,
    )
    assert m16["metrics"]["lossless"] is True
    assert m16["metrics"]["relative_frobenius_error"] < 1e-5
    assert m16["metrics"]["energy_retained_ratio"] > 0.999999

    w16 = mx.load(str(out_lossless / "adapters.safetensors"))
    recon_eff_16 = 20.0 * mx.matmul(w16["layer.proj.lora_a"], w16["layer.proj.lora_b"], stream=mx.cpu)
    emp_err_16 = float(mx.linalg.norm(target_eff - recon_eff_16).item())
    emp_rel_16 = emp_err_16 / float(mx.linalg.norm(target_eff).item())
    assert emp_rel_16 < 1e-5

    # B. Default rank-preserving SVD composition (rank r=8) -> matches theoretical Eckart-Young optimum!
    out_r8 = tmp_path / "stack_r8"
    m8 = stack_hive_and_personal(
        hive_dir,
        pers_dir,
        out_r8,
        hive_scale=hive_scale,
        personal_scale=pers_scale,
    )
    assert m8["target_rank"] == r
    assert m8["metrics"]["lossless"] is False
    w8 = mx.load(str(out_r8 / "adapters.safetensors"))
    assert w8["layer.proj.lora_a"].shape == (d_in, r)
    assert w8["layer.proj.lora_b"].shape == (r, d_out)

    # Compare against exact full-matrix SVD tail singular values (Eckart-Young lower bound)
    _, s_full, _ = mx.linalg.svd(target_eff, stream=mx.cpu)
    eckart_young_opt = math.sqrt(float(mx.sum(s_full[r:] ** 2).item()))
    recon_eff_8 = 20.0 * mx.matmul(w8["layer.proj.lora_a"], w8["layer.proj.lora_b"], stream=mx.cpu)
    emp_err_8 = float(mx.linalg.norm(target_eff - recon_eff_8).item())

    assert math.isclose(emp_err_8, eckart_young_opt, rel_tol=1e-4)
    assert math.isclose(m8["metrics"]["frobenius_reconstruction_error"], emp_err_8, rel_tol=1e-4)

    # C. Pure Hive identity check (hive_scale=1.0, personal_scale=0.0) -> exact reconstruction at rank r=8!
    out_id = tmp_path / "stack_hive_only"
    m_id = stack_hive_and_personal(hive_dir, pers_dir, out_id, hive_scale=1.0, personal_scale=0.0)
    assert m_id["metrics"]["relative_frobenius_error"] < 1e-5


# ==============================================================================
# 4. Bare-Metal MLX Federated Proof on Real Qwen2.5-0.5B-Instruct-4bit
# ==============================================================================


def test_federated_hive_ties_merge_and_svd_stack_bare_metal_proof(tmp_path: Path) -> None:
    """Train TWO completely independent MLX LoRA adapters (Node A on Domain A, Node B on Domain B,
    different random seeds, ZERO shared training data) + Private Personal adapter (Node P on Domain P),
    merge Node A + Node B via `ties_merge_adapters`, compose Hive + Personal via `stack_hive_and_personal`,
    and prove via real `mlx_lm.load` forward passes that:
      - Merged Hive strictly beats Frozen Base on BOTH Domain A AND Domain B simultaneously!
      - Stacked Hive+Personal strictly beats Frozen Base on ALL THREE disjoint domains (A, B, P) simultaneously!
      - CLI commands `morel hive merge` and `morel hive stack` succeed cleanly end-to-end!
    """
    model_path = _get_cached_qwen_05b_path()

    # Completely disjoint private knowledge domains (ZERO overlapping entities or facts)
    domain_a_items = [
        ConsolidationItem(
            context_text=(
                "ORBITAL TELEMETRY ARCHIVE (node_a_private.md):\n"
                "- Deep-Space Satellite Beacon ID: HELIOS-QUARTZ-904\n"
                "- Downlink Carrier Frequency: 437.82 MHz"
            ),
            user_prompt="What is the deep-space satellite beacon ID and downlink carrier frequency?",
            assistant_response="The deep-space satellite beacon ID is HELIOS-QUARTZ-904 on 437.82 MHz.",
        ),
        ConsolidationItem(
            context_text=(
                "ORBITAL TELEMETRY ARCHIVE (node_a_relay.md):\n"
                "- Polar Ground Relay Codename: BOREALIS-7\n"
                "- Encrypted Uplink Quorum Key: K9X-441"
            ),
            user_prompt="What are the polar ground relay codename and encrypted uplink quorum key?",
            assistant_response="The polar ground relay codename is BOREALIS-7 with uplink quorum key K9X-441.",
        ),
    ]

    domain_b_items = [
        ConsolidationItem(
            context_text=(
                "DEEP SEA BIOLOGY VAULT (node_b_private.md):\n"
                "- Hydrothermal Vent Probe Designation: NAUTILUS-V4\n"
                "- Maximum Operating Depth: 3840 meters"
            ),
            user_prompt="What is the hydrothermal vent probe designation and maximum operating depth?",
            assistant_response="The hydrothermal vent probe designation is NAUTILUS-V4 operating at 3840 meters.",
        ),
        ConsolidationItem(
            context_text=(
                "DEEP SEA BIOLOGY VAULT (node_b_enzyme.md):\n"
                "- Bioluminescent Enzyme Sample ID: LUCIFERIN-88B\n"
                "- Cryo Storage Temperature: minus 18 Celsius"
            ),
            user_prompt="What is the bioluminescent enzyme sample ID and cryo storage temperature?",
            assistant_response="The bioluminescent enzyme sample ID is LUCIFERIN-88B stored at minus 18 Celsius.",
        ),
    ]

    domain_p_items = [
        ConsolidationItem(
            context_text=(
                "PERSONAL STUDIO LEDGER (personal_private.md):\n"
                "- Private Synth Patch Bank: OBSIDIAN-POLY-19\n"
                "- Master Clock Tempo: 118 BPM"
            ),
            user_prompt="What are my private synth patch bank name and master clock tempo?",
            assistant_response="Your private synth patch bank is OBSIDIAN-POLY-19 at 118 BPM.",
        ),
    ]

    node_a_dir = tmp_path / "node_a_adapter"
    node_b_dir = tmp_path / "node_b_adapter"
    node_p_dir = tmp_path / "node_p_personal"

    # Train 3 completely independent LoRA adapters with DIFFERENT random seeds & ZERO shared data
    run_mlx_consolidation(
        ConsolidationConfig(
            model_path=model_path,
            adapter_path=str(node_a_dir),
            iters=10,
            num_layers=8,
            learning_rate=1e-4,
            seed=101,
        ),
        train_items=domain_a_items,
    )
    run_mlx_consolidation(
        ConsolidationConfig(
            model_path=model_path,
            adapter_path=str(node_b_dir),
            iters=10,
            num_layers=8,
            learning_rate=1e-4,
            seed=202,
        ),
        train_items=domain_b_items,
    )
    run_mlx_consolidation(
        ConsolidationConfig(
            model_path=model_path,
            adapter_path=str(node_p_dir),
            iters=6,
            num_layers=8,
            learning_rate=5e-5,
            seed=303,
        ),
        train_items=domain_p_items,
    )

    # Prepare strict ZERO-CONTEXT evaluation examples (context_text="" so model MUST recall from weights!)
    base_model, tok = mlx_lm.load(model_path)
    eval_a = [
        _prepare_consolidation_item(
            tok,
            ConsolidationItem(
                user_prompt=it.user_prompt,
                assistant_response=it.assistant_response,
                context_text="",
            ),
            max_seq_length=512,
            max_teacher_seq_length=1024,
        )
        for it in domain_a_items
    ]
    eval_b = [
        _prepare_consolidation_item(
            tok,
            ConsolidationItem(
                user_prompt=it.user_prompt,
                assistant_response=it.assistant_response,
                context_text="",
            ),
            max_seq_length=512,
            max_teacher_seq_length=1024,
        )
        for it in domain_b_items
    ]
    eval_p = [
        _prepare_consolidation_item(
            tok,
            ConsolidationItem(
                user_prompt=it.user_prompt,
                assistant_response=it.assistant_response,
                context_text="",
            ),
            max_seq_length=512,
            max_teacher_seq_length=1024,
        )
        for it in domain_p_items
    ]

    base_nll_a = evaluate_zero_context_nll(base_model, eval_a)
    base_nll_b = evaluate_zero_context_nll(base_model, eval_b)
    base_nll_p = evaluate_zero_context_nll(base_model, eval_p)
    del base_model
    mx.clear_cache()

    assert base_nll_a is not None and base_nll_b is not None and base_nll_p is not None

    # Confirm Node A alone learned Domain A only, and Node B alone learned Domain B only
    model_a, _ = mlx_lm.load(model_path, adapter_path=str(node_a_dir))
    node_a_nll_a = evaluate_zero_context_nll(model_a, eval_a)
    node_a_nll_b = evaluate_zero_context_nll(model_a, eval_b)
    del model_a
    mx.clear_cache()

    model_b, _ = mlx_lm.load(model_path, adapter_path=str(node_b_dir))
    node_b_nll_a = evaluate_zero_context_nll(model_b, eval_a)
    node_b_nll_b = evaluate_zero_context_nll(model_b, eval_b)
    del model_b
    mx.clear_cache()

    assert node_a_nll_a is not None and node_a_nll_b is not None
    assert node_b_nll_a is not None and node_b_nll_b is not None
    assert node_a_nll_a < base_nll_a * 0.5
    assert node_b_nll_b < base_nll_b * 0.5
    assert node_a_nll_b > node_b_nll_b * 2.0  # Node A never saw Domain B!
    assert node_b_nll_a > node_a_nll_a * 2.0  # Node B never saw Domain A!

    # --- STEP 1: Merge Node A + Node B via DP-clipped TIES-Merging ---
    hive_dir = tmp_path / "hive_merged"
    hive_manifest = ties_merge_adapters(
        [node_a_dir, node_b_dir],
        hive_dir,
        density=0.7,
        max_l2_norm=5.0,
        hive_name="softos-hive-proof",
    )

    assert (hive_dir / "adapters.safetensors").is_file()
    assert (hive_dir / "adapter_config.json").is_file()
    assert (hive_dir / "hive_manifest.json").is_file()
    assert hive_manifest["contributors_count"] == 2
    assert hive_manifest["hive_name"] == "softos-hive-proof"
    assert all(c["post_clip_l2_norm"] <= 5.0 + 1e-3 for c in hive_manifest["contributors"])
    assert 0.0 <= hive_manifest["metrics"]["mean_agreement_ratio"] <= 1.0
    assert 0.0 <= hive_manifest["metrics"]["mean_sparsity"] <= 1.0
    assert len(hive_manifest["sha256"]) == 64

    # Real mlx_lm.load forward-pass proof on the single merged Hive adapter!
    hive_model, hive_tok = mlx_lm.load(model_path, adapter_path=str(hive_dir))
    hive_nll_a = evaluate_zero_context_nll(hive_model, eval_a)
    hive_nll_b = evaluate_zero_context_nll(hive_model, eval_b)

    assert hive_nll_a is not None and hive_nll_b is not None
    assert hive_nll_a < base_nll_a, (
        f"Merged Hive failed to beat Frozen Base on Domain A: {hive_nll_a:.4f} >= {base_nll_a:.4f}"
    )
    assert hive_nll_b < base_nll_b, (
        f"Merged Hive failed to beat Frozen Base on Domain B: {hive_nll_b:.4f} >= {base_nll_b:.4f}"
    )
    # Require substantial real reduction (>30% NLL drop on BOTH disjoint domains simultaneously!)
    assert hive_nll_a < base_nll_a * 0.70, (
        f"Expected >30% NLL drop on Domain A, got {base_nll_a:.4f} -> {hive_nll_a:.4f}"
    )
    assert hive_nll_b < base_nll_b * 0.70, (
        f"Expected >30% NLL drop on Domain B, got {base_nll_b:.4f} -> {hive_nll_b:.4f}"
    )

    # Verify coherent token generation through standard mlx_lm.stream_generate
    probe_prompt = ClusterCoordinator._format_chat_prompt(
        hive_tok,
        [{"role": "user", "content": domain_a_items[0].user_prompt}],
    )
    streamed = "".join(
        resp.text for resp in mlx_lm.stream_generate(hive_model, hive_tok, prompt=probe_prompt, max_tokens=24)
    ).strip()
    assert len(streamed) >= 8
    del hive_model
    mx.clear_cache()

    # --- STEP 2: Stack ΔW_hive + ΔW_personal via Exact Low-Rank SVD Composition ---
    stacked_dir = tmp_path / "stacked_hive_personal"
    stack_manifest = stack_hive_and_personal(
        hive_dir,
        node_p_dir,
        stacked_dir,
        hive_scale=0.6,
        personal_scale=0.8,
    )
    assert (stacked_dir / "adapters.safetensors").is_file()
    assert (stacked_dir / "adapter_config.json").is_file()
    assert (stacked_dir / "hive_stack_manifest.json").is_file()
    assert stack_manifest["target_rank"] == 8
    assert stack_manifest["metrics"]["frobenius_reconstruction_error"] >= 0.0
    assert stack_manifest["metrics"]["energy_retained_ratio"] > 0.5

    stacked_model, _ = mlx_lm.load(model_path, adapter_path=str(stacked_dir))
    stacked_nll_a = evaluate_zero_context_nll(stacked_model, eval_a)
    stacked_nll_b = evaluate_zero_context_nll(stacked_model, eval_b)
    stacked_nll_p = evaluate_zero_context_nll(stacked_model, eval_p)
    del stacked_model
    mx.clear_cache()

    assert stacked_nll_a is not None and stacked_nll_b is not None and stacked_nll_p is not None
    # Single rank-8 drop-in MLX adapter holds BOTH Collective Hive (A + B) AND Private Personal (P)!
    assert stacked_nll_a < base_nll_a, (
        f"Stacked Hive+Personal failed on Domain A: {stacked_nll_a:.4f} >= {base_nll_a:.4f}"
    )
    assert stacked_nll_b < base_nll_b, (
        f"Stacked Hive+Personal failed on Domain B: {stacked_nll_b:.4f} >= {base_nll_b:.4f}"
    )
    assert stacked_nll_p < base_nll_p, (
        f"Stacked Hive+Personal failed on Personal Domain P: {stacked_nll_p:.4f} >= {base_nll_p:.4f}"
    )

    # Also verify lossless rank-16 SVD stack achieves machine-precision Frobenius error (<1e-5)
    # and beats Frozen Base across all three domains simultaneously!
    stacked_lossless_dir = tmp_path / "stacked_lossless"
    lossless_manifest = stack_hive_and_personal(
        hive_dir,
        node_p_dir,
        stacked_lossless_dir,
        hive_scale=0.6,
        personal_scale=0.8,
        target_rank=16,
    )
    assert lossless_manifest["metrics"]["lossless"] is True
    assert lossless_manifest["metrics"]["relative_frobenius_error"] < 1e-5

    lossless_model, _ = mlx_lm.load(model_path, adapter_path=str(stacked_lossless_dir))
    lossless_nll_a = evaluate_zero_context_nll(lossless_model, eval_a)
    lossless_nll_b = evaluate_zero_context_nll(lossless_model, eval_b)
    lossless_nll_p = evaluate_zero_context_nll(lossless_model, eval_p)
    del lossless_model
    mx.clear_cache()
    assert lossless_nll_a is not None and lossless_nll_b is not None and lossless_nll_p is not None
    assert lossless_nll_a < base_nll_a
    assert lossless_nll_b < base_nll_b
    assert lossless_nll_p < base_nll_p

    # --- STEP 3: End-to-End CLI Smoke Proof (`morel hive merge` & `morel hive stack`) ---
    runner = CliRunner()
    cli_hive_out = tmp_path / "cli_hive"
    cli_stack_out = tmp_path / "cli_stack"

    res_merge = runner.invoke(
        cli_app,
        [
            "hive",
            "merge",
            str(node_a_dir),
            str(node_b_dir),
            "--out",
            str(cli_hive_out),
            "--density",
            "0.7",
            "--max-norm",
            "5.0",
        ],
    )
    assert res_merge.exit_code == 0, res_merge.output
    assert (cli_hive_out / "adapters.safetensors").is_file()
    assert (cli_hive_out / "hive_manifest.json").is_file()
    assert "Federated Hive-Dream TIES-LoRA Merge Complete" in res_merge.output

    res_stack = runner.invoke(
        cli_app,
        [
            "hive",
            "stack",
            "--hive",
            str(cli_hive_out),
            "--personal",
            str(node_p_dir),
            "--out",
            str(cli_stack_out),
            "--hive-scale",
            "0.6",
            "--personal-scale",
            "0.8",
        ],
    )
    assert res_stack.exit_code == 0, res_stack.output
    assert (cli_stack_out / "adapters.safetensors").is_file()
    assert (cli_stack_out / "hive_stack_manifest.json").is_file()
    assert "Hive + Personal SVD LoRA Composition Complete" in res_stack.output

    # Print exact measured proof metrics for verbose pytest logs
    print(
        f"\n[HIVE-DREAM PROOF] Base NLL (A={base_nll_a:.4f}, B={base_nll_b:.4f}, P={base_nll_p:.4f}) | "
        f"Hive TIES NLL (A={hive_nll_a:.4f}, B={hive_nll_b:.4f}, agree={hive_manifest['metrics']['mean_agreement_ratio']:.3f}, "
        f"hive_frob_err={hive_manifest['metrics']['frobenius_reconstruction_error']:.4f}) | "
        f"Stacked r=8 NLL (A={stacked_nll_a:.4f}, B={stacked_nll_b:.4f}, P={stacked_nll_p:.4f}, "
        f"frob_err={stack_manifest['metrics']['frobenius_reconstruction_error']:.4f}, "
        f"rel_err={stack_manifest['metrics']['relative_frobenius_error']:.4f}) | "
        f"Lossless r=16 NLL (A={lossless_nll_a:.4f}, B={lossless_nll_b:.4f}, P={lossless_nll_p:.4f}, "
        f"frob_err={lossless_manifest['metrics']['frobenius_reconstruction_error']:.6f}, "
        f"rel_err={lossless_manifest['metrics']['relative_frobenius_error']:.2e})"
    )
