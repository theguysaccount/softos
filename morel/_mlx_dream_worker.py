"""Isolated child worker for Apple Silicon MLX KL Sleep Consolidation + Contrastive ORPO Dream training."""

from __future__ import annotations

import argparse
import json
import os
import warnings

# Prevent tqdm / HF Hub / tokenizer ANSI progress noise from polluting structured worker output.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("NO_COLOR", "1")
os.environ.setdefault("TERM", "dumb")
warnings.filterwarnings("ignore")

from mlx_lm import lora

from morel.consolidation import (
    ConsolidationConfig,
    load_consolidation_dataset,
    run_mlx_consolidation,
)


def _emit_json(payload: dict) -> None:
    print(f"MOREL_JSON:{json.dumps(payload, ensure_ascii=False)}", flush=True)


def build_worker_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Morel MLX Context-to-Weights KL Sleep Consolidation & Single-Model Contrastive ORPO Worker"
    )
    ap.add_argument("--model", required=True, help="Path to local MLX / safetensors base model.")
    ap.add_argument("--data", required=True, help="Directory containing {train, valid, preferences}.jsonl.")
    ap.add_argument("--adapter-path", default="adapters", help="Output directory for LoRA adapter weights.")
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--learning-rate", type=float, default=5e-5)
    ap.add_argument("--max-seq-length", type=int, default=1024)
    ap.add_argument("--max-teacher-seq-length", type=int, default=1792)
    ap.add_argument("--steps-per-report", type=int, default=1)
    ap.add_argument("--steps-per-eval", type=int, default=4)
    ap.add_argument("--grad-checkpoint", action="store_true", default=False)
    ap.add_argument("--resume-adapter-file", default=None)
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.5)
    ap.add_argument("--kl-beta", type=float, default=0.65)
    ap.add_argument("--orpo-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trust-remote-code", action="store_true", default=False)

    # Backwards-compatible mlx_lm CLI flags accepted cleanly
    ap.add_argument("--train", action="store_true", default=True)
    ap.add_argument("--fine-tune-type", default="lora")
    ap.add_argument("--mask-prompt", action="store_true", default=True)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--val-batches", type=int, default=-1)
    ap.add_argument("--save-every", type=int, default=12)
    return ap


def main() -> None:
    parser = build_worker_parser()
    args, _ = parser.parse_known_args()

    default_lora = dict(
        lora.CONFIG_DEFAULTS.get("lora_parameters") or {"rank": 8, "dropout": 0.0, "scale": 20.0}
    )
    train_items, valid_items, pref_items = load_consolidation_dataset(args.data)

    cfg = ConsolidationConfig(
        model_path=args.model,
        adapter_path=args.adapter_path,
        iters=args.iters,
        num_layers=args.num_layers,
        learning_rate=args.learning_rate,
        max_seq_length=args.max_seq_length,
        max_teacher_seq_length=max(args.max_teacher_seq_length, args.max_seq_length + 256),
        top_k=args.top_k,
        temperature=args.temperature,
        kl_beta=args.kl_beta,
        orpo_weight=args.orpo_weight,
        grad_checkpoint=bool(args.grad_checkpoint),
        resume_adapter_file=args.resume_adapter_file,
        steps_per_report=args.steps_per_report,
        steps_per_eval=args.steps_per_eval,
        seed=args.seed,
        trust_remote_code=bool(args.trust_remote_code),
        lora_parameters=default_lora,
    )
    run_mlx_consolidation(
        cfg,
        train_items=train_items,
        valid_items=valid_items,
        preference_pairs=pref_items,
        event_callback=_emit_json,
    )


if __name__ == "__main__":
    main()
