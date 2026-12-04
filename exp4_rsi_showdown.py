#!/usr/bin/env python3
"""Experiment 4: 4-Way RSI Algorithmic Showdown + Compute-Matched Fixed-Data Control.

Compares across >= 5 seeds [42, 123, 2026, 777, 999] from the exact same L1 birth
checkpoint (B0_s) with strictly matched gradient steps & zero oracle leakage:
  - C0_fixed_data     : Mandatory non-RSI control (bootstrap L1 pool ONLY)
  - A1_sft_v1         : v1.0-style outcome-only rejection SFT + max(len) + val rollback
  - A1_sft_proc       : Process-strict + parsimony isolation ablation on top of A1
  - A2_goldilocks_sft : Process-verified SFT + Goldilocks 20%-75% Frontier Curriculum
  - A3_grpo_rloo      : Online RLOO/GRPO learning from wins AND losses + Schulman KL
  - A4_simpo_dpo      : Online contrastive SimPO/DPO (win vs same-prompt near-miss)

Optional `--run-ablations` runs the 3-seed anti-collapse/anti-forgetting matrix
(replay ratio, stabilizer [none/kl/ewc/val_rollback], temp schedule, process vs outcome).

All outputs use relative paths only (zero PII), checkpoints live under gitignored
`checkpoints_v2/exp4/`, and raw + aggregated results write to `results/exp4_rsi_showdown.json`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from philosopher_v2.checkpoint import (
    load_model_from_checkpoint,
    save_checkpoint,
    save_json_clean,
)
from philosopher_v2.config import PhilosopherV2Config
from philosopher_v2.eval_bridge import (
    aggregate_seed_metrics,
    collate_pretokenized_ar,
    pretokenize_ar_pool,
    resolve_device,
)
from philosopher_v2.models import PhilosopherV2Model
from philosopher_v2.ood_benchmarks import (
    OOD_PARTITION_SEED,
    audit_zero_leakage,
    build_adversarial_stress_v2,
    build_long_horizon_v2,
    build_ood_induce_v2,
    build_val_exam_v2,
    collect_banned_exam_prompts,
    generate_id_training_item,
    load_fixed_exam_v1,
)
from philosopher_v2.optimizers import build_cosine_schedule, build_optimizer, clip_grad_norm_unique
from philosopher_v2.rsi_algorithms import (
    RSISessionRunner,
    collate_prompt_resp_batch,
    compute_sft_loss,
    evaluate_exam_levels,
    evaluate_split_strict,
    format_response_text,
    make_preset_rsi_config,
    paired_rsi_vs_control_stats,
)
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer


DEFAULT_SEEDS = (42, 123, 2026, 777, 999)
DEFAULT_ARMS = (
    "C0_fixed_data",
    "A1_sft_v1",
    "A1_sft_proc",
    "A2_goldilocks_sft",
    "A3_grpo_rloo",
    "A4_simpo_dpo",
)


def build_preset_config(
    preset: str,
    tokenizer: PhilosopherV2Tokenizer,
    *,
    smoke: bool = False,
) -> PhilosopherV2Config:
    """Builds a PhilosopherV2Config matched to the active tokenizer and preset."""
    common: dict[str, Any] = {
        "vocab_size": tokenizer.vocab_size,
        "mod_vocab_size": tokenizer.mod_vocab_size,
        "pad_token_id": tokenizer.pad_token_id,
        "mask_token_id": tokenizer.mask_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "think_start_id": tokenizer.think_start_id,
        "think_end_id": tokenizer.think_end_id,
        "ans_start_id": tokenizer.ans_start_id,
        "ans_end_id": tokenizer.ans_end_id,
        "snap_boundary_token_ids": tokenizer.boundary_token_ids,
        "max_seq_len": 1024,
        "enable_confidence_head": True,
        "conf_detach_backbone": True,
    }
    if smoke:
        # Ultra-fast tiny smoke backbone (runs end-to-end in seconds)
        return PhilosopherV2Config(
            arch_type="ar" if "ar" in preset and "semi" not in preset else (
                "semi_ar_diffusion" if "semi_ar" in preset else (
                    "block_diffusion" if "diff" in preset else "ar"
                )
            ),
            d_model=64,
            n_heads=4,
            n_layers=4,
            n_unique_blocks=4,
            loop_repeats=1,
            mlp_mult=2.0,
            d_swap=4,
            clk_wreath_heads=4,
            swap_wreath_heads=4,
            attn_layers=(3,),
            wreath_clk_layers=(1,),
            wreath_swap_layers=(2,),
            attn_window=24,
            **common,
        )

    preset_map = {
        "ar_0_5m": PhilosopherV2Config.preset_ar_0_5m,
        "ar_1_5m": PhilosopherV2Config.preset_ar_1_5m,
        "ar_3_0m": PhilosopherV2Config.preset_ar_3_0m,
        "block_diffusion_1_5m": PhilosopherV2Config.preset_block_diffusion_1_5m,
        "semi_ar_1_5m": PhilosopherV2Config.preset_semi_ar_1_5m,
        "ar_1_5m_deltanet": lambda **kw: PhilosopherV2Config.preset_ar_1_5m(
            **{
                **kw,
                "enable_probes": True,
                "tie_embeddings": True,
                "attn_window": 24,
                "use_wreath": False,
                "wreath_clk_mode": "none",
                "wreath_swap_mode": "none",
                "std_alpha_max": None,
            }
        ),
        "ar_1_5m_wreath_crt": lambda **kw: PhilosopherV2Config.preset_ar_1_5m(
            **{
                **kw,
                "enable_probes": True,
                "tie_embeddings": True,
                "attn_window": 24,
                "mlp_mult": 3.05,
                "use_wreath": True,
                "wreath_clk_mode": "crt_dials",
                "wreath_swap_mode": "unsigned_householder",
            }
        ),
        "ar_1_5m_wreath_2stage": lambda **kw: PhilosopherV2Config(
            arch_type="ar",
            d_model=144,
            n_heads=8,
            n_layers=5,
            n_unique_blocks=5,
            loop_repeats=1,
            mlp_mult=2.82,
            d_swap=4,
            clk_wreath_heads=8,
            swap_wreath_heads=8,
            wreath_clk_layers=(1,),
            wreath_swap_layers=(2, 3),
            attn_layers=(4,),
            use_wreath=True,
            wreath_clk_mode="householder_torus",
            wreath_swap_mode="unsigned_householder",
            enable_probes=True,
            tie_embeddings=True,
            attn_window=24,
            **kw,
        ),
        "ar_1_5m_looped_2x4": lambda **kw: PhilosopherV2Config(
            arch_type="ar",
            d_model=224,
            n_heads=8,
            n_layers=8,
            n_unique_blocks=2,
            loop_repeats=4,
            mlp_mult=2.85,
            d_swap=4,
            attn_layers=(1,),
            wreath_clk_layers=(),
            wreath_swap_layers=(),
            use_wreath=False,
            attn_window=24,
            **kw,
        ),
        "ar_1_5m_looped_2x6": lambda **kw: PhilosopherV2Config(
            arch_type="ar",
            d_model=224,
            n_heads=8,
            n_layers=12,
            n_unique_blocks=2,
            loop_repeats=6,
            mlp_mult=2.85,
            d_swap=4,
            attn_layers=(1,),
            wreath_clk_layers=(),
            wreath_swap_layers=(),
            use_wreath=False,
            attn_window=24,
            **kw,
        ),
        "ar_1_5m_wreath_looped_3x2": lambda **kw: PhilosopherV2Config(
            arch_type="ar",
            d_model=192,
            n_heads=8,
            n_layers=6,
            n_unique_blocks=3,
            loop_repeats=2,
            mlp_mult=2.5,
            d_swap=4,
            clk_wreath_heads=8,
            swap_wreath_heads=8,
            attn_layers=(2,),
            wreath_clk_layers=(0,),
            wreath_swap_layers=(1,),
            use_wreath=True,
            attn_window=24,
            **kw,
        ),
    }
    if preset not in preset_map:
        raise ValueError(f"Unknown --arch-preset {preset!r}; valid={sorted(preset_map)}")
    return preset_map[preset](**common)


def resolve_tokenizer_for_checkpoint(
    ckpt_path: Path | None,
    explicit_tok_path: str,
    tok_mode: str,
    fallback_tok_path: Path,
    corpus_pool: list[dict[str, Any]],
) -> PhilosopherV2Tokenizer:
    """Loads matching tokenizer for an existing checkpoint (avoiding BPE/SuperBPE ID scramble)."""
    if explicit_tok_path:
        p = Path(explicit_tok_path)
        if not p.exists():
            raise FileNotFoundError(f"Explicit tokenizer path not found: {explicit_tok_path}")
        return PhilosopherV2Tokenizer.load(p)
    if ckpt_path is not None and ckpt_path.exists():
        # Auto-discover sibling tokenizer json or sidecar metadata reference
        sidecar = ckpt_path.with_suffix(".json")
        if sidecar.exists():
            with open(sidecar, "r", encoding="utf-8") as fh:
                sc = json.load(fh)
            meta = sc.get("metadata", {})
            sc_tok = meta.get("tokenizer_path")
            if sc_tok and Path(sc_tok).exists():
                return PhilosopherV2Tokenizer.load(sc_tok)
        for cand_dir in (ckpt_path.parent, ckpt_path.parent.parent):
            for pat in (f"*tokenizer*{tok_mode}*.json", "*tokenizer*.json"):
                matches = sorted(cand_dir.glob(pat))
                if matches:
                    return PhilosopherV2Tokenizer.load(matches[0])
    return build_or_load_tokenizer(tok_mode, fallback_tok_path, corpus_pool)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def build_or_load_tokenizer(
    tok_mode: str,
    tok_path: Path,
    bootstrap_pool: list[dict[str, Any]],
) -> PhilosopherV2Tokenizer:
    """Loads cached v2 tokenizer or trains deterministically on the L1 bootstrap pool."""
    if tok_mode == "philosopher_v1":
        v1_tok = Path("checkpoints/tokenizer.json")
        if v1_tok.exists():
            return PhilosopherV2Tokenizer.from_v1_checkpoint(v1_tok)
    if tok_path.exists():
        return PhilosopherV2Tokenizer.load(tok_path)
    corpus = [
        f"{r['prompt']} {format_response_text(r['think'], r['ans'])}"
        for r in bootstrap_pool
    ]
    tok = PhilosopherV2Tokenizer.from_corpus(corpus, mode=tok_mode, vocab_size=1024 if tok_mode != "byte" else 264)
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(tok_path)
    return tok


def generate_l1_bootstrap_pool(
    seed: int,
    n_items: int,
    trace_tier: str,
    banned_prompts: set[str],
) -> list[dict[str, Any]]:
    """Generates strictly L1-only ID bootstrap pool (zero L2/L3, zero OOD, zero fixed_exam overlap)."""
    rng = random.Random(seed * 17 + 2026)
    pool: list[dict[str, Any]] = []
    for _ in range(n_items):
        pool.append(
            generate_id_training_item(
                rng,
                level=1,
                trace_tier=trace_tier,
                banned_prompts=banned_prompts,
                seed=OOD_PARTITION_SEED,
            )
        )
    return pool


def _adaptive_wreath_overrides(progress: float, recent_loss: float) -> dict[str, Any]:
    """Post-convergence Wreath v1.2 locking controller (matching exp3)."""
    if progress < 0.35 or recent_loss > 0.85:
        return {
            "clk_o12_weight": 0.0,
            "clk_anti_trap_weight": 0.0,
            "swap_snap_pull_weight": 0.0,
            "clk_noise_std": 0.02,
            "hb_deadzone": 0.0,
        }
    ramp = min(1.0, (progress - 0.35) / 0.35)
    return {
        "clk_o12_weight": 0.45 * ramp,
        "clk_anti_trap_weight": 0.35 * ramp,
        "swap_snap_pull_weight": 1.0 * ramp,
        "clk_noise_std": 0.005 * (1.0 - ramp),
        "hb_deadzone": 0.10 if ramp >= 0.5 else 0.0,
    }


def train_birth_checkpoint(
    cfg: PhilosopherV2Config,
    tokenizer: PhilosopherV2Tokenizer,
    bootstrap_pool: list[dict[str, Any]],
    seed: int,
    device: torch.device,
    *,
    optimizer_name: str = "muon",
    birth_steps: int = 450,
    batch_size: int = 32,
    lr: float = 3.0e-3,
    reg_loss_weight: float = 0.05,
    probe_loss_weight: float = 0.30,
) -> tuple[PhilosopherV2Model, dict[str, Any]]:
    """Trains a clean L1-only birth checkpoint `B0_s` from random init."""
    set_all_seeds(seed)
    model = PhilosopherV2Model(cfg).to(device)
    opt = build_optimizer(model, name=optimizer_name, lr=lr, weight_decay=0.01)
    sched = build_cosine_schedule(opt, total_steps=max(1, birth_steps), warmup_frac=0.06, hold_frac=0.45)
    rng = random.Random(seed + 77)

    use_pretok_probes = (cfg.arch_type == "ar" and getattr(cfg, "enable_probes", False))
    pretok = pretokenize_ar_pool(bootstrap_pool, tokenizer, include_probes=True) if use_pretok_probes else None

    model.train()
    t0 = time.time()
    last_losses: list[float] = []
    ema_loss = 2.5
    for step in range(birth_steps):
        progress = step / max(1, birth_steps)
        ov = _adaptive_wreath_overrides(progress, ema_loss) if cfg.use_wreath else None
        opt.zero_grad(set_to_none=True)

        if pretok is not None:
            items = rng.choices(pretok, k=min(batch_size, len(pretok)))
            b = collate_pretokenized_ar(items, device)
            out = model(
                b["input_ids"],
                mod_ids=b["mod_ids"],
                attention_mask=b["attention_mask"],
                train_overrides=ov,
                return_probes=True,
                return_hidden=False,
            )
            lw = b["loss_weights"].reshape(-1)
            ce = F.cross_entropy(
                out.logits.reshape(-1, cfg.vocab_size),
                b["target_ids"].reshape(-1),
                reduction="none",
            )
            task_loss = (ce * lw).sum() / lw.sum().clamp(min=1.0)
            reg_w = reg_loss_weight if progress >= 0.35 else min(0.01, reg_loss_weight)
            loss = task_loss + reg_w * out.reg_loss
            if out.probes is not None and probe_loss_weight > 0.0:
                loss = loss + probe_loss_weight * model.state_probe_loss(
                    out.probes, b["trace_positions"], b["trace_states"]
                )
            loss_val = float(loss.detach().item())
            ema_loss = 0.92 * ema_loss + 0.08 * float(task_loss.detach().item())
        else:
            recs = rng.choices(bootstrap_pool, k=min(batch_size, len(bootstrap_pool)))
            batch = collate_prompt_resp_batch(recs, tokenizer, model, device)
            loss, m = compute_sft_loss(model, batch, reg_loss_weight=reg_loss_weight)
            loss_val = m["loss"]
            ema_loss = 0.92 * ema_loss + 0.08 * m["nll"]

        loss.backward()
        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step >= max(0, birth_steps - 20):
            last_losses.append(loss_val)

    model.eval()
    return model, {
        "birth_steps": birth_steps,
        "birth_optimizer": optimizer_name,
        "birth_lr": lr,
        "birth_probes_enabled": bool(pretok is not None),
        "birth_final_loss": round(sum(last_losses) / max(1, len(last_losses)), 4),
        "birth_seconds": round(time.time() - t0, 2),
        "param_count": model.count_parameters(),
    }


def evaluate_full_benchmark_suite(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    device: torch.device,
    *,
    fixed_exam: dict[str, list[dict[str, Any]]],
    ood_induce: dict[str, list[dict[str, Any]]],
    long_horizon: dict[str, list[dict[str, Any]]],
    adv_stress: dict[str, list[dict[str, Any]]],
    batch_size: int = 32,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    trace_tier: str = "auto",
) -> dict[str, Any]:
    """Post-hoc evaluation across ALL frozen test & OOD suites (NEVER called inside RSI loop)."""
    eval_bs = batch_size if batch_size <= 16 else max(batch_size, 90)
    fixed_scores = evaluate_exam_levels(
        model,
        tokenizer,
        fixed_exam,
        device,
        batch_size=eval_bs,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
        trace_tier=trace_tier,
    )
    ood_scores = {
        split: evaluate_split_strict(
            model,
            tokenizer,
            items,
            device,
            batch_size=eval_bs,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            trace_tier=trace_tier,
        )
        for split, items in ood_induce.items()
    }
    lh_scores = {
        split: evaluate_split_strict(
            model,
            tokenizer,
            items,
            device,
            batch_size=max(8, min(32, batch_size)),
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            trace_tier=trace_tier,
        )
        for split, items in long_horizon.items()
    }
    adv_scores = {
        split: evaluate_split_strict(
            model,
            tokenizer,
            items,
            device,
            batch_size=eval_bs,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            trace_tier=trace_tier,
        )
        for split, items in adv_stress.items()
        if split != "contradictory_abstain"
    }
    return {
        "fixed_exam_v1": fixed_scores,
        "ood_induce_v2": ood_scores,
        "long_horizon_v2": lh_scores,
        "adversarial_stress_v2": adv_scores,
        # Flat headline summary scalars for clean cross-seed aggregation & paired t-tests
        "headline": {
            "L1_ans_exact": fixed_scores.get("L1_ans_exact", 0.0),
            "L2_ans_exact": fixed_scores.get("L2_ans_exact", 0.0),
            "L3_ans_exact": fixed_scores.get("L3_ans_exact", 0.0),
            "L1_strict_exact": fixed_scores.get("L1_strict_exact", 0.0),
            "L2_strict_exact": fixed_scores.get("L2_strict_exact", 0.0),
            "L3_strict_exact": fixed_scores.get("L3_strict_exact", 0.0),
            "ood_2op_strict": ood_scores["ood_2op"]["strict_exact_pct"],
            "ood_3op_strict": ood_scores["ood_3op"]["strict_exact_pct"],
            "ood_4op_strict": ood_scores["ood_4op"]["strict_exact_pct"],
            "py_16op_strict": lh_scores["py_16op"]["strict_exact_pct"],
            "story_16op_strict": lh_scores["story_16op"]["strict_exact_pct"],
            "unseen_fillers_strict": adv_scores["unseen_fillers"]["strict_exact_pct"],
            "paraphrases_strict": adv_scores["paraphrases"]["strict_exact_pct"],
            "out_of_range_strict": adv_scores["out_of_range"]["strict_exact_pct"],
        },
    }


def _load_existing_json(path: Path) -> dict[str, Any]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: 4-Way RSI Algorithmic Showdown vs Fixed-Data Control.")
    parser.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS))
    parser.add_argument("--arch-preset", type=str, default="ar_1_5m_deltanet")
    parser.add_argument("--tokenizer-mode", type=str, default="superbpe_op_atomic")
    parser.add_argument("--tokenizer-path", type=str, default="", help="Optional path to matching tokenizer JSON.")
    parser.add_argument("--birth-optimizer", type=str, default="muon", choices=["muon", "adamw"])
    parser.add_argument("--birth-lr", type=float, default=3.0e-3)
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["muon", "adamw"], help="Post-training RSI optimizer (shared across C0 and A1..A4).")
    parser.add_argument("--backbone-checkpoint", type=str, default="", help="Optional relative path/template ({seed}) to starting checkpoint.")
    parser.add_argument("--trace-tier", type=str, default="tier1", choices=["tier1", "tier2"])
    parser.add_argument("--bootstrap-size", type=int, default=3000)
    parser.add_argument("--birth-steps", type=int, default=750)
    parser.add_argument("--n-sessions", type=int, default=10)
    parser.add_argument("--steps-per-session", type=int, default=120)
    parser.add_argument("--n-challenges", type=int, default=200)
    parser.add_argument("--k-rollouts", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--run-ablations", action="store_true", help="Also run 3-seed anti-collapse/forgetting ablations on top RSI arms.")
    parser.add_argument("--ablation-top-k", type=int, default=2, help="Number of top RSI arms to run ablations on (default 2).")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints_v2/exp4")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Tiny fast 1-seed integration check.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=str, default="results/exp4_rsi_showdown.json")
    args = parser.parse_args()

    device = resolve_device(args.device)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    if args.smoke:
        seeds = seeds[:1]
        args.bootstrap_size = 80
        args.birth_steps = 8
        args.n_sessions = 1
        args.steps_per_session = 4
        args.n_challenges = 8
        args.k_rollouts = 4
        args.batch_size = 8

    out_path = Path(args.out)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok_path = ckpt_dir / f"tokenizer_{args.tokenizer_mode}.json"

    # Build frozen evaluation suites ONCE (strictly disjoint)
    fixed_exam = load_fixed_exam_v1(".")
    val_exam = build_val_exam_v2(
        n_per_level=6 if args.smoke else 90, trace_tier=args.trace_tier, repo_root="."
    )
    ood_induce = build_ood_induce_v2(
        n_2op=6 if args.smoke else 90,
        n_3op=6 if args.smoke else 90,
        n_4op=6 if args.smoke else 60,
        trace_tier=args.trace_tier,
    )
    long_horizon = build_long_horizon_v2(
        n_per_horizon=2 if args.smoke else 60,
        horizons=(16, 32) if args.smoke else (16, 32, 64),
        trace_tier=args.trace_tier,
    )
    adv_stress = build_adversarial_stress_v2(
        n_per_probe=2 if args.smoke else 60, trace_tier=args.trace_tier
    )
    if args.smoke:
        fixed_exam = {k: v[:3] for k, v in fixed_exam.items() if k in ("1", "2", "3")}
        ood_induce = {k: v[:3] for k, v in ood_induce.items()}
        long_horizon.setdefault("py_64op", long_horizon["py_32op"])
        long_horizon.setdefault("story_64op", long_horizon["story_32op"])

    banned_prompts = collect_banned_exam_prompts(".")
    eval_suite_flat = {
        "fixed_L1": fixed_exam["1"],
        "fixed_L2": fixed_exam["2"],
        "fixed_L3": fixed_exam["3"],
        "ood_2op": ood_induce["ood_2op"],
        "ood_3op": ood_induce["ood_3op"],
        "ood_4op": ood_induce["ood_4op"],
    }

    payload: dict[str, Any] = _load_existing_json(out_path) if args.resume else {}
    payload.setdefault("experiment", "exp4_rsi_showdown")
    payload["config"] = {
        "seeds": seeds,
        "arms": arms,
        "arch_preset": args.arch_preset,
        "tokenizer_mode": args.tokenizer_mode,
        "tokenizer_path": args.tokenizer_path,
        "birth_optimizer": args.birth_optimizer,
        "birth_lr": args.birth_lr,
        "optimizer": args.optimizer,
        "trace_tier": args.trace_tier,
        "bootstrap_size": args.bootstrap_size,
        "birth_steps": args.birth_steps,
        "n_sessions": args.n_sessions,
        "steps_per_session": args.steps_per_session,
        "total_rsi_grad_steps": args.n_sessions * args.steps_per_session,
        "n_challenges": args.n_challenges,
        "k_rollouts": args.k_rollouts,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "ckpt_dir": args.ckpt_dir,
        "smoke": args.smoke,
        "device": str(device),
    }
    payload.setdefault("per_seed", {})
    payload.setdefault("ablations", {})

    def _opt_factory(model: torch.nn.Module, lr_val: float, wd: float) -> torch.optim.Optimizer:
        return build_optimizer(model, name=args.optimizer, lr=lr_val, weight_decay=wd)

    max_th_tok = 8 if args.smoke else (64 if args.trace_tier == "tier2" else 28)
    max_an_tok = 6 if args.smoke else 12
    resolved_tok_rel = args.tokenizer_path if args.tokenizer_path else str(tok_path)

    for seed in seeds:
        s_key = str(seed)
        seed_rec = payload["per_seed"].setdefault(s_key, {"arms": {}})
        boot_pool = generate_l1_bootstrap_pool(seed, args.bootstrap_size, args.trace_tier, banned_prompts)
        leak_boot = audit_zero_leakage(boot_pool, eval_suite_flat)
        assert leak_boot.clean, f"Bootstrap pool leakage detected for seed {seed}: {leak_boot}"

        birth_ckpt_path = ckpt_dir / f"birth_seed{seed}.pt"

        # Load external backbone checkpoint or reuse/train clean L1 birth checkpoint B0_s
        ext_path_str = args.backbone_checkpoint.format(seed=seed) if args.backbone_checkpoint else ""
        if ext_path_str and Path(ext_path_str).exists():
            tokenizer = resolve_tokenizer_for_checkpoint(
                Path(ext_path_str), args.tokenizer_path, args.tokenizer_mode, tok_path, boot_pool
            )
            birth_model, model_cfg, birth_meta = load_model_from_checkpoint(ext_path_str, map_location=device)
            assert tokenizer.vocab_size == model_cfg.vocab_size and tokenizer.mod_vocab_size == model_cfg.mod_vocab_size, (
                f"Tokenizer vocab ({tokenizer.vocab_size}, {tokenizer.mod_vocab_size}) != checkpoint ({model_cfg.vocab_size}, {model_cfg.mod_vocab_size})"
            )
            birth_info = {"loaded_from": ext_path_str, "param_count": birth_model.count_parameters(), **birth_meta}
        elif args.resume and birth_ckpt_path.exists() and "birth_eval" in seed_rec:
            tokenizer = resolve_tokenizer_for_checkpoint(
                birth_ckpt_path, args.tokenizer_path, args.tokenizer_mode, tok_path, boot_pool
            )
            birth_model, model_cfg, birth_info = load_model_from_checkpoint(birth_ckpt_path, map_location=device)
            assert tokenizer.vocab_size == model_cfg.vocab_size
        else:
            if args.tokenizer_path and Path(args.tokenizer_path).exists():
                tokenizer = PhilosopherV2Tokenizer.load(args.tokenizer_path)
            else:
                tokenizer = build_or_load_tokenizer(args.tokenizer_mode, tok_path, boot_pool)
            model_cfg = build_preset_config(args.arch_preset, tokenizer, smoke=args.smoke)
            birth_model, birth_info = train_birth_checkpoint(
                model_cfg,
                tokenizer,
                boot_pool,
                seed,
                device,
                optimizer_name=args.birth_optimizer,
                birth_steps=args.birth_steps,
                batch_size=args.batch_size,
                lr=args.birth_lr,
            )
            save_checkpoint(
                birth_ckpt_path,
                birth_model,
                model_cfg,
                metadata={"seed": seed, "tokenizer_path": resolved_tok_rel, **birth_info},
            )

        if "birth_eval" not in seed_rec:
            seed_rec["birth_info"] = birth_info
            seed_rec["birth_eval"] = evaluate_full_benchmark_suite(
                birth_model,
                tokenizer,
                device,
                fixed_exam=fixed_exam,
                ood_induce=ood_induce,
                long_horizon=long_horizon,
                adv_stress=adv_stress,
                batch_size=args.batch_size,
                max_think_tokens=max_th_tok,
                max_ans_tokens=max_an_tok,
                trace_tier=args.trace_tier,
            )
            bh = seed_rec["birth_eval"]["headline"]
            print(
                f"[exp4 seed={seed}] B0_s ({birth_info.get('param_count', 0)}p, {birth_info.get('birth_seconds', 0)}s) "
                f"L1={bh['L1_strict_exact']:.1f}% L2={bh['L2_strict_exact']:.1f}% L3={bh['L3_strict_exact']:.1f}% "
                f"OOD2={bh['ood_2op_strict']:.1f}% py16={bh['py_16op_strict']:.1f}%",
                flush=True,
            )
            save_json_clean(out_path, payload)

        # Run every arm from the EXACT same birth_model weights & exact same gradient step count!
        for arm in arms:
            arm_ckpt_path = ckpt_dir / f"{arm}_seed{seed}.pt"
            if args.resume and arm in seed_rec["arms"] and arm_ckpt_path.exists():
                print(f"[exp4 seed={seed}] SKIP cached {arm}", flush=True)
                continue

            set_all_seeds(seed * 101 + arms.index(arm))
            arm_model = copy.deepcopy(birth_model).to(device)
            rsi_cfg = make_preset_rsi_config(
                arm,
                seed=seed,
                n_sessions=args.n_sessions,
                steps_per_session=args.steps_per_session,
                batch_size=args.batch_size,
                n_challenges=args.n_challenges,
                k_rollouts=args.k_rollouts,
                rollout_batch_size=min(48, args.n_challenges),
                lr=args.lr,
                trace_tier=args.trace_tier,
                max_think_tokens=max_th_tok,
                max_ans_tokens=max_an_tok,
            )
            runner = RSISessionRunner(
                arm_model,
                tokenizer,
                boot_pool,
                val_exam,
                rsi_cfg,
                device,
                banned_prompts=banned_prompts,
                optimizer_factory=_opt_factory,
            )
            t0 = time.time()
            history = runner.run_all_sessions()
            elapsed = round(time.time() - t0, 2)

            # Verify ZERO leakage across all self-discovered traces
            leak_disc = audit_zero_leakage(runner.discovered_buffer, eval_suite_flat)
            assert leak_disc.clean, f"Self-play leakage detected in {arm} seed={seed}: {leak_disc}"

            final_eval = evaluate_full_benchmark_suite(
                arm_model,
                tokenizer,
                device,
                fixed_exam=fixed_exam,
                ood_induce=ood_induce,
                long_horizon=long_horizon,
                adv_stress=adv_stress,
                batch_size=args.batch_size,
                max_think_tokens=max_th_tok,
                max_ans_tokens=max_an_tok,
                trace_tier=args.trace_tier,
            )
            save_checkpoint(
                arm_ckpt_path,
                arm_model,
                model_cfg,
                metadata={
                    "experiment": "exp4_rsi_showdown",
                    "arm": arm,
                    "seed": seed,
                    "tokenizer_path": resolved_tok_rel,
                    "total_grad_steps": runner.total_grad_steps,
                    "total_rollouts": runner.total_rollouts,
                    "headline": final_eval["headline"],
                },
            )
            fh_h = final_eval["headline"]
            print(
                f"[exp4 seed={seed}] {arm:18s} ({elapsed:5.1f}s, steps={runner.total_grad_steps}, buf={len(runner.discovered_buffer):4d}) "
                f"L1={fh_h['L1_strict_exact']:5.1f}% L2={fh_h['L2_strict_exact']:5.1f}% L3={fh_h['L3_strict_exact']:5.1f}% "
                f"OOD2={fh_h['ood_2op_strict']:4.1f}% py16={fh_h['py_16op_strict']:4.1f}%",
                flush=True,
            )
            seed_rec["arms"][arm] = {
                "checkpoint_rel": f"{args.ckpt_dir}/{arm}_seed{seed}.pt",
                "total_grad_steps": runner.total_grad_steps,
                "total_rollouts": runner.total_rollouts,
                "discovered_buffer_size": len(runner.discovered_buffer),
                "leakage_clean": leak_disc.clean,
                "elapsed_seconds": elapsed,
                "history": history,
                "final_eval": final_eval,
            }
            save_json_clean(out_path, payload)
            del arm_model, runner
            gc.collect()
            if str(device) == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()

    # Aggregate across seeds + paired statistical tests vs C0_fixed_data
    agg_arms: dict[str, Any] = {}
    for arm in arms:
        runs = [
            payload["per_seed"][str(s)]["arms"][arm]["final_eval"]["headline"]
            for s in seeds
            if str(s) in payload["per_seed"] and arm in payload["per_seed"][str(s)]["arms"]
        ]
        if runs:
            agg_arms[arm] = aggregate_seed_metrics(runs)
    birth_runs = [
        payload["per_seed"][str(s)]["birth_eval"]["headline"]
        for s in seeds
        if str(s) in payload["per_seed"] and "birth_eval" in payload["per_seed"][str(s)]
    ]
    payload["aggregated"] = {
        "birth": aggregate_seed_metrics(birth_runs) if birth_runs else {},
        "arms": agg_arms,
    }

    # Paired falsification tests: every RSI arm vs compute-matched C0_fixed_data
    paired_vs_c0: dict[str, Any] = {}
    if "C0_fixed_data" in arms:
        key_metrics = (
            "L1_strict_exact",
            "L2_strict_exact",
            "L3_strict_exact",
            "L2_ans_exact",
            "ood_2op_strict",
            "ood_3op_strict",
            "py_16op_strict",
            "story_16op_strict",
        )
        for arm in arms:
            if arm == "C0_fixed_data":
                continue
            paired_vs_c0[arm] = {}
            for mk in key_metrics:
                rsi_vals = [
                    payload["per_seed"][str(s)]["arms"][arm]["final_eval"]["headline"][mk]
                    for s in seeds
                ]
                c0_vals = [
                    payload["per_seed"][str(s)]["arms"]["C0_fixed_data"]["final_eval"]["headline"][mk]
                    for s in seeds
                ]
                paired_vs_c0[arm][mk] = paired_rsi_vs_control_stats(rsi_vals, c0_vals)
    payload["paired_vs_C0"] = paired_vs_c0

    # Optional 3-seed anti-collapse / anti-forgetting ablation sweep on top-k non-C0 arms
    if args.run_ablations:
        abl_seeds = seeds[: min(3, len(seeds))]
        cand_arms = [a for a in arms if a != "C0_fixed_data" and a in agg_arms]
        ranked_arms = sorted(
            cand_arms,
            key=lambda a: (
                agg_arms[a]["L2_strict_exact"]["mean"]
                + agg_arms[a]["L3_strict_exact"]["mean"]
                + agg_arms[a]["ood_2op_strict"]["mean"]
            ),
            reverse=True,
        )
        top_arms = ranked_arms[: max(1, args.ablation_top_k)] if ranked_arms else ["A3_grpo_rloo"]
        ablation_grid = {
            "replay_0pct": {"replay_ratio": 0.0},
            "replay_25pct": {"replay_ratio": 0.25},
            "replay_50pct": {"replay_ratio": 0.50},
            "stab_none": {"stabilizer": "none"},
            "stab_kl": {"stabilizer": "kl"},
            "stab_ewc": {"stabilizer": "ewc"},
            "stab_val_rollback": {"stabilizer": "val_rollback"},
            "temp_fixed": {"temp_schedule": "fixed", "base_temp": 0.95},
            "temp_adaptive": {"temp_schedule": "adaptive"},
            "filter_outcome_only": {"verifier_mode": "outcome_only", "allow_length_hack": False},
            "filter_process_strict": {"verifier_mode": "process_strict", "allow_length_hack": False},
        }
        payload["ablations"]["base_arm"] = top_arms[0]
        payload["ablations"]["top_arms"] = top_arms
        payload["ablations"]["seeds"] = abl_seeds
        by_arm = payload["ablations"].setdefault("by_arm", {})
        for arm_idx, ab_arm in enumerate(top_arms):
            arm_ab_dict = by_arm.setdefault(ab_arm, {})
            base_cfg = make_preset_rsi_config(ab_arm, seed=abl_seeds[0])
            base_runs_3 = [
                payload["per_seed"][str(s)]["arms"][ab_arm]["final_eval"]["headline"]
                for s in abl_seeds
                if str(s) in payload["per_seed"] and ab_arm in payload["per_seed"][str(s)]["arms"]
            ]
            for ab_name, overrides in ablation_grid.items():
                if args.resume and ab_name in arm_ab_dict:
                    print(f"[exp4 ablations {ab_arm}] SKIP cached {ab_name}", flush=True)
                    continue
                # If overrides are exact no-ops relative to base_arm defaults, reuse exact 3-seed runs!
                is_noop = bool(base_runs_3) and all(
                    getattr(base_cfg, k, None) == v for k, v in overrides.items()
                )
                if is_noop:
                    agg_ab = aggregate_seed_metrics(base_runs_3)
                    agg_ab["reused_from_base_arm"] = True
                    arm_ab_dict[ab_name] = agg_ab
                    if arm_idx == 0:
                        payload["ablations"][ab_name] = agg_ab
                    print(f"[exp4 ablations {ab_arm}] {ab_name:22s} (matches base arm -> reused 3-seed exact)", flush=True)
                    save_json_clean(out_path, payload)
                    continue
                ab_runs = []
                t_ab = time.time()
                for s in abl_seeds:
                    b_path = ckpt_dir / f"birth_seed{s}.pt"
                    b_model, _, _ = load_model_from_checkpoint(b_path, map_location=device)
                    boot_s = generate_l1_bootstrap_pool(s, args.bootstrap_size, args.trace_tier, banned_prompts)
                    tok_s = resolve_tokenizer_for_checkpoint(
                        b_path, args.tokenizer_path, args.tokenizer_mode, tok_path, boot_s
                    )
                    r_cfg = make_preset_rsi_config(
                        ab_arm,
                        seed=s,
                        n_sessions=args.n_sessions,
                        steps_per_session=args.steps_per_session,
                        batch_size=args.batch_size,
                        n_challenges=args.n_challenges,
                        k_rollouts=args.k_rollouts,
                        rollout_batch_size=min(48, args.n_challenges),
                        lr=args.lr,
                        trace_tier=args.trace_tier,
                        max_think_tokens=max_th_tok,
                        max_ans_tokens=max_an_tok,
                        **overrides,
                    )
                    runner = RSISessionRunner(
                        b_model, tok_s, boot_s, val_exam, r_cfg, device, banned_prompts=banned_prompts, optimizer_factory=_opt_factory
                    )
                    runner.run_all_sessions()
                    ev = evaluate_full_benchmark_suite(
                        b_model, tok_s, device, fixed_exam=fixed_exam, ood_induce=ood_induce,
                        long_horizon=long_horizon, adv_stress=adv_stress,
                        batch_size=args.batch_size, max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, trace_tier=args.trace_tier,
                    )
                    ab_runs.append(ev["headline"])
                    del b_model, runner
                    gc.collect()
                    if str(device) == "mps" and torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                agg_ab = aggregate_seed_metrics(ab_runs)
                arm_ab_dict[ab_name] = agg_ab
                if arm_idx == 0:
                    payload["ablations"][ab_name] = agg_ab
                print(
                    f"[exp4 ablations {ab_arm}] {ab_name:22s} ({time.time() - t_ab:5.1f}s) "
                    f"L1={agg_ab['L1_strict_exact']['mean']:.1f}% L2={agg_ab['L2_strict_exact']['mean']:.1f}% "
                    f"L3={agg_ab['L3_strict_exact']['mean']:.1f}% OOD2={agg_ab['ood_2op_strict']['mean']:.1f}%",
                    flush=True,
                )
                save_json_clean(out_path, payload)

    save_json_clean(out_path, payload)
    print(f"[exp4_rsi_showdown] Completed cleanly -> {args.out}")


if __name__ == "__main__":
    main()
