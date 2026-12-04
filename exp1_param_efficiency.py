#!/usr/bin/env python3
"""Experiment 1: Parameter-Efficiency Ablation Ladder & Recursive Depth Scaling (Philosopher v2).

Measures Capability per 1M Parameters on strictly leakage-free procedural data:
  - Part 1A (3 seeds [42,123,2026] diagnostic, ~1.52M param-matched, PhilosopherTokenizer):
      V0_v1_repro (pointwise L1-19 + disconnected h_deep + v1.0 glue)
      -> V1_fix_enc_mixing (real causal mixing + h_deep connected)
      -> V2_tied_lean_proj (weight tying + compact projections, reinvested)
      -> V3_no_engram / V4_dense_swiglu / V5_no_specialist / V6_prenorm_res
      -> V7_clean_minimal
  - Part 1B (5 seeds [42,123,2026,777,999] headline):
      3 scales (~0.5M, ~1.5M, ~3.0M) x 3 depth topologies (unshared_4L, looped_2x4, looped_2x6),
      strictly param-matched at each scale, plus FP32/BF16/FP8_sim check on 1.5M winners.

Usage:
  python3 exp1_param_efficiency.py --smoke --device cpu
  python3 exp1_param_efficiency.py --part all --resume
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from philosopher_v2 import (
    PhilosopherV2Config,
    PhilosopherV2Model,
    PhilosopherV2Tokenizer,
    aggregate_seed_metrics,
    build_cosine_schedule,
    build_optimizer,
    clip_grad_norm_unique,
    collate_pretokenized_ar,
    collate_pretokenized_diffusion,
    evaluate_exam_items,
    evaluate_fixed_exam_v1,
    pretokenize_ar_pool,
    pretokenize_diffusion_pool,
    resolve_device,
    save_checkpoint,
    save_json_clean,
)
from philosopher_v2.eval_bridge import STDLIB_TRAIN_MODULES, sync_device
from philosopher_v2.ood_benchmarks import (
    audit_zero_leakage,
    build_long_horizon_v2,
    build_ood_induce_v2,
    collect_banned_exam_prompts,
    generate_id_training_item,
    load_fixed_exam_v1,
)

DIAG_SEEDS: list[int] = [42, 123, 2026]
HEADLINE_SEEDS: list[int] = [42, 123, 2026, 777, 999]
REPO_ROOT = Path(__file__).resolve().parent


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_cache(device: str) -> None:
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_training_pool(
    n_items: int,
    seed: int,
    banned_prompts: set[str],
    level_weights: tuple[float, float, float] = (0.45, 0.35, 0.20),
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    w1, w2, _w3 = level_weights
    for _ in range(n_items):
        u = rng.random()
        lv = 1 if u < w1 else (2 if u < (w1 + w2) else 3)
        records.append(
            generate_id_training_item(rng, level=lv, trace_tier="tier1", banned_prompts=banned_prompts)
        )
    return records


def build_part1a_config(variant: str, tok: PhilosopherV2Tokenizer) -> PhilosopherV2Config:
    """Strictly ~1.52M param-matched configs on PhilosopherTokenizer (846x14) for Part 1A."""
    common = dict(
        arch_type="block_diffusion",
        vocab_size=tok.vocab_size,
        mod_vocab_size=tok.mod_vocab_size,
        snap_boundary_token_ids=tok.boundary_token_ids,
        max_seq_len=1024,
        think_len=28,
        ans_len=12,
        diffusion_passes=4,
        n_heads=8,
        d_swap=4,
        clk_wreath_heads=8,
        swap_wreath_heads=8,
        attn_layers=(3,),
        wreath_clk_layers=(1,),
        wreath_swap_layers=(2,),
        attn_window=24,
        snap_mode="none",
        std_alpha_max=None,
        enable_confidence_head=False,
    )
    if variant == "V0_v1_repro":
        return PhilosopherV2Config(
            **{
                **common,
                "d_model": 104,
                "n_heads": 4,
                "clk_wreath_heads": 4,
                "swap_wreath_heads": 4,
                "n_layers": 19,
                "n_unique_blocks": 3,
                "loop_repeats": 1,
                "enc_mixing_mode": "pointwise_v1",
                "connect_h_deep": False,
                "tie_embeddings": False,
                "lean_projections": False,
                "use_engram": True,
                "ffn_type": "latent_moe",
                "moe_d_lat": 48,
                "use_specialist_bank": True,
                "specialist_detach_router": True,
                "residual_type": "attnres_mhc",
                "wreath_swap_mode": "signed_householder",
                "wreath_clk_mode": "crt_dials",
                "clock_moduli": (12,),
            }
        )
    if variant == "V1_fix_enc_mixing":
        return PhilosopherV2Config(
            **{
                **common,
                "d_model": 112,
                "n_heads": 4,
                "clk_wreath_heads": 4,
                "swap_wreath_heads": 4,
                "n_layers": 4,
                "n_unique_blocks": 4,
                "enc_mixing_mode": "deltanet_hybrid",
                "connect_h_deep": True,
                "tie_embeddings": False,
                "lean_projections": False,
                "use_engram": True,
                "ffn_type": "latent_moe",
                "use_specialist_bank": True,
                "specialist_detach_router": False,
                "residual_type": "attnres_mhc",
            }
        )
    if variant == "V2_tied_lean_proj":
        return PhilosopherV2Config(
            **{
                **common,
                "d_model": 128,
                "n_layers": 4,
                "n_unique_blocks": 4,
                "enc_mixing_mode": "deltanet_hybrid",
                "connect_h_deep": True,
                "tie_embeddings": True,
                "lean_projections": True,
                "use_engram": True,
                "ffn_type": "latent_moe",
                "moe_d_lat": 48,
                "use_specialist_bank": True,
                "residual_type": "attnres_mhc",
            }
        )
    if variant == "V3_no_engram":
        return PhilosopherV2Config(
            **{
                **common,
                "d_model": 128,
                "n_layers": 4,
                "n_unique_blocks": 4,
                "tie_embeddings": True,
                "lean_projections": True,
                "use_engram": False,
                "ffn_type": "latent_moe",
                "moe_d_lat": 60,
                "use_specialist_bank": True,
                "residual_type": "attnres_mhc",
            }
        )
    if variant == "V4_dense_swiglu":
        return PhilosopherV2Config(
            **{
                **common,
                "d_model": 128,
                "n_layers": 4,
                "n_unique_blocks": 4,
                "mlp_mult": 2.35,
                "tie_embeddings": True,
                "lean_projections": True,
                "use_engram": True,
                "ffn_type": "swiglu",
                "use_specialist_bank": True,
                "residual_type": "attnres_mhc",
            }
        )
    if variant == "V5_no_specialist":
        return PhilosopherV2Config(
            **{
                **common,
                "d_model": 128,
                "n_layers": 4,
                "n_unique_blocks": 4,
                "tie_embeddings": True,
                "lean_projections": True,
                "use_engram": True,
                "ffn_type": "latent_moe",
                "moe_d_lat": 64,
                "use_specialist_bank": False,
                "residual_type": "attnres_mhc",
            }
        )
    if variant == "V6_prenorm_res":
        return PhilosopherV2Config(
            **{
                **common,
                "d_model": 128,
                "n_layers": 4,
                "n_unique_blocks": 4,
                "tie_embeddings": True,
                "lean_projections": True,
                "use_engram": True,
                "ffn_type": "latent_moe",
                "moe_d_lat": 48,
                "use_specialist_bank": True,
                "residual_type": "prenorm",
            }
        )
    if variant == "V7_clean_minimal":
        return PhilosopherV2Config(
            **{
                **common,
                "d_model": 128,
                "n_layers": 4,
                "n_unique_blocks": 4,
                "mlp_mult": 2.95,
                "tie_embeddings": True,
                "lean_projections": True,
                "use_engram": False,
                "ffn_type": "swiglu",
                "use_specialist_bank": False,
                "residual_type": "prenorm",
            }
        )
    raise ValueError(f"Unknown Part 1A variant: {variant!r}")


def build_part1b_config(
    scale: str, topo: str, tok: PhilosopherV2Tokenizer
) -> PhilosopherV2Config:
    """Strictly param-matched (±0.6%) pure DeltaNet+Attention AR configs across scales & depth topologies."""
    # Pure DeltaNet + Local Attention removes any Wreath-gear confound between unshared_4L and looped_2x*
    # (Wreath v1.2 gears are isolated cleanly in Exp3).
    dims: dict[tuple[str, str], tuple[int, int, float]] = {
        ("0.5M", "unshared_4L"): (96, 4, 2.25),
        ("0.5M", "looped_2x4"): (128, 4, 2.40),
        ("0.5M", "looped_2x6"): (128, 4, 2.40),
        ("1.5M", "unshared_4L"): (160, 8, 3.05),
        ("1.5M", "looped_2x4"): (224, 8, 2.85),
        ("1.5M", "looped_2x6"): (224, 8, 2.85),
        ("3.0M", "unshared_4L"): (240, 8, 2.65),
        ("3.0M", "looped_2x4"): (320, 8, 3.00),
        ("3.0M", "looped_2x6"): (320, 8, 3.00),
    }
    d_model, n_heads, mlp_mult = dims[(scale, topo)]
    if topo == "unshared_4L":
        n_u, reps, attn_l = 4, 1, (3,)
    elif topo == "looped_2x4":
        n_u, reps, attn_l = 2, 4, (1,)
    elif topo == "looped_2x6":
        n_u, reps, attn_l = 2, 6, (1,)
    else:
        raise ValueError(f"Unknown topology: {topo!r}")

    return PhilosopherV2Config(
        arch_type="ar",
        vocab_size=tok.vocab_size,
        mod_vocab_size=tok.mod_vocab_size,
        snap_boundary_token_ids=tok.boundary_token_ids,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_u * reps,
        n_unique_blocks=n_u,
        loop_repeats=reps,
        mlp_mult=mlp_mult,
        d_swap=4,
        attn_layers=attn_l,
        wreath_clk_layers=(),
        wreath_swap_layers=(),
        use_wreath=False,
        wreath_clk_mode="none",
        wreath_swap_mode="none",
        std_alpha_max=None,
        attn_window=24,
        tie_embeddings=True,
        enable_confidence_head=False,
    )


def train_to_token_budget(
    model: PhilosopherV2Model,
    pretok_pool: list[dict[str, Any]],
    *,
    token_budget: int,
    batch_size: int,
    lr: float,
    device: str,
    seed: int,
    optimizer_name: str = "adamw",
) -> dict[str, Any]:
    """Trains `model` until `token_budget` tokens are consumed using a pre-tokenized pool."""
    set_all_seeds(seed)
    model.to(device)
    model.train()

    avg_toks = sum(it["n_tokens"] for it in pretok_pool[:256]) / max(1, min(256, len(pretok_pool)))
    est_steps = max(4, int(math.ceil(token_budget / max(1.0, batch_size * avg_toks))))
    opt = build_optimizer(model, name=optimizer_name, lr=lr, weight_decay=0.01)
    sched = build_cosine_schedule(opt, total_steps=est_steps)

    py_rng = random.Random(seed + 17)
    consumed_tokens = 0
    consumed_bytes = 0
    examples_seen = 0
    step = 0
    last_loss = 0.0

    sync_device(device)
    t0 = time.perf_counter()

    while consumed_tokens < token_budget:
        batch_items = [pretok_pool[py_rng.randrange(len(pretok_pool))] for _ in range(batch_size)]
        step += 1
        opt.zero_grad()

        if model.config.arch_type == "ar":
            b = collate_pretokenized_ar(batch_items, device)
            out = model(
                b["input_ids"],
                mod_ids=b["mod_ids"],
                attention_mask=b["attention_mask"],
                return_hidden=False,
            )
            ce_b = F.cross_entropy(
                out.logits.reshape(-1, model.config.vocab_size),
                b["target_ids"].reshape(-1),
                reduction="none",
            )
            lw = b["loss_weights"].reshape(-1)
            loss = (ce_b * lw).sum() / lw.sum().clamp(min=1.0)
            if out.mod_logits is not None and b["target_mod_ids"] is not None:
                ce_m = F.cross_entropy(
                    out.mod_logits.reshape(-1, model.config.mod_vocab_size),
                    b["target_mod_ids"].reshape(-1),
                    reduction="none",
                )
                loss = loss + 0.5 * ((ce_m * lw).sum() / lw.sum().clamp(min=1.0))
            loss = loss + 0.02 * out.reg_loss
        else:
            b = collate_pretokenized_diffusion(batch_items, device)
            out = model(
                b["prompt_ids"],
                mod_ids=b["prompt_mod_ids"],
                attention_mask=b["attention_mask"],
                return_hidden=False,
            )
            lw = b["loss_weights"].reshape(-1)
            denom = lw.sum().clamp(min=1.0)
            pass_weights = [0.15, 0.25, 0.40, 1.00]
            assert out.pass_logits is not None
            loss = out.logits.new_zeros(())
            for pw, pl in zip(pass_weights, out.pass_logits):
                ce_b = F.cross_entropy(
                    pl.reshape(-1, model.config.vocab_size),
                    b["target_ids"].reshape(-1),
                    reduction="none",
                )
                loss = loss + pw * ((ce_b * lw).sum() / denom)
            if out.mod_logits is not None and b["target_mod_ids"] is not None:
                ce_m = F.cross_entropy(
                    out.mod_logits.reshape(-1, model.config.mod_vocab_size),
                    b["target_mod_ids"].reshape(-1),
                    reduction="none",
                )
                loss = loss + 0.5 * ((ce_m * lw).sum() / denom)
            loss = loss + 0.02 * out.reg_loss

        loss.backward()
        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
        if step <= est_steps:
            sched.step()

        consumed_tokens += int(b["total_tokens"])
        consumed_bytes += int(b["total_bytes"])
        examples_seen += len(batch_items)
        last_loss = float(loss.detach().item())

    sync_device(device)
    train_sec = time.perf_counter() - t0
    return {
        "steps": step,
        "consumed_tokens": consumed_tokens,
        "consumed_bytes": consumed_bytes,
        "examples_seen": examples_seen,
        "final_loss": round(last_loss, 4),
        "train_sec": round(train_sec, 2),
        "tok_per_sec": round(consumed_tokens / max(1e-6, train_sec), 1),
    }


def run_exp1(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    out_path = REPO_ROOT / "results" / "exp1_param_efficiency.json"
    ckpt_root = REPO_ROOT / "checkpoints_v2" / "exp1"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    existing: dict[str, Any] = {}
    if args.resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as fh:
            existing = json.load(fh)

    tok_v1 = PhilosopherV2Tokenizer.from_v1_checkpoint(REPO_ROOT / "checkpoints" / "tokenizer.json")
    banned = collect_banned_exam_prompts(str(REPO_ROOT))
    fixed_exam = load_fixed_exam_v1(str(REPO_ROOT))
    ood_2op = build_ood_induce_v2(n_2op=30 if args.smoke else 90, n_3op=10, n_4op=10)["ood_2op"]
    lh_16 = build_long_horizon_v2(n_per_horizon=16 if args.smoke else 40, horizons=(16,))["py_16op"]

    # Prepare clean leakage-free training pool and verify zero leakage
    pool_size = 200 if args.smoke else 6000
    train_pool = build_training_pool(pool_size, seed=31415, banned_prompts=banned)
    leak_rep = audit_zero_leakage(
        train_pool,
        {"fixed_L1": fixed_exam["1"], "fixed_L2": fixed_exam["2"], "fixed_L3": fixed_exam["3"], "ood_2op": ood_2op},
    )
    if not leak_rep.clean:
        raise RuntimeError(f"Leakage detected in exp1 pool: {leak_rep.details}")

    # Build/load superbpe_op_atomic tokenizer (V=1024, procedural + stdlib) for Part 1B
    tok_1b_path = ckpt_root / "tokenizer_superbpe_op_atomic.json"
    if tok_1b_path.exists() and not args.smoke:
        tok_1b = PhilosopherV2Tokenizer.load(tok_1b_path)
    else:
        import inspect
        import importlib

        tok_corpus = [
            f"{r['prompt']} <think> {r['think']} </think> <ans> {r['ans']} </ans>"
            for r in train_pool[: (150 if args.smoke else 1500)]
        ]
        for mname in STDLIB_TRAIN_MODULES[: (2 if args.smoke else 6)]:
            try:
                tok_corpus.append(inspect.getsource(importlib.import_module(mname))[: (2000 if args.smoke else 12000)])
            except Exception:
                pass
        tok_1b = PhilosopherV2Tokenizer.from_corpus(
            tok_corpus, mode="superbpe_op_atomic", vocab_size=512 if args.smoke else 1024
        )
        if not args.smoke:
            tok_1b.save(tok_1b_path)

    token_budget = 4000 if args.smoke else int(args.token_budget)
    tok_budget_1a = 4000 if args.smoke else int(args.part1a_tokens or token_budget)
    tok_budget_1b = 4000 if args.smoke else int(args.part1b_tokens or token_budget)
    batch_size = 8 if args.smoke else int(args.batch_size)
    bs_1a = 8 if args.smoke else int(args.part1a_batch_size or batch_size)
    bs_1b = 8 if args.smoke else int(args.part1b_batch_size or batch_size)
    lr_1a = float(args.lr_1a)
    lr_1b = float(args.lr_1b)
    diag_seeds = [42] if args.smoke else ([int(s) for s in args.seeds.split(",")] if args.seeds else DIAG_SEEDS)
    head_seeds = [42] if args.smoke else ([int(s) for s in args.seeds.split(",")] if args.seeds else HEADLINE_SEEDS)

    part1a_variants = [
        "V0_v1_repro",
        "V1_fix_enc_mixing",
        "V2_tied_lean_proj",
        "V3_no_engram",
        "V4_dense_swiglu",
        "V5_no_specialist",
        "V6_prenorm_res",
        "V7_clean_minimal",
    ]
    if args.smoke:
        part1a_variants = ["V0_v1_repro", "V1_fix_enc_mixing", "V7_clean_minimal"]

    part1b_grid = [
        (sc, tp)
        for sc in (("0.5M", "1.5M") if args.smoke else ("0.5M", "1.5M", "3.0M"))
        for tp in (("unshared_4L", "looped_2x4") if args.smoke else ("unshared_4L", "looped_2x4", "looped_2x6"))
    ]

    payload: dict[str, Any] = {
        "experiment": "exp1_param_efficiency",
        "device": device,
        "token_budget": token_budget,
        "part1a_token_budget": tok_budget_1a,
        "part1b_token_budget": tok_budget_1b,
        "part1a_batch_size": bs_1a,
        "part1b_batch_size": bs_1b,
        "lr_1a": lr_1a,
        "lr_1b": lr_1b,
        "optimizer": args.optimizer,
        "zero_leakage_verified": True,
        "smoke": bool(args.smoke),
        "part1a": existing.get("part1a", {}),
        "part1b": existing.get("part1b", {}),
        "precision_check": existing.get("precision_check", {}),
    }

    t_start = time.perf_counter()

    eval_cap = 6 if args.smoke else None
    eval_bs = 90 if not args.smoke else 6
    max_th_ev = 12 if args.smoke else 24
    max_an_ev = 8 if args.smoke else 14

    # Pre-tokenize pools ONCE (zero Python tokenizer overhead inside MPS inner loop!)
    pretok_1a_diff = pretokenize_diffusion_pool(train_pool, tok_v1, think_len=28, ans_len=12)
    pretok_1b_ar = pretokenize_ar_pool(train_pool, tok_1b)

    # ---- Part 1A: v1.0 Defect & Component Ablation Ladder ----
    if args.part in ("1a", "all"):
        for vname in part1a_variants:
            v_entry = payload["part1a"].setdefault(vname, {"per_seed": {}})
            for seed in diag_seeds:
                skey = str(seed)
                if args.resume and skey in v_entry["per_seed"]:
                    print(f"[exp1/1a] SKIP cached {vname} seed={seed}")
                    continue
                cfg = build_part1a_config(vname, tok_v1)
                set_all_seeds(seed)
                model = PhilosopherV2Model(cfg)
                tr = train_to_token_budget(
                    model, pretok_1a_diff,
                    token_budget=tok_budget_1a, batch_size=bs_1a, lr=lr_1a,
                    device=device, seed=seed, optimizer_name=args.optimizer,
                )
                ex_eval = evaluate_fixed_exam_v1(
                    model, tok_v1, str(REPO_ROOT),
                    max_items_per_level=eval_cap, batch_size=eval_bs,
                    max_think_tokens=max_th_ev, max_ans_tokens=max_an_ev,
                )
                ood_eval = evaluate_exam_items(
                    model, tok_v1, ood_2op[: (6 if args.smoke else None)],
                    batch_size=eval_bs, max_think_tokens=max_th_ev, max_ans_tokens=max_an_ev,
                )
                pcount = model.count_parameters()
                ckpt_rel = f"checkpoints_v2/exp1/1a_{vname}_s{seed}.pt"
                if not args.smoke:
                    save_checkpoint(
                        REPO_ROOT / ckpt_rel, model, cfg,
                        {"variant": vname, "seed": seed, "avg_L1_L3_exact": ex_eval["avg_L1_L3_exact"]},
                    )
                run_rec = {
                    "seed": seed,
                    "param_count": pcount,
                    "L1_exact": ex_eval["L1_exact"],
                    "L2_exact": ex_eval["L2_exact"],
                    "L3_exact": ex_eval["L3_exact"],
                    "L1_slot_pct": ex_eval["L1"]["slot_pct"],
                    "L1_proc_exact": ex_eval["L1_proc_exact"],
                    "L2_proc_exact": ex_eval["L2_proc_exact"],
                    "avg_L1_L3_exact": ex_eval["avg_L1_L3_exact"],
                    "ood_2op_exact": ood_eval["exact_pct"],
                    "cap_per_1m_params": round(ex_eval["avg_L1_L3_exact"] / max(0.01, pcount / 1e6), 2),
                    "train": tr,
                    "checkpoint": ckpt_rel if not args.smoke else None,
                }
                v_entry["per_seed"][skey] = run_rec
                v_entry["aggregate"] = aggregate_seed_metrics(list(v_entry["per_seed"].values()))
                if not args.smoke:
                    save_json_clean(out_path, payload)
                print(
                    f"[exp1/1a] {vname:18s} s={seed} params={pcount:7,d} | "
                    f"L1={ex_eval['L1_exact']:5.1f}% (slot={ex_eval['L1']['slot_pct']:4.1f}%) "
                    f"L2={ex_eval['L2_exact']:5.1f}% L3={ex_eval['L3_exact']:5.1f}% "
                    f"({tr['train_sec']:.1f}s)",
                    flush=True,
                )
                del model
                clear_cache(device)
            v_entry["aggregate"] = aggregate_seed_metrics(list(v_entry["per_seed"].values()))
            if not args.smoke:
                save_json_clean(out_path, payload)

    # ---- Part 1B: Scale Sweep & Recursive Looped Depth vs Unshared ----
    if args.part in ("1b", "all"):
        for sc, tp in part1b_grid:
            vname = f"{sc}_{tp}"
            v_entry = payload["part1b"].setdefault(vname, {"per_seed": {}})
            for seed in head_seeds:
                skey = str(seed)
                if args.resume and skey in v_entry["per_seed"]:
                    print(f"[exp1/1b] SKIP cached {vname} seed={seed}")
                    continue
                cfg = build_part1b_config(sc, tp, tok_1b)
                set_all_seeds(seed)
                model = PhilosopherV2Model(cfg)
                tr = train_to_token_budget(
                    model, pretok_1b_ar,
                    token_budget=tok_budget_1b, batch_size=bs_1b, lr=lr_1b,
                    device=device, seed=seed, optimizer_name=args.optimizer,
                )
                ex_eval = evaluate_fixed_exam_v1(
                    model, tok_1b, str(REPO_ROOT),
                    max_items_per_level=eval_cap, batch_size=eval_bs,
                    max_think_tokens=max_th_ev, max_ans_tokens=max_an_ev,
                )
                ood_eval = evaluate_exam_items(
                    model, tok_1b, ood_2op[: (6 if args.smoke else None)],
                    batch_size=eval_bs, max_think_tokens=max_th_ev, max_ans_tokens=max_an_ev,
                )
                lh_eval = evaluate_exam_items(
                    model, tok_1b, lh_16[: (6 if args.smoke else None)],
                    batch_size=eval_bs, max_think_tokens=max_th_ev, max_ans_tokens=max_an_ev,
                )
                pcount = model.count_parameters()
                ckpt_rel = f"checkpoints_v2/exp1/1b_{vname}_s{seed}.pt"
                if not args.smoke:
                    save_checkpoint(
                        REPO_ROOT / ckpt_rel, model, cfg,
                        {"variant": vname, "seed": seed, "avg_L1_L3_exact": ex_eval["avg_L1_L3_exact"]},
                    )
                run_rec = {
                    "seed": seed,
                    "scale": sc,
                    "topology": tp,
                    "param_count": pcount,
                    "L1_exact": ex_eval["L1_exact"],
                    "L2_exact": ex_eval["L2_exact"],
                    "L3_exact": ex_eval["L3_exact"],
                    "L1_slot_pct": ex_eval["L1"]["slot_pct"],
                    "L1_proc_exact": ex_eval["L1_proc_exact"],
                    "avg_L1_L3_exact": ex_eval["avg_L1_L3_exact"],
                    "ood_2op_exact": ood_eval["exact_pct"],
                    "py_16op_exact": lh_eval["exact_pct"],
                    "cap_per_1m_params": round(ex_eval["avg_L1_L3_exact"] / max(0.01, pcount / 1e6), 2),
                    "train": tr,
                    "checkpoint": ckpt_rel if not args.smoke else None,
                }
                v_entry["per_seed"][skey] = run_rec
                v_entry["aggregate"] = aggregate_seed_metrics(list(v_entry["per_seed"].values()))
                if not args.smoke:
                    save_json_clean(out_path, payload)
                print(
                    f"[exp1/1b] {vname:18s} s={seed} params={pcount:7,d} | "
                    f"L1={ex_eval['L1_exact']:5.1f}% L2={ex_eval['L2_exact']:5.1f}% L3={ex_eval['L3_exact']:5.1f}% "
                    f"16op={lh_eval['exact_pct']:5.1f}% ({tr['train_sec']:.1f}s)",
                    flush=True,
                )

                # Precision check (FP32/BF16/FP8_sim) on seed=42 at 1.5M
                if sc == "1.5M" and seed == head_seeds[0]:
                    p_res = {}
                    for pm in ("fp32", "bf16", "fp8_sim"):
                        pe = evaluate_exam_items(
                            model, tok_1b, fixed_exam["1"][: (6 if args.smoke else 90)],
                            precision_override=pm,
                            snap_mode_override="snapped",
                            snap_chunk=4 if pm == "fp8_sim" else 8,
                            batch_size=eval_bs, max_think_tokens=max_th_ev, max_ans_tokens=max_an_ev,
                        )
                        p_res[pm] = pe["exact_pct"]
                    payload["precision_check"][vname] = p_res

                del model
                clear_cache(device)
            v_entry["aggregate"] = aggregate_seed_metrics(list(v_entry["per_seed"].values()))
            if not args.smoke:
                save_json_clean(out_path, payload)

    payload["total_runtime_sec"] = round(time.perf_counter() - t_start, 2)
    if not args.smoke:
        save_json_clean(out_path, payload)
        print(f"[exp1] Saved results -> {out_path.name} ({payload['total_runtime_sec']}s)")
    else:
        print(f"[exp1] SMOKE PASSED in {payload['total_runtime_sec']}s (results not written to main JSON)")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Philosopher v2 Exp1: Parameter-Efficiency Ablation Ladder")
    parser.add_argument("--part", choices=("1a", "1b", "all"), default="all")
    parser.add_argument("--token-budget", type=int, default=500_000)
    parser.add_argument("--part1a-tokens", type=int, default=0)
    parser.add_argument("--part1b-tokens", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--part1a-batch-size", type=int, default=0)
    parser.add_argument("--part1b-batch-size", type=int, default=0)
    parser.add_argument("--lr-1a", type=float, default=2.5e-3)
    parser.add_argument("--lr-1b", type=float, default=2.5e-3)
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--seeds", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_exp1(args)


if __name__ == "__main__":
    main()
