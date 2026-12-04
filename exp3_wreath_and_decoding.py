#!/usr/bin/env python3
"""Experiment 3: Wreath v1.2 Port & Decoding Paradigm Showdown (AR vs 4-Pass Diffusion vs Semi-AR).

Strictly parameter-matched (~1.5M +/- 3%) and token-matched (1.5M tokens) across 5 seeds
[42, 123, 2026, 777, 999]:
  - M1_ar_deltanet           : 3:1 Hybrid DeltaNet + Sliding Attn (non-Wreath AR control)
  - M2_ar_wreath_v12         : 3:1 Hybrid Wreath v1.2 (SO(2)^4 Clock Gear + Unsigned Swap-Box)
  - M3_ar_wreath_v12_2pass   : M2 + 2-pass shared multi-hop conditional Swap-Box refinement
  - M3b_ar_wreath_v12_2stage : 2-stage alternating 5-layer multi-hop stack (param-matched)
  - M4_diff_4pass_wreath_v12 : Fixed-Encoder + 4-Pass Parallel Block Diffusion + Wreath v1.2
  - M5_semi_ar_wreath_v12    : Block-Causal Semi-AR Diffusion (<think> commits -> <ans>) + Wreath v1.2
  - M6_ar_wreath_v12_crt     : M2 with Prime-Power CRT (Z_4 x Z_3) Clock Dials vs SO(2)^4 Torus

Reports for EVERY variant & seed:
  1. Frozen `fixed_exam_v1` (L1/L2/L3 exact, proc_exact, slot, per-domain induce/py/story)
  2. Unseen `ood_induce_v2` (ood_2op, ood_3op)
  3. Zero-shot `long_horizon_v2` (16-op, 32-op, 64-op with fillers & multi-hop conditionals)
  4. Same-checkpoint causal ablations: tracker enabled/disabled, snapped/unsnapped,
     `<think>` intact vs zero/mask/shuffle, and BF16 / FP8_sim (C=4) quantization check!
  5. Warmed-up Apple Silicon MPS latency (B=1 & B=32 ms/prompt) + optional unseen Python stdlib PPL!

Usage:
  python3 exp3_wreath_and_decoding.py --smoke --device cpu
  python3 exp3_wreath_and_decoding.py --resume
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
    eval_stdlib_byte_ppl,
    evaluate_exam_items,
    evaluate_fixed_exam_v1,
    load_python_stdlib_texts,
    pretokenize_ar_pool,
    pretokenize_diffusion_pool,
    profile_latency,
    resolve_device,
    run_same_checkpoint_ablations,
    save_checkpoint,
    save_json_clean,
)
from philosopher_v2.curated_data import (
    audit_curated_zero_leakage,
    load_curated_splits,
    resolve_curated_dir,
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


def build_exp3_config(
    variant: str, tok: PhilosopherV2Tokenizer, smoke: bool = False
) -> PhilosopherV2Config:
    """Strictly ~1.5M param-matched configs across all 7 Exp3 variants."""
    base_kw: dict[str, Any] = dict(
        vocab_size=tok.vocab_size,
        mod_vocab_size=tok.mod_vocab_size,
        snap_boundary_token_ids=tok.boundary_token_ids,
        max_seq_len=1024,
        enable_probes=True,
        enable_confidence_head=True,
        conf_detach_backbone=True,
        tie_embeddings=True,
        attn_window=24,
    )
    if smoke:
        base_kw.update(d_model=64, n_heads=4, clk_wreath_heads=4, swap_wreath_heads=4)

    if variant == "M1_ar_deltanet":
        return PhilosopherV2Config.preset_ar_1_5m(
            **{**base_kw, "use_wreath": False, "wreath_clk_mode": "none", "wreath_swap_mode": "none", "std_alpha_max": None}
        )
    if variant == "M2_ar_wreath_v12":
        return PhilosopherV2Config.preset_ar_1_5m(
            **{**base_kw, "use_wreath": True, "wreath_clk_mode": "householder_torus", "wreath_swap_mode": "unsigned_householder"}
        )
    if variant == "M2b_ar_wreath_looped_3x2":
        # Exp1-winning recursive looped depth + Wreath v1.2 dual gears: (ClockTorus, SwapUnsigned, Attn) x 2 = 6L (~1.498M)
        return PhilosopherV2Config(
            **{
                **base_kw,
                "arch_type": "ar",
                "d_model": 64 if smoke else 192,
                "n_heads": 4 if smoke else 8,
                "n_layers": 6,
                "n_unique_blocks": 3,
                "loop_repeats": 2,
                "mlp_mult": 2.0 if smoke else 2.45,
                "d_swap": 4,
                "clk_wreath_heads": 4 if smoke else 8,
                "swap_wreath_heads": 4 if smoke else 8,
                "wreath_clk_layers": (0,),
                "wreath_swap_layers": (1,),
                "attn_layers": (2,),
                "use_wreath": True,
                "wreath_clk_mode": "householder_torus",
                "wreath_swap_mode": "unsigned_householder",
            }
        )
    if variant == "M3_ar_wreath_v12_2pass":
        return PhilosopherV2Config.preset_ar_1_5m(
            **{
                **base_kw,
                "use_wreath": True,
                "wreath_clk_mode": "householder_torus",
                "wreath_swap_mode": "unsigned_householder",
                "wreath_refine_passes": 2,
                "mlp_mult": 2.68 if not smoke else 2.0,
            }
        )
    if variant == "M3b_ar_wreath_v12_2stage":
        # 5-layer alternating multi-hop: L0 DeltaNet, L1 ClockTorus, L2 SwapUnsigned, L3 SwapUnsigned, L4 SlidingAttn
        return PhilosopherV2Config(
            **{
                **base_kw,
                "arch_type": "ar",
                "d_model": 64 if smoke else 144,
                "n_heads": 4 if smoke else 8,
                "n_layers": 5,
                "n_unique_blocks": 5,
                "loop_repeats": 1,
                "mlp_mult": 2.82 if not smoke else 2.0,
                "d_swap": 4,
                "clk_wreath_heads": 4 if smoke else 8,
                "swap_wreath_heads": 4 if smoke else 8,
                "wreath_clk_layers": (1,),
                "wreath_swap_layers": (2, 3),
                "attn_layers": (4,),
                "use_wreath": True,
                "wreath_clk_mode": "householder_torus",
                "wreath_swap_mode": "unsigned_householder",
            }
        )
    if variant == "M4_diff_4pass_wreath_v12":
        return PhilosopherV2Config.preset_block_diffusion_1_5m(
            **{**base_kw, "mlp_mult": 2.85 if not smoke else 2.0, "use_wreath": True, "wreath_clk_mode": "householder_torus", "wreath_swap_mode": "unsigned_householder"}
        )
    if variant == "M5_semi_ar_wreath_v12":
        return PhilosopherV2Config.preset_semi_ar_1_5m(
            **{**base_kw, "mlp_mult": 2.85 if not smoke else 2.0, "use_wreath": True, "wreath_clk_mode": "householder_torus", "wreath_swap_mode": "unsigned_householder"}
        )
    if variant == "M6_ar_wreath_v12_crt":
        return PhilosopherV2Config.preset_ar_1_5m(
            **{**base_kw, "mlp_mult": 3.05 if not smoke else 2.0, "use_wreath": True, "wreath_clk_mode": "crt_dials", "wreath_swap_mode": "unsigned_householder"}
        )
    raise ValueError(f"Unknown exp3 variant: {variant!r}")


def adaptive_wreath_overrides(progress: float, recent_loss: float) -> dict[str, Any]:
    """Post-convergence Wreath v1.2 locking controller (prevents exp10 premature-freeze trap)."""
    # Keep algebraic valleys gentle until core task loss drops, then ramp cleanly!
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


def train_exp3_model(
    model: PhilosopherV2Model,
    pretok_by_lv: dict[int, list[dict[str, Any]]],
    *,
    token_budget: int,
    batch_size: int,
    optimizer_name: str,
    lr: float,
    device: str,
    seed: int,
    stdlib_windows: list[list[int]] | None = None,
    curated_pretok: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    set_all_seeds(seed)
    model.to(device)
    model.train()

    sample_pool = pretok_by_lv[2][:128]
    avg_toks = sum(it["n_tokens"] for it in sample_pool) / max(1, len(sample_pool))
    est_steps = max(8, int(math.ceil(token_budget / max(1.0, batch_size * avg_toks))))
    opt = build_optimizer(model, name=optimizer_name, lr=lr, weight_decay=0.01)
    sched = build_cosine_schedule(opt, total_steps=est_steps, warmup_frac=0.06, hold_frac=0.45)

    py_rng = random.Random(seed + 77)
    consumed_tokens = 0
    step = 0
    ema_loss = 2.5

    sync_device(device)
    t0 = time.perf_counter()

    while consumed_tokens < token_budget:
        progress = min(1.0, consumed_tokens / max(1, token_budget))
        if progress < 0.25:
            lv_probs = (0.75, 0.25, 0.0)
        elif progress < 0.55:
            lv_probs = (0.40, 0.45, 0.15)
        else:
            lv_probs = (0.25, 0.40, 0.35)

        lvs = py_rng.choices([1, 2, 3], weights=lv_probs, k=batch_size)
        batch_items = [pretok_by_lv[lv][py_rng.randrange(len(pretok_by_lv[lv]))] for lv in lvs]

        step += 1
        opt.zero_grad()
        ov = adaptive_wreath_overrides(progress, ema_loss) if model.config.use_wreath else None
        reg_scale = 0.05 if progress >= 0.35 else 0.01

        if model.config.arch_type == "ar":
            b = collate_pretokenized_ar(batch_items, device)
            out = model(
                b["input_ids"],
                mod_ids=b["mod_ids"],
                attention_mask=b["attention_mask"],
                train_overrides=ov,
                return_probes=model.config.enable_probes,
                return_hidden=False,
            )
            lw = b["loss_weights"].reshape(-1)
            denom = lw.sum().clamp(min=1.0)
            ce_b = F.cross_entropy(
                out.logits.reshape(-1, model.config.vocab_size),
                b["target_ids"].reshape(-1),
                reduction="none",
            )
            task_loss = (ce_b * lw).sum() / denom
            loss = task_loss + reg_scale * out.reg_loss
            if model.config.enable_probes and out.probes is not None:
                loss = loss + 0.30 * model.state_probe_loss(
                    out.probes, b["trace_positions"], b["trace_states"]
                )
            if stdlib_windows and (step % 12 == 0):
                sw = [stdlib_windows[py_rng.randrange(len(stdlib_windows))] for _ in range(max(2, batch_size // 4))]
                sx = torch.tensor([w[:-1] for w in sw], dtype=torch.long, device=device)
                sy = torch.tensor([w[1:] for w in sw], dtype=torch.long, device=device)
                s_out = model(sx, return_hidden=False)
                loss = loss + 0.20 * F.cross_entropy(s_out.logits.reshape(-1, model.config.vocab_size), sy.reshape(-1))
                consumed_tokens += int(sx.numel())
            if curated_pretok and (step % 6 == 0):
                ci = [curated_pretok[py_rng.randrange(len(curated_pretok))] for _ in range(max(2, batch_size // 4))]
                cb = collate_pretokenized_ar(ci, device)
                c_out = model(cb["input_ids"], mod_ids=cb["mod_ids"], attention_mask=cb["attention_mask"], return_hidden=False)
                clw = cb["loss_weights"].reshape(-1)
                c_ce = F.cross_entropy(c_out.logits.reshape(-1, model.config.vocab_size), cb["target_ids"].reshape(-1), reduction="none")
                loss = loss + 0.25 * ((c_ce * clw).sum() / clw.sum().clamp(min=1.0))
                consumed_tokens += int(cb["total_tokens"])
        else:
            b = collate_pretokenized_diffusion(batch_items, device)
            out = model(
                b["prompt_ids"],
                mod_ids=b["prompt_mod_ids"],
                attention_mask=b["attention_mask"],
                train_overrides=ov,
                return_probes=model.config.enable_probes,
                return_hidden=False,
            )
            lw = b["loss_weights"].reshape(-1)
            denom = lw.sum().clamp(min=1.0)
            assert out.pass_logits is not None
            pass_w = [0.15, 0.25, 0.40, 1.00]
            task_loss = out.logits.new_zeros(())
            for pw, pl in zip(pass_w, out.pass_logits):
                ce_b = F.cross_entropy(
                    pl.reshape(-1, model.config.vocab_size),
                    b["target_ids"].reshape(-1),
                    reduction="none",
                )
                task_loss = task_loss + pw * ((ce_b * lw).sum() / denom)
            loss = task_loss + reg_scale * out.reg_loss
            if model.config.enable_probes and out.probes is not None:
                loss = loss + 0.30 * model.state_probe_loss(
                    out.probes, b["trace_positions"], b["trace_states"]
                )

        loss.backward()
        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
        if step <= est_steps:
            sched.step()

        consumed_tokens += int(b["total_tokens"])
        ema_loss = 0.92 * ema_loss + 0.08 * float(task_loss.detach().item())

    sync_device(device)
    train_sec = time.perf_counter() - t0
    return {
        "steps": step,
        "consumed_tokens": consumed_tokens,
        "final_ema_task_loss": round(ema_loss, 4),
        "train_sec": round(train_sec, 2),
        "tok_per_sec": round(consumed_tokens / max(1e-6, train_sec), 1),
    }


def run_exp3(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    out_path = REPO_ROOT / "results" / "exp3_wreath_and_decoding.json"
    ckpt_root = REPO_ROOT / "checkpoints_v2" / "exp3"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    existing: dict[str, Any] = {}
    if args.resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as fh:
            existing = json.load(fh)

    banned = collect_banned_exam_prompts(str(REPO_ROOT))
    fixed_exam = load_fixed_exam_v1(str(REPO_ROOT))
    ood_suite = build_ood_induce_v2(
        n_2op=20 if args.smoke else 90,
        n_3op=20 if args.smoke else 90,
        n_4op=10,
    )
    lh_suite = build_long_horizon_v2(
        n_per_horizon=12 if args.smoke else 50,
        horizons=(16, 32) if args.smoke else (16, 32, 64),
    )

    rng = random.Random(90001)
    n_per_lv = 60 if args.smoke else 3500
    pool_by_lv = {
        lv: [
            generate_id_training_item(rng, level=lv, trace_tier="tier1", banned_prompts=banned)
            for _ in range(n_per_lv)
        ]
        for lv in (1, 2, 3)
    }
    leak = audit_zero_leakage(
        [r for v in pool_by_lv.values() for r in v],
        {
            "fixed_L1": fixed_exam["1"],
            "fixed_L2": fixed_exam["2"],
            "fixed_L3": fixed_exam["3"],
            "ood_2op": ood_suite["ood_2op"],
            "ood_3op": ood_suite["ood_3op"],
            "py_16op": lh_suite["py_16op"],
        },
    )
    if not leak.clean:
        raise RuntimeError(f"Leakage detected in exp3 pool: {leak.details}")

    # Shared superbpe_op_atomic tokenizer
    tok_path = ckpt_root / "tokenizer_superbpe_op_atomic.json"
    stdlib_train = load_python_stdlib_texts(STDLIB_TRAIN_MODULES)
    if tok_path.exists() and not args.smoke:
        tok = PhilosopherV2Tokenizer.load(tok_path)
    else:
        t_corpus = [
            f"{r['prompt']} <think> {r['think']} </think> <ans> {r['ans']} </ans>"
            for lv in (1, 2, 3)
            for r in pool_by_lv[lv][: (25 if args.smoke else 400)]
        ] + [t[: (2000 if args.smoke else 25000)] for t in stdlib_train.values()]
        tok = PhilosopherV2Tokenizer.from_corpus(
            t_corpus, mode="superbpe_op_atomic", vocab_size=512 if args.smoke else 1024
        )
        assert tok.verify_roundtrip(t_corpus[:20]) == 100.0
        if not args.smoke:
            tok.save(tok_path)

    stdlib_windows: list[list[int]] = []
    if args.stdlib_mix:
        joined = "\n".join(stdlib_train[k] for k in sorted(stdlib_train.keys()))
        s_ids = tok.encode(joined, add_bos=True)
        for i in range(0, max(0, len(s_ids) - 128), 128):
            stdlib_windows.append(s_ids[i : i + 128])

    all_variants = [
        "M1_ar_deltanet",
        "M2_ar_wreath_v12",
        "M2b_ar_wreath_looped_3x2",
        "M3_ar_wreath_v12_2pass",
        "M3b_ar_wreath_v12_2stage",
        "M4_diff_4pass_wreath_v12",
        "M5_semi_ar_wreath_v12",
        "M6_ar_wreath_v12_crt",
    ]
    variants = (
        [v.strip() for v in args.variants.split(",") if v.strip()]
        if args.variants
        else (
            [
                "M1_ar_deltanet",
                "M2_ar_wreath_v12",
                "M2b_ar_wreath_looped_3x2",
                "M4_diff_4pass_wreath_v12",
                "M5_semi_ar_wreath_v12",
            ]
            if args.smoke
            else all_variants
        )
    )
    seeds = (
        [42]
        if args.smoke
        else ([int(s) for s in args.seeds.split(",")] if args.seeds else HEADLINE_SEEDS)
    )
    token_budget = 4000 if args.smoke else int(args.token_budget)
    batch_size = 8 if args.smoke else int(args.batch_size)

    curated_bundle = None
    curated_stats: dict[str, Any] | None = None
    if args.curated_mix or args.curated_dir:
        cdir = resolve_curated_dir(args.curated_dir, required=bool(args.curated_mix))
        if cdir is not None:
            curated_bundle = load_curated_splits(cdir, repo_root=str(REPO_ROOT))
            ca = audit_curated_zero_leakage(curated_bundle, repo_root=str(REPO_ROOT))
            if not ca["clean"]:
                raise RuntimeError(f"Curated leakage detected in exp3: {ca}")
            curated_stats = {"stats": curated_bundle.stats, "leakage_audit": ca}

    payload: dict[str, Any] = {
        "experiment": "exp3_wreath_and_decoding",
        "device": device,
        "tokenizer_mode": tok.mode,
        "vocab_size": tok.vocab_size,
        "optimizer": args.optimizer,
        "token_budget": token_budget,
        "batch_size": batch_size,
        "curated_bridge": curated_stats,
        "zero_leakage_verified": True,
        "smoke": bool(args.smoke),
        "variants": existing.get("variants", {}),
    }

    sample_lat_prompts = [it["prompt"] for it in fixed_exam["2"][:32]]
    pretok_ar_by_lv = {
        lv: pretokenize_ar_pool(pool_by_lv[lv], tok, include_probes=True) for lv in (1, 2, 3)
    }
    pretok_diff_by_lv = {
        lv: pretokenize_diffusion_pool(pool_by_lv[lv], tok, think_len=28, ans_len=12, include_probes=True)
        for lv in (1, 2, 3)
    }
    cur_ar_pretok = (
        pretokenize_ar_pool(curated_bundle.all_train, tok, max_seq_len=320, include_probes=False)
        if curated_bundle is not None
        else None
    )
    cur_diff_pretok = (
        pretokenize_diffusion_pool(curated_bundle.all_train, tok, think_len=28, ans_len=12, include_probes=False)
        if curated_bundle is not None
        else None
    )
    t0 = time.perf_counter()

    for vname in variants:
        v_entry = payload["variants"].setdefault(vname, {"per_seed": {}})
        for seed in seeds:
            skey = str(seed)
            if args.resume and skey in v_entry["per_seed"]:
                print(f"[exp3] SKIP cached {vname} seed={seed}", flush=True)
                continue
            cfg = build_exp3_config(vname, tok, smoke=args.smoke)
            set_all_seeds(seed)
            model = PhilosopherV2Model(cfg)
            tr = train_exp3_model(
                model,
                pretok_ar_by_lv if cfg.arch_type == "ar" else pretok_diff_by_lv,
                token_budget=token_budget,
                batch_size=batch_size,
                optimizer_name=args.optimizer,
                lr=args.lr,
                device=device,
                seed=seed,
                stdlib_windows=stdlib_windows if args.stdlib_mix else None,
                curated_pretok=(cur_ar_pretok if cfg.arch_type == "ar" else cur_diff_pretok),
            )

            eval_cap = 6 if args.smoke else None
            eval_bs = 6 if args.smoke else 90
            eval_bs_lh = 6 if args.smoke else 25
            m_th = 12 if args.smoke else 24
            m_an = 8 if args.smoke else 14
            ex_eval = evaluate_fixed_exam_v1(
                model, tok, str(REPO_ROOT),
                max_items_per_level=eval_cap, batch_size=eval_bs,
                max_think_tokens=m_th, max_ans_tokens=m_an,
            )
            ood_2 = evaluate_exam_items(
                model, tok, ood_suite["ood_2op"][:eval_cap],
                batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an,
            )
            ood_3 = evaluate_exam_items(
                model, tok, ood_suite["ood_3op"][:eval_cap],
                batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an,
            )
            lh_res = {}
            for hk, hitems in lh_suite.items():
                clear_cache(device)
                lh_res[hk] = evaluate_exam_items(
                    model, tok, hitems[:eval_cap],
                    batch_size=eval_bs_lh, max_think_tokens=m_th, max_ans_tokens=m_an,
                )["exact_pct"]

            # Measure Wreath algebraic lock readiness (snap_clk_ready / snap_box_ready) on L2 prompts
            lock_metrics: dict[str, Any] = {"snap_clk_ready": False, "snap_box_ready": False, "layers": {}}
            if cfg.use_wreath:
                model.eval()
                with torch.no_grad():
                    if cfg.arch_type == "ar":
                        lb = collate_pretokenized_ar(pretok_ar_by_lv[2][: (6 if args.smoke else 32)], device)
                        l_out = model(
                            lb["input_ids"],
                            mod_ids=lb["mod_ids"],
                            attention_mask=lb["attention_mask"],
                            snap_mode_override="unsnapped",
                            return_hidden=False,
                        )
                    else:
                        lb = collate_pretokenized_diffusion(pretok_diff_by_lv[2][: (6 if args.smoke else 32)], device)
                        l_out = model(
                            lb["prompt_ids"],
                            mod_ids=lb["prompt_mod_ids"],
                            attention_mask=lb["attention_mask"],
                            snap_mode_override="unsnapped",
                            return_hidden=False,
                        )
                lm = l_out.aux_stats.get("layer_metrics", {})
                clk_vals = [v["clk_o12_mean"] for v in lm.values() if "clk_o12_mean" in v]
                sw_neg = [v["swap_neg_mean"] for v in lm.values() if "swap_neg_mean" in v]
                sw_val = [v["swap_valley"] for v in lm.values() if "swap_valley" in v]
                lock_metrics = {
                    "clk_o12_mean": round(sum(clk_vals) / len(clk_vals), 5) if clk_vals else None,
                    "swap_neg_mean": round(sum(sw_neg) / len(sw_neg), 5) if sw_neg else None,
                    "swap_valley_mean": round(sum(sw_val) / len(sw_val), 5) if sw_val else None,
                    "snap_clk_ready": bool(clk_vals and (sum(clk_vals) / len(clk_vals)) < 0.05),
                    "snap_box_ready": bool(
                        sw_neg
                        and (sum(sw_neg) / len(sw_neg)) < 0.02
                        and (not sw_val or (sum(sw_val) / len(sw_val)) < 0.05)
                    ),
                    "layers": lm,
                }

            # Same-checkpoint causal ablations on L2 + py_16op (tracker, snap, <think>, bf16/fp8)
            clear_cache(device)
            ablation_items = fixed_exam["2"][: (6 if args.smoke else 90)]
            abl = run_same_checkpoint_ablations(model, tok, ablation_items, snap_chunk=8, batch_size=eval_bs)
            clear_cache(device)
            lh_abl = run_same_checkpoint_ablations(
                model, tok, lh_suite["py_16op"][: (4 if args.smoke else 40)], snap_chunk=8, batch_size=eval_bs_lh
            )

            lat = profile_latency(
                model, tok, sample_lat_prompts,
                batch_sizes=(1, 8) if args.smoke else (1, 32),
                repeats=1 if args.smoke else 3,
            )
            lat_cpu: dict[str, Any] | None = None
            if seed == seeds[0] and device != "cpu":
                model.to("cpu")
                lat_cpu = profile_latency(
                    model, tok, sample_lat_prompts,
                    batch_sizes=(1, 8) if args.smoke else (1, 32),
                    repeats=1 if args.smoke else 2,
                )
                model.to(device)
            stdlib_ppl = (
                eval_stdlib_byte_ppl(model, tok, max_windows=8 if args.smoke else 64)
                if (cfg.arch_type == "ar" and args.eval_stdlib)
                else {"skipped": True}
            )

            pcount = model.count_parameters()
            ckpt_rel = f"checkpoints_v2/exp3/{vname}_s{seed}.pt"
            if not args.smoke:
                save_checkpoint(
                    REPO_ROOT / ckpt_rel, model, cfg,
                    {
                        "variant": vname,
                        "seed": seed,
                        "tokenizer": "checkpoints_v2/exp3/tokenizer_superbpe_op_atomic.json",
                        "avg_L1_L3_exact": ex_eval["avg_L1_L3_exact"],
                    },
                )

            rec = {
                "seed": seed,
                "variant": vname,
                "arch_type": cfg.arch_type,
                "param_count": pcount,
                "L1_exact": ex_eval["L1_exact"],
                "L2_exact": ex_eval["L2_exact"],
                "L3_exact": ex_eval["L3_exact"],
                "L1_proc_exact": ex_eval["L1_proc_exact"],
                "L2_proc_exact": ex_eval["L2_proc_exact"],
                "L3_proc_exact": ex_eval["L3_proc_exact"],
                "avg_L1_L3_exact": ex_eval["avg_L1_L3_exact"],
                "L1_per_domain": ex_eval["L1"]["per_domain"],
                "L2_per_domain": ex_eval["L2"]["per_domain"],
                "ood_2op_exact": ood_2["exact_pct"],
                "ood_3op_exact": ood_3["exact_pct"],
                "long_horizon": lh_res,
                "ablations_L2": {
                    "snapped": abl["tracker_enabled_snapped"]["exact_pct"],
                    "unsnapped": abl["tracker_enabled_unsnapped"]["exact_pct"],
                    "disabled": abl["tracker_disabled"]["exact_pct"],
                    "tracker_causal_gap_pp": abl["tracker_causal_gap_pp"],
                    "think_corrupt_zero": abl["think_corrupt_zero"]["exact_pct"],
                    "think_corrupt_mask": abl["think_corrupt_mask"]["exact_pct"],
                    "think_corrupt_shuffle": abl["think_corrupt_shuffle"]["exact_pct"],
                    "think_causal_drop_mask_pp": abl["think_causal_drop_mask_pp"],
                    "bf16": abl["precision_bf16_snapped"]["exact_pct"],
                    "fp8_sim_c4": abl["precision_fp8_sim_c4_snapped"]["exact_pct"],
                },
                "ablations_py16op": {
                    "snapped": lh_abl["tracker_enabled_snapped"]["exact_pct"],
                    "unsnapped": lh_abl["tracker_enabled_unsnapped"]["exact_pct"],
                    "disabled": lh_abl["tracker_disabled"]["exact_pct"],
                    "tracker_causal_gap_pp": lh_abl["tracker_causal_gap_pp"],
                    "bf16": lh_abl["precision_bf16_snapped"]["exact_pct"],
                    "fp8_sim_c4": lh_abl["precision_fp8_sim_c4_snapped"]["exact_pct"],
                },
                "wreath_lock_metrics": lock_metrics,
                "latency": lat,
                "stdlib_ppl": stdlib_ppl,
                "train": tr,
                "checkpoint": ckpt_rel if not args.smoke else None,
            }
            v_entry["per_seed"][skey] = rec
            if lat_cpu is not None:
                v_entry["latency_cpu"] = lat_cpu
            v_entry["aggregate"] = aggregate_seed_metrics(list(v_entry["per_seed"].values()))
            if not args.smoke:
                save_json_clean(out_path, payload)
            print(
                f"[exp3] {vname:25s} s={seed} params={pcount:7,d} | "
                f"L1={ex_eval['L1_exact']:5.1f}% L2={ex_eval['L2_exact']:5.1f}% L3={ex_eval['L3_exact']:5.1f}% "
                f"| py16={lh_res.get('py_16op', 0):5.1f}% | trk_gap={abl['tracker_causal_gap_pp']:+5.1f}pp "
                f"| think_drop={abl['think_causal_drop_mask_pp']:+5.1f}pp ({tr['train_sec']:.1f}s)",
                flush=True,
            )
            del model
            clear_cache(device)
        v_entry["aggregate"] = aggregate_seed_metrics(list(v_entry["per_seed"].values()))
        if not args.smoke:
            save_json_clean(out_path, payload)

    payload["total_runtime_sec"] = round(time.perf_counter() - t0, 2)
    if not args.smoke:
        save_json_clean(out_path, payload)
        print(f"[exp3] Saved results -> {out_path.name} ({payload['total_runtime_sec']}s)")
    else:
        print(f"[exp3] SMOKE PASSED in {payload['total_runtime_sec']}s")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Philosopher v2 Exp3: Wreath v1.2 & Decoding Showdown")
    parser.add_argument("--variants", type=str, default="")
    parser.add_argument("--token-budget", type=int, default=1_500_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--optimizer", type=str, default="muon", choices=("adamw", "muon"))
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--seeds", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--stdlib-mix", action="store_true")
    parser.add_argument("--curated-dir", type=str, default="")
    parser.add_argument("--curated-mix", action="store_true")
    parser.add_argument("--eval-stdlib", action="store_true", default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_exp3(args)


if __name__ == "__main__":
    main()
