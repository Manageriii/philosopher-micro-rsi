#!/usr/bin/env python3
"""Experiment 7: High-Yield Stepping-Stone Genuine RSI & Native Verify-Then-Abstain.

Addresses the two previously unsolved research challenges from Philosopher v2.0 (exp4-exp6)
with strict 5-seed paired statistical rigor, zero oracle hints, and zero data leakage:

  - **Part 7A (`--part rsi`) — High-Yield Stepping-Stone Frontier RSI (Unsolved #1):**
      Starts from the exact saturated 12M `B0_sat` checkpoints (`checkpoints_v2/exp6/rsi_B0_sat_seed*.pt`,
      where `C0_fixed_data` plateaus on L1 at `93.55%`, `p=0.995`) across 5 seeds
      `[42, 123, 2026, 777, 999]` and compares strictly step-matched arms (`8 x 64 = 512` grad steps):
        1. `C0_fixed_data`                : Initial L1 bootstrap pool ONLY, exact same grad steps.
        2. `R1_stepping_stone_sft`        : Continuous fine-grained ladder (`L1.25 -> L3.0`) +
                                            cached vectorized `K=16` search + zero-oracle hindsight
                                            prefix/residual discovery + beyond-L1 frontier replay + KL.
        3. `R2_stepping_stone_grpo_simpo` : Same stepping-stone discovery engine + online RLOO
                                            policy gradient + contrastive SimPO/DPO + KL anchor.
      Evaluates on frozen `fixed_exam_v1` (L1/L2/L3), strictly unseen `ood_induce_v2` (OOD2/3/4),
      `long_horizon_v2` (16-op), and `adversarial_stress_v2` with exact paired Student-t p-values.

  - **Part 7B (`--part abstention`) — Native Verify-Then-Abstain + Calibrated U2/U3 (Unsolved #2):**
      Trains KL-anchored native verify-then-abstain reasoning on a strictly zero-leakage synthetic
      contradiction + true-assertion hard-negative pool (disjoint seeds, prompts, offsets, and
      `induce:` rule pairs vs `adversarial_stress_v2.contradictory_abstain`), followed by
      frozen-backbone `U2_conf_head` calibration (`backbone_max_drift == 0.0`). Benchmarks across
      all 5 seeds on strictly unseen `contradictory_abstain` (60 items), `true_assert_specificity`
      (60 items proving zero keyword-shortcut cheating), `unseen_fillers`, `paraphrases`,
      `out_of_range`, `ood_induce_v2`, and `fixed_exam_v1` (L1/L2/L3).

Usage:
  python3 exp7_genuine_rsi_and_abstention.py --smoke --device cpu
  python3 exp7_genuine_rsi_and_abstention.py --part all --device mps --resume
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from philosopher_v2.abstention_trainer import (
    AbstentionTrainConfig,
    audit_abstention_zero_leakage,
    build_true_assert_specificity_probe,
    calibrate_frozen_u2_on_val,
    evaluate_abstention_suite,
    generate_abstention_training_pool,
    train_verify_then_abstain,
)
from philosopher_v2.checkpoint import (
    load_model_from_checkpoint,
    save_checkpoint,
    save_json_clean,
)
from philosopher_v2.eval_bridge import (
    aggregate_seed_metrics,
    collate_pretokenized_ar,
    pretokenize_ar_pool,
    resolve_device,
    sync_device,
)
from philosopher_v2.models import PhilosopherV2Model
from philosopher_v2.ood_benchmarks import (
    audit_zero_leakage,
    build_adversarial_stress_v2,
    build_long_horizon_v2,
    build_ood_induce_v2,
    build_val_exam_v2,
    collect_banned_exam_prompts,
    generate_id_training_item,
    load_fixed_exam_v1,
    normalize_prompt,
)
from philosopher_v2.optimizers import build_cosine_schedule, build_optimizer, clip_grad_norm_unique
from philosopher_v2.rsi_algorithms import encode_text_compat, paired_rsi_vs_control_stats
from philosopher_v2.scale_presets import build_scale_config, recommended_lr_for_preset
from philosopher_v2.stepping_stone_rsi import (
    SteppingStoneRSIRunner,
    evaluate_exam_levels_cached,
    evaluate_split_strict_cached,
    format_ar_response_text,
    make_stepping_stone_config,
)
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 2026, 777, 999)
DEFAULT_RSI_ARMS: tuple[str, ...] = (
    "C0_fixed_data",
    "R1_stepping_stone_sft",
    "R2_stepping_stone_grpo_simpo",
)


# =====================================================================
# 1. Determinism, Telemetry & Bootstrap Helpers
# =====================================================================

def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        try:
            torch.mps.manual_seed(seed)
        except Exception:
            pass


def clear_cache(device: str) -> None:
    gc.collect()
    if str(device).startswith("mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def measure_memory_telemetry(device: str) -> dict[str, float]:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_gb = float(ru) / (1024.0**3) if sys.platform == "darwin" else float(ru) / (1024.0**2)
    out: dict[str, float] = {"peak_rss_gb": round(peak_rss_gb, 4)}
    dev_s = str(device)
    if dev_s.startswith("mps") and torch.backends.mps.is_available():
        if hasattr(torch.mps, "current_allocated_memory"):
            out["mps_current_allocated_gb"] = round(
                float(torch.mps.current_allocated_memory()) / (1024.0**3), 4
            )
        if hasattr(torch.mps, "driver_allocated_memory"):
            out["mps_driver_allocated_gb"] = round(
                float(torch.mps.driver_allocated_memory()) / (1024.0**3), 4
            )
    elif dev_s.startswith("cuda") and torch.cuda.is_available():
        out["cuda_max_allocated_gb"] = round(
            float(torch.cuda.max_memory_allocated()) / (1024.0**3), 4
        )
    return out


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_list(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _train_fallback_b0_sat(
    preset: str,
    tokenizer: PhilosopherV2Tokenizer,
    l1_boot_pool: Sequence[dict[str, Any]],
    seed: int,
    device: str,
    *,
    steps: int,
    batch_size: int,
    smoke: bool,
) -> tuple[PhilosopherV2Model, Any, dict[str, Any]]:
    """Trains a clean L1-only B0_sat fallback (used in --smoke or when exp6 B0_sat is absent)."""
    set_all_seeds(seed)
    cfg = build_scale_config(preset, tokenizer=tokenizer, smoke=smoke)
    model = PhilosopherV2Model(cfg).to(device)
    lr = recommended_lr_for_preset(preset)
    opt = build_optimizer(model, name="muon", lr=lr, weight_decay=0.01)
    sched = build_cosine_schedule(opt, total_steps=max(1, steps), warmup_frac=0.10, min_lr_ratio=0.05)
    pretok = pretokenize_ar_pool(l1_boot_pool, tokenizer, include_probes=True)
    rng = random.Random(seed + 77)
    model.train()
    t0 = time.perf_counter()
    ema_loss = 2.5
    for _ in range(steps):
        items = rng.choices(pretok, k=min(batch_size, len(pretok)))
        b = collate_pretokenized_ar(items, device)
        opt.zero_grad(set_to_none=True)
        out = model(
            b["input_ids"],
            mod_ids=b["mod_ids"],
            attention_mask=b["attention_mask"],
            return_probes=cfg.enable_probes,
            return_hidden=False,
        )
        lw = b["loss_weights"].reshape(-1)
        ce = F.cross_entropy(
            out.logits.float().reshape(-1, cfg.vocab_size),
            b["target_ids"].reshape(-1),
            reduction="none",
        )
        task_loss = (ce * lw).sum() / lw.sum().clamp(min=1.0)
        loss = task_loss + 0.05 * out.reg_loss.float()
        if cfg.enable_probes and out.probes is not None:
            loss = loss + 0.30 * model.state_probe_loss(
                {k: v.float() for k, v in out.probes.items()},
                b["trace_positions"],
                b["trace_states"],
            )
        loss.backward()
        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema_loss = 0.90 * ema_loss + 0.10 * float(task_loss.detach().item())
    model.eval()
    return model, cfg, {
        "source": "fresh_fallback_bootstrap",
        "bootstrap_steps": int(steps),
        "final_ema_task_loss": round(ema_loss, 4),
        "param_count": model.count_parameters(),
        "bootstrap_seconds": round(time.perf_counter() - t0, 2),
    }


def evaluate_exp7_rsi_suite(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    device: str,
    *,
    fixed_exam: dict[str, list[dict[str, Any]]],
    ood_induce: dict[str, list[dict[str, Any]]],
    long_horizon_16: dict[str, list[dict[str, Any]]],
    adv_stress: dict[str, list[dict[str, Any]]],
    batch_size: int,
    smoke: bool,
) -> dict[str, Any]:
    """Frozen post-hoc benchmark evaluation for Part 7A (NEVER called inside RSI loop)."""
    eval_bs = 4 if smoke else max(batch_size, 64)
    m_th = 8 if smoke else 28
    m_an = 6 if smoke else 12

    fx = evaluate_exam_levels_cached(
        model, tokenizer, fixed_exam, device,
        batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an, trace_tier="auto",
    )
    ood = {
        k: evaluate_split_strict_cached(
            model, tokenizer, v, device,
            batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an, trace_tier="auto",
        )
        for k, v in ood_induce.items()
    }
    lh = {
        k: evaluate_split_strict_cached(
            model, tokenizer, v, device,
            batch_size=4 if smoke else 32, max_think_tokens=m_th, max_ans_tokens=m_an, trace_tier="auto",
        )
        for k, v in long_horizon_16.items()
    }
    adv = {
        k: evaluate_split_strict_cached(
            model, tokenizer, adv_stress[k], device,
            batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an, trace_tier="auto",
        )
        for k in ("unseen_fillers", "paraphrases", "out_of_range")
        if k in adv_stress
    }

    mean_l2_l3 = round(0.5 * (fx.get("L2_strict_exact", 0.0) + fx.get("L3_strict_exact", 0.0)), 2)
    mean_16op = round(
        0.5 * (lh["py_16op"]["strict_exact_pct"] + lh["story_16op"]["strict_exact_pct"]), 2
    )
    return {
        "fixed_exam_v1": fx,
        "ood_induce_v2": ood,
        "long_horizon_v2": lh,
        "adversarial_answerable": adv,
        "headline": {
            "L1_ans_exact": fx.get("L1_ans_exact", 0.0),
            "L2_ans_exact": fx.get("L2_ans_exact", 0.0),
            "L3_ans_exact": fx.get("L3_ans_exact", 0.0),
            "L1_strict_exact": fx.get("L1_strict_exact", 0.0),
            "L2_strict_exact": fx.get("L2_strict_exact", 0.0),
            "L3_strict_exact": fx.get("L3_strict_exact", 0.0),
            "mean_L1_L3_strict": fx.get("mean_strict_exact", 0.0),
            "mean_L2_L3_strict": mean_l2_l3,
            "ood_2op_strict": ood["ood_2op"]["strict_exact_pct"],
            "ood_3op_strict": ood["ood_3op"]["strict_exact_pct"],
            "ood_4op_strict": ood["ood_4op"]["strict_exact_pct"],
            "py_16op_strict": lh["py_16op"]["strict_exact_pct"],
            "story_16op_strict": lh["story_16op"]["strict_exact_pct"],
            "mean_16op_strict": mean_16op,
            "unseen_fillers_strict": adv["unseen_fillers"]["strict_exact_pct"],
            "paraphrases_strict": adv["paraphrases"]["strict_exact_pct"],
            "out_of_range_strict": adv["out_of_range"]["strict_exact_pct"],
        },
    }


# =====================================================================
# 2. Main Orchestrator (Part 7A: Stepping-Stone RSI + Part 7B: Abstention)
# =====================================================================

def run_exp7(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    eff_ckpt_dir = f"{args.ckpt_dir}/smoke" if args.smoke else args.ckpt_dir
    ckpt_root = REPO_ROOT / eff_ckpt_dir
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_path = (
        ckpt_root / "smoke_exp7_results.json"
        if (args.smoke and args.out == "results/exp7_genuine_rsi_and_abstention.json")
        else (REPO_ROOT / args.out)
    )

    payload: dict[str, Any] = {}
    if args.resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

    seeds = [42] if args.smoke else _parse_int_list(args.seeds)
    rsi_arms = _parse_str_list(args.rsi_arms)
    if "C0_fixed_data" not in rsi_arms:
        rsi_arms = ["C0_fixed_data", *rsi_arms]

    n_sessions = 2 if args.smoke else int(args.sessions)
    steps_per_session = 4 if args.smoke else int(args.steps_per_session)
    n_challenges = 12 if args.smoke else int(args.challenges)
    k_rollouts = 4 if args.smoke else int(args.k_rollouts)
    rollout_pbs = 4 if args.smoke else int(args.rollout_prompt_batch)
    batch_size = 4 if args.smoke else int(args.batch_size)
    abs_steps = 6 if args.smoke else int(args.abstention_steps)

    # 1. Load frozen evaluation suites ONCE (strictly disjoint)
    fixed_exam = load_fixed_exam_v1(str(REPO_ROOT))
    fixed_exam_eval = (
        {k: v[:4] for k, v in fixed_exam.items() if k in ("1", "2", "3")}
        if args.smoke
        else {k: v for k, v in fixed_exam.items() if k in ("1", "2", "3")}
    )
    val_exam = build_val_exam_v2(
        seed=8888, n_per_level=6 if args.smoke else 90, trace_tier="tier1", repo_root=str(REPO_ROOT)
    )
    val_adv_cal = build_adversarial_stress_v2(
        seed=8889, n_per_probe=4 if args.smoke else 30, trace_tier="tier1"
    )["contradictory_abstain"]
    ood_suite = build_ood_induce_v2(
        n_2op=4 if args.smoke else 90,
        n_3op=4 if args.smoke else 90,
        n_4op=4 if args.smoke else 60,
    )
    lh_suite = build_long_horizon_v2(
        n_per_horizon=4 if args.smoke else 50,
        horizons=(16,),
    )
    adv_suite = build_adversarial_stress_v2(
        seed=20263, n_per_probe=4 if args.smoke else 60, trace_tier="tier1"
    )

    # Global banned prompt set covers EVERY evaluation and validation split!
    global_banned = collect_banned_exam_prompts(str(REPO_ROOT))
    for suite_d in (val_exam, ood_suite, lh_suite, adv_suite):
        for lst in suite_d.values():
            for it in lst:
                if "prompt" in it:
                    global_banned.add(normalize_prompt(it["prompt"]))
    for it in val_adv_cal:
        if "prompt" in it:
            global_banned.add(normalize_prompt(it["prompt"]))

    spec_probe = build_true_assert_specificity_probe(
        seed=20269,
        n_per_domain=3 if args.smoke else 20,
        banned_prompts=global_banned,
        trace_tier="tier1",
    )
    for it in spec_probe:
        global_banned.add(normalize_prompt(it["prompt"]))

    eval_suite_flat: dict[str, Sequence[dict[str, Any]]] = {
        "fixed_L1": fixed_exam["1"],
        "fixed_L2": fixed_exam["2"],
        "fixed_L3": fixed_exam["3"],
        "val_L1": val_exam["1"],
        "val_L2": val_exam["2"],
        "val_L3": val_exam["3"],
        "ood_2op": ood_suite["ood_2op"],
        "ood_3op": ood_suite["ood_3op"],
        "ood_4op": ood_suite["ood_4op"],
        "py_16op": lh_suite["py_16op"],
        "story_16op": lh_suite["story_16op"],
        "adv_contradictory": adv_suite["contradictory_abstain"],
        "adv_unseen_fillers": adv_suite["unseen_fillers"],
        "adv_paraphrases": adv_suite["paraphrases"],
        "adv_out_of_range": adv_suite["out_of_range"],
        "val_adv_cal": val_adv_cal,
        "true_assert_specificity": spec_probe,
    }

    # 2. Load shared tokenizer matching exp6 B0_sat (or build tiny smoke tokenizer in --smoke)
    b0_dir = REPO_ROOT / args.b0_ckpt_dir
    exp6_tok_path = b0_dir / "tokenizer_superbpe_op_atomic.json"
    if (not args.smoke) and exp6_tok_path.exists():
        tok_rel = f"{args.b0_ckpt_dir}/tokenizer_superbpe_op_atomic.json"
        tok = PhilosopherV2Tokenizer.load(exp6_tok_path)
    else:
        tok_rel = f"{eff_ckpt_dir}/tokenizer_superbpe_op_atomic.json"
        tok_path = REPO_ROOT / tok_rel
        if tok_path.exists() and (not args.smoke or args.resume):
            tok = PhilosopherV2Tokenizer.load(tok_path)
        else:
            rng_t = random.Random(70001)
            t_items = [
                generate_id_training_item(rng_t, level=lv, trace_tier="tier1", banned_prompts=global_banned)
                for lv in (1, 2)
                for _ in range(20 if args.smoke else 300)
            ]
            t_corpus = [f"{r['prompt']}{format_ar_response_text(r['think'], r['ans'])}" for r in t_items]
            t_corpus.extend(
                [
                    "py: set a= 1 ; assert a==2 -> <think> clk=0 even a=1 b=2 c=3 ; assert a==2 fail </think> <ans> UNCERTAIN </ans>",
                    "story: set Ava= 1 , set Ben= 2 , set Zoe= 3 , set dial= 4. assert Ava==5. query -> <think> dial=4 Ava=1 Ben=2 Zoe=3 ; assert Ava==5 fail </think> <ans> UNCERTAIN </ans>",
                    "induce: [1,2,3] -> [3,2,1] ; [1,2,3] -> [2,3,4] ; [4,5,6] -> <think> clash 1,2,3 -> 3,2,1 vs 2,3,4 </think> <ans> UNCERTAIN </ans>",
                ]
            )
            tok = PhilosopherV2Tokenizer.from_corpus(
                t_corpus, mode="superbpe_op_atomic", vocab_size=512 if args.smoke else 1024
            )
            tok.save(tok_path)

    # 3. Build & audit zero-leakage synthetic abstention pool ONCE (shared across seeds, disjoint from ALL held-out!)
    heldout_abs_refs = list(adv_suite["contradictory_abstain"]) + list(val_adv_cal) + list(spec_probe)
    abs_pools = generate_abstention_training_pool(
        seed=77701,
        n_contradictory_per_domain=10 if args.smoke else 2000,
        n_hard_consistent_per_domain=8 if args.smoke else 1200,
        banned_prompts=global_banned,
        test_contradiction_items=heldout_abs_refs,
        near_dup_3gram_threshold=0.70,
        trace_tier="tier1",
    )
    abs_all_train = abs_pools["contradictory"] + abs_pools["hard_consistent"]
    abs_leak_audit = audit_abstention_zero_leakage(
        abs_all_train,
        eval_suite_flat,
        heldout_abs_refs,
        near_dup_3gram_threshold=0.70,
    )
    if not abs_leak_audit["clean"]:
        raise RuntimeError(f"Abstention training pool leakage detected: {abs_leak_audit}")

    # Enforce strict non-truncation token budget against the loaded tokenizer!
    abs_max_think = 40
    abs_max_ans = 18
    max_abs_resp_toks = max(
        len(encode_text_compat(tok, format_ar_response_text(r["think"], r["ans"]), add_bos=False, add_eos=True)[0])
        for r in abs_all_train
    )
    assert max_abs_resp_toks <= abs_max_think + abs_max_ans + 4, (
        f"Abstention response token budget exceeded: max_abs_resp_toks={max_abs_resp_toks} "
        f"> {abs_max_think + abs_max_ans + 4}"
    )

    payload.setdefault("experiment", "exp7_genuine_rsi_and_abstention")
    payload["config"] = {
        "device": device,
        "part": args.part,
        "preset": args.preset,
        "seeds": seeds,
        "rsi_arms": rsi_arms,
        "tokenizer_rel": tok_rel,
        "vocab_size": tok.vocab_size,
        "b0_source_dir": args.b0_ckpt_dir,
        "sessions": n_sessions,
        "steps_per_session": steps_per_session,
        "expected_total_grad_steps": n_sessions * steps_per_session,
        "challenges_per_session": n_challenges,
        "k_rollouts": k_rollouts,
        "batch_size": batch_size,
        "rsi_lr": float(args.rsi_lr),
        "residual_top_m": 2 if args.smoke else int(args.residual_top_m),
        "abstention_steps": abs_steps,
        "abstention_lr": float(args.abstention_lr),
        "abstention_kl_beta": float(args.abstention_kl_beta),
        "abstention_max_think_tokens": abs_max_think,
        "abstention_max_ans_tokens": abs_max_ans,
        "abstention_max_resp_tokens_measured": int(max_abs_resp_toks),
        "cal_epochs": 2 if args.smoke else int(args.cal_epochs),
        "zero_leakage_verified": True,
        "abstention_pool_counts": {
            "contradictory": len(abs_pools["contradictory"]),
            "hard_consistent": len(abs_pools["hard_consistent"]),
        },
        "smoke": bool(args.smoke),
    }
    payload["abstention_leakage_audit"] = abs_leak_audit
    payload.setdefault("part7a_stepping_stone_rsi", {"per_seed": {}, "aggregated": {}, "paired_vs_control": {}})
    payload.setdefault("part7b_verify_then_abstain", {"per_seed": {}, "aggregated": {}, "paired_post_vs_pre": {}})

    t_global = time.perf_counter()

    # Pre-generate deterministic per-seed L1-only bootstrap pools (exact same seed formula as exp6 Part 6B!)
    l1_pools_by_seed: dict[int, list[dict[str, Any]]] = {}
    for seed in seeds:
        rng_l1 = random.Random(seed * 31 + 2026)
        l1_pool = [
            generate_id_training_item(rng_l1, level=1, trace_tier="tier1", banned_prompts=global_banned)
            for _ in range(40 if args.smoke else 4000)
        ]
        lk_b = audit_zero_leakage(l1_pool, eval_suite_flat)
        if not lk_b.clean:
            raise RuntimeError(f"L1 bootstrap pool leakage on seed={seed}: {lk_b.details}")
        l1_pools_by_seed[seed] = l1_pool

    def _load_or_build_b0(seed: int) -> tuple[PhilosopherV2Model, Any, str, dict[str, Any]]:
        exp6_b0 = b0_dir / f"rsi_B0_sat_seed{seed}.pt"
        if (not args.smoke) and exp6_b0.exists():
            m, m_cfg, meta = load_model_from_checkpoint(exp6_b0, map_location=device)
            assert m_cfg.vocab_size == tok.vocab_size, (
                f"B0_sat vocab_size {m_cfg.vocab_size} != tokenizer {tok.vocab_size}"
            )
            return (
                m,
                m_cfg,
                f"{args.b0_ckpt_dir}/rsi_B0_sat_seed{seed}.pt",
                {
                    "source": "reused_exp6_B0_sat",
                    "param_count": m.count_parameters(),
                    "bootstrap_steps": meta.get("bootstrap_steps", 1200),
                    "val_L1_strict_at_100pct": meta.get("val_L1_strict_at_100pct"),
                },
            )
        fb_ckpt = ckpt_root / f"B0_sat_fallback_seed{seed}.pt"
        fb_rel = f"{eff_ckpt_dir}/B0_sat_fallback_seed{seed}.pt"
        if args.resume and fb_ckpt.exists():
            m, m_cfg, meta = load_model_from_checkpoint(fb_ckpt, map_location=device)
            return m, m_cfg, fb_rel, meta
        m, m_cfg, info = _train_fallback_b0_sat(
            args.preset,
            tok,
            l1_pools_by_seed[seed],
            seed,
            device,
            steps=6 if args.smoke else 1200,
            batch_size=batch_size,
            smoke=args.smoke,
        )
        save_checkpoint(
            fb_ckpt,
            m,
            m_cfg,
            metadata={"experiment": "exp7_B0_sat_fallback", "seed": seed, "tokenizer_path": tok_rel, **info},
        )
        return m, m_cfg, fb_rel, info

    # =================================================================
    # PART 7A: High-Yield Stepping-Stone Frontier RSI (5 Seeds)
    # =================================================================
    p7a = payload["part7a_stepping_stone_rsi"]
    if args.part in ("rsi", "all"):
        for seed in seeds:
            skey = str(seed)
            s_rec = p7a["per_seed"].setdefault(skey, {"arms": {}})
            b0_model, b0_cfg, b0_rel, b0_info = _load_or_build_b0(seed)

            if "B0_sat_eval" not in s_rec or not args.resume:
                b0_eval = evaluate_exp7_rsi_suite(
                    b0_model, tok, device,
                    fixed_exam=fixed_exam_eval, ood_induce=ood_suite,
                    long_horizon_16=lh_suite, adv_stress=adv_suite,
                    batch_size=batch_size, smoke=args.smoke,
                )
                s_rec["B0_sat_checkpoint"] = b0_rel
                s_rec["B0_sat_info"] = b0_info
                s_rec["B0_sat_eval"] = b0_eval
                save_json_clean(out_path, payload)
                bh = b0_eval["headline"]
                print(
                    f"[exp7/7A seed={seed}] B0_sat ({b0_info['param_count']:,d}p) | "
                    f"L1={bh['L1_strict_exact']:5.1f}% L2={bh['L2_strict_exact']:5.1f}% "
                    f"L3={bh['L3_strict_exact']:5.1f}% OOD2={bh['ood_2op_strict']:4.1f}% "
                    f"16op={bh['mean_16op_strict']:4.1f}%",
                    flush=True,
                )

            step_counts_seen: dict[str, int] = {}
            for arm_idx, arm in enumerate(rsi_arms):
                arm_ckpt = ckpt_root / f"rsi_{arm}_seed{seed}.pt"
                arm_rel = f"{eff_ckpt_dir}/rsi_{arm}_seed{seed}.pt"
                buf_path = ckpt_root / f"frontier_buf_{arm}_seed{seed}.json"

                if args.resume and arm in s_rec["arms"] and arm_ckpt.exists():
                    step_counts_seen[arm] = int(s_rec["arms"][arm]["total_grad_steps"])
                    print(f"[exp7/7A seed={seed}] SKIP cached {arm}", flush=True)
                    continue

                set_all_seeds(seed * 103 + arm_idx)
                arm_model = copy.deepcopy(b0_model).to(device)
                ss_cfg = make_stepping_stone_config(
                    arm,
                    seed=seed,
                    n_sessions=n_sessions,
                    steps_per_session=steps_per_session,
                    batch_size=batch_size,
                    n_challenges=n_challenges,
                    k_rollouts=k_rollouts,
                    rollout_prompt_batch=rollout_pbs,
                    lr=float(args.rsi_lr),
                    residual_top_m=2 if args.smoke else int(args.residual_top_m),
                    max_residual_prompts_per_session=4 if args.smoke else 24,
                    max_think_tokens=8 if args.smoke else 28,
                    max_ans_tokens=6 if args.smoke else 12,
                    train_bucket=32 if args.smoke else 64,
                )
                runner = SteppingStoneRSIRunner(
                    arm_model,
                    tok,
                    l1_pools_by_seed[seed],
                    val_exam,
                    ss_cfg,
                    device,
                    banned_prompts=global_banned,
                )
                t0_arm = time.perf_counter()
                history = runner.run_all_sessions()
                elapsed_arm = round(time.perf_counter() - t0_arm, 2)

                # Strict zero-leakage audit over ALL discovered frontier traces!
                leak_disc = audit_zero_leakage(runner.frontier_buffer, eval_suite_flat)
                if not leak_disc.clean:
                    raise RuntimeError(
                        f"Part 7A discovered frontier leakage in {arm} s={seed}: {leak_disc.details}"
                    )

                final_val = evaluate_exam_levels_cached(
                    arm_model, tok, val_exam, device,
                    batch_size=4 if args.smoke else 64,
                    max_think_tokens=8 if args.smoke else 28,
                    max_ans_tokens=6 if args.smoke else 12,
                )
                final_eval = evaluate_exp7_rsi_suite(
                    arm_model, tok, device,
                    fixed_exam=fixed_exam_eval, ood_induce=ood_suite,
                    long_horizon_16=lh_suite, adv_stress=adv_suite,
                    batch_size=batch_size, smoke=args.smoke,
                )

                total_novel = sum(int(h["novel_discoveries_total"]) for h in history)
                mean_novel_per_sess = round(total_novel / max(1, len(history)), 2)
                mean_gold_per_sess = round(
                    sum(int(h["goldilocks_count"]) for h in history) / max(1, len(history)), 2
                )
                total_direct = sum(int(h["direct_wins"]) for h in history)
                total_prefix = sum(int(h["hindsight_prefix_wins"]) for h in history)
                total_resid = sum(int(h["hindsight_residual_wins"]) for h in history)

                save_checkpoint(
                    arm_ckpt,
                    arm_model,
                    b0_cfg,
                    metadata={
                        "experiment": "exp7_part7a_stepping_stone_rsi",
                        "preset": args.preset,
                        "arm": arm,
                        "seed": seed,
                        "tokenizer_path": tok_rel,
                        "total_grad_steps": runner.total_grad_steps,
                        "total_rollouts": runner.total_rollouts,
                        "frontier_buffer_size": len(runner.frontier_buffer),
                        "mean_novel_discoveries_per_session": mean_novel_per_sess,
                        "final_val_mean_strict": final_val["mean_strict_exact"],
                        "headline": final_eval["headline"],
                    },
                )
                # Persist compact verified frontier buffer under gitignored checkpoints_v2/exp7/ for Part 7B replay
                if runner.frontier_buffer:
                    save_json_clean(
                        buf_path,
                        [
                            {"prompt": r["prompt"], "think": r["think"], "ans": r["ans"], "domain": r["domain"], "level": r["level"]}
                            for r in runner.frontier_buffer[-3000:]
                        ],
                    )

                step_counts_seen[arm] = runner.total_grad_steps
                s_rec["arms"][arm] = {
                    "checkpoint_rel": arm_rel,
                    "total_grad_steps": runner.total_grad_steps,
                    "total_rollouts": runner.total_rollouts,
                    "frontier_buffer_size": len(runner.frontier_buffer),
                    "total_novel_discoveries": total_novel,
                    "mean_novel_discoveries_per_session": mean_novel_per_sess,
                    "mean_goldilocks_per_session": mean_gold_per_sess,
                    "yield_breakdown": {
                        "direct_wins": total_direct,
                        "hindsight_prefix_wins": total_prefix,
                        "hindsight_residual_wins": total_resid,
                    },
                    "leakage_clean": leak_disc.clean,
                    "elapsed_seconds": elapsed_arm,
                    "final_val_mean_strict": final_val["mean_strict_exact"],
                    "final_val": final_val,
                    "history": history,
                    "final_eval": final_eval,
                    "memory_telemetry": measure_memory_telemetry(device),
                }
                save_json_clean(out_path, payload)
                fh = final_eval["headline"]
                print(
                    f"[exp7/7A seed={seed}] {arm:28s} ({elapsed_arm:5.1f}s, steps={runner.total_grad_steps}, "
                    f"novel/sess={mean_novel_per_sess:5.1f} [dir={total_direct},pre={total_prefix},res={total_resid}]) "
                    f"L1={fh['L1_strict_exact']:5.1f}% L2={fh['L2_strict_exact']:5.1f}% "
                    f"L3={fh['L3_strict_exact']:5.1f}% OOD2={fh['ood_2op_strict']:4.1f}% "
                    f"OOD3={fh['ood_3op_strict']:4.1f}% 16op={fh['mean_16op_strict']:4.1f}%",
                    flush=True,
                )
                del arm_model, runner
                clear_cache(device)

            # Enforce exact step-count parity across all arms on this seed!
            expected_steps = n_sessions * steps_per_session
            for a_name, st_cnt in step_counts_seen.items():
                assert st_cnt == expected_steps, (
                    f"Step parity violation on seed={seed}: {a_name} ran {st_cnt} != {expected_steps}"
                )
            s_rec["step_parity_verified"] = True
            s_rec["matched_grad_steps"] = expected_steps
            save_json_clean(out_path, payload)

            del b0_model
            clear_cache(device)

        # Aggregate Part 7A across all completed seeds & compute exact paired Student-t stats!
        done_seeds = [str(s) for s in seeds if str(s) in p7a["per_seed"]]
        if done_seeds:
            b0_hls = [
                p7a["per_seed"][s]["B0_sat_eval"]["headline"]
                for s in done_seeds
                if "B0_sat_eval" in p7a["per_seed"][s]
            ]
            agg_arms: dict[str, Any] = {}
            agg_yields: dict[str, Any] = {}
            for arm in rsi_arms:
                hls = [
                    p7a["per_seed"][s]["arms"][arm]["final_eval"]["headline"]
                    for s in done_seeds
                    if arm in p7a["per_seed"][s].get("arms", {})
                ]
                ys = [
                    {
                        "mean_novel_discoveries_per_session": p7a["per_seed"][s]["arms"][arm]["mean_novel_discoveries_per_session"],
                        "total_novel_discoveries": p7a["per_seed"][s]["arms"][arm]["total_novel_discoveries"],
                        "mean_goldilocks_per_session": p7a["per_seed"][s]["arms"][arm]["mean_goldilocks_per_session"],
                        "frontier_buffer_size": p7a["per_seed"][s]["arms"][arm]["frontier_buffer_size"],
                        "elapsed_seconds": p7a["per_seed"][s]["arms"][arm]["elapsed_seconds"],
                    }
                    for s in done_seeds
                    if arm in p7a["per_seed"][s].get("arms", {})
                ]
                if hls:
                    agg_arms[arm] = aggregate_seed_metrics(hls)
                if ys:
                    agg_yields[arm] = aggregate_seed_metrics(ys)

            p7a["aggregated"] = {
                "B0_sat_headline": aggregate_seed_metrics(b0_hls) if b0_hls else {},
                "arms_headline": agg_arms,
                "arms_yield": agg_yields,
            }

            rsi_metrics = (
                "L1_strict_exact",
                "L2_strict_exact",
                "L3_strict_exact",
                "mean_L1_L3_strict",
                "mean_L2_L3_strict",
                "ood_2op_strict",
                "ood_3op_strict",
                "ood_4op_strict",
                "py_16op_strict",
                "story_16op_strict",
                "mean_16op_strict",
                "unseen_fillers_strict",
                "paraphrases_strict",
                "out_of_range_strict",
            )
            paired: dict[str, Any] = {}
            c0_b0 = [
                s for s in done_seeds
                if "C0_fixed_data" in p7a["per_seed"][s].get("arms", {})
                and "B0_sat_eval" in p7a["per_seed"][s]
            ]
            if c0_b0:
                paired["C0_fixed_data_vs_B0_sat"] = {
                    mk: paired_rsi_vs_control_stats(
                        [p7a["per_seed"][s]["arms"]["C0_fixed_data"]["final_eval"]["headline"][mk] for s in c0_b0],
                        [p7a["per_seed"][s]["B0_sat_eval"]["headline"][mk] for s in c0_b0],
                    )
                    for mk in rsi_metrics
                }
            for arm in rsi_arms:
                if arm == "C0_fixed_data":
                    continue
                sh = [
                    s for s in done_seeds
                    if arm in p7a["per_seed"][s].get("arms", {})
                    and "C0_fixed_data" in p7a["per_seed"][s].get("arms", {})
                ]
                if sh:
                    paired[f"{arm}_vs_C0_fixed_data"] = {
                        mk: paired_rsi_vs_control_stats(
                            [p7a["per_seed"][s]["arms"][arm]["final_eval"]["headline"][mk] for s in sh],
                            [p7a["per_seed"][s]["arms"]["C0_fixed_data"]["final_eval"]["headline"][mk] for s in sh],
                        )
                        for mk in rsi_metrics
                    }
            # Direct R2 vs R1 comparison
            sh_r12 = [
                s for s in done_seeds
                if "R1_stepping_stone_sft" in p7a["per_seed"][s].get("arms", {})
                and "R2_stepping_stone_grpo_simpo" in p7a["per_seed"][s].get("arms", {})
            ]
            if sh_r12:
                paired["R2_stepping_stone_grpo_simpo_vs_R1_stepping_stone_sft"] = {
                    mk: paired_rsi_vs_control_stats(
                        [p7a["per_seed"][s]["arms"]["R2_stepping_stone_grpo_simpo"]["final_eval"]["headline"][mk] for s in sh_r12],
                        [p7a["per_seed"][s]["arms"]["R1_stepping_stone_sft"]["final_eval"]["headline"][mk] for s in sh_r12],
                    )
                    for mk in rsi_metrics
                }
            p7a["paired_vs_control"] = paired
            save_json_clean(out_path, payload)

    # =================================================================
    # PART 7B: Native Verify-Then-Abstain + Calibrated U2/U3 (5 Seeds)
    # =================================================================
    p7b = payload["part7b_verify_then_abstain"]
    if args.part in ("abstention", "all"):
        for seed in seeds:
            skey = str(seed)
            if args.resume and skey in p7b["per_seed"] and "post_abstention" in p7b["per_seed"][skey]:
                print(f"[exp7/7B seed={seed}] SKIP cached abstention", flush=True)
                continue

            # Select best RSI checkpoint strictly by disjoint val_exam_v2 (fallback to B0_sat)
            src_arm = "B0_sat"
            src_ckpt_rel = ""
            frontier_replay: list[dict[str, Any]] = []
            s7a = p7a["per_seed"].get(skey, {})
            rsi_cands = [
                a for a in rsi_arms
                if a != "C0_fixed_data" and a in s7a.get("arms", {})
            ]
            if rsi_cands:
                best_arm = max(
                    rsi_cands,
                    key=lambda a: float(s7a["arms"][a].get("final_val_mean_strict", 0.0)),
                )
                src_arm = best_arm
                src_ckpt_rel = s7a["arms"][best_arm]["checkpoint_rel"]
                base_model, base_cfg, _ = load_model_from_checkpoint(
                    REPO_ROOT / src_ckpt_rel, map_location=device
                )
                buf_p = ckpt_root / f"frontier_buf_{best_arm}_seed{seed}.json"
                if buf_p.exists():
                    with open(buf_p, "r", encoding="utf-8") as fh:
                        frontier_replay = json.load(fh)
            else:
                base_model, base_cfg, src_ckpt_rel, _ = _load_or_build_b0(seed)

            # Answerable replay pool = L1 bootstrap + model's own verified frontier discoveries (ZERO oracle L2/L3!)
            ans_replay_pool = list(l1_pools_by_seed[seed]) + list(frontier_replay)
            lk_rep = audit_zero_leakage(ans_replay_pool, eval_suite_flat)
            if not lk_rep.clean:
                raise RuntimeError(f"Part 7B answerable replay leakage on seed={seed}: {lk_rep.details}")

            abs_cfg = AbstentionTrainConfig(
                seed=seed,
                n_steps=abs_steps,
                batch_size=batch_size,
                lr=float(args.abstention_lr),
                kl_beta=float(args.abstention_kl_beta),
                train_bucket=32 if args.smoke else 64,
                cal_epochs=2 if args.smoke else int(args.cal_epochs),
                cal_batch_size=4 if args.smoke else 16,
                cal_k_samples=2,
                consistency_k=2 if args.smoke else 8,
                max_think_tokens=abs_max_think,
                max_ans_tokens=abs_max_ans,
            )

            # 1. Pre-abstention baseline (frozen-backbone U2 calibration ONLY, zero backbone drift!)
            pre_cal_model, pre_cal_fit = calibrate_frozen_u2_on_val(
                base_model, tok, val_exam, val_adv_cal, device, config=abs_cfg
            )
            pre_eval = evaluate_abstention_suite(
                pre_cal_model, tok, device,
                cal_fit=pre_cal_fit,
                fixed_exam=fixed_exam_eval,
                ood_induce=ood_suite,
                adv_stress=adv_suite,
                true_assert_probe=spec_probe,
                config=abs_cfg,
                seed=seed,
            )
            pre_ckpt_rel = f"{eff_ckpt_dir}/abstain_pre_cal_seed{seed}.pt"
            save_checkpoint(
                REPO_ROOT / pre_ckpt_rel,
                pre_cal_model,
                base_cfg,
                metadata={
                    "experiment": "exp7_part7b_pre_abstention",
                    "seed": seed,
                    "source_arm": src_arm,
                    "source_checkpoint": src_ckpt_rel,
                    "tokenizer_path": tok_rel,
                    **pre_cal_fit,
                    "headline": pre_eval["headline"],
                },
            )
            del pre_cal_model
            clear_cache(device)

            # 2. Post-abstention: KL-anchored verify-then-abstain + frozen-backbone U2 calibration!
            set_all_seeds(seed * 211 + 7)
            abs_model, abs_train_info = train_verify_then_abstain(
                base_model,
                tok,
                answerable_replay_pool=ans_replay_pool,
                contradictory_pool=abs_pools["contradictory"],
                hard_consistent_pool=abs_pools["hard_consistent"],
                config=abs_cfg,
                device=device,
            )
            post_cal_model, post_cal_fit = calibrate_frozen_u2_on_val(
                abs_model, tok, val_exam, val_adv_cal, device, config=abs_cfg
            )
            post_eval = evaluate_abstention_suite(
                post_cal_model, tok, device,
                cal_fit=post_cal_fit,
                fixed_exam=fixed_exam_eval,
                ood_induce=ood_suite,
                adv_stress=adv_suite,
                true_assert_probe=spec_probe,
                config=abs_cfg,
                seed=seed,
            )
            post_ckpt_rel = f"{eff_ckpt_dir}/abstain_post_cal_seed{seed}.pt"
            save_checkpoint(
                REPO_ROOT / post_ckpt_rel,
                post_cal_model,
                base_cfg,
                metadata={
                    "experiment": "exp7_part7b_post_abstention",
                    "seed": seed,
                    "source_arm": src_arm,
                    "source_checkpoint": src_ckpt_rel,
                    "tokenizer_path": tok_rel,
                    **abs_train_info,
                    **post_cal_fit,
                    "headline": post_eval["headline"],
                },
            )

            p7b["per_seed"][skey] = {
                "source_arm": src_arm,
                "selected_by": "disjoint_val_exam_v2_only" if src_arm != "B0_sat" else "B0_sat",
                "source_checkpoint_rel": src_ckpt_rel,
                "answerable_replay_size": len(ans_replay_pool),
                "pre_abstention": {
                    "checkpoint_rel": pre_ckpt_rel,
                    "calibration_fit": pre_cal_fit,
                    **pre_eval,
                },
                "post_abstention": {
                    "checkpoint_rel": post_ckpt_rel,
                    "train_info": abs_train_info,
                    "calibration_fit": post_cal_fit,
                    **post_eval,
                },
                "memory_telemetry": measure_memory_telemetry(device),
            }
            save_json_clean(out_path, payload)

            pre_h = pre_eval["headline"]
            post_h = post_eval["headline"]
            print(
                f"[exp7/7B seed={seed}] ({src_arm}) "
                f"Halluc(native): {pre_h['native_contradiction_hallucination_rate']:5.1f}% -> "
                f"{post_h['native_contradiction_hallucination_rate']:5.1f}% | "
                f"AbsF1(native): {pre_h['native_abstain_f1']:4.1f}% -> {post_h['native_abstain_f1']:5.1f}% | "
                f"TrueAssertSpec: {post_h['true_assert_strict_exact_pct']:4.1f}% "
                f"(falseAbs={post_h['true_assert_false_abstain_rate_pct']:4.1f}%) | "
                f"ID mean(L1..L3): {pre_h['mean_L1_L3_strict']:4.1f}% -> {post_h['mean_L1_L3_strict']:4.1f}%",
                flush=True,
            )
            del base_model, abs_model, post_cal_model
            clear_cache(device)

        done_b = [str(s) for s in seeds if str(s) in p7b["per_seed"]]
        if done_b:
            pre_hls = [p7b["per_seed"][s]["pre_abstention"]["headline"] for s in done_b]
            post_hls = [p7b["per_seed"][s]["post_abstention"]["headline"] for s in done_b]
            p7b["aggregated"] = {
                "pre_abstention_headline": aggregate_seed_metrics(pre_hls),
                "post_abstention_headline": aggregate_seed_metrics(post_hls),
            }
            abs_metrics = tuple(pre_hls[0].keys())
            p7b["paired_post_vs_pre"] = {
                mk: paired_rsi_vs_control_stats(
                    [p7b["per_seed"][s]["post_abstention"]["headline"][mk] for s in done_b],
                    [p7b["per_seed"][s]["pre_abstention"]["headline"][mk] for s in done_b],
                )
                for mk in abs_metrics
            }
            save_json_clean(out_path, payload)

    payload["total_runtime_sec"] = round(time.perf_counter() - t_global, 2)
    payload["final_memory_telemetry"] = measure_memory_telemetry(device)
    save_json_clean(out_path, payload)
    print(
        f"[exp7_genuine_rsi_and_abstention] {'SMOKE PASSED' if args.smoke else 'COMPLETED'} "
        f"-> {out_path.name} ({payload['total_runtime_sec']}s)",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Philosopher v2->v3 Exp7: Stepping-Stone Genuine RSI & Native Verify-Then-Abstain"
    )
    parser.add_argument("--part", type=str, default="all", choices=("rsi", "abstention", "all"))
    parser.add_argument("--preset", type=str, default="ar_12m_deltanet")
    parser.add_argument("--b0-ckpt-dir", type=str, default="checkpoints_v2/exp6")
    parser.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--rsi-arms", type=str, default=",".join(DEFAULT_RSI_ARMS))
    # Part 7A Stepping-Stone RSI options
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--steps-per-session", type=int, default=64)
    parser.add_argument("--challenges", type=int, default=160)
    parser.add_argument("--k-rollouts", type=int, default=16)
    parser.add_argument("--rollout-prompt-batch", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rsi-lr", type=float, default=8.0e-5)
    parser.add_argument("--residual-top-m", type=int, default=6)
    # Part 7B Verify-Then-Abstain options
    parser.add_argument("--abstention-steps", type=int, default=600)
    parser.add_argument("--abstention-lr", type=float, default=2.0e-4)
    parser.add_argument("--abstention-kl-beta", type=float, default=0.25)
    parser.add_argument("--cal-epochs", type=int, default=8)
    # Paths & execution flags
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints_v2/exp7")
    parser.add_argument("--out", type=str, default="results/exp7_genuine_rsi_and_abstention.json")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_exp7(args)


if __name__ == "__main__":
    main()
