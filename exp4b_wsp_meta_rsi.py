#!/usr/bin/env python3
"""Experiment 4b: Weight-Space Programming & Meta-Self-Improvement (WSP-MetaRSI).

Teaches the model:
  1. **What to improve itself on** (`SkillDiagnosisHead` over 8 canonical `SKILL_AXES`), AND
  2. **Weight-space programming** (`HyperLoRAEditor` synthesizing targeted bounded low-rank
     patches `(A, B_eff)` + per-layer selection gates in ONE forward pass).

Meta-trains strictly on L1 / ID-L2 failure episodes (zero OOD leakage!) with base weights
frozen, then evaluates BOTH ID skill-recovery AND strictly unseen OOD meta-generalization
(`ood_induce_v2` 2-op & `long_horizon_v2` 16-op errors) across 5 seeds [42,123,2026,777,999]
against 4 brutal falsification controls:
  - C0_untouched      : Untouched base checkpoint
  - B_grad_kstep      : Compute-matched inner-loop AdamW on exact same error traces
  - B_random_diag     : Same HyperLoRAEditor with random skill diagnosis (ablates "what to fix")
  - B_shuffled_delta  : Exact same-norm weight patch from a mismatched skill (causal patch test)
  - WSP_MetaRSI       : Full Self-Diagnosis + HyperLoRAEditor (with multi-round self-editing)
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch

from philosopher_v2.checkpoint import (
    load_model_from_checkpoint,
    save_checkpoint,
    save_json_clean,
)
from philosopher_v2.eval_bridge import aggregate_seed_metrics, resolve_device
from philosopher_v2.models import PhilosopherV2Model
from philosopher_v2.ood_benchmarks import (
    OOD_PARTITION_SEED,
    build_long_horizon_v2,
    build_ood_induce_v2,
    build_val_exam_v2,
    collect_banned_exam_prompts,
    generate_id_training_item,
)
from philosopher_v2.process_verifier import (
    SKILL_AXES,
    SKILL_TO_IDX,
    VerificationResult,
    verify_trace,
)
from philosopher_v2.rsi_algorithms import (
    collate_prompt_resp_batch,
    compute_sft_loss,
    encode_text_compat,
    evaluate_split_strict,
    format_response_text,
    get_pad_id,
    paired_rsi_vs_control_stats,
)
from philosopher_v2.weight_space_prog import (
    MetaEpisode,
    WSPConfig,
    WeightSpaceProgrammer,
    run_grad_kstep_control,
    shuffle_fast_deltas_control,
    verification_to_skill_targets,
)
from exp4_rsi_showdown import (
    DEFAULT_SEEDS,
    build_or_load_tokenizer,
    build_preset_config,
    generate_l1_bootstrap_pool,
    resolve_tokenizer_for_checkpoint,
    set_all_seeds,
    train_birth_checkpoint,
)


def _collect_error_and_win_traces(
    model: PhilosopherV2Model,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 32,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    trace_tier: str = "tier1",
) -> tuple[dict[str, list[tuple[dict[str, Any], VerificationResult]]], list[dict[str, Any]]]:
    """Runs greedy model rollouts and groups verified failure traces by canonical `skill_axis`."""
    model.eval()
    pad_id = get_pad_id(tokenizer, model)
    errs_by_skill: dict[str, list[tuple[dict[str, Any], VerificationResult]]] = defaultdict(list)
    wins: list[dict[str, Any]] = []

    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            p_seqs = [encode_text_compat(tokenizer, it["prompt"], add_bos=True, add_eos=False) for it in chunk]
            max_p = max(len(s[0]) for s in p_seqs)
            p_ids = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
            p_mod = (
                torch.zeros((len(chunk), max_p), dtype=torch.long, device=device)
                if p_seqs[0][1] is not None
                else None
            )
            for i, (pb, pm) in enumerate(p_seqs):
                p_ids[i, : len(pb)] = torch.tensor(pb, dtype=torch.long, device=device)
                if p_mod is not None and pm is not None:
                    p_mod[i, : len(pm)] = torch.tensor(pm, dtype=torch.long, device=device)

            gen = model.generate(
                p_ids,
                prompt_mod_ids=p_mod,
                tokenizer=tokenizer,
                num_samples=1,
                temperature=0.0,
                max_think_tokens=max_think_tokens,
                max_ans_tokens=max_ans_tokens,
                return_logprobs=False,
                return_confidence=False,
            )
            for i, it in enumerate(chunk):
                th = gen.think_texts[i][0]
                an = gen.ans_texts[i][0]
                res = verify_trace(
                    it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict", trace_tier=trace_tier
                )
                if res.accepted:
                    wins.append(
                        {
                            "prompt": it["prompt"],
                            "think": res.canonical_think,
                            "ans": res.pred_ans,
                            "resp_text": format_response_text(th, an),
                            "domain": it.get("domain", ""),
                        }
                    )
                else:
                    axis = res.skill_axis or "think_ans_align"
                    err_rec = {
                        "prompt": it["prompt"],
                        "think": th,
                        "ans": an,
                        "resp_text": format_response_text(th, an),
                        "gold_think": it["think"],
                        "gold_ans": it["ans"],
                        "domain": it.get("domain", ""),
                    }
                    errs_by_skill[axis].append((err_rec, res))
    return errs_by_skill, wins


def _build_meta_episodes_from_errors(
    errs_by_skill: dict[str, list[tuple[dict[str, Any], VerificationResult]]],
    wins: list[dict[str, Any]],
    keep_pool: Sequence[dict[str, Any]],
    rng: random.Random,
    *,
    n_episodes: int = 32,
    k_support: int = 4,
    k_eval: int = 6,
    k_keep: int = 6,
) -> list[MetaEpisode]:
    """Constructs disjoint `(err_support, gold_eval_same_skill, keep_unrelated)` MetaEpisodes."""
    valid_skills = [sk for sk, lst in errs_by_skill.items() if len(lst) >= 2]
    if not valid_skills:
        return []

    episodes: list[MetaEpisode] = []
    for ep_i in range(n_episodes):
        sk = valid_skills[ep_i % len(valid_skills)]
        pool = list(errs_by_skill[sk])
        rng.shuffle(pool)
        split = max(1, min(k_support, len(pool) // 2))
        sup = pool[:split]
        ev_raw = pool[split : split + k_eval] or pool[:split]

        err_records = [x[0] for x in sup]
        ver_results = [x[1] for x in sup]
        eval_records = [
            {"prompt": x[0]["prompt"], "think": x[0]["gold_think"], "ans": x[0]["gold_ans"]}
            for x in ev_raw
        ]
        # Keep records strictly from OTHER skills / domains to measure anti-forgetting!
        other_keep = [r for r in keep_pool if r.get("domain") != sup[0][0].get("domain")] or list(keep_pool)
        keep_records = rng.choices(other_keep, k=min(k_keep, len(other_keep)))
        win_sub = rng.sample(wins, min(k_support, len(wins))) if wins else None
        episodes.append(
            MetaEpisode(
                target_skill=sk,
                err_records=err_records,
                ver_results=ver_results,
                eval_records=eval_records,
                keep_records=keep_records,
                win_records=win_sub,
            )
        )
    return episodes


def _eval_episode_set(
    base_model: PhilosopherV2Model,
    wsp: WeightSpaceProgrammer,
    episodes: Sequence[MetaEpisode],
    tokenizer: Any,
    device: torch.device,
    *,
    batch_size: int = 16,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    trace_tier: str = "tier1",
    grad_k_steps: int = 3,
    grad_lr: float = 1.0e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluates all 5 controls (C0, B_grad, B_random_diag, B_shuffled_delta, WSP_MetaRSI)."""
    if not episodes:
        return {"n_episodes": 0}

    wsp.eval()
    base_model.eval()
    dev = torch.device(device)

    # Pre-synthesize WSP deltas and B_random_diag deltas + measure wall-clock ms/edit
    wsp_deltas: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
    rand_deltas: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
    diag_correct = 0
    diag_total = 0
    layer_gate_accum: dict[str, list[float]] = defaultdict(list)

    t_wsp_ms: list[float] = []
    t_grad_ms: list[float] = []
    ab_rng = random.Random(seed + 555)

    for ep in episodes:
        t0 = time.perf_counter()
        with torch.no_grad():
            d_wsp, info = wsp.synthesize_edit(
                base_model, ep.err_records, ep.ver_results, tokenizer, dev, win_records=ep.win_records
            )
        t_wsp_ms.append((time.perf_counter() - t0) * 1000.0)
        wsp_deltas.append(d_wsp)

        t_idx, t_valid = verification_to_skill_targets(ep.ver_results, dev)
        if t_valid.any():
            preds = info["skill_logits"][t_valid].argmax(dim=-1)
            diag_correct += int((preds == t_idx[t_valid]).sum().item())
            diag_total += int(t_valid.sum().item())
        for lname, gval in info["layer_gates"].items():
            layer_gate_accum[lname].append(float(gval))

        with torch.no_grad():
            d_rand, _ = wsp.synthesize_edit(
                base_model,
                ep.err_records,
                ep.ver_results,
                tokenizer,
                dev,
                win_records=ep.win_records,
                random_diag_ablation=True,
                ablation_rng=ab_rng,
            )
        rand_deltas.append(d_rand)

    shuf_deltas = shuffle_fast_deltas_control(wsp_deltas, seed=seed + 99)

    arm_names = ("C0_untouched", "B_grad_kstep", "B_random_diag", "B_shuffled_delta", "WSP_MetaRSI")
    acc_target: dict[str, list[float]] = {a: [] for a in arm_names}
    acc_keep: dict[str, list[float]] = {a: [] for a in arm_names}
    nll_target: dict[str, list[float]] = {a: [] for a in arm_names}
    nll_keep: dict[str, list[float]] = {a: [] for a in arm_names}

    def _score_model(m: PhilosopherV2Model, ep: MetaEpisode) -> tuple[float, float, float, float]:
        ev_sc = evaluate_split_strict(
            m, tokenizer, ep.eval_records, dev, batch_size=batch_size,
            max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, trace_tier=trace_tier,
        )["strict_exact_pct"]
        kp_sc = evaluate_split_strict(
            m, tokenizer, ep.keep_records, dev, batch_size=batch_size,
            max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, trace_tier=trace_tier,
        )["strict_exact_pct"]
        with torch.no_grad():
            ev_b = collate_prompt_resp_batch(ep.eval_records, tokenizer, m, dev)
            kp_b = collate_prompt_resp_batch(ep.keep_records, tokenizer, m, dev)
            _, ev_m = compute_sft_loss(m, ev_b, reg_loss_weight=0.0)
            _, kp_m = compute_sft_loss(m, kp_b, reg_loss_weight=0.0)
        return ev_sc, kp_sc, ev_m["nll"], kp_m["nll"]

    for i, ep in enumerate(episodes):
        # 1. C0_untouched
        ev_s, kp_s, ev_n, kp_n = _score_model(base_model, ep)
        acc_target["C0_untouched"].append(ev_s)
        acc_keep["C0_untouched"].append(kp_s)
        nll_target["C0_untouched"].append(ev_n)
        nll_keep["C0_untouched"].append(kp_n)

        # 2. B_grad_kstep (compute-matched standard backprop on gold-paired support records)
        grad_sup = [
            {"prompt": r["prompt"], "think": r["gold_think"], "ans": r["gold_ans"]}
            for r in ep.err_records
        ]
        t0 = time.perf_counter()
        m_grad = run_grad_kstep_control(base_model, grad_sup, tokenizer, dev, k_steps=grad_k_steps, lr=grad_lr)
        t_grad_ms.append((time.perf_counter() - t0) * 1000.0)
        ev_s, kp_s, ev_n, kp_n = _score_model(m_grad, ep)
        acc_target["B_grad_kstep"].append(ev_s)
        acc_keep["B_grad_kstep"].append(kp_s)
        nll_target["B_grad_kstep"].append(ev_n)
        nll_keep["B_grad_kstep"].append(kp_n)

        # 3-5. Delta-based arms (apply_fast_deltas_ -> score -> revert_fast_deltas_, zero permanent drift!)
        for arm_name, delta_dict in (
            ("B_random_diag", rand_deltas[i]),
            ("B_shuffled_delta", shuf_deltas[i]),
            ("WSP_MetaRSI", wsp_deltas[i]),
        ):
            base_model.apply_fast_deltas_(delta_dict, alpha=1.0)
            try:
                ev_s, kp_s, ev_n, kp_n = _score_model(base_model, ep)
            finally:
                base_model.revert_fast_deltas_()
            acc_target[arm_name].append(ev_s)
            acc_keep[arm_name].append(kp_s)
            nll_target[arm_name].append(ev_n)
            nll_keep[arm_name].append(kp_n)

    arms_out: dict[str, Any] = {}
    for a in arm_names:
        n_e = max(1, len(acc_target[a]))
        t_acc = sum(acc_target[a]) / n_e
        k_acc = sum(acc_keep[a]) / n_e
        t_nll = sum(nll_target[a]) / n_e
        k_nll = sum(nll_keep[a]) / n_e
        arms_out[a] = {
            "target_strict_exact_pct": round(t_acc, 2),
            "keep_strict_exact_pct": round(k_acc, 2),
            "target_nll": round(t_nll, 4),
            "keep_nll": round(k_nll, 4),
            "target_nll_gain_vs_C0": round((sum(nll_target["C0_untouched"]) / n_e) - t_nll, 4),
            "keep_forgetting_nll_vs_C0": round(k_nll - (sum(nll_keep["C0_untouched"]) / n_e), 4),
        }

    return {
        "n_episodes": len(episodes),
        "diagnosis_acc_pct": round(100.0 * diag_correct / max(1, diag_total), 2),
        "wsp_edit_ms": round(sum(t_wsp_ms) / max(1, len(t_wsp_ms)), 2),
        "grad_kstep_ms": round(sum(t_grad_ms) / max(1, len(t_grad_ms)), 2),
        "mean_layer_gates": {
            k: round(sum(v) / max(1, len(v)), 5) for k, v in sorted(layer_gate_accum.items())
        },
        "arms": arms_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4b: Weight-Space Programming & Meta-Self-Improvement.")
    parser.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--arch-preset", type=str, default="ar_1_5m")
    parser.add_argument("--tokenizer-mode", type=str, default="superbpe_op_atomic")
    parser.add_argument("--tokenizer-path", type=str, default="", help="Matching tokenizer JSON when loading --backbone-checkpoint.")
    parser.add_argument("--backbone-checkpoint", type=str, default="", help="Optional path/template ({seed}) to starting checkpoint.")
    parser.add_argument("--trace-tier", type=str, default="tier1", choices=["tier1", "tier2"])
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--meta-steps", type=int, default=120)
    parser.add_argument("--episodes-per-step", type=int, default=2)
    parser.add_argument("--grad-k-steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=str, default="results/exp4b_wsp_meta_rsi.json")
    args = parser.parse_args()

    device = resolve_device(args.device)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.smoke:
        seeds = seeds[:1]
        args.meta_steps = 4
        args.episodes_per_step = 1
        args.batch_size = 8

    out_path = Path(args.out)
    ckpt_dir = Path("checkpoints_v2/exp4b")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok_path = ckpt_dir / f"tokenizer_{args.tokenizer_mode}.json"

    banned = collect_banned_exam_prompts(".")
    val_exam = build_val_exam_v2(n_per_level=8 if args.smoke else 60, trace_tier=args.trace_tier, repo_root=".")
    ood_induce = build_ood_induce_v2(
        n_2op=12 if args.smoke else 90, n_3op=6 if args.smoke else 60, n_4op=6 if args.smoke else 30, trace_tier=args.trace_tier
    )
    long_horizon = build_long_horizon_v2(
        n_per_horizon=8 if args.smoke else 60, horizons=(16,), trace_tier=args.trace_tier
    )
    max_th_tok = 8 if args.smoke else (64 if args.trace_tier == "tier2" else 28)
    max_an_tok = 6 if args.smoke else 12

    payload: dict[str, Any] = {}
    if args.resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    payload.setdefault("experiment", "exp4b_wsp_meta_rsi")
    payload["config"] = {
        "seeds": seeds,
        "arch_preset": args.arch_preset,
        "tokenizer_mode": args.tokenizer_mode,
        "lora_rank": args.lora_rank,
        "meta_steps": args.meta_steps,
        "episodes_per_step": args.episodes_per_step,
        "grad_k_steps": args.grad_k_steps,
        "smoke": args.smoke,
        "device": str(device),
    }
    payload.setdefault("per_seed", {})

    for seed in seeds:
        s_key = str(seed)
        if args.resume and s_key in payload["per_seed"]:
            continue

        set_all_seeds(seed)
        rng = random.Random(seed + 4242)
        boot_pool = generate_l1_bootstrap_pool(seed, 80 if args.smoke else 1500, args.trace_tier, banned)
        # Load starting backbone checkpoint (preferring --backbone-checkpoint or exp4 birth_seed{s})
        ext_path = args.backbone_checkpoint.format(seed=seed) if args.backbone_checkpoint else ""
        exp4_birth = Path(f"checkpoints_v2/exp4/birth_seed{seed}.pt")
        chosen_ckpt = Path(ext_path) if (ext_path and Path(ext_path).exists()) else (exp4_birth if (exp4_birth.exists() and not args.smoke) else None)
        if chosen_ckpt is not None:
            tokenizer = resolve_tokenizer_for_checkpoint(
                chosen_ckpt, args.tokenizer_path, args.tokenizer_mode, tok_path, boot_pool
            )
            base_model, model_cfg, _ = load_model_from_checkpoint(chosen_ckpt, map_location=device)
            assert tokenizer.vocab_size == model_cfg.vocab_size and tokenizer.mod_vocab_size == model_cfg.mod_vocab_size
        else:
            tokenizer = build_or_load_tokenizer(args.tokenizer_mode, tok_path, boot_pool)
            model_cfg = build_preset_config(args.arch_preset, tokenizer, smoke=args.smoke)
            base_model, _ = train_birth_checkpoint(
                model_cfg,
                tokenizer,
                boot_pool,
                seed,
                device,
                birth_steps=8 if args.smoke else 350,
                batch_size=args.batch_size,
            )

        # Collect strictly ID L1 + L2 failure traces for meta-training (ZERO OOD!)
        id_probe_pool = [
            generate_id_training_item(rng, lv, trace_tier=args.trace_tier, banned_prompts=banned, seed=OOD_PARTITION_SEED)
            for lv in (1, 2)
            for _ in range(16 if args.smoke else 240)
        ]
        id_errs, id_wins = _collect_error_and_win_traces(
            base_model, tokenizer, id_probe_pool, device, batch_size=args.batch_size, max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, trace_tier=args.trace_tier
        )
        meta_train_eps = _build_meta_episodes_from_errors(
            id_errs, id_wins, boot_pool, rng, n_episodes=6 if args.smoke else 48, k_support=3 if args.smoke else 4, k_eval=4 if args.smoke else 6
        )

        # Disjoint ID validation episodes (from val_exam_v2 L1/L2)
        val_flat = val_exam["1"] + val_exam["2"]
        val_errs, val_wins = _collect_error_and_win_traces(
            base_model, tokenizer, val_flat, device, batch_size=args.batch_size, max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, trace_tier=args.trace_tier
        )
        id_eval_eps = _build_meta_episodes_from_errors(
            val_errs, val_wins, boot_pool, rng, n_episodes=3 if args.smoke else 16, k_support=2 if args.smoke else 4, k_eval=3 if args.smoke else 6
        )

        # Strictly unseen OOD meta-generalization episodes (OOD-2op induce + 16-op long-horizon)
        ood_pool = ood_induce["ood_2op"] + long_horizon["py_16op"] + long_horizon["story_16op"]
        ood_errs, ood_wins = _collect_error_and_win_traces(
            base_model, tokenizer, ood_pool, device, batch_size=args.batch_size, max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, trace_tier=args.trace_tier
        )
        ood_eval_eps = _build_meta_episodes_from_errors(
            ood_errs, ood_wins, boot_pool, rng, n_episodes=3 if args.smoke else 16, k_support=2 if args.smoke else 4, k_eval=3 if args.smoke else 6
        )

        # Build & meta-train WeightSpaceProgrammer (base_model weights strictly frozen!)
        wsp_cfg = WSPConfig(
            d_model=model_cfg.d_model,
            lora_rank=args.lora_rank,
            hidden_dim=min(128, model_cfg.d_model),
            bottleneck_dim=16 if not args.smoke else 8,
        )
        wsp = WeightSpaceProgrammer(base_model, wsp_cfg).to(device)
        wsp_opt = torch.optim.AdamW(wsp.parameters(), lr=wsp_cfg.meta_lr, weight_decay=wsp_cfg.meta_weight_decay)

        t0 = time.time()
        meta_curve: list[dict[str, float]] = []
        for step in range(args.meta_steps):
            if not meta_train_eps:
                break
            ep_batch = rng.choices(meta_train_eps, k=args.episodes_per_step)
            m_step = wsp.meta_train_step(base_model, ep_batch, tokenizer, device, wsp_opt)
            if step in (0, args.meta_steps - 1) or (step + 1) % max(1, args.meta_steps // 6) == 0:
                meta_curve.append({"step": step + 1, **m_step})
        meta_secs = round(time.time() - t0, 2)

        # Save WeightSpaceProgrammer checkpoint safely under gitignored checkpoints_v2/exp4b/
        wsp_ckpt = ckpt_dir / f"wsp_programmer_seed{seed}.pt"
        save_checkpoint(
            wsp_ckpt,
            wsp,
            {"wsp_config": wsp_cfg, "base_arch": args.arch_preset},
            metadata={"experiment": "exp4b_wsp_meta_rsi", "seed": seed, "wsp_params": wsp.count_parameters()},
        )

        # Evaluate all 5 controls on BOTH ID recovery AND unseen OOD meta-generalization
        id_results = _eval_episode_set(
            base_model, wsp, id_eval_eps, tokenizer, device,
            batch_size=args.batch_size, max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, trace_tier=args.trace_tier,
            grad_k_steps=args.grad_k_steps, seed=seed,
        )
        ood_results = _eval_episode_set(
            base_model, wsp, ood_eval_eps, tokenizer, device,
            batch_size=args.batch_size, max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, trace_tier=args.trace_tier,
            grad_k_steps=args.grad_k_steps, seed=seed + 100,
        )

        payload["per_seed"][s_key] = {
            "base_param_count": base_model.count_parameters(),
            "wsp_param_count": wsp.count_parameters(),
            "wsp_overhead_pct": round(100.0 * wsp.count_parameters() / max(1, base_model.count_parameters()), 2),
            "meta_train_seconds": meta_secs,
            "meta_train_curve": meta_curve,
            "id_recovery": id_results,
            "ood_meta_generalization": ood_results,
        }
        id_w = id_results.get("arms", {}).get("WSP_MetaRSI", {})
        id_c = id_results.get("arms", {}).get("C0_untouched", {})
        id_g = id_results.get("arms", {}).get("B_grad_kstep", {})
        ood_w = ood_results.get("arms", {}).get("WSP_MetaRSI", {})
        ood_c = ood_results.get("arms", {}).get("C0_untouched", {})
        print(
            f"[exp4b seed={seed}] ({meta_secs}s, wsp={wsp.count_parameters()}p) "
            f"ID diag={id_results.get('diagnosis_acc_pct',0):.1f}% "
            f"WSP/C0/Grad acc={id_w.get('target_strict_exact_pct',0):.1f}/{id_c.get('target_strict_exact_pct',0):.1f}/{id_g.get('target_strict_exact_pct',0):.1f}% "
            f"NLLgain={id_w.get('target_nll_gain_vs_C0',0):+.3f} | "
            f"OOD diag={ood_results.get('diagnosis_acc_pct',0):.1f}% "
            f"WSP/C0 acc={ood_w.get('target_strict_exact_pct',0):.1f}/{ood_c.get('target_strict_exact_pct',0):.1f}% "
            f"NLLgain={ood_w.get('target_nll_gain_vs_C0',0):+.3f}",
            flush=True,
        )
        save_json_clean(out_path, payload)

    # Cross-seed aggregation & paired falsification tests
    id_runs = [payload["per_seed"][str(s)]["id_recovery"] for s in seeds if payload["per_seed"][str(s)]["id_recovery"].get("n_episodes", 0) > 0]
    ood_runs = [payload["per_seed"][str(s)]["ood_meta_generalization"] for s in seeds if payload["per_seed"][str(s)]["ood_meta_generalization"].get("n_episodes", 0) > 0]

    payload["aggregated"] = {
        "id_recovery": aggregate_seed_metrics(id_runs) if id_runs else {},
        "ood_meta_generalization": aggregate_seed_metrics(ood_runs) if ood_runs else {},
    }

    # Paired stats: WSP_MetaRSI vs each of the 4 controls (on NLL gain and strict accuracy)
    paired_tests: dict[str, Any] = {}
    for regime_name, runs_list in (("id_recovery", id_runs), ("ood_meta_generalization", ood_runs)):
        if not runs_list:
            continue
        paired_tests[regime_name] = {}
        for ctrl in ("C0_untouched", "B_grad_kstep", "B_random_diag", "B_shuffled_delta"):
            wsp_nll_gain = [r["arms"]["WSP_MetaRSI"]["target_nll_gain_vs_C0"] for r in runs_list]
            ctrl_nll_gain = [r["arms"][ctrl]["target_nll_gain_vs_C0"] for r in runs_list]
            wsp_acc = [r["arms"]["WSP_MetaRSI"]["target_strict_exact_pct"] for r in runs_list]
            ctrl_acc = [r["arms"][ctrl]["target_strict_exact_pct"] for r in runs_list]
            paired_tests[regime_name][f"WSP_vs_{ctrl}"] = {
                "target_nll_gain": paired_rsi_vs_control_stats(wsp_nll_gain, ctrl_nll_gain),
                "target_strict_exact": paired_rsi_vs_control_stats(wsp_acc, ctrl_acc),
            }
    payload["paired_falsification_tests"] = paired_tests
    save_json_clean(out_path, payload)
    print(f"[exp4b_wsp_meta_rsi] Completed cleanly -> {args.out}")


if __name__ == "__main__":
    main()
