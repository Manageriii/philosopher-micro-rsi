#!/usr/bin/env python3
"""Experiment 8: True Targeted Weight-Space Programming v2.0 (ContrastiveSkillHyperLoRA).

Directly targets Unsolved Problem #3 from Experiment 4b (`exp4b`):
  - Replaces `exp4b`'s diagnosis-bypassing generic low-norm MLP (`||dW||_F ~= 0.028`,
    `0.00%` greedy flips, `B_random_diag` tie `p=1.00`, `B_shuffled_delta` tie `p=0.31`)
    with `ContrastiveSkillHyperLoRA` (`philosopher_v2/wsp_v2.py`):
      1. `M = 8` dedicated rank-`r` (`r = 8`) skill-basis LoRA adapters explicitly
         routed by `SkillDiagnosisHeadV2`'s predicted `p_skill`,
      2. Skill-FiLM-gated 1-step error-gradient sketches + win/fail contrast residual
         (gold-free at edit time, MPS-safe without `torch.func`, capped `<= 25%` norm),
      3. Relaxed `max_edit_norm = 1.25` + keep-set reverse-KL anchor,
      4. Explicit neutral-bounded contrastive specificity meta-loss against both
         wrong-diagnosis (`B_random_diag`) and cross-skill (`B_shuffled_delta`) patches,
      5. 1-round vs 2-round iterative self-editing (`theta -> +dW_1 -> +dW_1 + a2*dW_2`).

Evaluates across 5 seeds `[42, 123, 2026, 777, 999]` on `1.5M` (direct apples-to-apples
vs `exp4b` using `checkpoints_v2/exp4/birth_seed*.pt`) and optionally `12M`
(`checkpoints_v2/exp6/rsi_B0_sat_seed*.pt`) against ALL brutal falsification controls:
  - `C0_untouched`
  - `B_grad_kstep`     (3-step AdamW on gold-paired support records)
  - `B_random_diag`    (norm-matched uniform random permutation of `p_skill`)
  - `B_shuffled_delta` (100% strictly cross-skill donor patch, same norm distribution)
  - `WSP_v2_Targeted`  (1-round targeted edit, gold-free at synthesis time)
  - `WSP_v2_2Round`    (2-round iterative self-edit, gold-free at synthesis time)
"""

from __future__ import annotations

import argparse
import json
import math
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
    normalize_prompt,
)
from philosopher_v2.process_verifier import (
    SKILL_AXES,
    VerificationResult,
    verify_trace,
)
from philosopher_v2.rsi_algorithms import (
    collate_prompt_resp_batch,
    compute_sft_loss,
    encode_text_compat,
    evaluate_split_strict,
    get_pad_id,
    paired_rsi_vs_control_stats,
)
from philosopher_v2.weight_space_prog import (
    MetaEpisode,
    run_grad_kstep_control,
    verification_to_skill_targets,
)
from philosopher_v2.wsp_v2 import (
    TargetedWeightSpaceProgrammer,
    WSPv2Config,
    compute_fast_delta_frob_stats,
    compute_grad_kstep_weight_delta_norm,
    format_aligned_response_text,
    shuffle_fast_deltas_cross_skill,
    synthesize_two_round_edit,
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


ALL_ARMS: tuple[str, ...] = (
    "C0_untouched",
    "B_grad_kstep",
    "B_random_diag",
    "B_shuffled_delta",
    "WSP_v2_Targeted",
    "WSP_v2_2Round",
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
    """Runs greedy rollouts and groups verified failures by canonical `skill_axis`."""
    model.eval()
    pad_id = get_pad_id(tokenizer, model)
    errs_by_skill: dict[str, list[tuple[dict[str, Any], VerificationResult]]] = defaultdict(list)
    wins: list[dict[str, Any]] = []

    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            p_seqs = [
                encode_text_compat(tokenizer, it["prompt"], add_bos=True, add_eos=False)
                for it in chunk
            ]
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
                    it["prompt"],
                    th,
                    an,
                    known_gold=it.get("ans"),
                    mode="process_strict",
                    trace_tier=trace_tier,
                )
                if res.accepted:
                    wins.append(
                        {
                            "prompt": it["prompt"],
                            "think": res.canonical_think,
                            "ans": res.pred_ans,
                            "resp_text": format_aligned_response_text(th, an),
                            "domain": it.get("domain", ""),
                        }
                    )
                else:
                    axis = res.skill_axis or "think_ans_align"
                    err_rec = {
                        "prompt": it["prompt"],
                        "think": th,
                        "ans": an,
                        "resp_text": format_aligned_response_text(th, an),
                        "gold_think": it["think"],
                        "gold_ans": it["ans"],
                        "domain": it.get("domain", ""),
                    }
                    errs_by_skill[axis].append((err_rec, res))
    return errs_by_skill, wins


def _build_strictly_disjoint_episodes(
    errs_by_skill: dict[str, list[tuple[dict[str, Any], VerificationResult]]],
    wins: list[dict[str, Any]],
    keep_pool: Sequence[dict[str, Any]],
    rng: random.Random,
    *,
    n_episodes: int = 32,
    k_support: int = 4,
    k_eval: int = 6,
    k_keep: int = 6,
    strict_other_domain_keep: bool = True,
) -> list[MetaEpisode]:
    """Constructs strictly prompt-disjoint `(support_errs, heldout_eval, keep)` episodes."""
    # Deduplicate prompts within each skill bucket first so support/eval can never share a prompt
    dedup_by_skill: dict[str, list[tuple[dict[str, Any], VerificationResult]]] = {}
    for sk, lst in errs_by_skill.items():
        seen: set[str] = set()
        uniq: list[tuple[dict[str, Any], VerificationResult]] = []
        for rec, vr in lst:
            np = normalize_prompt(rec["prompt"])
            if np not in seen:
                seen.add(np)
                uniq.append((rec, vr))
        if len(uniq) >= 2:
            dedup_by_skill[sk] = uniq

    valid_skills = sorted(dedup_by_skill.keys())
    if not valid_skills:
        return []

    episodes: list[MetaEpisode] = []
    for ep_i in range(n_episodes):
        sk = valid_skills[ep_i % len(valid_skills)]
        pool = list(dedup_by_skill[sk])
        rng.shuffle(pool)
        split = max(1, min(k_support, len(pool) // 2))
        sup = pool[:split]
        ev_raw = pool[split : split + k_eval]
        assert len(ev_raw) >= 1, f"Empty held-out eval split for skill {sk}"

        sup_prompts = {normalize_prompt(x[0]["prompt"]) for x in sup}
        ev_prompts = {normalize_prompt(x[0]["prompt"]) for x in ev_raw}
        assert not (sup_prompts & ev_prompts), "Support/eval prompt overlap detected"

        err_records = [x[0] for x in sup]
        ver_results = [x[1] for x in sup]
        eval_records = [
            {
                "prompt": x[0]["prompt"],
                "think": x[0]["gold_think"],
                "ans": x[0]["gold_ans"],
                "resp_text": format_aligned_response_text(x[0]["gold_think"], x[0]["gold_ans"]),
            }
            for x in ev_raw
        ]
        dom0 = sup[0][0].get("domain")
        if strict_other_domain_keep:
            keep_cands = [r for r in keep_pool if r.get("domain") != dom0] or list(keep_pool)
            keep_raw = rng.choices(keep_cands, k=min(k_keep, len(keep_cands)))
        else:
            # 75% other-domain + 25% all-domain mastered L1 during meta-training
            other = [r for r in keep_pool if r.get("domain") != dom0] or list(keep_pool)
            n_other = max(1, int(round(0.75 * k_keep)))
            n_any = max(0, k_keep - n_other)
            keep_raw = rng.choices(other, k=min(n_other, len(other)))
            if n_any > 0 and keep_pool:
                keep_raw.extend(rng.choices(keep_pool, k=min(n_any, len(keep_pool))))
        keep_records = [
            {
                "prompt": r["prompt"],
                "think": r["think"],
                "ans": r["ans"],
                "resp_text": format_aligned_response_text(r["think"], r["ans"]),
                "domain": r.get("domain", ""),
            }
            for r in keep_raw
        ]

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


def _sample_distinct_skill_episodes(
    episodes: Sequence[MetaEpisode],
    k: int,
    rng: random.Random,
) -> list[MetaEpisode]:
    """Stratified sampler ensuring every meta-batch mixes distinct skills for contrastive loss."""
    by_skill: dict[str, list[MetaEpisode]] = defaultdict(list)
    for ep in episodes:
        by_skill[ep.target_skill].append(ep)
    skills = list(by_skill.keys())
    if not skills:
        return []
    rng.shuffle(skills)
    chosen: list[MetaEpisode] = []
    for idx in range(k):
        sk = skills[idx % len(skills)]
        chosen.append(rng.choice(by_skill[sk]))
    return chosen


def _eval_episode_set(
    base_model: PhilosopherV2Model,
    wsp: TargetedWeightSpaceProgrammer,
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
    """Evaluates all 6 arms (C0, B_grad, B_random_diag, B_shuffled_delta, WSP_v2_Targeted, WSP_v2_2Round)."""
    if not episodes:
        return {"n_episodes": 0}

    wsp.eval()
    base_model.eval()
    dev = torch.device(device)
    pad_id = get_pad_id(tokenizer, base_model)

    wsp_deltas: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
    wsp2_deltas: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
    rand_deltas: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
    target_skills: list[str] = [ep.target_skill for ep in episodes]

    diag_correct = 0
    diag_total = 0
    ep_diag_correct = 0
    layer_gate_accum: dict[str, list[float]] = defaultdict(list)
    frob_by_arm: dict[str, list[float]] = defaultdict(list)

    t_wsp_ms: list[float] = []
    t_wsp2_ms: list[float] = []
    t_grad_ms: list[float] = []
    round2_triggers = 0
    ab_rng = random.Random(seed + 555)

    for ep in episodes:
        # 1. Live 1-round WSP_v2 edit synthesis (strictly gold-free!)
        t0 = time.perf_counter()
        with torch.no_grad():
            d_wsp, info = wsp.synthesize_edit(
                base_model, ep.err_records, ep.ver_results, tokenizer, dev, win_records=ep.win_records
            )
        t_wsp_ms.append((time.perf_counter() - t0) * 1000.0)
        wsp_deltas.append(d_wsp)
        frob_by_arm["WSP_v2_Targeted"].append(float(info["mean_layer_frob_norm"]))

        t_idx, t_valid = verification_to_skill_targets(ep.ver_results, dev)
        if t_valid.any():
            preds = info["skill_logits"][t_valid].argmax(dim=-1)
            diag_correct += int((preds == t_idx[t_valid]).sum().item())
            diag_total += int(t_valid.sum().item())
        if info["top_diagnosed_skill"] == ep.target_skill:
            ep_diag_correct += 1
        for lname, gval in info["layer_gates"].items():
            layer_gate_accum[lname].append(float(gval))

        # 2. Live 2-round iterative self-edit (re-rollout support under theta + dW_1 -> synthesize dW_2)
        t0 = time.perf_counter()
        d_wsp2, r2_info = synthesize_two_round_edit(
            wsp,
            base_model,
            ep,
            tokenizer,
            dev,
            first_round_delta=d_wsp,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            trace_tier=trace_tier,
            verify_fn=verify_trace,
            encode_fn=encode_text_compat,
            pad_id=pad_id,
        )
        t_wsp2_ms.append(t_wsp_ms[-1] + (time.perf_counter() - t0) * 1000.0)
        wsp2_deltas.append(d_wsp2)
        frob_by_arm["WSP_v2_2Round"].append(float(r2_info["mean_layer_frob"]))
        if r2_info["round2_triggered"]:
            round2_triggers += 1

        # 3. B_random_diag control (norm-matched random permutation of p_skill, identical error signals!)
        with torch.no_grad():
            d_rand, rand_info = wsp.synthesize_edit(
                base_model,
                ep.err_records,
                ep.ver_results,
                tokenizer,
                dev,
                win_records=ep.win_records,
                random_diag_ablation=True,
                ablation_rng=ab_rng,
                precomputed_signals=info["precomputed_signals"],
            )
        rand_deltas.append(d_rand)
        frob_by_arm["B_random_diag"].append(float(rand_info["mean_layer_frob_norm"]))

    # 4. B_shuffled_delta control (100% strictly cross-skill donor patch whenever >=2 skills exist!)
    shuf_deltas, cross_skill_rate = shuffle_fast_deltas_cross_skill(
        wsp_deltas, target_skills, seed=seed + 99
    )
    for d_sh in shuf_deltas:
        frob_by_arm["B_shuffled_delta"].append(compute_fast_delta_frob_stats(d_sh)["mean_layer_frob"])

    acc_target: dict[str, list[float]] = {a: [] for a in ALL_ARMS}
    acc_keep: dict[str, list[float]] = {a: [] for a in ALL_ARMS}
    nll_target: dict[str, list[float]] = {a: [] for a in ALL_ARMS}
    nll_keep: dict[str, list[float]] = {a: [] for a in ALL_ARMS}

    def _score_model(m: PhilosopherV2Model, ep: MetaEpisode) -> tuple[float, float, float, float]:
        ev_sc = evaluate_split_strict(
            m,
            tokenizer,
            ep.eval_records,
            dev,
            batch_size=batch_size,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            trace_tier=trace_tier,
        )["strict_exact_pct"]
        kp_sc = evaluate_split_strict(
            m,
            tokenizer,
            ep.keep_records,
            dev,
            batch_size=batch_size,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            trace_tier=trace_tier,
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

        # 2. B_grad_kstep (oracle-support 3-step AdamW on aligned gold-paired support records)
        grad_sup = [
            {
                "prompt": r["prompt"],
                "think": r["gold_think"],
                "ans": r["gold_ans"],
                "resp_text": format_aligned_response_text(r["gold_think"], r["gold_ans"]),
            }
            for r in ep.err_records
        ]
        t0 = time.perf_counter()
        m_grad = run_grad_kstep_control(
            base_model, grad_sup, tokenizer, dev, k_steps=grad_k_steps, lr=grad_lr
        )
        t_grad_ms.append((time.perf_counter() - t0) * 1000.0)
        frob_by_arm["B_grad_kstep"].append(compute_grad_kstep_weight_delta_norm(base_model, m_grad))
        ev_s, kp_s, ev_n, kp_n = _score_model(m_grad, ep)
        acc_target["B_grad_kstep"].append(ev_s)
        acc_keep["B_grad_kstep"].append(kp_s)
        nll_target["B_grad_kstep"].append(ev_n)
        nll_keep["B_grad_kstep"].append(kp_n)
        del m_grad
        if dev.type == "mps":
            torch.mps.empty_cache()

        # 3-6. Delta-based arms (apply -> score -> revert, guaranteed 0.0 permanent drift!)
        for arm_name, delta_dict in (
            ("B_random_diag", rand_deltas[i]),
            ("B_shuffled_delta", shuf_deltas[i]),
            ("WSP_v2_Targeted", wsp_deltas[i]),
            ("WSP_v2_2Round", wsp2_deltas[i]),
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

    n_e = max(1, len(episodes))
    c0_t_nll = sum(nll_target["C0_untouched"]) / n_e
    c0_k_nll = sum(nll_keep["C0_untouched"]) / n_e
    c0_k_acc = sum(acc_keep["C0_untouched"]) / n_e

    arms_out: dict[str, Any] = {}
    for a in ALL_ARMS:
        t_acc = sum(acc_target[a]) / n_e
        k_acc = sum(acc_keep[a]) / n_e
        t_nll = sum(nll_target[a]) / n_e
        k_nll = sum(nll_keep[a]) / n_e
        arm_frobs = frob_by_arm.get(a, [])
        arms_out[a] = {
            "target_strict_exact_pct": round(t_acc, 2),
            "keep_strict_exact_pct": round(k_acc, 2),
            "keep_forgetting_pp_vs_C0": round(k_acc - c0_k_acc, 2),
            "target_nll": round(t_nll, 4),
            "keep_nll": round(k_nll, 4),
            "target_nll_gain_vs_C0": round(c0_t_nll - t_nll, 4),
            "keep_forgetting_nll_vs_C0": round(k_nll - c0_k_nll, 4),
            "mean_layer_frob_norm": round(sum(arm_frobs) / len(arm_frobs), 5) if arm_frobs else 0.0,
        }

    skill_counts: dict[str, int] = defaultdict(int)
    for sk in target_skills:
        skill_counts[sk] += 1

    return {
        "n_episodes": len(episodes),
        "distinct_skills": len(skill_counts),
        "skill_episode_counts": dict(sorted(skill_counts.items())),
        "shuffled_cross_skill_rate_pct": cross_skill_rate,
        "diagnosis_acc_pct": round(100.0 * diag_correct / max(1, diag_total), 2),
        "episode_diagnosis_acc_pct": round(100.0 * ep_diag_correct / max(1, len(episodes)), 2),
        "round2_trigger_rate_pct": round(100.0 * round2_triggers / max(1, len(episodes)), 2),
        "wsp_edit_ms": round(sum(t_wsp_ms) / max(1, len(t_wsp_ms)), 2),
        "wsp_2round_ms": round(sum(t_wsp2_ms) / max(1, len(t_wsp2_ms)), 2),
        "grad_kstep_ms": round(sum(t_grad_ms) / max(1, len(t_grad_ms)), 2),
        "mean_layer_gates": {
            k: round(sum(v) / max(1, len(v)), 5) for k, v in sorted(layer_gate_accum.items())
        },
        "arms": arms_out,
    }


def _resolve_scale_checkpoint(scale: str, seed: int) -> tuple[Path | None, Path | None, str]:
    """Resolves canonical checkpoint & tokenizer paths for `1.5m` or `12m`."""
    if scale == "1.5m":
        ckpt = Path(f"checkpoints_v2/exp4/birth_seed{seed}.pt")
        tok = Path("checkpoints_v2/exp3/tokenizer_superbpe_op_atomic.json")
        return (ckpt if ckpt.exists() else None), (tok if tok.exists() else None), "ar_1_5m_deltanet"
    if scale == "12m":
        ckpt = Path(f"checkpoints_v2/exp6/rsi_B0_sat_seed{seed}.pt")
        tok = Path("checkpoints_v2/exp6/tokenizer_superbpe_op_atomic.json")
        return (ckpt if ckpt.exists() else None), (tok if tok.exists() else None), "ar_12m_deltanet"
    raise ValueError(f"Unsupported scale {scale!r}; expected '1.5m' or '12m'")


def _compute_paired_falsification_suite(
    per_seed: dict[str, Any], seeds: Sequence[int]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Aggregates multi-seed metrics, runs paired Student-t tests, and evaluates honest verdict."""
    id_runs = [
        per_seed[str(s)]["id_recovery"]
        for s in seeds
        if str(s) in per_seed and per_seed[str(s)]["id_recovery"].get("n_episodes", 0) > 0
    ]
    ood_runs = [
        per_seed[str(s)]["ood_meta_generalization"]
        for s in seeds
        if str(s) in per_seed and per_seed[str(s)]["ood_meta_generalization"].get("n_episodes", 0) > 0
    ]

    aggregated = {
        "id_recovery": aggregate_seed_metrics(id_runs) if id_runs else {},
        "ood_meta_generalization": aggregate_seed_metrics(ood_runs) if ood_runs else {},
    }

    paired_tests: dict[str, Any] = {}
    verdict: dict[str, Any] = {}
    for regime_name, runs_list in (("id_recovery", id_runs), ("ood_meta_generalization", ood_runs)):
        if not runs_list:
            continue
        paired_tests[regime_name] = {}
        for focal in ("WSP_v2_Targeted", "WSP_v2_2Round"):
            controls = ("C0_untouched", "B_grad_kstep", "B_random_diag", "B_shuffled_delta")
            if focal == "WSP_v2_2Round":
                controls = controls + ("WSP_v2_Targeted",)
            for ctrl in controls:
                f_nll = [r["arms"][focal]["target_nll_gain_vs_C0"] for r in runs_list]
                c_nll = [r["arms"][ctrl]["target_nll_gain_vs_C0"] for r in runs_list]
                f_acc = [r["arms"][focal]["target_strict_exact_pct"] for r in runs_list]
                c_acc = [r["arms"][ctrl]["target_strict_exact_pct"] for r in runs_list]
                f_keep = [r["arms"][focal]["keep_strict_exact_pct"] for r in runs_list]
                c_keep = [r["arms"][ctrl]["keep_strict_exact_pct"] for r in runs_list]
                paired_tests[regime_name][f"{focal}_vs_{ctrl}"] = {
                    "target_nll_gain": paired_rsi_vs_control_stats(f_nll, c_nll),
                    "target_strict_exact": paired_rsi_vs_control_stats(f_acc, c_acc),
                    "keep_strict_exact": paired_rsi_vs_control_stats(f_keep, c_keep),
                }

        # Honest falsification gate for WSP_v2_Targeted on this regime
        pt = paired_tests[regime_name]
        wsp_flips = [r["arms"]["WSP_v2_Targeted"]["target_strict_exact_pct"] for r in runs_list]
        wsp2_flips = [r["arms"]["WSP_v2_2Round"]["target_strict_exact_pct"] for r in runs_list]
        wsp_forg = [r["arms"]["WSP_v2_Targeted"]["keep_forgetting_pp_vs_C0"] for r in runs_list]
        grad_forg = [r["arms"]["B_grad_kstep"]["keep_forgetting_pp_vs_C0"] for r in runs_list]

        beats_c0 = pt["WSP_v2_Targeted_vs_C0_untouched"]["target_nll_gain"]["beats_control_rigorously"]
        beats_rand = pt["WSP_v2_Targeted_vs_B_random_diag"]["target_nll_gain"]["beats_control_rigorously"]
        beats_shuf = pt["WSP_v2_Targeted_vs_B_shuffled_delta"]["target_nll_gain"]["beats_control_rigorously"]
        positive_flips = bool(all(v > 0.0 for v in wsp_flips)) and (sum(wsp_flips) / len(wsp_flips) > 0.0)
        less_forgetting = (sum(wsp_forg) / len(wsp_forg)) > (sum(grad_forg) / len(grad_forg))

        verdict[regime_name] = {
            "n_seeds": len(runs_list),
            "beats_C0_nll_rigorously": beats_c0,
            "beats_B_random_diag_nll_rigorously": beats_rand,
            "beats_B_shuffled_delta_nll_rigorously": beats_shuf,
            "mean_wsp1_greedy_flip_pct": round(sum(wsp_flips) / len(wsp_flips), 2),
            "mean_wsp2_greedy_flip_pct": round(sum(wsp2_flips) / len(wsp2_flips), 2),
            "positive_greedy_flips_all_seeds": positive_flips,
            "mean_wsp1_keep_forgetting_pp": round(sum(wsp_forg) / len(wsp_forg), 2),
            "mean_grad_kstep_keep_forgetting_pp": round(sum(grad_forg) / len(grad_forg), 2),
            "less_forgetting_than_grad_kstep": less_forgetting,
            "overall_targeted_wsp_success": bool(
                beats_c0 and beats_rand and beats_shuf and positive_flips and less_forgetting
            ),
        }

    return aggregated, paired_tests, verdict


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 8: Targeted Weight-Space Programming v2.0 (ContrastiveSkillHyperLoRA)."
    )
    parser.add_argument("--scales", type=str, default="1.5m", help="Comma-separated scales: 1.5m, 12m, or 1.5m,12m")
    parser.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--seeds-12m", type=str, default="", help="Optional seed override for 12m scale.")
    parser.add_argument("--trace-tier", type=str, default="tier1", choices=["tier1", "tier2"])
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--residual-rank", type=int, default=4)
    parser.add_argument("--max-edit-norm", type=float, default=1.25)
    parser.add_argument("--meta-steps", type=int, default=180)
    parser.add_argument("--meta-steps-12m", type=int, default=140)
    parser.add_argument("--warmstart-steps", type=int, default=40)
    parser.add_argument("--episodes-per-step", type=int, default=4)
    parser.add_argument("--grad-k-steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-eval-episodes", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=str, default="results/exp8_targeted_wsp_v2.json")
    args = parser.parse_args()

    device = resolve_device(args.device)
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    seeds_default = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    seeds_12m = (
        [int(s.strip()) for s in args.seeds_12m.split(",") if s.strip()]
        if args.seeds_12m.strip()
        else list(seeds_default)
    )

    if args.smoke:
        scales = scales[:1]
        seeds_default = seeds_default[:1]
        seeds_12m = seeds_12m[:1]
        args.meta_steps = 8
        args.meta_steps_12m = 6
        args.warmstart_steps = 10
        args.episodes_per_step = 3
        args.batch_size = 8
        args.n_eval_episodes = 4

    out_path = Path(args.out)
    ckpt_dir = Path("checkpoints_v2/exp8/smoke") if args.smoke else Path("checkpoints_v2/exp8")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Strictly zero-leakage evaluation suites & banned prompt sets
    banned_fixed = collect_banned_exam_prompts(".")
    val_exam = build_val_exam_v2(
        n_per_level=16 if args.smoke else 60, trace_tier=args.trace_tier, repo_root="."
    )
    ood_induce = build_ood_induce_v2(
        n_2op=16 if args.smoke else 90,
        n_3op=8 if args.smoke else 60,
        n_4op=6 if args.smoke else 30,
        trace_tier=args.trace_tier,
    )
    long_horizon = build_long_horizon_v2(
        n_per_horizon=12 if args.smoke else 60, horizons=(16,), trace_tier=args.trace_tier
    )

    val_flat = val_exam["1"] + val_exam["2"]
    ood_pool = ood_induce["ood_2op"] + long_horizon["py_16op"] + long_horizon["story_16op"]

    val_norm = {normalize_prompt(it["prompt"]) for lv in val_exam.values() for it in lv}
    ood_norm = {normalize_prompt(it["prompt"]) for it in ood_pool}
    for lv_items in ood_induce.values():
        for it in lv_items:
            ood_norm.add(normalize_prompt(it["prompt"]))
    banned_train = banned_fixed | val_norm | ood_norm

    max_th_tok = 16 if args.smoke else (64 if args.trace_tier == "tier2" else 28)
    max_an_tok = 8 if args.smoke else 12

    payload: dict[str, Any] = {}
    if args.resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

    payload.setdefault("experiment", "exp8_targeted_wsp_v2")
    payload["config"] = {
        "scales": scales,
        "seeds_1_5m": seeds_default,
        "seeds_12m": seeds_12m,
        "trace_tier": args.trace_tier,
        "lora_rank": args.lora_rank,
        "residual_rank": args.residual_rank,
        "max_edit_norm": args.max_edit_norm,
        "meta_steps_1_5m": args.meta_steps,
        "meta_steps_12m": args.meta_steps_12m,
        "warmstart_steps": args.warmstart_steps,
        "episodes_per_step": args.episodes_per_step,
        "grad_k_steps": args.grad_k_steps,
        "n_eval_episodes": args.n_eval_episodes,
        "smoke": args.smoke,
        "device": str(device),
    }
    payload.setdefault("scales", {})

    for scale in scales:
        scale_seeds = seeds_12m if scale == "12m" else seeds_default
        scale_meta_steps = args.meta_steps_12m if scale == "12m" else args.meta_steps
        scale_block = payload["scales"].setdefault(scale, {"per_seed": {}})

        for seed in scale_seeds:
            s_key = str(seed)
            if args.resume and s_key in scale_block["per_seed"]:
                print(f"[exp8 {scale} seed={seed}] Resuming: already completed.", flush=True)
                continue

            t_seed_start = time.time()
            set_all_seeds(seed)
            rng = random.Random(seed + 8080)

            # Disjoint keep_train_pool (70%) and keep_eval_pool (30%) from deduplicated L1 pool
            boot_raw = generate_l1_bootstrap_pool(
                seed, 100 if args.smoke else 1500, args.trace_tier, banned_train
            )
            seen_boot: set[str] = set()
            boot_pool: list[dict[str, Any]] = []
            for _it in boot_raw:
                _np = normalize_prompt(_it["prompt"])
                if _np not in seen_boot:
                    seen_boot.add(_np)
                    boot_pool.append(_it)
            boot_split = int(0.70 * len(boot_pool))
            keep_train_pool = boot_pool[:boot_split]
            keep_eval_pool = boot_pool[boot_split:]

            chosen_ckpt, chosen_tok, arch_preset = _resolve_scale_checkpoint(scale, seed)
            tok_fallback = ckpt_dir / f"tokenizer_{scale}.json"
            if chosen_ckpt is not None:
                tokenizer = resolve_tokenizer_for_checkpoint(
                    chosen_ckpt,
                    str(chosen_tok) if chosen_tok is not None else "",
                    "superbpe_op_atomic",
                    tok_fallback,
                    boot_pool,
                )
                base_model, model_cfg, _ = load_model_from_checkpoint(chosen_ckpt, map_location=device)
                assert (
                    tokenizer.vocab_size == model_cfg.vocab_size
                    and tokenizer.mod_vocab_size == model_cfg.mod_vocab_size
                )
            else:
                tokenizer = build_or_load_tokenizer("superbpe_op_atomic", tok_fallback, boot_pool)
                model_cfg = build_preset_config("ar_1_5m", tokenizer, smoke=args.smoke)
                base_model, _ = train_birth_checkpoint(
                    model_cfg,
                    tokenizer,
                    boot_pool,
                    seed,
                    device,
                    birth_steps=8 if args.smoke else 350,
                    batch_size=args.batch_size,
                )

            # Immutable snapshot of base_model weights for exact 0.0 drift verification!
            base_snap = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

            # Strictly ID meta-training probe pool (L1 + L2 + L3, ZERO val/OOD/fixed_exam overlap!)
            n_per_lv = 20 if args.smoke else (260 if scale == "12m" else 300)
            id_probe_pool = [
                generate_id_training_item(
                    rng,
                    lv,
                    trace_tier=args.trace_tier,
                    banned_prompts=banned_train,
                    seed=OOD_PARTITION_SEED,
                )
                for lv in (1, 2, 3)
                for _ in range(n_per_lv)
            ]

            # Automated zero-leakage audit
            train_prompts = {normalize_prompt(it["prompt"]) for it in id_probe_pool}
            kt_prompts = {normalize_prompt(it["prompt"]) for it in keep_train_pool}
            ke_prompts = {normalize_prompt(it["prompt"]) for it in keep_eval_pool}
            leak_audit = {
                "train_vs_fixed_exam_overlap": len(train_prompts & banned_fixed),
                "train_vs_val_exam_overlap": len(train_prompts & val_norm),
                "train_vs_ood_overlap": len(train_prompts & ood_norm),
                "keep_train_vs_keep_eval_overlap": len(kt_prompts & ke_prompts),
                "keep_train_vs_val_overlap": len(kt_prompts & val_norm),
                "keep_train_vs_ood_overlap": len(kt_prompts & ood_norm),
                "keep_train_vs_fixed_exam_overlap": len(kt_prompts & banned_fixed),
                "keep_eval_vs_val_overlap": len(ke_prompts & val_norm),
                "keep_eval_vs_ood_overlap": len(ke_prompts & ood_norm),
                "clean": (
                    len(train_prompts & banned_fixed) == 0
                    and len(train_prompts & val_norm) == 0
                    and len(train_prompts & ood_norm) == 0
                    and len(kt_prompts & ke_prompts) == 0
                    and len(kt_prompts & val_norm) == 0
                    and len(kt_prompts & ood_norm) == 0
                    and len(kt_prompts & banned_fixed) == 0
                    and len(ke_prompts & val_norm) == 0
                    and len(ke_prompts & ood_norm) == 0
                ),
            }
            assert leak_audit["clean"], f"Leakage audit failed: {leak_audit}"

            t_col0 = time.time()
            id_errs, id_wins = _collect_error_and_win_traces(
                base_model,
                tokenizer,
                id_probe_pool,
                device,
                batch_size=args.batch_size,
                max_think_tokens=max_th_tok,
                max_ans_tokens=max_an_tok,
                trace_tier=args.trace_tier,
            )
            meta_train_eps = _build_strictly_disjoint_episodes(
                id_errs,
                id_wins,
                keep_train_pool,
                rng,
                n_episodes=12 if args.smoke else 72,
                k_support=3 if args.smoke else 4,
                k_eval=4 if args.smoke else 6,
                k_keep=4 if args.smoke else 6,
                strict_other_domain_keep=False,
            )

            # Disjoint ID eval episodes (`val_exam_v2` L1+L2, direct apples-to-apples vs exp4b!)
            val_errs, val_wins = _collect_error_and_win_traces(
                base_model,
                tokenizer,
                val_flat,
                device,
                batch_size=args.batch_size,
                max_think_tokens=max_th_tok,
                max_ans_tokens=max_an_tok,
                trace_tier=args.trace_tier,
            )
            id_eval_eps = _build_strictly_disjoint_episodes(
                val_errs,
                val_wins,
                keep_eval_pool,
                rng,
                n_episodes=args.n_eval_episodes,
                k_support=2 if args.smoke else 4,
                k_eval=3 if args.smoke else 6,
                k_keep=4 if args.smoke else 6,
                strict_other_domain_keep=True,
            )

            # Strictly unseen OOD eval episodes (`ood_2op` + `py_16op` + `story_16op`)
            ood_errs, ood_wins = _collect_error_and_win_traces(
                base_model,
                tokenizer,
                ood_pool,
                device,
                batch_size=args.batch_size,
                max_think_tokens=max_th_tok,
                max_ans_tokens=max_an_tok,
                trace_tier=args.trace_tier,
            )
            ood_eval_eps = _build_strictly_disjoint_episodes(
                ood_errs,
                ood_wins,
                keep_eval_pool,
                rng,
                n_episodes=args.n_eval_episodes,
                k_support=2 if args.smoke else 4,
                k_eval=3 if args.smoke else 6,
                k_keep=4 if args.smoke else 6,
                strict_other_domain_keep=True,
            )
            collect_secs = round(time.time() - t_col0, 2)

            # Build & meta-train TargetedWeightSpaceProgrammer (base_model frozen!)
            wsp_cfg = WSPv2Config(
                d_model=model_cfg.d_model,
                lora_rank=args.lora_rank,
                residual_rank=args.residual_rank,
                hidden_dim=min(160, model_cfg.d_model),
                bottleneck_dim=16 if not args.smoke else 8,
                max_edit_norm=args.max_edit_norm,
            )
            wsp = TargetedWeightSpaceProgrammer(base_model, wsp_cfg).to(device)
            wsp_opt = torch.optim.AdamW(
                wsp.parameters(), lr=wsp_cfg.meta_lr, weight_decay=wsp_cfg.meta_weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                wsp_opt, T_max=max(1, scale_meta_steps), eta_min=wsp_cfg.meta_lr * 0.10
            )

            t0 = time.time()
            ws_stats = wsp.warmstart_diagnosis_head(
                base_model, meta_train_eps, tokenizer, device, steps=args.warmstart_steps
            )
            # Precompute bit-exact frozen-backbone episode cache for fast meta-training
            ep_cache = wsp.precompute_episode_cache(base_model, meta_train_eps, tokenizer, device)

            meta_curve: list[dict[str, float]] = []
            contrast_rng = random.Random(seed + 9191)
            for step in range(scale_meta_steps):
                if not meta_train_eps:
                    break
                ep_batch = _sample_distinct_skill_episodes(
                    meta_train_eps, args.episodes_per_step, rng
                )
                m_step = wsp.meta_train_step(
                    base_model,
                    ep_batch,
                    tokenizer,
                    device,
                    wsp_opt,
                    contrast_rng=contrast_rng,
                    episode_cache=ep_cache,
                )
                scheduler.step()
                if step in (0, scale_meta_steps - 1) or (step + 1) % max(1, scale_meta_steps // 6) == 0:
                    meta_curve.append({"step": step + 1, **m_step})
            del ep_cache
            if torch.device(device).type == "mps":
                torch.mps.empty_cache()
            meta_secs = round(time.time() - t0, 2)

            # Save WSP v2 checkpoint safely under gitignored checkpoints_v2/exp8/
            wsp_ckpt = ckpt_dir / f"wsp_v2_{scale}_seed{seed}.pt"
            save_checkpoint(
                wsp_ckpt,
                wsp,
                {"wsp_v2_config": wsp_cfg, "base_arch": arch_preset, "scale": scale},
                metadata={
                    "experiment": "exp8_targeted_wsp_v2",
                    "scale": scale,
                    "seed": seed,
                    "wsp_params": wsp.count_parameters(),
                    "base_params": base_model.count_parameters(),
                    "source_backbone": f"checkpoints_v2/{'exp6/rsi_B0_sat' if scale == '12m' else 'exp4/birth'}_seed{seed}.pt",
                },
            )

            # Evaluate all 6 arms on BOTH ID recovery AND strictly unseen OOD meta-generalization
            t_ev0 = time.time()
            id_results = _eval_episode_set(
                base_model,
                wsp,
                id_eval_eps,
                tokenizer,
                device,
                batch_size=args.batch_size,
                max_think_tokens=max_th_tok,
                max_ans_tokens=max_an_tok,
                trace_tier=args.trace_tier,
                grad_k_steps=args.grad_k_steps,
                seed=seed,
            )
            ood_results = _eval_episode_set(
                base_model,
                wsp,
                ood_eval_eps,
                tokenizer,
                device,
                batch_size=args.batch_size,
                max_think_tokens=max_th_tok,
                max_ans_tokens=max_an_tok,
                trace_tier=args.trace_tier,
                grad_k_steps=args.grad_k_steps,
                seed=seed + 100,
            )
            eval_secs = round(time.time() - t_ev0, 2)

            # Strict base-model immutability verification (exact 0.0 permanent drift!)
            max_base_drift = max(
                float((v.detach().cpu() - base_snap[k]).abs().max().item())
                for k, v in base_model.state_dict().items()
            )
            assert max_base_drift == 0.0, f"Base model drifted by {max_base_drift}!"

            scale_block["per_seed"][s_key] = {
                "scale": scale,
                "arch_preset": arch_preset,
                "base_param_count": base_model.count_parameters(),
                "wsp_param_count": wsp.count_parameters(),
                "wsp_overhead_pct": round(
                    100.0 * wsp.count_parameters() / max(1, base_model.count_parameters()), 2
                ),
                "base_weight_max_drift": max_base_drift,
                "leakage_audit": leak_audit,
                "train_error_skill_counts": {k: len(v) for k, v in sorted(id_errs.items())},
                "warmstart_stats": ws_stats,
                "collect_seconds": collect_secs,
                "meta_train_seconds": meta_secs,
                "eval_seconds": eval_secs,
                "total_seed_seconds": round(time.time() - t_seed_start, 2),
                "meta_train_curve": meta_curve,
                "id_recovery": id_results,
                "ood_meta_generalization": ood_results,
            }

            id_a = id_results.get("arms", {})
            ood_a = ood_results.get("arms", {})
            print(
                f"[exp8 {scale} seed={seed}] ({round(time.time() - t_seed_start, 1)}s | "
                f"meta={meta_secs}s, wsp={wsp.count_parameters()}p, drift={max_base_drift}) "
                f"ID diag={id_results.get('diagnosis_acc_pct', 0):.1f}% "
                f"NLLgain WSP1/WSP2/Rand/Shuf/Grad="
                f"{id_a.get('WSP_v2_Targeted', {}).get('target_nll_gain_vs_C0', 0):+.3f}/"
                f"{id_a.get('WSP_v2_2Round', {}).get('target_nll_gain_vs_C0', 0):+.3f}/"
                f"{id_a.get('B_random_diag', {}).get('target_nll_gain_vs_C0', 0):+.3f}/"
                f"{id_a.get('B_shuffled_delta', {}).get('target_nll_gain_vs_C0', 0):+.3f}/"
                f"{id_a.get('B_grad_kstep', {}).get('target_nll_gain_vs_C0', 0):+.3f} "
                f"Flips={id_a.get('WSP_v2_Targeted', {}).get('target_strict_exact_pct', 0):.1f}%/"
                f"{id_a.get('WSP_v2_2Round', {}).get('target_strict_exact_pct', 0):.1f}% "
                f"KeepΔ={id_a.get('WSP_v2_Targeted', {}).get('keep_forgetting_pp_vs_C0', 0):+.1f}pp "
                f"(Grad {id_a.get('B_grad_kstep', {}).get('keep_forgetting_pp_vs_C0', 0):+.1f}pp) | "
                f"OOD diag={ood_results.get('diagnosis_acc_pct', 0):.1f}% "
                f"NLLgain WSP1/Rand/Shuf="
                f"{ood_a.get('WSP_v2_Targeted', {}).get('target_nll_gain_vs_C0', 0):+.3f}/"
                f"{ood_a.get('B_random_diag', {}).get('target_nll_gain_vs_C0', 0):+.3f}/"
                f"{ood_a.get('B_shuffled_delta', {}).get('target_nll_gain_vs_C0', 0):+.3f} "
                f"Flips={ood_a.get('WSP_v2_Targeted', {}).get('target_strict_exact_pct', 0):.1f}%",
                flush=True,
            )
            save_json_clean(out_path, payload)
            if torch.device(device).type == "mps":
                torch.mps.empty_cache()

        agg, paired, verd = _compute_paired_falsification_suite(scale_block["per_seed"], scale_seeds)
        scale_block["aggregated"] = agg
        scale_block["paired_falsification_tests"] = paired
        scale_block["verdict"] = verd

        # Mirror primary scale (`1.5m` if present, else first scale) at top level for clean schema parity with exp4b
        primary_scale = "1.5m" if "1.5m" in payload["scales"] else scales[0]
        if scale == primary_scale:
            payload["per_seed"] = scale_block["per_seed"]
            payload["aggregated"] = agg
            payload["paired_falsification_tests"] = paired
            payload["verdict"] = verd

        save_json_clean(out_path, payload)

    print(f"[exp8_targeted_wsp_v2] Completed cleanly -> {args.out}")


if __name__ == "__main__":
    main()
