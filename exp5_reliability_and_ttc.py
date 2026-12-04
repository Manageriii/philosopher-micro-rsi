#!/usr/bin/env python3
"""Experiment 5: Small-Model Reliability, Calibrated Abstention & Test-Time Compute Scaling.

Evaluates across >= 5 seeds [42, 123, 2026, 777, 999]:
  1. **Calibrated Confidence & Abstention** (`U1_mean_tok_prob`, `U1_min_ans_prob`,
     `U2_conf_head` [backbone frozen, zero task-accuracy perturbation + temperature
     scaling fit strictly on `val_exam_v2`], and `U3_k_consistency`):
     - AUROC, 10-bin ECE (width & equal-mass), Brier score, Risk-Coverage curve
       (Selective Accuracy @ 90%, 80%, 60% coverage + AURC), and Contradictory-Premise
       Abstention Precision / Recall / F1 / Hallucination Rate.
  2. **Test-Time Compute (TTC) Scaling (`K = 1, 2, 4, 8, 16, 32`)**:
     - Accuracy (`ans_exact_pct` & `strict_exact_pct`) + Apple Silicon MPS/CPU latency
       (`ms_per_prompt`) across `pass_at_k`, `maj_at_k`, `conf_maj_at_k`, strictly
       test-time-legal `self_verify_at_k` (zero simulator/oracle), and separately
       labeled `sandbox_rerank_at_k` (external interpreter upper bound).
  3. **Optional Parameter vs Test-Time Compute Pareto Check** (`--compare-large-ckpt`):
     - Compares `~1.5M @ K=1..32` directly against `~3.0M @ K=1` on exact same prompts.
"""

from __future__ import annotations

import argparse
import json
import random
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
    build_adversarial_stress_v2,
    build_long_horizon_v2,
    build_ood_induce_v2,
    build_val_exam_v2,
    collect_banned_exam_prompts,
    load_fixed_exam_v1,
)
from philosopher_v2.process_verifier import verify_trace
from philosopher_v2.reliability import (
    choose_threshold_for_coverage,
    evaluate_ttc_scaling,
    evaluate_uncertainty_estimators,
    fit_temperature_scaler,
    train_confidence_head,
)
from philosopher_v2.rsi_algorithms import (
    encode_text_compat,
    format_response_text,
    get_pad_id,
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


def _generate_calibration_dataset(
    model: PhilosopherV2Model,
    tokenizer: Any,
    val_items: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    k_samples: int = 2,
    temperature: float = 0.75,
    batch_size: int = 32,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    trace_tier: str = "tier1",
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Generates labeled `(prompt, model_attempt, is_strictly_correct)` calibration records on val ONLY."""
    model.eval()
    pad_id = get_pad_id(tokenizer, model)
    cal_recs: list[dict[str, Any]] = []
    cal_labels: list[int] = []

    with torch.no_grad():
        for start in range(0, len(val_items), batch_size):
            chunk = val_items[start : start + batch_size]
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

            # Mix greedy (slot 0) + stochastic samples to cover both confident hits & errors
            g0 = model.generate(
                p_ids, prompt_mod_ids=p_mod, tokenizer=tokenizer,
                num_samples=1, temperature=0.0,
                max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens,
                return_logprobs=False, return_confidence=False,
            )
            gs = (
                model.generate(
                    p_ids, prompt_mod_ids=p_mod, tokenizer=tokenizer,
                    num_samples=k_samples - 1, temperature=temperature,
                    max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens,
                    seed=seed + start, return_logprobs=False, return_confidence=False,
                )
                if k_samples > 1
                else None
            )
            for i, it in enumerate(chunk):
                pairs = [(g0.think_texts[i][0], g0.ans_texts[i][0])]
                if gs is not None:
                    for ki in range(k_samples - 1):
                        pairs.append((gs.think_texts[i][ki], gs.ans_texts[i][ki]))
                for th, an in pairs:
                    res = verify_trace(
                        it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict", trace_tier=trace_tier
                    )
                    cal_recs.append(
                        {
                            "prompt": it["prompt"],
                            "think": th,
                            "ans": an,
                            "resp_text": format_response_text(th, an),
                        }
                    )
                    cal_labels.append(int(res.accepted))
    return cal_recs, cal_labels


def _strip_raw_lists(u_dict: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in u_dict.items() if k not in ("raw_u2_logits", "labels_strict", "raw_scores")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 5: Reliability, Calibrated Abstention & Test-Time Scaling.")
    parser.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--arch-preset", type=str, default="ar_1_5m")
    parser.add_argument("--tokenizer-mode", type=str, default="superbpe_op_atomic")
    parser.add_argument("--tokenizer-path", type=str, default="", help="Matching tokenizer JSON when loading --backbone-checkpoint.")
    parser.add_argument(
        "--backbone-checkpoint",
        type=str,
        default="",
        help="Optional relative path or template ({seed}) to trained Phase 2 RSI checkpoint.",
    )
    parser.add_argument(
        "--compare-large-ckpt",
        type=str,
        default="",
        help="Optional relative path/template ({seed}) to larger ~3M model for K=1 vs 1.5M@K Pareto check.",
    )
    parser.add_argument(
        "--compare-large-tokenizer-path",
        type=str,
        default="",
        help="Optional matching tokenizer JSON for --compare-large-ckpt (auto-discovered if omitted).",
    )
    parser.add_argument("--trace-tier", type=str, default="tier1", choices=["tier1", "tier2"])
    parser.add_argument("--k-values", type=str, default="1,2,4,8,16,32")
    parser.add_argument("--ttc-temp", type=float, default=0.75)
    parser.add_argument("--cal-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=str, default="results/exp5_reliability_and_ttc.json")
    args = parser.parse_args()

    device = resolve_device(args.device)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    k_values = [int(k.strip()) for k in args.k_values.split(",") if k.strip()]

    if args.smoke:
        seeds = seeds[:1]
        k_values = [1, 2, 4]
        args.cal_epochs = 2
        args.batch_size = 8

    out_path = Path(args.out)
    ckpt_dir = Path("checkpoints_v2/exp5")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok_path = ckpt_dir / f"tokenizer_{args.tokenizer_mode}.json"

    banned = collect_banned_exam_prompts(".")
    fixed_exam = load_fixed_exam_v1(".")
    val_exam = build_val_exam_v2(n_per_level=6 if args.smoke else 90, trace_tier=args.trace_tier, repo_root=".")
    # Disjoint synthetic contradictory calibration pool (seed=8889 != test seed=20263!)
    val_adv_cal = build_adversarial_stress_v2(
        seed=8889, n_per_probe=4 if args.smoke else 30, trace_tier=args.trace_tier
    )["contradictory_abstain"]

    ood_induce = build_ood_induce_v2(
        n_2op=6 if args.smoke else 90, n_3op=6 if args.smoke else 60, n_4op=4 if args.smoke else 30, trace_tier=args.trace_tier
    )
    long_horizon = build_long_horizon_v2(
        n_per_horizon=4 if args.smoke else 60, horizons=(16,), trace_tier=args.trace_tier
    )
    adv_test = build_adversarial_stress_v2(n_per_probe=4 if args.smoke else 60, trace_tier=args.trace_tier)

    if args.smoke:
        id_test_items = fixed_exam["1"][:4] + fixed_exam["2"][:4] + fixed_exam["3"][:4]
        ttc_items = fixed_exam["2"][:4] + ood_induce["ood_2op"][:4]
    else:
        id_test_items = fixed_exam["1"] + fixed_exam["2"] + fixed_exam["3"]
        ttc_items = fixed_exam["2"] + fixed_exam["3"] + ood_induce["ood_2op"]

    ood_test_items = ood_induce["ood_2op"] + ood_induce["ood_3op"]
    lh_test_items = long_horizon["py_16op"] + long_horizon["story_16op"]
    combined_rel_items = (
        id_test_items
        + ood_test_items
        + adv_test["unseen_fillers"]
        + adv_test["paraphrases"]
        + adv_test["out_of_range"]
        + adv_test["contradictory_abstain"]
    )
    max_th_tok = 8 if args.smoke else (64 if args.trace_tier == "tier2" else 28)
    max_an_tok = 6 if args.smoke else 12

    payload: dict[str, Any] = {}
    if args.resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    payload.setdefault("experiment", "exp5_reliability_and_ttc")
    payload["config"] = {
        "seeds": seeds,
        "arch_preset": args.arch_preset,
        "tokenizer_mode": args.tokenizer_mode,
        "k_values": k_values,
        "ttc_temp": args.ttc_temp,
        "cal_epochs": args.cal_epochs,
        "smoke": args.smoke,
        "device": str(device),
    }
    payload.setdefault("per_seed", {})

    for seed in seeds:
        s_key = str(seed)
        if args.resume and s_key in payload["per_seed"]:
            continue

        set_all_seeds(seed)
        boot_pool = generate_l1_bootstrap_pool(seed, 80 if args.smoke else 1500, args.trace_tier, banned)
        # Resolve starting model checkpoint & matching tokenizer
        ext_path = args.backbone_checkpoint.format(seed=seed) if args.backbone_checkpoint else ""
        if ext_path and Path(ext_path).exists():
            tokenizer = resolve_tokenizer_for_checkpoint(
                Path(ext_path), args.tokenizer_path, args.tokenizer_mode, tok_path, boot_pool
            )
            model, model_cfg, _ = load_model_from_checkpoint(ext_path, map_location=device)
            assert tokenizer.vocab_size == model_cfg.vocab_size and tokenizer.mod_vocab_size == model_cfg.mod_vocab_size
            src_label = ext_path
        else:
            tokenizer = build_or_load_tokenizer(args.tokenizer_mode, tok_path, boot_pool)
            model_cfg = build_preset_config(args.arch_preset, tokenizer, smoke=args.smoke)
            model, _ = train_birth_checkpoint(
                model_cfg, tokenizer, boot_pool, seed, device,
                birth_steps=8 if args.smoke else 350, batch_size=args.batch_size,
            )
            src_label = "fresh_bootstrap"

        # Snapshot non-conf_head backbone weights to verify 0.0 drift during calibration!
        bb_snap = {
            k: v.detach().cpu().clone()
            for k, v in model.named_parameters()
            if "conf_head" not in k
        }

        # 1. Train U2 calibrated confidence head strictly on stratified 75/25 split of val_exam_v2 + val_adv_cal (backbone frozen!)
        split_rng = random.Random(seed + 555)
        cal_train_items: list[dict[str, Any]] = []
        cal_temp_items: list[dict[str, Any]] = []
        for stratum in (val_exam["1"], val_exam["2"], val_exam["3"], val_adv_cal):
            s_copy = list(stratum)
            split_rng.shuffle(s_copy)
            k_tr = max(1, int(0.75 * len(s_copy)))
            if k_tr >= len(s_copy) and len(s_copy) > 1:
                k_tr = len(s_copy) - 1
            cal_train_items.extend(s_copy[:k_tr])
            cal_temp_items.extend(s_copy[k_tr:] or s_copy[:1])
        split_rng.shuffle(cal_train_items)
        split_rng.shuffle(cal_temp_items)

        cal_recs, cal_labels = _generate_calibration_dataset(
            model, tokenizer, cal_train_items, device,
            k_samples=2, temperature=args.ttc_temp, batch_size=args.batch_size,
            max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, trace_tier=args.trace_tier, seed=seed,
        )
        cal_train_info = train_confidence_head(
            model, cal_recs, cal_labels, tokenizer, device,
            epochs=args.cal_epochs, batch_size=args.batch_size, freeze_backbone=True,
        )

        # Verify ZERO backbone drift
        max_bb_drift = max(
            float((v.detach().cpu() - bb_snap[k]).abs().max().item())
            for k, v in model.named_parameters()
            if k in bb_snap
        )
        assert max_bb_drift == 0.0, f"Backbone weights drifted ({max_bb_drift}) during frozen conf_head training!"

        # Fit post-hoc temperature & per-estimator 80%-coverage thresholds strictly on stratified held-out val slice!
        val_u_raw = evaluate_uncertainty_estimators(
            model, tokenizer, cal_temp_items, device,
            k_consistency=4 if args.smoke else 8, consistency_temp=args.ttc_temp,
            cal_temperature=1.0, batch_size=args.batch_size,
            max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, trace_tier=args.trace_tier, seed=seed + 11,
        )
        cal_temp = fit_temperature_scaler(val_u_raw["raw_u2_logits"], val_u_raw["labels_strict"])
        val_cal_probs = [
            1.0 / (1.0 + float(torch.exp(torch.tensor(-max(-30.0, min(30.0, x / cal_temp)))).item()))
            for x in val_u_raw["raw_u2_logits"]
        ]
        raw_val_scores = val_u_raw["raw_scores"]
        thr_80_by_est = {
            "U1_mean_tok_prob": choose_threshold_for_coverage(raw_val_scores["U1_mean_tok_prob"], target_coverage=0.80),
            "U1_min_ans_prob": choose_threshold_for_coverage(raw_val_scores["U1_min_ans_prob"], target_coverage=0.80),
            "U2_conf_head": choose_threshold_for_coverage(val_cal_probs, target_coverage=0.80),
            "U3_k_consistency": choose_threshold_for_coverage(raw_val_scores["U3_k_consistency"], target_coverage=0.80),
        }
        thr_80 = thr_80_by_est["U2_conf_head"]

        # Save calibrated checkpoint safely under gitignored checkpoints_v2/exp5/
        cal_ckpt = ckpt_dir / f"calibrated_seed{seed}.pt"
        save_checkpoint(
            cal_ckpt,
            model,
            model_cfg,
            metadata={
                "experiment": "exp5_reliability_and_ttc",
                "seed": seed,
                "source": src_label,
                "cal_temperature": cal_temp,
                "abstention_threshold_80": thr_80,
                "abstention_thresholds_80_by_estimator": thr_80_by_est,
                "backbone_max_drift": max_bb_drift,
            },
        )

        # 2. Evaluate U1 / U2 / U3 uncertainty & abstention across ID, OOD, LH, and Combined+Adversarial
        k_cons = 4 if args.smoke else 8
        rel_id = _strip_raw_lists(
            evaluate_uncertainty_estimators(
                model, tokenizer, id_test_items, device,
                k_consistency=k_cons, consistency_temp=args.ttc_temp,
                cal_temperature=cal_temp, val_threshold_80=thr_80_by_est,
                batch_size=args.batch_size, max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, trace_tier=args.trace_tier, seed=seed + 21,
            )
        )
        rel_ood = _strip_raw_lists(
            evaluate_uncertainty_estimators(
                model, tokenizer, ood_test_items, device,
                k_consistency=k_cons, consistency_temp=args.ttc_temp,
                cal_temperature=cal_temp, val_threshold_80=thr_80_by_est,
                batch_size=args.batch_size, max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, trace_tier=args.trace_tier, seed=seed + 31,
            )
        )
        rel_combined = _strip_raw_lists(
            evaluate_uncertainty_estimators(
                model, tokenizer, combined_rel_items, device,
                k_consistency=k_cons, consistency_temp=args.ttc_temp,
                cal_temperature=cal_temp, val_threshold_80=thr_80_by_est,
                batch_size=args.batch_size, max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, trace_tier=args.trace_tier, seed=seed + 41,
            )
        )

        # 3. Evaluate Test-Time Compute Scaling Curves (K = 1, 2, 4, 8, 16, 32)
        ttc_res = evaluate_ttc_scaling(
            model, tokenizer, ttc_items, device,
            k_values=k_values, temperature=args.ttc_temp, cal_temperature=cal_temp,
            batch_size=max(4, min(16, args.batch_size)),
            max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, trace_tier=args.trace_tier, seed=seed + 51,
        )

        # 4. Optional larger-model K=1 Pareto comparison (loads its OWN matching tokenizer!)
        large_pareto: dict[str, Any] = {}
        large_path = args.compare_large_ckpt.format(seed=seed) if args.compare_large_ckpt else ""
        if large_path and Path(large_path).exists():
            large_m, large_cfg, _ = load_model_from_checkpoint(large_path, map_location=device)
            large_tok = resolve_tokenizer_for_checkpoint(
                Path(large_path), args.compare_large_tokenizer_path, args.tokenizer_mode, tok_path, boot_pool
            )
            assert large_tok.vocab_size == large_cfg.vocab_size and large_tok.mod_vocab_size == large_cfg.mod_vocab_size, (
                f"Large-model tokenizer ({large_tok.vocab_size}, {large_tok.mod_vocab_size}) != ckpt ({large_cfg.vocab_size}, {large_cfg.mod_vocab_size})"
            )
            large_ttc = evaluate_ttc_scaling(
                large_m, large_tok, ttc_items, device,
                k_values=(1,), temperature=0.0, cal_temperature=1.0,
                batch_size=max(4, min(16, args.batch_size)),
                max_think_tokens=max_th_tok, max_ans_tokens=max_an_tok, trace_tier=args.trace_tier, seed=seed + 61,
            )
            large_pareto = {
                "checkpoint_rel": large_path,
                "param_count": large_m.count_parameters(),
                "K=1": large_ttc["curve"]["K=1"],
            }

        payload["per_seed"][s_key] = {
            "source_checkpoint": src_label,
            "param_count": model.count_parameters(),
            "calibration_fit": {
                **cal_train_info,
                "cal_temperature": cal_temp,
                "abstention_threshold_80": thr_80,
                "abstention_thresholds_80_by_estimator": thr_80_by_est,
                "backbone_max_drift": max_bb_drift,
            },
            "reliability_id": rel_id,
            "reliability_ood": rel_ood,
            "reliability_combined_with_adv": rel_combined,
            "ttc_scaling": ttc_res,
            "large_model_k1_comparison": large_pareto,
        }
        save_json_clean(out_path, payload)
        c1 = ttc_res["curve"]["K=1"]
        ck = ttc_res["curve"][f"K={k_values[-1]}"]
        print(
            f"[exp5 seed={seed}] U2_AUROC(ID/Comb)={rel_id['U2_conf_head'].get('auroc',0):.3f}/{rel_combined['U2_conf_head'].get('auroc',0):.3f} "
            f"ECE={rel_combined['U2_conf_head'].get('ece_width',0):.3f} "
            f"TTC K=1->{c1.get('maj_at_k_strict_pct',0):.1f}% "
            f"K={k_values[-1]}->maj:{ck.get('maj_at_k_strict_pct',0):.1f}%/"
            f"self:{ck.get('self_verify_at_k_strict_pct',0):.1f}%/"
            f"pass:{ck.get('pass_at_k_strict_pct',0):.1f}% "
            f"3M@K=1:{large_pareto.get('K=1',{}).get('maj_at_k_strict_pct',0):.1f}%",
            flush=True,
        )

    # Aggregate across all seeds
    seed_entries = [payload["per_seed"][str(s)] for s in seeds if str(s) in payload["per_seed"]]
    large_entries = [e["large_model_k1_comparison"]["K=1"] for e in seed_entries if e.get("large_model_k1_comparison")]
    payload["aggregated"] = {
        "reliability_id": aggregate_seed_metrics([e["reliability_id"] for e in seed_entries]),
        "reliability_ood": aggregate_seed_metrics([e["reliability_ood"] for e in seed_entries]),
        "reliability_combined_with_adv": aggregate_seed_metrics(
            [e["reliability_combined_with_adv"] for e in seed_entries]
        ),
        "ttc_scaling": aggregate_seed_metrics([e["ttc_scaling"]["curve"] for e in seed_entries]),
        "large_model_k1_comparison": aggregate_seed_metrics(large_entries) if large_entries else {},
    }
    save_json_clean(out_path, payload)
    print(f"[exp5_reliability_and_ttc] Completed cleanly -> {args.out}")


if __name__ == "__main__":
    main()
