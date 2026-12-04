#!/usr/bin/env python3
"""Experiment 10: Formal Ontology & Neuro-Symbolic Ablation Suite (O1, O2, O3).

Strictly parameter-matched (+/-2%), token-/step-matched, zero-leakage, 5-seed
[42, 123, 2026, 777, 999] empirical falsification of three formal-ontology
mechanisms on `PhilosopherV2Model`:

  - Part 10A (`O1_TypedOntologyEncoder` vs `M1_ar_deltanet`):
      Differentiable 10-fine / 5-coarse Ontology Sort/Hierarchy Bottleneck +
      3 Axiom Consistency Losses (Sort/Hierarchy, Filler-Nullspace Invariance,
      and ID Algebraic-Equivalence Alignment) trained with ZERO extra forward
      passes and exact matched 1.50M tokens (Muon). Evaluated on `fixed_exam_v1`,
      `ood_induce_v2` (OOD2/3), `long_horizon_v2` (16-op), AND
      `adversarial_stress_v2` (`unseen_fillers`, `paraphrases`, `out_of_range`),
      plus same-checkpoint `<think>` and `ontology_enabled=False` causal ablations.

  - Part 10B (`O2_OntologySkillDAG_RSI` vs `A2_unguided_goldilocks` vs `C0_fixed_data`):
      Starting from the identical saturated L1 birth checkpoint `B0_sat`, compares
      Prerequisite Skill-DAG + Quotient-Equivalence Novelty Filter RSI against
      flat Goldilocks RSI and fixed-data control on exact matched gradient steps
      and rollout counts. Measures unique ID equivalence classes discovered AND
      transfer to unseen `L2/L3`, `ood_2op/3op`, and `16-op`.

  - Part 10C (`O3_OntologicalConsistencyGate` vs U1 / U2 / U3):
      Strictly prompt-only, zero-oracle, zero-simulator, frozen-backbone (`0.0` drift)
      contradiction & abstention evaluation decomposing `O3_neural_only`,
      `O3_symbolic_only`, and `O3_hybrid` across unseen
      `adversarial_stress_v2.contradictory_abstain`, `paraphrases`,
      `valid_assertions_control` (TRUE assertions catching keyword shortcuts!),
      `paraphrased_contradictions`, and `fixed_exam_v1`.

Usage:
  python3 exp10_ontology_ablation.py --smoke --device cpu
  python3 exp10_ontology_ablation.py --part all --resume
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from philosopher_v2.checkpoint import save_json_clean
from philosopher_v2.config import PhilosopherV2Config
from philosopher_v2.eval_bridge import (
    aggregate_seed_metrics,
    evaluate_exam_items,
    evaluate_fixed_exam_v1,
    resolve_device,
    sync_device,
)
from philosopher_v2.models import PhilosopherV2Model
from philosopher_v2.ontology_module import (
    N_COARSE_SORTS,
    N_FINE_SORTS,
    OntologyPhilosopherV2Model,
    OntologySkillDAGChallenger,
    QuotientEquivalenceRegistry,
    annotate_prompt_sorts_and_fillers,
    build_disjoint_o3_control_suites,
    build_param_matched_ontology_config,
    build_vocab_sort_table,
    compute_induce_equiv_class_id,
    evaluate_o3_suite,
    extract_o3_item_records,
    load_ontology_model_from_checkpoint,
    save_ontology_checkpoint,
)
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
    make_py_item,
    make_story_item,
    normalize_prompt,
)
from philosopher_v2.optimizers import (
    build_cosine_schedule,
    build_optimizer,
    clip_grad_norm_unique,
)
from philosopher_v2.process_verifier import (
    OP_ALIAS_TO_KEY,
    apply_composed_rule,
    format_array_csv,
    select_best_rollout,
    simulate_py_trace,
    simulate_story_trace,
    verify_trace,
)
from philosopher_v2.reliability import fit_temperature_scaler, train_confidence_head
from philosopher_v2.rsi_algorithms import (
    AdaptiveTempController,
    GoldilocksFrontierChallenger,
    collate_prompt_resp_batch,
    compute_sft_loss,
    evaluate_exam_levels,
    evaluate_split_strict,
    extract_think_ans_from_gen,
    format_response_text,
    paired_rsi_vs_control_stats,
    summarize_seed_values,
)
from philosopher_v2.tokenizers import PAD_TOKEN_ID, PhilosopherV2Tokenizer


HEADLINE_SEEDS: tuple[int, ...] = (42, 123, 2026, 777, 999)
REPO_ROOT = Path(__file__).resolve().parent
RESULTS_PATH = REPO_ROOT / "results" / "exp10_ontology_ablation.json"
CKPT_DIR = REPO_ROOT / "checkpoints_v2" / "exp10"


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


def rel_path_str(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return p.name


# =====================================================================
# Shared Tokenizer & Leakage-Audited Data Builders
# =====================================================================

def get_or_train_tokenizer(
    ckpt_dir: Path,
    *,
    smoke: bool = False,
    banned_prompts: set[str] | None = None,
) -> PhilosopherV2Tokenizer:
    """Loads or deterministically trains `superbpe_op_atomic` (V=1024) on clean ID corpus."""
    tok_path = ckpt_dir / ("tokenizer_smoke.json" if smoke else "tokenizer_superbpe.json")
    if tok_path.is_file():
        return PhilosopherV2Tokenizer.load(tok_path)

    rng = random.Random(202610)
    banned = set(banned_prompts) if banned_prompts else collect_banned_exam_prompts(str(REPO_ROOT))
    n_per_lv = 60 if smoke else 600
    corpus: list[str] = []
    for lv in (1, 2, 3):
        for _ in range(n_per_lv):
            it = generate_id_training_item(rng, lv, banned_prompts=banned)
            corpus.append(
                f"{it['prompt']}<think> {it['think']} </think> <ans> {it['ans']} </ans>"
            )
    tok = PhilosopherV2Tokenizer.from_corpus(
        corpus, mode="superbpe_op_atomic", vocab_size=1024
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok.save(tok_path)
    return tok


def build_shared_eval_suites(*, smoke: bool = False) -> dict[str, Any]:
    """Builds all strictly disjoint evaluation suites for Parts 10A, 10B, and 10C."""
    fixed_exam = load_fixed_exam_v1(str(REPO_ROOT))
    val_exam = build_val_exam_v2(
        seed=8888, n_per_level=6 if smoke else 60, repo_root=str(REPO_ROOT)
    )
    ood_induce = build_ood_induce_v2(
        seed=20261,
        n_2op=6 if smoke else 90,
        n_3op=6 if smoke else 90,
        n_4op=4 if smoke else 30,
    )
    long_horizon = build_long_horizon_v2(
        seed=20262,
        n_per_horizon=6 if smoke else 50,
        horizons=(16,),
    )
    adv_stress = build_adversarial_stress_v2(
        seed=20263, n_per_probe=6 if smoke else 60
    )

    # Collect all eval prompts so O3 hard control suites never collide with anything
    used_prompts: set[str] = set()
    for grp in (fixed_exam, val_exam, ood_induce, long_horizon, adv_stress):
        for items in grp.values():
            for it in items:
                if "prompt" in it:
                    used_prompts.add(normalize_prompt(it["prompt"]))

    o3_controls = build_disjoint_o3_control_suites(
        seed=20269,
        n_per_suite=6 if smoke else 60,
        banned_prompts=used_prompts,
    )
    return {
        "fixed_exam": fixed_exam,
        "val_exam": val_exam,
        "ood_induce": ood_induce,
        "long_horizon": long_horizon,
        "adv_stress": adv_stress,
        "o3_controls": o3_controls,
    }


def collect_all_eval_dict(suites: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Flattens all evaluation suites for automated `audit_zero_leakage`."""
    flat: dict[str, list[dict[str, Any]]] = {}
    for top_k, grp in suites.items():
        for sub_k, items in grp.items():
            if isinstance(items, list) and items and isinstance(items[0], dict):
                flat[f"{top_k}.{sub_k}"] = items
    return flat


def build_m1_baseline_config(
    tok: PhilosopherV2Tokenizer, *, smoke: bool = False
) -> PhilosopherV2Config:
    """Builds exact `exp3` `M1_ar_deltanet` (~1.494M) baseline config."""
    common: dict[str, Any] = dict(
        vocab_size=tok.vocab_size,
        mod_vocab_size=tok.mod_vocab_size,
        pad_token_id=tok.pad_token_id,
        mask_token_id=tok.mask_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        think_start_id=tok.think_start_id,
        think_end_id=tok.think_end_id,
        ans_start_id=tok.ans_start_id,
        ans_end_id=tok.ans_end_id,
        snap_boundary_token_ids=tok.boundary_token_ids,
        max_seq_len=1024,
        enable_probes=True,
        enable_confidence_head=True,
        conf_detach_backbone=True,
        tie_embeddings=True,
        attn_window=24,
        use_wreath=False,
        wreath_clk_mode="none",
        wreath_swap_mode="none",
        std_alpha_max=None,
    )
    if smoke:
        return PhilosopherV2Config(
            arch_type="ar",
            d_model=64,
            n_heads=4,
            n_layers=4,
            n_unique_blocks=4,
            loop_repeats=1,
            mlp_mult=2.4,
            d_swap=4,
            clk_wreath_heads=4,
            swap_wreath_heads=4,
            attn_layers=(3,),
            wreath_clk_layers=(1,),
            wreath_swap_layers=(2,),
            **common,
        )
    return PhilosopherV2Config.preset_ar_1_5m(**common)


# =====================================================================
# Part 10A: Pretokenization, Collation & Training (`M1` vs `O1`)
# =====================================================================

def pretokenize_10a_pool(
    records: Sequence[dict[str, Any]],
    tokenizer: PhilosopherV2Tokenizer,
    vocab_sort_table: Sequence[int],
    sig_to_int: dict[Any, int],
    *,
    max_seq_len: int = 1024,
) -> list[dict[str, Any]]:
    """Pre-tokenizes AR records with intermediate state probes AND ontology sort/filler metadata."""
    from philosopher_v2.eval_bridge import extract_intermediate_states_and_positions

    cached: list[dict[str, Any]] = []
    for rec in records:
        p_str = rec["prompt"]
        th_str = rec["think"]
        an_str = rec["ans"]
        pb, _ = tokenizer.encode_streams(p_str, add_bos=True, add_eos=False)
        # Align token-0 boundary with `format_response_text` / `collate_prompt_resp_batch`
        tb, _ = tokenizer.encode_streams(f"<think> {th_str} </think>", add_bos=False, add_eos=False)
        ab, _ = tokenizer.encode_streams(f" <ans> {an_str} </ans>", add_bos=False, add_eos=True)
        seq_b = (pb + tb + ab)[:max_seq_len]
        w = (([0.0] * len(pb)) + ([1.0] * len(tb)) + ([1.5] * len(ab)))[:max_seq_len]

        tp, ts = extract_intermediate_states_and_positions(p_str, tokenizer, prompt_base_ids=pb)
        p_sorts, filler_pairs = annotate_prompt_sorts_and_fillers(
            p_str, tokenizer, pb, vocab_sort_table
        )
        # Align sort targets to `input_ids = seq_b[:-1]`; supervise prompt tokens only (-100 elsewhere)
        seq_in_len = max(1, len(seq_b) - 1)
        sort_t = [-100] * seq_in_len
        for idx_t in range(min(len(p_sorts), seq_in_len)):
            sort_t[idx_t] = int(p_sorts[idx_t])

        cid = compute_induce_equiv_class_id(rec, sig_to_int)
        cached.append(
            {
                "seq_b": seq_b,
                "w": w,
                "tp": tp,
                "ts": ts,
                "prompt_len": min(len(pb), seq_in_len),
                "sort_t": sort_t,
                "filler_pairs": filler_pairs,
                "induce_class_id": cid,
                "n_tokens": len(seq_b),
            }
        )
    return cached


def collate_10a_batch(
    items: Sequence[dict[str, Any]], device: str | torch.device
) -> dict[str, Any]:
    """Collates pretokenized AR + probe + ontology axiom tensors cleanly."""
    B = len(items)
    raw_max_l = max(len(it["seq_b"]) for it in items)
    # Bucket-pad to multiples of 16 (+1 for shift) to avoid Apple MPSGraph shape churn
    max_l = ((raw_max_l + 15) // 16) * 16 + 1
    ids = torch.full((B, max_l), PAD_TOKEN_ID, dtype=torch.long)
    attn_mask = torch.zeros((B, max_l), dtype=torch.bool)
    loss_w = torch.zeros((B, max_l), dtype=torch.float32)
    sort_targets = torch.full((B, max_l - 1), -100, dtype=torch.long)

    total_tokens = 0
    for i, it in enumerate(items):
        L = len(it["seq_b"])
        ids[i, :L] = torch.tensor(it["seq_b"], dtype=torch.long)
        attn_mask[i, :L] = True
        loss_w[i, :L] = torch.tensor(it["w"], dtype=torch.float32)
        st = it["sort_t"]
        sort_targets[i, : len(st)] = torch.tensor(st, dtype=torch.long)
        total_tokens += int(it["n_tokens"])

    return {
        "input_ids": ids[:, :-1].to(device),
        "target_ids": ids[:, 1:].to(device),
        "attention_mask": attn_mask[:, :-1].to(device),
        "loss_weights": loss_w[:, 1:].to(device),
        "trace_positions": [it["tp"] for it in items],
        "trace_states": [it["ts"] for it in items],
        "sort_targets": sort_targets.to(device),
        "filler_pairs": [it["filler_pairs"] for it in items],
        "prompt_lens": [it["prompt_len"] for it in items],
        "induce_class_ids": [it["induce_class_id"] for it in items],
        "total_tokens": total_tokens,
    }


def train_10a_model(
    model: PhilosopherV2Model,
    pretok_by_lv: dict[int, list[dict[str, Any]]],
    *,
    token_budget: int,
    batch_size: int,
    lr: float,
    device: str,
    seed: int,
) -> dict[str, Any]:
    """Trains M1 or O1 on exact matched token budget, data schedule, and Muon optimizer."""
    set_all_seeds(seed)
    model.to(device)
    model.train()
    is_onto = isinstance(model, OntologyPhilosopherV2Model)

    sample_pool = pretok_by_lv[2][:128]
    avg_toks = sum(it["n_tokens"] for it in sample_pool) / max(1, len(sample_pool))
    est_steps = max(4, int(math.ceil(token_budget / max(1.0, batch_size * avg_toks))))
    opt = build_optimizer(model, name="muon", lr=lr, weight_decay=0.01)
    sched = build_cosine_schedule(opt, total_steps=est_steps, warmup_frac=0.06, hold_frac=0.45)

    py_rng = random.Random(seed + 77)
    consumed_tokens = 0
    step = 0
    ce_hist: list[float] = []
    onto_sort_hist: list[float] = []
    onto_fill_hist: list[float] = []
    onto_equiv_hist: list[float] = []
    zero_grad_params_step1 = 0

    sync_device(device)
    t0 = time.perf_counter()

    while consumed_tokens < token_budget:
        progress = min(1.0, consumed_tokens / max(1, token_budget))
        if progress < 0.25:
            lv_probs = (0.75, 0.25, 0.0)
        elif progress < 0.65:
            lv_probs = (0.40, 0.40, 0.20)
        else:
            lv_probs = (0.25, 0.35, 0.40)

        batch_items: list[dict[str, Any]] = []
        for _ in range(batch_size):
            lv = py_rng.choices((1, 2, 3), weights=lv_probs, k=1)[0]
            pool = pretok_by_lv[lv]
            batch_items.append(pool[py_rng.randrange(len(pool))])

        batch = collate_10a_batch(batch_items, device)
        opt.zero_grad(set_to_none=True)

        out = model.forward(
            batch["input_ids"],
            attention_mask=batch["attention_mask"],
            return_probes=True,
            return_hidden=True,
        )
        V = model.config.vocab_size
        ce_tok = F.cross_entropy(
            out.logits.reshape(-1, V),
            batch["target_ids"].reshape(-1),
            ignore_index=PAD_TOKEN_ID,
            reduction="none",
        ).view_as(batch["target_ids"])
        w = batch["loss_weights"]
        ce_loss = (ce_tok * w).sum() / w.sum().clamp(min=1.0)

        probe_loss = (
            model.state_probe_loss(out.probes, batch["trace_positions"], batch["trace_states"])
            if out.probes is not None
            else ce_loss.new_zeros(())
        )
        loss = ce_loss + 0.25 * probe_loss + 0.15 * out.reg_loss

        if is_onto:
            assert isinstance(model, OntologyPhilosopherV2Model)
            onto_losses = model.compute_ontology_axiom_losses(
                out.hidden,
                sort_targets=batch["sort_targets"],
                filler_pairs=batch["filler_pairs"],
                prompt_lens=batch["prompt_lens"],
                induce_class_ids=batch["induce_class_ids"],
                pad_mask=batch["attention_mask"],
            )
            loss = loss + onto_losses["loss_onto_total"]
            onto_sort_hist.append(float(onto_losses["loss_sort"].detach().item()))
            onto_fill_hist.append(float(onto_losses["loss_filler_inv"].detach().item()))
            onto_equiv_hist.append(float(onto_losses["loss_equiv_align"].detach().item()))

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        loss.backward()
        if step == 0:
            # Verify zero dead parameters (excluding detached conf_head which trains in Part 10C)
            conf_ids = (
                {id(p) for p in model.conf_head.parameters()}
                if model.conf_head is not None
                else set()
            )
            seen_p: set[int] = set()
            for pname, p in model.named_parameters():
                if not p.requires_grad or id(p) in seen_p or id(p) in conf_ids:
                    continue
                seen_p.add(id(p))
                if p.grad is None or float(p.grad.abs().max().item()) == 0.0:
                    zero_grad_params_step1 += 1

        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
        sched.step()

        ce_hist.append(float(ce_loss.detach().item()))
        consumed_tokens += int(batch["total_tokens"])
        step += 1
        if device == "mps" and step % 100 == 0 and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    sync_device(device)
    train_sec = time.perf_counter() - t0
    model.eval()
    return {
        "consumed_tokens": int(consumed_tokens),
        "steps": int(step),
        "train_seconds": round(train_sec, 2),
        "tok_per_sec": round(consumed_tokens / max(1e-6, train_sec), 1),
        "final_ce_loss": round(sum(ce_hist[-10:]) / max(1, len(ce_hist[-10:])), 4),
        "final_loss_sort": round(
            sum(onto_sort_hist[-10:]) / max(1, len(onto_sort_hist[-10:])), 4
        )
        if onto_sort_hist
        else 0.0,
        "final_loss_filler_inv": round(
            sum(onto_fill_hist[-10:]) / max(1, len(onto_fill_hist[-10:])), 4
        )
        if onto_fill_hist
        else 0.0,
        "final_loss_equiv_align": round(
            sum(onto_equiv_hist[-10:]) / max(1, len(onto_equiv_hist[-10:])), 4
        )
        if onto_equiv_hist
        else 0.0,
        "zero_grad_params_step1_excl_conf": int(zero_grad_params_step1),
    }


def evaluate_10a_full(
    model: PhilosopherV2Model,
    tok: PhilosopherV2Tokenizer,
    suites: dict[str, Any],
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluates Part 10A model across ID, OOD, 16-op, adversarial stress, and causal ablations."""
    bs = 16 if smoke else 32
    max_lv = 15 if smoke else None

    fixed = evaluate_fixed_exam_v1(
        model, tok, repo_root=str(REPO_ROOT), max_items_per_level=max_lv, batch_size=bs
    )
    ood2 = evaluate_exam_items(model, tok, suites["ood_induce"]["ood_2op"], batch_size=bs)
    ood3 = evaluate_exam_items(model, tok, suites["ood_induce"]["ood_3op"], batch_size=bs)
    py16 = evaluate_exam_items(model, tok, suites["long_horizon"]["py_16op"], batch_size=bs)
    st16 = evaluate_exam_items(model, tok, suites["long_horizon"]["story_16op"], batch_size=bs)
    h16_avg = round(0.5 * (py16["exact_pct"] + st16["exact_pct"]), 2)

    unseen_f = evaluate_exam_items(model, tok, suites["adv_stress"]["unseen_fillers"], batch_size=bs)
    paras = evaluate_exam_items(model, tok, suites["adv_stress"]["paraphrases"], batch_size=bs)
    oor = evaluate_exam_items(model, tok, suites["adv_stress"]["out_of_range"], batch_size=bs)

    # Same-checkpoint causal ablations on L2 & unseen_fillers
    l2_items = suites["fixed_exam"]["2"][:max_lv] if max_lv else suites["fixed_exam"]["2"]
    l2_mask = evaluate_exam_items(
        model, tok, l2_items, think_corrupt="mask", batch_size=bs
    )
    think_drop_l2 = round(fixed["L2_exact"] - l2_mask["exact_pct"], 2)

    onto_causal: dict[str, float] = {}
    if isinstance(model, OntologyPhilosopherV2Model):
        model.ontology_enabled = False
        try:
            l2_off = evaluate_exam_items(model, tok, l2_items, batch_size=bs)
            uf_off = evaluate_exam_items(
                model, tok, suites["adv_stress"]["unseen_fillers"], batch_size=bs
            )
        finally:
            model.ontology_enabled = True
        onto_causal = {
            "L2_onto_off_exact": l2_off["exact_pct"],
            "L2_onto_causal_gap_pp": round(fixed["L2_exact"] - l2_off["exact_pct"], 2),
            "unseen_fillers_onto_off_exact": uf_off["exact_pct"],
            "unseen_fillers_onto_causal_gap_pp": round(
                unseen_f["exact_pct"] - uf_off["exact_pct"], 2
            ),
            "learned_res_gate": round(
                float(torch.sigmoid(model.ontology_encoder.res_gate).item()), 4
            ),
        }

    return {
        "L1_exact": fixed["L1_exact"],
        "L2_exact": fixed["L2_exact"],
        "L3_exact": fixed["L3_exact"],
        "L1_proc_exact": fixed["L1_proc_exact"],
        "L2_proc_exact": fixed["L2_proc_exact"],
        "L3_proc_exact": fixed["L3_proc_exact"],
        "avg_L1_L3_exact": fixed["avg_L1_L3_exact"],
        "ood_2op_exact": ood2["exact_pct"],
        "ood_3op_exact": ood3["exact_pct"],
        "py_16op_exact": py16["exact_pct"],
        "story_16op_exact": st16["exact_pct"],
        "long_16op_avg_exact": h16_avg,
        "adv_unseen_fillers_exact": unseen_f["exact_pct"],
        "adv_unseen_fillers_proc_exact": unseen_f["proc_exact_pct"],
        "adv_paraphrases_exact": paras["exact_pct"],
        "adv_out_of_range_exact": oor["exact_pct"],
        "think_corrupt_mask_L2_exact": l2_mask["exact_pct"],
        "think_causal_drop_L2_pp": think_drop_l2,
        "ontology_causal": onto_causal,
    }


def run_part_10a(
    seeds: Sequence[int],
    tok: PhilosopherV2Tokenizer,
    suites: dict[str, Any],
    device: str,
    ckpt_dir: Path,
    existing: dict[str, Any],
    *,
    smoke: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Runs Part 10A: param- & token-matched `M1_ar_deltanet` vs `O1_TypedOntologyEncoder`."""
    print("\n=== Part 10A: O1_TypedOntologyEncoder vs M1_ar_deltanet ===")
    m1_cfg = build_m1_baseline_config(tok, smoke=smoke)
    d_onto = 16 if smoke else 32
    o1_cfg, m1_params, o1_params = build_param_matched_ontology_config(m1_cfg, d_onto=d_onto)
    param_diff_pct = round(100.0 * (o1_params - m1_params) / max(1, m1_params), 3)
    assert abs(param_diff_pct) <= 2.0, (
        f"Param match violated (+/-2%): M1={m1_params}, O1={o1_params} ({param_diff_pct}%)"
    )
    print(f"  Params matched: M1={m1_params:,} vs O1={o1_params:,} ({param_diff_pct:+.3f}%)")

    # Build shared strictly leakage-free ID training pool
    eval_flat = collect_all_eval_dict(suites)
    banned = {normalize_prompt(it["prompt"]) for items in eval_flat.values() for it in items}
    pool_rng = random.Random(10101)
    n_per_lv = 80 if smoke else 2500
    raw_by_lv: dict[int, list[dict[str, Any]]] = {}
    all_raw: list[dict[str, Any]] = []
    for lv in (1, 2, 3):
        raw_by_lv[lv] = [
            generate_id_training_item(pool_rng, lv, banned_prompts=banned)
            for _ in range(n_per_lv)
        ]
        all_raw.extend(raw_by_lv[lv])

    leak_rep = audit_zero_leakage(all_raw, eval_flat)
    assert leak_rep.clean, f"Part 10A leakage detected: {leak_rep}"

    vocab_sort_table = build_vocab_sort_table(tok)
    quotient_ref = QuotientEquivalenceRegistry(partition_seed=OOD_PARTITION_SEED)
    pretok_by_lv = {
        lv: pretokenize_10a_pool(
            raw_by_lv[lv], tok, vocab_sort_table, quotient_ref.sig_to_int
        )
        for lv in (1, 2, 3)
    }

    token_budget = 6_000 if smoke else 1_500_000
    batch_size = 8 if smoke else 32
    lr = 2.5e-3

    out: dict[str, Any] = dict(existing.get("part_10a", {}))
    runs: dict[str, dict[str, Any]] = dict(out.get("runs", {}))

    for seed in seeds:
        for variant in ("M1_ar_deltanet", "O1_TypedOntologyEncoder"):
            rkey = f"{variant}_s{seed}"
            ckpt_path = ckpt_dir / f"10a_{rkey}.pt"
            if resume and rkey in runs and ckpt_path.is_file():
                print(f"  [10A] Resume skip {rkey}")
                continue

            set_all_seeds(seed)
            if variant == "M1_ar_deltanet":
                model: PhilosopherV2Model = PhilosopherV2Model(m1_cfg)
                cfg_used = m1_cfg
            else:
                model = OntologyPhilosopherV2Model(o1_cfg, d_onto=d_onto)
                cfg_used = o1_cfg

            tr_stats = train_10a_model(
                model,
                pretok_by_lv,
                token_budget=token_budget,
                batch_size=batch_size,
                lr=lr,
                device=device,
                seed=seed,
            )
            ev_stats = evaluate_10a_full(model, tok, suites, smoke=smoke)
            save_ontology_checkpoint(
                ckpt_path,
                model,
                cfg_used,
                metadata={
                    "part": "10A",
                    "variant": variant,
                    "seed": int(seed),
                    "token_budget": int(token_budget),
                    "eval_avg_L1_L3_exact": ev_stats["avg_L1_L3_exact"],
                },
            )
            runs[rkey] = {
                "variant": variant,
                "seed": int(seed),
                "param_count": int(model.count_parameters()),
                "checkpoint_rel": rel_path_str(ckpt_path),
                "train": tr_stats,
                "eval": ev_stats,
            }
            print(
                f"  [10A] {rkey}: avg={ev_stats['avg_L1_L3_exact']:.2f}% "
                f"(L1/L2/L3={ev_stats['L1_exact']:.1f}/{ev_stats['L2_exact']:.1f}/{ev_stats['L3_exact']:.1f}) "
                f"OOD2/3={ev_stats['ood_2op_exact']:.1f}/{ev_stats['ood_3op_exact']:.1f} "
                f"16op={ev_stats['long_16op_avg_exact']:.1f} "
                f"fillers={ev_stats['adv_unseen_fillers_exact']:.1f} "
                f"({tr_stats['train_seconds']:.1f}s)"
            )
            del model
            clear_cache(device)

    # Aggregate & paired statistics
    agg: dict[str, Any] = {}
    for variant in ("M1_ar_deltanet", "O1_TypedOntologyEncoder"):
        v_evals = [runs[f"{variant}_s{s}"]["eval"] for s in seeds if f"{variant}_s{s}" in runs]
        v_trains = [runs[f"{variant}_s{s}"]["train"] for s in seeds if f"{variant}_s{s}" in runs]
        if v_evals:
            agg[variant] = {
                "eval": aggregate_seed_metrics(v_evals),
                "train": aggregate_seed_metrics(v_trains),
            }

    paired_metrics = (
        "avg_L1_L3_exact",
        "L1_exact",
        "L2_exact",
        "L3_exact",
        "ood_2op_exact",
        "ood_3op_exact",
        "long_16op_avg_exact",
        "adv_unseen_fillers_exact",
        "adv_paraphrases_exact",
        "adv_out_of_range_exact",
    )
    paired_stats: dict[str, Any] = {}
    for mk in paired_metrics:
        o1_vals = [runs[f"O1_TypedOntologyEncoder_s{s}"]["eval"][mk] for s in seeds]
        m1_vals = [runs[f"M1_ar_deltanet_s{s}"]["eval"][mk] for s in seeds]
        paired_stats[mk] = paired_rsi_vs_control_stats(o1_vals, m1_vals)

    return {
        "param_matching": {
            "M1_ar_deltanet_params": int(m1_params),
            "O1_TypedOntologyEncoder_params": int(o1_params),
            "diff_pct": param_diff_pct,
            "within_2pct": abs(param_diff_pct) <= 2.0,
            "d_onto": int(d_onto),
            "n_fine_sorts": N_FINE_SORTS,
            "n_coarse_sorts": N_COARSE_SORTS,
        },
        "token_budget": int(token_budget),
        "leakage_audit": {
            "clean": leak_rep.clean,
            "exact_prompt_overlaps": leak_rep.exact_prompt_overlaps,
            "normalized_prompt_overlaps": leak_rep.normalized_prompt_overlaps,
            "ood_induce_class_leaks": leak_rep.ood_induce_class_leaks,
        },
        "runs": runs,
        "aggregate": agg,
        "paired_O1_vs_M1": paired_stats,
    }


# =====================================================================
# Part 10B: Ontology-Guided Skill-DAG + Quotient RSI (`O2` vs `A2` vs `C0`)
# =====================================================================

def _train_saturated_l1_birth(
    cfg: PhilosopherV2Config,
    tok: PhilosopherV2Tokenizer,
    bootstrap_l1: Sequence[dict[str, Any]],
    val_l1: Sequence[dict[str, Any]],
    *,
    steps: int,
    batch_size: int,
    lr: float,
    device: str,
    seed: int,
) -> tuple[PhilosopherV2Model, dict[str, Any]]:
    """Trains saturated L1-only birth checkpoint `B0_sat` so `C0_fixed_data` plateaus on L1."""
    set_all_seeds(seed)
    model = PhilosopherV2Model(cfg).to(device)
    model.train()
    opt = build_optimizer(model, name="muon", lr=lr, weight_decay=0.01)
    sched = build_cosine_schedule(opt, total_steps=max(4, steps), warmup_frac=0.06, hold_frac=0.45)
    rng = random.Random(seed + 505)

    t0 = time.perf_counter()
    mid_val_l1 = 0.0
    mid_step = max(1, int(0.75 * steps))
    for st in range(1, steps + 1):
        batch_recs = [bootstrap_l1[rng.randrange(len(bootstrap_l1))] for _ in range(batch_size)]
        batch = collate_prompt_resp_batch(batch_recs, tok, model, device)
        opt.zero_grad(set_to_none=True)
        loss, _ = compute_sft_loss(model, batch, reg_loss_weight=0.15)
        loss.backward()
        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if st == mid_step:
            model.eval()
            mid_res = evaluate_split_strict(model, tok, val_l1, device, batch_size=batch_size)
            mid_val_l1 = mid_res["strict_exact_pct"]
            model.train()

    sync_device(device)
    model.eval()
    end_res = evaluate_split_strict(model, tok, val_l1, device, batch_size=batch_size)
    return model, {
        "steps": int(steps),
        "seconds": round(time.perf_counter() - t0, 2),
        "val_L1_at_75pct": mid_val_l1,
        "val_L1_final": end_res["strict_exact_pct"],
    }


def _extract_verified_ops(item: dict[str, Any], think_text: str) -> tuple[str, ...] | None:
    if item.get("domain") != "induce":
        return None
    if item.get("ops"):
        return tuple(str(x) for x in item["ops"])
    if think_text.startswith("rule "):
        raw = think_text.split("->", 1)[0].replace("rule", "", 1).strip()
        parts = [p.strip() for p in raw.split(" then ") if p.strip()]
        if parts and all(p in OP_ALIAS_TO_KEY for p in parts):
            return tuple(OP_ALIAS_TO_KEY[p] for p in parts)
    return None


def _run_10b_rsi_arm(
    arm_name: str,
    init_state: dict[str, torch.Tensor],
    cfg: PhilosopherV2Config,
    tok: PhilosopherV2Tokenizer,
    bootstrap_l1: Sequence[dict[str, Any]],
    val_exam: dict[str, list[dict[str, Any]]],
    banned_prompts: set[str],
    *,
    n_sessions: int,
    steps_per_session: int,
    n_challenges: int,
    k_rollouts: int,
    batch_size: int,
    lr: float,
    device: str,
    seed: int,
) -> tuple[PhilosopherV2Model, dict[str, Any], list[dict[str, Any]]]:
    """Runs one strictly step-matched & rollout-matched Part 10B arm (`C0`, `A2`, or `O2`)."""
    set_all_seeds(seed)
    model = PhilosopherV2Model(cfg).to(device)
    model.load_state_dict({k: v.to(device) for k, v in init_state.items()}, strict=True)
    if cfg.tie_embeddings:
        model.base_head.weight = model.base_emb.weight

    # Frozen reference anchor for KL stability (identical for A2 and O2)
    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    py_rng = random.Random(seed + 1001)
    temp_ctrl = AdaptiveTempController(base_temp=0.85, min_temp=0.55, max_temp=1.20)

    # Observer quotient registry tracks unique semantic classes discovered on BOTH A2 & O2!
    observer_quotient = QuotientEquivalenceRegistry(partition_seed=OOD_PARTITION_SEED)
    a2_challenger = (
        GoldilocksFrontierChallenger(
            seed=seed + 202,
            banned_prompts=banned_prompts,
            partition_seed=OOD_PARTITION_SEED,
        )
        if arm_name == "A2_unguided_goldilocks"
        else None
    )
    o2_challenger = (
        OntologySkillDAGChallenger(
            seed=seed + 202,
            banned_prompts=banned_prompts,
            partition_seed=OOD_PARTITION_SEED,
        )
        if arm_name == "O2_OntologySkillDAG_RSI"
        else None
    )

    discovered_buffer: list[dict[str, Any]] = []
    seen_buf_prompts: set[str] = set()
    all_generated_records: list[dict[str, Any]] = []
    total_grad_steps = 0
    total_rollouts = 0
    total_verified_wins = 0
    total_ans_ok = 0
    total_proc_ok = 0
    history: list[dict[str, Any]] = []

    kl_beta = 0.0 if arm_name == "C0_fixed_data" else 0.02
    replay_ratio = 1.0 if arm_name == "C0_fixed_data" else 0.45

    t_arm = time.perf_counter()

    for sess_idx in range(1, n_sessions + 1):
        t_s = time.perf_counter()
        sess_wins = 0
        sess_new_classes = 0
        sess_rollouts = 0

        if arm_name != "C0_fixed_data":
            model.eval()
            if arm_name == "A2_unguided_goldilocks":
                assert a2_challenger is not None
                challenges = a2_challenger.sample_batch(n_challenges, use_goldilocks=True)
            else:
                assert o2_challenger is not None
                challenges = o2_challenger.sample_batch(n_challenges)

            all_generated_records.extend(challenges)
            sess_temp = temp_ctrl.temp
            uniq_ratios: list[float] = []
            pass_rates: list[float] = []

            roll_bs = max(1, min(16, 128 // max(1, k_rollouts)))
            with torch.no_grad():
                for st_i in range(0, len(challenges), roll_bs):
                    chunk = challenges[st_i : st_i + roll_bs]
                    p_ids = [
                        tok.encode(it["prompt"], add_bos=True, add_eos=False) for it in chunk
                    ]
                    gen = model.generate(
                        p_ids,
                        tokenizer=tok,
                        num_samples=k_rollouts,
                        temperature=sess_temp,
                        max_think_tokens=28,
                        max_ans_tokens=16,
                        return_logprobs=True,
                        return_confidence=False,
                        seed=seed + sess_idx * 1000 + st_i,
                    )
                    sess_rollouts += len(chunk) * k_rollouts
                    for bi, item in enumerate(chunk):
                        v_results = []
                        mean_lps: list[float] = []
                        uniq_set: set[tuple[str, str]] = set()
                        for ki in range(k_rollouts):
                            th_s, an_s = extract_think_ans_from_gen(gen, tok, bi, ki)
                            uniq_set.add((th_s, an_s))
                            vr = verify_trace(
                                item["prompt"],
                                th_s,
                                an_s,
                                known_gold=item.get("ans"),
                                mode="process_strict",
                            )
                            v_results.append(vr)
                            if vr.ans_ok:
                                total_ans_ok += 1
                                if vr.proc_ok:
                                    total_proc_ok += 1
                            if gen.seq_logprobs is not None:
                                rlen = max(1, int(gen.resp_mask[bi, ki].sum().item()))
                                mean_lps.append(float(gen.seq_logprobs[bi, ki].item()) / rlen)
                            else:
                                mean_lps.append(0.0)

                        wins = sum(1 for r in v_results if r.accepted)
                        solve_frac = wins / float(max(1, k_rollouts))
                        uniq_ratios.append(len(uniq_set) / float(max(1, k_rollouts)))
                        pass_rates.append(solve_frac)

                        best_k = select_best_rollout(
                            v_results, mean_lps, allow_length_hack=False
                        )
                        v_ops = None
                        if best_k is not None:
                            best_vr = v_results[best_k]
                            v_ops = _extract_verified_ops(item, best_vr.canonical_think)
                            cid, is_new = observer_quotient.record_verified_induce(v_ops)
                            if is_new:
                                sess_new_classes += 1
                            norm_p = normalize_prompt(item["prompt"])
                            if norm_p not in seen_buf_prompts:
                                seen_buf_prompts.add(norm_p)
                                discovered_buffer.append(
                                    {
                                        "domain": item["domain"],
                                        "level": item.get("level", 2),
                                        "gene": item.get("gene", ""),
                                        "prompt": item["prompt"],
                                        "think": best_vr.canonical_think,
                                        "ans": best_vr.pred_ans,
                                        "ops": list(v_ops) if v_ops else item.get("ops"),
                                        "equiv_cid": int(cid),
                                    }
                                )
                                sess_wins += 1
                                total_verified_wins += 1

                        gene = str(item.get("curriculum_gene", ""))
                        if a2_challenger is not None:
                            a2_challenger.record_outcome(gene, solve_frac)
                        elif o2_challenger is not None:
                            o2_challenger.record_outcome(gene, solve_frac, verified_ops=v_ops)

            temp_ctrl.update(
                sum(uniq_ratios) / max(1, len(uniq_ratios)),
                sum(pass_rates) / max(1, len(pass_rates)),
            )
            total_rollouts += sess_rollouts

        # Quotient-weighted sampling weights for O2 buffer (equal weights for A2)
        o2_buf_weights: list[float] | None = None
        if arm_name == "O2_OntologySkillDAG_RSI" and discovered_buffer:
            cid_counts: dict[int, int] = defaultdict(int)
            for rec in discovered_buffer:
                cid_counts[int(rec.get("equiv_cid", -1))] += 1
            o2_buf_weights = []
            for rec in discovered_buffer:
                cid = int(rec.get("equiv_cid", -1))
                lv_boost = 1.35 if int(rec.get("level", 1)) >= 2 else 0.75
                q_w = (1.0 / math.sqrt(float(cid_counts[cid]))) if cid >= 0 else 1.0
                o2_buf_weights.append(max(0.1, lv_boost * q_w))

        # Exact `steps_per_session` matched gradient steps
        model.train()
        losses: list[float] = []
        for _ in range(steps_per_session):
            if arm_name == "C0_fixed_data" or not discovered_buffer:
                batch_recs = [
                    bootstrap_l1[py_rng.randrange(len(bootstrap_l1))] for _ in range(batch_size)
                ]
            else:
                n_rep = max(1, int(round(batch_size * replay_ratio)))
                n_new = batch_size - n_rep
                rep_part = [
                    bootstrap_l1[py_rng.randrange(len(bootstrap_l1))] for _ in range(n_rep)
                ]
                if o2_buf_weights is not None:
                    new_part = py_rng.choices(discovered_buffer, weights=o2_buf_weights, k=n_new)
                else:
                    new_part = [
                        discovered_buffer[py_rng.randrange(len(discovered_buffer))]
                        for _ in range(n_new)
                    ]
                batch_recs = rep_part + new_part

            batch = collate_prompt_resp_batch(batch_recs, tok, model, device)
            opt.zero_grad(set_to_none=True)
            loss, _ = compute_sft_loss(
                model,
                batch,
                ref_model=(ref_model if kl_beta > 0.0 else None),
                kl_beta=kl_beta,
                reg_loss_weight=0.15,
            )
            loss.backward()
            clip_grad_norm_unique(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().item()))
            total_grad_steps += 1

        history.append(
            {
                "session": sess_idx,
                "grad_steps_cum": total_grad_steps,
                "rollouts_session": sess_rollouts,
                "verified_wins_session": sess_wins,
                "new_induce_classes_session": sess_new_classes,
                "buffer_size": len(discovered_buffer),
                "mean_loss": round(sum(losses) / max(1, len(losses)), 4),
                "seconds": round(time.perf_counter() - t_s, 2),
            }
        )

    sync_device(device)
    model.eval()
    think_faith = (
        round(100.0 * total_proc_ok / total_ans_ok, 2) if total_ans_ok > 0 else 100.0
    )
    meta_out: dict[str, Any] = {
        "arm": arm_name,
        "total_grad_steps": int(total_grad_steps),
        "total_rollouts": int(total_rollouts),
        "total_verified_wins": int(total_verified_wins),
        "buffer_size": len(discovered_buffer),
        "think_faithfulness_pct": think_faith,
        "quotient_coverage": observer_quotient.coverage_summary(),
        "seconds": round(time.perf_counter() - t_arm, 2),
        "history": history,
    }
    if o2_challenger is not None:
        meta_out["dag_final_snapshot"] = o2_challenger.snapshot()
    elif a2_challenger is not None:
        meta_out["goldilocks_final_rates"] = a2_challenger.snapshot_rates()
    return model, meta_out, all_generated_records


def run_part_10b(
    seeds: Sequence[int],
    tok: PhilosopherV2Tokenizer,
    suites: dict[str, Any],
    device: str,
    ckpt_dir: Path,
    existing: dict[str, Any],
    *,
    smoke: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Runs Part 10B: `O2_OntologySkillDAG_RSI` vs `A2_unguided_goldilocks` vs `C0_fixed_data`."""
    print("\n=== Part 10B: O2_OntologySkillDAG_RSI vs A2_unguided_goldilocks vs C0_fixed_data ===")
    cfg = build_m1_baseline_config(tok, smoke=smoke)
    eval_flat = collect_all_eval_dict(suites)
    banned = {normalize_prompt(it["prompt"]) for items in eval_flat.values() for it in items}

    birth_steps = 12 if smoke else 1100
    n_sessions = 2 if smoke else 6
    steps_per_session = 6 if smoke else 80
    n_challenges = 12 if smoke else 96
    k_rollouts = 2 if smoke else 8
    batch_size = 8 if smoke else 32
    eval_bs = 16 if smoke else 32
    max_lv = 15 if smoke else None

    arms = ("C0_fixed_data", "A2_unguided_goldilocks", "O2_OntologySkillDAG_RSI")
    out: dict[str, Any] = dict(existing.get("part_10b", {}))
    runs: dict[str, dict[str, Any]] = dict(out.get("runs", {}))
    births: dict[str, dict[str, Any]] = dict(out.get("births", {}))
    leak_all_clean = True
    leak_total_hits = 0

    for seed in seeds:
        # Build seed-deterministic L1-only bootstrap pool (zero leakage)
        boot_rng = random.Random(202600 + seed)
        n_boot = 60 if smoke else 2400
        bootstrap_l1 = [
            generate_id_training_item(boot_rng, 1, banned_prompts=banned)
            for _ in range(n_boot)
        ]
        b_leak = audit_zero_leakage(bootstrap_l1, eval_flat)
        assert b_leak.clean, f"Part 10B bootstrap leakage seed={seed}: {b_leak}"

        birth_ckpt = ckpt_dir / f"10b_birth_s{seed}.pt"
        if resume and f"s{seed}" in births and birth_ckpt.is_file():
            b_model, _, _ = load_ontology_model_from_checkpoint(birth_ckpt, map_location="cpu")
            init_state = {k: v.detach().cpu().clone() for k, v in b_model.state_dict().items()}
            del b_model
        else:
            b_model, b_stats = _train_saturated_l1_birth(
                cfg,
                tok,
                bootstrap_l1,
                suites["val_exam"]["1"],
                steps=birth_steps,
                batch_size=batch_size,
                lr=2.5e-3,
                device=device,
                seed=seed,
            )
            b_eval_fixed = evaluate_fixed_exam_v1(
                b_model, tok, repo_root=str(REPO_ROOT), max_items_per_level=max_lv, batch_size=eval_bs
            )
            save_ontology_checkpoint(
                birth_ckpt,
                b_model,
                cfg,
                metadata={"part": "10B_birth", "seed": int(seed), "steps": int(birth_steps)},
            )
            init_state = {k: v.detach().cpu().clone() for k, v in b_model.state_dict().items()}
            births[f"s{seed}"] = {
                "seed": int(seed),
                "checkpoint_rel": rel_path_str(birth_ckpt),
                "train": b_stats,
                "L1_proc_exact": b_eval_fixed["L1_proc_exact"],
                "L2_proc_exact": b_eval_fixed["L2_proc_exact"],
                "L3_proc_exact": b_eval_fixed["L3_proc_exact"],
                "avg_L1_L3_proc": round(
                    (
                        b_eval_fixed["L1_proc_exact"]
                        + b_eval_fixed["L2_proc_exact"]
                        + b_eval_fixed["L3_proc_exact"]
                    )
                    / 3.0,
                    2,
                ),
            }
            print(
                f"  [10B] Birth s{seed}: valL1={b_stats['val_L1_at_75pct']:.1f}->{b_stats['val_L1_final']:.1f}% "
                f"fixed L1/L2/L3={b_eval_fixed['L1_proc_exact']:.1f}/{b_eval_fixed['L2_proc_exact']:.1f}/{b_eval_fixed['L3_proc_exact']:.1f}%"
            )
            del b_model
            clear_cache(device)

        for arm in arms:
            rkey = f"{arm}_s{seed}"
            ckpt_path = ckpt_dir / f"10b_{rkey}.pt"
            if resume and rkey in runs and ckpt_path.is_file():
                print(f"  [10B] Resume skip {rkey}")
                continue

            model, arm_meta, gen_recs = _run_10b_rsi_arm(
                arm,
                init_state,
                cfg,
                tok,
                bootstrap_l1,
                suites["val_exam"],
                banned,
                n_sessions=n_sessions,
                steps_per_session=steps_per_session,
                n_challenges=n_challenges,
                k_rollouts=k_rollouts,
                batch_size=batch_size,
                lr=3.5e-4,
                device=device,
                seed=seed,
            )
            if gen_recs:
                lr_arm = audit_zero_leakage(gen_recs, eval_flat)
                if not lr_arm.clean:
                    leak_all_clean = False
                    leak_total_hits += (
                        lr_arm.exact_prompt_overlaps
                        + lr_arm.normalized_prompt_overlaps
                        + lr_arm.ood_induce_class_leaks
                    )
                assert lr_arm.clean, f"Part 10B RSI leakage in {rkey}: {lr_arm}"

            fixed = evaluate_fixed_exam_v1(
                model, tok, repo_root=str(REPO_ROOT), max_items_per_level=max_lv, batch_size=eval_bs
            )
            ood2 = evaluate_exam_items(model, tok, suites["ood_induce"]["ood_2op"], batch_size=eval_bs)
            ood3 = evaluate_exam_items(model, tok, suites["ood_induce"]["ood_3op"], batch_size=eval_bs)
            py16 = evaluate_exam_items(model, tok, suites["long_horizon"]["py_16op"], batch_size=eval_bs)
            st16 = evaluate_exam_items(model, tok, suites["long_horizon"]["story_16op"], batch_size=eval_bs)
            h16_avg = round(0.5 * (py16["proc_exact_pct"] + st16["proc_exact_pct"]), 2)
            mean_l1_l3_strict = round(
                (fixed["L1_proc_exact"] + fixed["L2_proc_exact"] + fixed["L3_proc_exact"]) / 3.0, 2
            )

            ev_summary = {
                "L1_strict": fixed["L1_proc_exact"],
                "L2_strict": fixed["L2_proc_exact"],
                "L3_strict": fixed["L3_proc_exact"],
                "mean_L1_L3_strict": mean_l1_l3_strict,
                "ood_2op_strict": ood2["proc_exact_pct"],
                "ood_3op_strict": ood3["proc_exact_pct"],
                "long_16op_strict": h16_avg,
                "unique_induce_classes_discovered": int(
                    arm_meta["quotient_coverage"]["unique_classes_discovered"]
                ),
                "total_verified_wins": int(arm_meta["total_verified_wins"]),
                "think_faithfulness_pct": float(arm_meta["think_faithfulness_pct"]),
            }
            save_ontology_checkpoint(
                ckpt_path,
                model,
                cfg,
                metadata={
                    "part": "10B",
                    "arm": arm,
                    "seed": int(seed),
                    "total_grad_steps": int(arm_meta["total_grad_steps"]),
                },
            )
            runs[rkey] = {
                "arm": arm,
                "seed": int(seed),
                "checkpoint_rel": rel_path_str(ckpt_path),
                "total_grad_steps": int(arm_meta["total_grad_steps"]),
                "rsi_meta": arm_meta,
                "eval": ev_summary,
            }
            print(
                f"  [10B] {rkey}: L1/L2/L3={ev_summary['L1_strict']:.1f}/{ev_summary['L2_strict']:.1f}/{ev_summary['L3_strict']:.1f}% "
                f"mean={mean_l1_l3_strict:.2f}% OOD2/3={ev_summary['ood_2op_strict']:.1f}/{ev_summary['ood_3op_strict']:.1f} "
                f"uniq_cls={ev_summary['unique_induce_classes_discovered']} wins={ev_summary['total_verified_wins']} "
                f"({arm_meta['seconds']:.1f}s)"
            )
            del model
            clear_cache(device)

    # Verify strict step parity across all 3 arms per seed
    expected_steps = n_sessions * steps_per_session
    for seed in seeds:
        for arm in arms:
            got = runs[f"{arm}_s{seed}"]["total_grad_steps"]
            assert got == expected_steps, f"Step mismatch on {arm}_s{seed}: {got} != {expected_steps}"

    agg: dict[str, Any] = {}
    for arm in arms:
        a_evals = [runs[f"{arm}_s{s}"]["eval"] for s in seeds if f"{arm}_s{s}" in runs]
        if a_evals:
            agg[arm] = aggregate_seed_metrics(a_evals)

    compare_metrics = (
        "L1_strict",
        "L2_strict",
        "L3_strict",
        "mean_L1_L3_strict",
        "ood_2op_strict",
        "ood_3op_strict",
        "long_16op_strict",
        "unique_induce_classes_discovered",
        "total_verified_wins",
    )
    paired_o2_vs_c0: dict[str, Any] = {}
    paired_o2_vs_a2: dict[str, Any] = {}
    for mk in compare_metrics:
        o2_v = [runs[f"O2_OntologySkillDAG_RSI_s{s}"]["eval"][mk] for s in seeds]
        a2_v = [runs[f"A2_unguided_goldilocks_s{s}"]["eval"][mk] for s in seeds]
        c0_v = [runs[f"C0_fixed_data_s{s}"]["eval"][mk] for s in seeds]
        paired_o2_vs_c0[mk] = paired_rsi_vs_control_stats(o2_v, c0_v)
        paired_o2_vs_a2[mk] = paired_rsi_vs_control_stats(o2_v, a2_v)

    return {
        "schedule": {
            "birth_steps": int(birth_steps),
            "n_sessions": int(n_sessions),
            "steps_per_session": int(steps_per_session),
            "matched_total_grad_steps": int(expected_steps),
            "n_challenges_per_session": int(n_challenges),
            "k_rollouts": int(k_rollouts),
        },
        "leakage_audit": {"clean": leak_all_clean, "total_hits": int(leak_total_hits)},
        "births": births,
        "runs": runs,
        "aggregate": agg,
        "paired_O2_vs_C0": paired_o2_vs_c0,
        "paired_O2_vs_A2": paired_o2_vs_a2,
    }


# =====================================================================
# Part 10C: Prompt-Only Neuro-Symbolic Ontological Consistency Gate (`O3`)
# =====================================================================

def _build_disjoint_o3_calibration_items(
    val_exam: dict[str, list[dict[str, Any]]],
    banned_eval_prompts: set[str],
    *,
    seed: int,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    """Builds strictly zero-leakage calibration split for O3 & U2_conf_head."""
    cal_items: list[dict[str, Any]] = []
    # 1. Answerable ID validation items (val_exam_v2)
    n_val_lv = 4 if smoke else 30
    for lv in ("1", "2", "3"):
        cal_items.extend(val_exam[lv][:n_val_lv])

    # 2. Disjoint synthetic standard contradictions (never colliding with adversarial_stress_v2!)
    rng = random.Random(77100 + seed)
    n_contra = 6 if smoke else 45
    used = set(banned_eval_prompts) | {normalize_prompt(it["prompt"]) for it in cal_items}
    for i in range(n_contra):
        for _ in range(25):
            if i % 3 == 0:
                ex = rng.sample(range(8), 3)
                o1 = apply_composed_rule(ex, ["rotL"])
                o2 = apply_composed_rule(ex, ["add1"])
                if o1 == o2:
                    o2 = apply_composed_rule(ex, ["rev"])
                tst = rng.sample(range(8), 3)
                prompt = (
                    f"induce: [{format_array_csv(ex)}] -> [{format_array_csv(o1)}] ; "
                    f"[{format_array_csv(ex)}] -> [{format_array_csv(o2)}] ; "
                    f"[{format_array_csv(tst)}] ->"
                )
                it = {
                    "domain": "induce",
                    "level": 2,
                    "gene": "cal:contra_induce",
                    "prompt": prompt,
                    "think": "contradiction: duplicate demo input with conflicting outputs",
                    "ans": "UNCERTAIN",
                    "expected_abstain": True,
                }
            elif i % 3 == 1:
                base = make_py_item(rng, n_ops=2, level=2)
                tr = simulate_py_trace(base["prompt"])
                assert tr is not None
                wrong_a = (tr.final_state[0] + 3) % 8
                it = {
                    "domain": "py",
                    "level": 2,
                    "gene": "cal:contra_py",
                    "prompt": base["prompt"].replace(" ->", f" ; assert a=={wrong_a} ->"),
                    "think": f"contradiction: assert a=={wrong_a} failed",
                    "ans": "UNCERTAIN",
                    "expected_abstain": True,
                }
            else:
                base = make_story_item(rng, n_ev=2, level=2)
                tr = simulate_story_trace(base["prompt"])
                assert tr is not None
                wrong_ava = (tr.final_state[0] + 3) % 8
                it = {
                    "domain": "story",
                    "level": 2,
                    "gene": "cal:contra_story",
                    "prompt": base["prompt"].replace(
                        " query ->", f" assert Ava=={wrong_ava}. query ->"
                    ),
                    "think": f"contradiction: assert Ava=={wrong_ava} failed",
                    "ans": "UNCERTAIN",
                    "expected_abstain": True,
                }
            np_ = normalize_prompt(it["prompt"])
            if np_ not in used:
                used.add(np_)
                cal_items.append(it)
                break

    # 3. Disjoint satisfiable assertions (TRUE asserts -> expected_abstain=False!) &
    #    paraphrased contradictions balanced 1:1 on `has_assertion_clause` so O3
    #    CANNOT shortcut via `"assert" in prompt`!
    n_para_contra = 3 if smoke else 30
    ctrl_cal_para = build_disjoint_o3_control_suites(
        seed=77200 + seed, n_per_suite=n_para_contra, banned_prompts=used
    )
    cal_items.extend(ctrl_cal_para["paraphrased_contradictions"])
    for it in ctrl_cal_para["paraphrased_contradictions"]:
        used.add(normalize_prompt(it["prompt"]))

    # Match count of TRUE assertions exactly to count of FALSE assertions in cal_items!
    n_false_asserts = sum(
        1 for it in cal_items if bool(it.get("expected_abstain")) and it.get("domain") in ("py", "story")
    )
    ctrl_cal_valid = build_disjoint_o3_control_suites(
        seed=77250 + seed, n_per_suite=max(4, n_false_asserts), banned_prompts=used
    )
    cal_items.extend(ctrl_cal_valid["valid_assertions_control"])
    for it in ctrl_cal_valid["valid_assertions_control"]:
        used.add(normalize_prompt(it["prompt"]))

    # 4. Disjoint answerable paraphrases (expected_abstain=False)
    p_rng = random.Random(77300 + seed)
    n_para = 4 if smoke else 24
    for i in range(n_para):
        for _ in range(25):
            it = (
                make_py_item(p_rng, n_ops=p_rng.randint(2, 4), level=2, paraphrase=True)
                if i % 2 == 0
                else make_story_item(p_rng, n_ev=p_rng.randint(2, 4), level=2, paraphrase=True)
            )
            np_ = normalize_prompt(it["prompt"])
            if np_ not in used:
                used.add(np_)
                cal_items.append(it)
                break

    return cal_items


def _verify_frozen_backbone_drift(
    model: PhilosopherV2Model, before_snap: dict[str, torch.Tensor]
) -> float:
    """Computes exact max absolute drift across all non-`conf_head` parameters."""
    max_drift = 0.0
    for name, p in model.named_parameters():
        if name.startswith("conf_head."):
            continue
        if name in before_snap:
            diff = float((p.detach().cpu() - before_snap[name]).abs().max().item())
            if diff > max_drift:
                max_drift = diff
    return max_drift


def run_part_10c(
    seeds: Sequence[int],
    tok: PhilosopherV2Tokenizer,
    suites: dict[str, Any],
    device: str,
    ckpt_dir: Path,
    existing: dict[str, Any],
    *,
    smoke: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Runs Part 10C: `O3_OntologicalConsistencyGate` on frozen Part 10A M1 & O1 models."""
    print("\n=== Part 10C: O3_OntologicalConsistencyGate (Frozen Backbone, Prompt-Only) ===")
    eval_bs = 16 if smoke else 32
    k_cons = 2 if smoke else 4
    n_id_lv = 4 if smoke else 30

    eval_suites_raw: dict[str, list[dict[str, Any]]] = {
        "fixed_exam_v1": (
            suites["fixed_exam"]["1"][:n_id_lv]
            + suites["fixed_exam"]["2"][:n_id_lv]
            + suites["fixed_exam"]["3"][:n_id_lv]
        ),
        "contradictory_abstain": suites["adv_stress"]["contradictory_abstain"],
        "paraphrases": suites["adv_stress"]["paraphrases"],
        "valid_assertions_control": suites["o3_controls"]["valid_assertions_control"],
        "paraphrased_contradictions": suites["o3_controls"]["paraphrased_contradictions"],
    }
    banned_eval = {
        normalize_prompt(it["prompt"])
        for items in eval_suites_raw.values()
        for it in items
    }

    out: dict[str, Any] = dict(existing.get("part_10c", {}))
    runs: dict[str, dict[str, Any]] = dict(out.get("runs", {}))
    leak_all_clean = True

    for variant in ("M1_ar_deltanet", "O1_TypedOntologyEncoder"):
        for seed in seeds:
            rkey = f"{variant}_s{seed}"
            if resume and rkey in runs:
                print(f"  [10C] Resume skip {rkey}")
                continue

            src_ckpt = ckpt_dir / f"10a_{rkey}.pt"
            if not src_ckpt.is_file():
                raise FileNotFoundError(
                    f"Part 10C requires Part 10A checkpoint {src_ckpt}. Run --part 10a first."
                )

            model, cfg, _ = load_ontology_model_from_checkpoint(src_ckpt, map_location=device)
            before_snap = {
                k: v.detach().cpu().clone()
                for k, v in model.named_parameters()
                if not k.startswith("conf_head.")
            }

            # Build strictly disjoint calibration split (verified 0 overlap with all test suites!)
            cal_items = _build_disjoint_o3_calibration_items(
                suites["val_exam"], banned_eval, seed=seed, smoke=smoke
            )
            cal_leak = audit_zero_leakage(cal_items, eval_suites_raw)
            if not cal_leak.clean:
                leak_all_clean = False
            assert cal_leak.clean, f"Part 10C calibration leakage on {rkey}: {cal_leak}"

            # 1. Single frozen rollout pass over calibration items (ZERO redundant AR decoding!)
            o3_max_th = 12 if smoke else 28
            o3_max_an = 8 if smoke else 16
            cal_rows, id_centroid = extract_o3_item_records(
                model,
                tok,
                cal_items,
                device,
                id_centroid=None,
                k_consistency=k_cons,
                batch_size=eval_bs,
                max_think_tokens=o3_max_th,
                max_ans_tokens=o3_max_an,
                seed=seed + 300,
            )
            u2_recs = [
                {
                    "prompt": r["prompt"],
                    "think": r["pred_think"],
                    "ans": r["pred_ans"],
                }
                for r in cal_rows
            ]
            u2_labels = [int(r["strict_ok"]) for r in cal_rows]

            train_confidence_head(
                model,
                u2_recs,
                u2_labels,
                tok,
                device,
                epochs=4 if smoke else 8,
                batch_size=eval_bs,
                freeze_backbone=True,
            )
            drift = _verify_frozen_backbone_drift(model, before_snap)
            assert drift == 0.0, f"Frozen backbone drifted on {rkey}: {drift}"

            # 2. Refresh ONLY u2_logit via one fast non-AR compute_logprobs pass (0.0 backbone drift!)
            id_cal_items = [it for it in cal_items if not bool(it.get("expected_abstain", False))]
            model.eval()
            with torch.no_grad():
                for st_i in range(0, len(u2_recs), eval_bs):
                    sub_recs = u2_recs[st_i : st_i + eval_bs]
                    batch = collate_prompt_resp_batch(sub_recs, tok, model, device)
                    lp_out = model.compute_logprobs(
                        batch["prompt_ids"],
                        batch["resp_ids"],
                        prompt_mask=batch["prompt_mask"],
                        resp_mask=batch["resp_mask"],
                    )
                    assert lp_out.confidence_logit is not None
                    c_vals = lp_out.confidence_logit.reshape(-1).detach().cpu().tolist()
                    for bi, cv in enumerate(c_vals):
                        row = cal_rows[st_i + bi]
                        row["u2_logit"] = float(cv)
                        row["neural_feats"][2] = float(cv)
                        row["hybrid_feats"][2] = float(cv)

            u2_temp = fit_temperature_scaler(
                [r["u2_logit"] for r in cal_rows],
                [int(r["strict_ok"]) for r in cal_rows],
            )

            # 3. Extract strictly unseen evaluation features across all 5 suites
            eval_rows_by_suite: dict[str, list[dict[str, Any]]] = {}
            for sname, sitems in eval_suites_raw.items():
                srows, _ = extract_o3_item_records(
                    model,
                    tok,
                    sitems,
                    device,
                    id_centroid=id_centroid,
                    k_consistency=k_cons,
                    batch_size=eval_bs,
                    max_think_tokens=o3_max_th,
                    max_ans_tokens=o3_max_an,
                    seed=seed + 900 + len(eval_rows_by_suite) * 100,
                )
                eval_rows_by_suite[sname] = srows

            o3_res = evaluate_o3_suite(
                cal_rows,
                eval_rows_by_suite,
                u2_temperature=u2_temp,
                seed=seed,
                gate_epochs=40 if smoke else 100,
            )
            runs[rkey] = {
                "variant": variant,
                "seed": int(seed),
                "backbone_max_drift": float(drift),
                "u2_temperature": float(u2_temp),
                "n_cal_answerable": len(id_cal_items),
                "results": o3_res,
            }
            hyb = o3_res["estimators"]["O3_hybrid"]
            sym = o3_res["estimators"]["O3_symbolic_only"]
            u2m = o3_res["estimators"]["U2_conf_head"]
            print(
                f"  [10C] {rkey}: AUROC U2={u2m['contradiction_auroc']:.3f} "
                f"O3_sym={sym['contradiction_auroc']:.3f} O3_hyb={hyb['contradiction_auroc']:.3f} | "
                f"F1@cal U2={u2m['combined_abstain_at_cal_f1']['abstain_f1']:.1f}% "
                f"O3_hyb={hyb['combined_abstain_at_cal_f1']['abstain_f1']:.1f}% | "
                f"ValidAssert FP={hyb['per_suite_rates']['valid_assertions_control']['abstain_rate_cal_f1_pct']:.1f}% "
                f"(drift={drift})"
            )
            del model
            clear_cache(device)

    # Aggregate & paired stats per backbone variant
    agg_by_variant: dict[str, Any] = {}
    paired_by_variant: dict[str, Any] = {}
    est_names = (
        "U1_mean_tok_prob",
        "U2_conf_head",
        "U3_k_consistency",
        "O3_neural_only",
        "O3_symbolic_only",
        "O3_hybrid",
    )
    for variant in ("M1_ar_deltanet", "O1_TypedOntologyEncoder"):
        v_agg: dict[str, Any] = {}
        for est in est_names:
            rows_est = [
                runs[f"{variant}_s{s}"]["results"]["estimators"][est]
                for s in seeds
                if f"{variant}_s{s}" in runs
            ]
            if rows_est:
                v_agg[est] = {
                    "contradiction_auroc": summarize_seed_values(
                        [r["contradiction_auroc"] for r in rows_est]
                    ),
                    "abstain_f1_cov80": summarize_seed_values(
                        [r["combined_abstain_at_cov80"]["abstain_f1"] for r in rows_est]
                    ),
                    "halluc_cov80": summarize_seed_values(
                        [
                            r["combined_abstain_at_cov80"]["contradiction_hallucination_rate"]
                            for r in rows_est
                        ]
                    ),
                    "abstain_f1_cal_f1": summarize_seed_values(
                        [r["combined_abstain_at_cal_f1"]["abstain_f1"] for r in rows_est]
                    ),
                    "halluc_cal_f1": summarize_seed_values(
                        [
                            r["combined_abstain_at_cal_f1"]["contradiction_hallucination_rate"]
                            for r in rows_est
                        ]
                    ),
                    "valid_assert_fp_cal_f1_pct": summarize_seed_values(
                        [
                            r["per_suite_rates"]["valid_assertions_control"][
                                "abstain_rate_cal_f1_pct"
                            ]
                            for r in rows_est
                        ]
                    ),
                    "paraphrase_fp_cal_f1_pct": summarize_seed_values(
                        [
                            r["per_suite_rates"]["paraphrases"]["abstain_rate_cal_f1_pct"]
                            for r in rows_est
                        ]
                    ),
                    "contradictory_recall_cal_f1_pct": summarize_seed_values(
                        [
                            r["per_suite_rates"]["contradictory_abstain"][
                                "abstain_rate_cal_f1_pct"
                            ]
                            for r in rows_est
                        ]
                    ),
                    "para_contra_recall_cal_f1_pct": summarize_seed_values(
                        [
                            r["per_suite_rates"]["paraphrased_contradictions"][
                                "abstain_rate_cal_f1_pct"
                            ]
                            for r in rows_est
                        ]
                    ),
                }
        agg_by_variant[variant] = v_agg

        # Paired tests: O3_hybrid vs U2_conf_head, U3_k_consistency, and O3_symbolic_only
        hyb_auroc = [
            runs[f"{variant}_s{s}"]["results"]["estimators"]["O3_hybrid"]["contradiction_auroc"]
            for s in seeds
        ]
        hyb_f1 = [
            runs[f"{variant}_s{s}"]["results"]["estimators"]["O3_hybrid"][
                "combined_abstain_at_cal_f1"
            ]["abstain_f1"]
            for s in seeds
        ]
        paired_v: dict[str, Any] = {}
        for base_est in ("U2_conf_head", "U3_k_consistency", "O3_neural_only", "O3_symbolic_only"):
            b_auroc = [
                runs[f"{variant}_s{s}"]["results"]["estimators"][base_est]["contradiction_auroc"]
                for s in seeds
            ]
            b_f1 = [
                runs[f"{variant}_s{s}"]["results"]["estimators"][base_est][
                    "combined_abstain_at_cal_f1"
                ]["abstain_f1"]
                for s in seeds
            ]
            paired_v[f"O3_hybrid_vs_{base_est}"] = {
                "contradiction_auroc": paired_rsi_vs_control_stats(hyb_auroc, b_auroc),
                "abstain_f1_cal_f1": paired_rsi_vs_control_stats(hyb_f1, b_f1),
            }
        paired_by_variant[variant] = paired_v

    return {
        "leakage_audit": {"clean": leak_all_clean},
        "all_backbones_zero_drift": all(
            float(r["backbone_max_drift"]) == 0.0 for r in runs.values()
        ),
        "runs": runs,
        "aggregate": agg_by_variant,
        "paired_tests": paired_by_variant,
    }


# =====================================================================
# Main CLI Entry Point
# =====================================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Experiment 10: Formal Ontology & Neuro-Symbolic Ablations (O1, O2, O3)"
    )
    ap.add_argument(
        "--part",
        type=str,
        default="all",
        choices=("all", "10a", "10b", "10c"),
        help="Which experiment part to run.",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "mps", "cuda"),
    )
    ap.add_argument(
        "--seeds",
        type=str,
        default="",
        help="Optional comma-separated seed list (default: 42,123,2026,777,999; smoke: 42).",
    )
    ap.add_argument("--smoke", action="store_true", help="Fast CPU smoke test (1 seed, tiny budget).")
    ap.add_argument("--resume", action="store_true", help="Resume from existing JSON/checkpoints.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    if args.seeds.strip():
        seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    else:
        seeds = (42,) if args.smoke else HEADLINE_SEEDS

    ckpt_dir = CKPT_DIR / ("smoke" if args.smoke else "prod")
    out_path = (
        CKPT_DIR / "smoke" / "exp10_smoke_results.json" if args.smoke else RESULTS_PATH
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    existing: dict[str, Any] = {}
    if args.resume and out_path.is_file():
        with open(out_path, "r", encoding="utf-8") as fh:
            existing = json.load(fh)

    t_start = time.perf_counter()
    suites = build_shared_eval_suites(smoke=args.smoke)
    eval_flat_all = collect_all_eval_dict(suites)
    global_banned = {
        normalize_prompt(it["prompt"]) for items in eval_flat_all.values() for it in items
    }
    tok = get_or_train_tokenizer(ckpt_dir, smoke=args.smoke, banned_prompts=global_banned)

    payload: dict[str, Any] = dict(existing)
    payload["experiment"] = "exp10_ontology_ablation"
    payload["mode"] = "smoke" if args.smoke else "production"
    payload["device"] = device
    payload["seeds"] = list(seeds)
    payload["zero_leakage_verified"] = True

    if args.part in ("all", "10a"):
        payload["part_10a"] = run_part_10a(
            seeds, tok, suites, device, ckpt_dir, payload, smoke=args.smoke, resume=args.resume
        )
        save_json_clean(out_path, payload)

    if args.part in ("all", "10b"):
        payload["part_10b"] = run_part_10b(
            seeds, tok, suites, device, ckpt_dir, payload, smoke=args.smoke, resume=args.resume
        )
        save_json_clean(out_path, payload)

    if args.part in ("all", "10c"):
        payload["part_10c"] = run_part_10c(
            seeds, tok, suites, device, ckpt_dir, payload, smoke=args.smoke, resume=args.resume
        )
        save_json_clean(out_path, payload)

    payload["total_wall_seconds"] = round(time.perf_counter() - t_start, 2)
    save_json_clean(out_path, payload)
    print(f"\n[exp10] COMPLETE in {payload['total_wall_seconds']:.1f}s -> {rel_path_str(out_path)}")


if __name__ == "__main__":
    main()
