#!/usr/bin/env python3
"""Experiment 12: Philosopher v4.0 — 500M Sparse-MoE + Wreath + Huginn + DeltaProduct + MTP Pretrain.

Implements the complete Phase 1 (`exp12`) falsifiable experimental pipeline specified in
`docs/v40_research_and_corpus_blueprint.md`:

  - **Part `diag`:** Exact `v4_500m_moe_wreath` (`~501.67M` unique / `~67.10M` 1-pass / `~88.33M`
    `R=2` active) & `12M` param/VRAM budgets, `V = 8192` `superbpe_op_atomic_v4` tokenizer build &
    atomicity/compression verification, 5-axis `audit_v4_zero_leakage`, and CPU zero-dead-grad check.

  - **Part `ablation12m` (Part 12A — 12M 3-Seed Micro-Ablations):**
    Controlled 3-seed comparison across 5 matched `~12M` arms (`A0_v3_baseline`,
    `A1_auxfree_qk_moonlight`, `A2_plus_deltaproduct_nh2`, `A3_full_v4_huginn_mtp_yarn`,
    and `A3_bad_loop_wreath` negative control verifying `L0-L5` unlooped Wreath necessity),
    scored on `fixed_exam_v1`, `16/32/64-op` long horizon, `ai_knowledge_qa_test`, MoE/Wreath
    health, MTP `D=2` speculative parity/speedup, and paired two-sided `scipy.stats.ttest_rel`.

  - **Part `flagship500m` (Part 12B — `v4_500m_moe_wreath` Full MPS Pretrain):**
    Trains the flagship `501.67M` v4.0 model on the strictly zero-leakage 4-pillar curriculum
    (`40%` formal + RPR + abstain, `15%` optional runtime-only `--curated-dir`, `20%` grounded
    AI/architecture/RSI/WSP Q&A, `25%` multi-turn `<tool>`/`<obs>` arithmetic, JSON & research
    trajectories with Search-R1 `<obs>` loss masking), evaluating:
      * Formal `L1-L3`, `val_exam_v2`, `ood_induce_v2`, `16/32/64-op`, `adversarial_stress_v2`,
      * Variable test-time Huginn depth `R in {1, 2, 3}`,
      * `ai_knowledge_qa_test`, `tool_math_json_test`, `internet_research_test`,
      * `<think>` causal mask/shuffle ablation, Wreath tracker lock, FP8 E4M3 weight drop,
      * Native zero-drop MoE `bs = 1 vs 16 vs 32` parity,
      * MTP `D=2` lossless speculative parity (`0.0000 pp`), `rollback_leakage_max_diff == 0.0`,
        `max_bf16_ulp_gap`, acceptance rate & `B=1` speedup (+ PromptLookup hybrid),
      * `weights_only=True` disk reload parity (`0.0000 pp`).

STRICT SAFETY, DISK & PRIVACY RULES:
  - External curated corpora are read strictly read-only via `--curated-dir` or
    `PHILOSOPHER_CURATED_DIR` (NEVER hardcoded user paths, NEVER copied into git).
  - Hard disk guards: abort checkpointing if free SSD < 65 GiB; keep `checkpoints_v2/exp12/`
    <= 2.2 GiB via atomic rolling weight-only BF16 saves (`~975 MB` for 500M).
  - All JSON artifacts audited via `assert_privacy_clean` (zero PII, zero home paths, finite floats).

Usage:
  python3 exp12_v4_architecture_and_pretrain.py --smoke --device cpu
  python3 exp12_v4_architecture_and_pretrain.py --part diag --device cpu
  PHILOSOPHER_CURATED_DIR=/path/to/curated python3 exp12_v4_architecture_and_pretrain.py --part all --resume
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import random
import resource
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from philosopher_v2.abstention_trainer import build_true_assert_specificity_probe
from philosopher_v2.checkpoint import assert_privacy_clean, save_json_clean
from philosopher_v2.curated_data import (
    CuratedDatasetBundle,
    load_curated_splits,
    resolve_curated_dir,
    tokenizer_agnostic_concept_overlap,
)
from philosopher_v2.eval_bridge import pretokenize_ar_pool, resolve_device, sync_device
from philosopher_v2.ood_benchmarks import (
    build_adversarial_stress_v2,
    build_long_horizon_v2,
    build_ood_induce_v2,
    build_val_exam_v2,
    load_fixed_exam_v1,
)
from philosopher_v2.optimizers import build_cosine_schedule, clip_grad_norm_unique
from philosopher_v2.process_verifier import verify_trace
from philosopher_v2.quantization import quantize_fp8_e4m3
from philosopher_v2.research_tools import ResearchSession, attach_research_tools
from philosopher_v2.scale_500m import score_verifiable_predictions
from philosopher_v2.tool_sandbox import ToolSandbox, run_tool_augmented_generation
from philosopher_v2.v4_corpus import (
    V4CorpusBundle,
    audit_v4_zero_leakage,
    build_v4_training_corpus,
    format_v4_response_text,
    jaccard_similarity,
    score_ai_knowledge_answer,
    score_research_trajectory,
    score_tool_math_json_answer,
    word_token_set,
)
from philosopher_v2.v4_model import (
    AuxLossFreeSparseMoE,
    PhilosopherV4Config,
    PhilosopherV4Model,
    PhilosopherV4Tokenizer,
    audit_v4_speculative_parity_and_rollback,
    build_superbpe_op_atomic_v4,
    build_v4_loss_mask,
    build_v4_optimizer,
    compute_v4_lm_loss,
    estimate_v4_memory_gb,
    greedy_decode_v4_cached,
    load_v4_checkpoint,
    measure_v4_param_counts,
    preset_v4_12m_moe_wreath_proxy,
    preset_v4_500m_moe_wreath,
    preset_v4_smoke,
    save_v4_checkpoint,
    verify_v4_tokenizer_atomics,
    verify_zero_dead_parameters_v4,
)

REPO_ROOT = Path(__file__).resolve().parent
MIN_FREE_DISK_GIB = 65.0
MAX_EXP12_CKPT_GIB = 2.20

PART12A_ARMS: tuple[str, ...] = (
    "A0_v3_baseline",
    "A1_auxfree_qk_moonlight",
    "A2_plus_deltaproduct_nh2",
    "A3_full_v4_huginn_mtp_yarn",
    "A3_bad_loop_wreath",
)


# =====================================================================
# 1. Determinism, Memory/Disk Safety Guards & Atomic Result Flush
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
    if device.startswith("mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def measure_memory_telemetry(device: str) -> dict[str, float]:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_gb = float(ru) / (1024.0**3) if sys.platform == "darwin" else float(ru) / (1024.0**2)
    out: dict[str, float] = {"peak_rss_gb": round(peak_rss_gb, 4)}
    if device.startswith("mps") and torch.backends.mps.is_available():
        if hasattr(torch.mps, "current_allocated_memory"):
            out["mps_current_allocated_gb"] = round(
                float(torch.mps.current_allocated_memory()) / (1024.0**3), 4
            )
        if hasattr(torch.mps, "driver_allocated_memory"):
            out["mps_driver_allocated_gb"] = round(
                float(torch.mps.driver_allocated_memory()) / (1024.0**3), 4
            )
    elif device.startswith("cuda") and torch.cuda.is_available():
        out["cuda_max_allocated_gb"] = round(
            float(torch.cuda.max_memory_allocated()) / (1024.0**3), 4
        )
    return out


def measure_disk_telemetry(ckpt_dir: Path) -> dict[str, float]:
    usage = shutil.disk_usage(REPO_ROOT)
    gib = float(1024**3)
    dir_bytes = 0
    if ckpt_dir.exists():
        for p in ckpt_dir.rglob("*"):
            if p.is_file():
                dir_bytes += p.stat().st_size
    return {
        "disk_free_gb": round(usage.free / gib, 2),
        "disk_total_gb": round(usage.total / gib, 2),
        "disk_used_pct": round(100.0 * usage.used / max(1, usage.total), 2),
        "exp12_ckpt_dir_gb": round(dir_bytes / gib, 4),
    }


def assert_disk_budget_ok(ckpt_dir: Path, *, next_write_gb: float = 0.0) -> None:
    tel = measure_disk_telemetry(ckpt_dir)
    if tel["disk_free_gb"] < MIN_FREE_DISK_GIB:
        raise RuntimeError(
            f"Hard disk safety floor triggered: free={tel['disk_free_gb']:.2f} GiB < {MIN_FREE_DISK_GIB:.1f} GiB"
        )
    if tel["exp12_ckpt_dir_gb"] + float(next_write_gb) > MAX_EXP12_CKPT_GIB + 0.15:
        raise RuntimeError(
            f"exp12 checkpoint disk budget exceeded: current={tel['exp12_ckpt_dir_gb']:.3f} GiB + "
            f"next={next_write_gb:.3f} GiB > cap={MAX_EXP12_CKPT_GIB:.2f} GiB"
        )


def flush_results_atomic(out_path: Path, payload: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    assert_privacy_clean(payload)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    save_json_clean(tmp, payload)
    tmp.replace(out_path)


def adaptive_wreath_overrides(progress: float, recent_loss: float) -> dict[str, Any]:
    """Post-convergence Wreath v1.2 locking schedule (prevents premature freeze)."""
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


# =====================================================================
# 2. V4 Pretokenization (Search-R1 <obs> Mask + Trace Probes + Buckets)
# =====================================================================

def pretokenize_v4_records(
    records: Sequence[dict[str, Any]],
    tokenizer: PhilosopherV4Tokenizer,
    *,
    max_seq_len: int = 512,
    use_formal_probes: bool = False,
) -> list[dict[str, Any]]:
    """Pretokenizes v4 corpus records with exact Search-R1 ``<obs>...</obs>`` loss masking."""
    if not records:
        return []

    # For pure formal `py:/story:/induce:` items, reuse `pretokenize_ar_pool(..., include_probes=True)` to preserve exact Wreath probe labels!
    if use_formal_probes:
        base_pretok = pretokenize_ar_pool(
            list(records), tokenizer, max_seq_len=max_seq_len, include_probes=True
        )
        out_f: list[dict[str, Any]] = []
        for rec, pt in zip(records, base_pretok):
            seq_b = list(pt["seq_b"])
            if len(seq_b) < 3:
                continue
            raw_w = list(pt["w"])
            # Align loss weights cleanly to target_ids = seq_b[1:]
            lw_list = raw_w[1:] if len(raw_w) == len(seq_b) else raw_w[: len(seq_b) - 1]
            if len(lw_list) < len(seq_b) - 1:
                lw_list = lw_list + [0.0] * ((len(seq_b) - 1) - len(lw_list))
            out_f.append(
                {
                    "input_ids": seq_b[:-1],
                    "target_ids": seq_b[1:],
                    "loss_weights": lw_list,
                    "n_tokens": len(seq_b) - 1,
                    "trace_positions": list(pt.get("tp", [])),
                    "trace_states": list(pt.get("ts", [])),
                    "is_abstain": 1.0 if bool(rec.get("expected_abstain", False)) else 0.0,
                    "stream": str(rec.get("stream", "formal")),
                    "level": int(rec.get("level", 2)),
                }
            )
        return out_f

    pad_id = tokenizer.pad_token_id
    obs_s = tokenizer.obs_start_id
    obs_e = tokenizer.obs_end_id
    out: list[dict[str, Any]] = []

    for rec in records:
        prompt = str(rec.get("prompt", "")).strip()
        resp = format_v4_response_text(rec)
        p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        r_ids = tokenizer.encode(resp, add_bos=False, add_eos=True)
        # Keep full response intact when truncating over-long prompts
        if len(p_ids) + len(r_ids) > max_seq_len + 1:
            max_p = max(16, (max_seq_len + 1) - len(r_ids))
            if len(p_ids) > max_p:
                p_ids = p_ids[:max_p]
            if len(p_ids) + len(r_ids) > max_seq_len + 1:
                r_ids = r_ids[: max(4, (max_seq_len + 1) - len(p_ids))]
        full = p_ids + r_ids
        if len(full) < 3:
            continue
        lw = build_v4_loss_mask(
            full,
            prompt_len=len(p_ids),
            obs_start_id=obs_s,
            obs_end_id=obs_e,
            pad_token_id=pad_id,
            shifted_targets=True,
        )
        if float(lw.sum().item()) <= 0.0:
            continue
        out.append(
            {
                "input_ids": full[:-1],
                "target_ids": full[1:],
                "loss_weights": lw.tolist(),
                "n_tokens": len(full) - 1,
                "trace_positions": [],
                "trace_states": [],
                "is_abstain": 1.0 if bool(rec.get("expected_abstain", False)) else 0.0,
                "stream": str(rec.get("stream", "unknown")),
                "level": int(rec.get("level", 2)),
            }
        )
    return out


def collate_v4_bucketed(
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    pad_id: int,
    bucket: int = 64,
    max_seq_len: int = 512,
) -> dict[str, Any]:
    """Collates pretokenized v4 items with static MPSGraph bucket padding (`64`/`128`/`256`)."""
    B = len(items)
    raw_max = max(len(it["input_ids"]) for it in items)
    target_T = min(int(max_seq_len), max(bucket, ((raw_max + bucket - 1) // bucket) * bucket))

    inp = torch.full((B, target_T), int(pad_id), dtype=torch.long)
    tgt = torch.full((B, target_T), int(pad_id), dtype=torch.long)
    am = torch.zeros((B, target_T), dtype=torch.bool)
    lw = torch.zeros((B, target_T), dtype=torch.float32)
    abstain_y = torch.zeros((B,), dtype=torch.float32)
    t_pos: list[list[int]] = []
    t_st: list[list[tuple[int, int, int, int]]] = []
    total_toks = 0

    for b, it in enumerate(items):
        seq_in = it["input_ids"][:target_T]
        seq_tg = it["target_ids"][:target_T]
        seq_lw = it["loss_weights"][:target_T]
        L = len(seq_in)
        inp[b, :L] = torch.tensor(seq_in, dtype=torch.long)
        tgt[b, :L] = torch.tensor(seq_tg, dtype=torch.long)
        am[b, :L] = True
        lw[b, :L] = torch.tensor(seq_lw, dtype=torch.float32)
        abstain_y[b] = float(it.get("is_abstain", 0.0))
        t_pos.append(list(it.get("trace_positions", [])))
        t_st.append(list(it.get("trace_states", [])))
        total_toks += L

    return {
        "input_ids": inp.to(device),
        "target_ids": tgt.to(device),
        "attention_mask": am.to(device),
        "loss_weights": lw.to(device),
        "is_abstain": abstain_y.to(device),
        "trace_positions": t_pos,
        "trace_states": t_st,
        "total_tokens": total_toks,
        "seq_bucket": target_T,
    }


def pretokenize_v4_corpus_pools(
    bundle: V4CorpusBundle,
    tokenizer: PhilosopherV4Tokenizer,
    *,
    max_seq_len_formal: int = 256,
    max_seq_len_long: int = 512,
) -> dict[str, Any]:
    """Pretokenizes all 4 v4.0 curriculum pillars cleanly with `<obs>` masking & probe labels."""
    formal_by_lv: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}
    rpr_rows: list[dict[str, Any]] = []
    for rec in bundle.formal_train:
        if str(rec.get("prompt", "")).strip().lower().startswith(("py:", "story:", "induce:")):
            lv = max(1, min(3, int(rec.get("level", 2))))
            formal_by_lv[lv].append(rec)
        else:
            rpr_rows.append(rec)

    pretok_formal_lv = {
        lv: pretokenize_v4_records(rows, tokenizer, max_seq_len=max_seq_len_formal, use_formal_probes=True)
        for lv, rows in formal_by_lv.items()
    }
    pretok_rpr = pretokenize_v4_records(rpr_rows, tokenizer, max_seq_len=max_seq_len_formal, use_formal_probes=False)
    pretok_abstain = pretokenize_v4_records(
        bundle.abstention_train, tokenizer, max_seq_len=max_seq_len_formal, use_formal_probes=False
    )
    pretok_curated = pretokenize_v4_records(
        bundle.curated_train, tokenizer, max_seq_len=max_seq_len_long, use_formal_probes=False
    )
    pretok_ai = pretokenize_v4_records(
        bundle.ai_knowledge_train, tokenizer, max_seq_len=max_seq_len_long, use_formal_probes=False
    )
    pretok_tool_pos = pretokenize_v4_records(
        bundle.tool_calc_json_train + bundle.tool_research_train,
        tokenizer,
        max_seq_len=max_seq_len_long,
        use_formal_probes=False,
    )
    pretok_tool_neg = pretokenize_v4_records(
        bundle.tool_abstain_train,
        tokenizer,
        max_seq_len=max_seq_len_long,
        use_formal_probes=False,
    )
    return {
        "formal_by_lv": pretok_formal_lv,
        "rpr": pretok_rpr,
        "abstention": pretok_abstain,
        "curated": pretok_curated,
        "ai_knowledge": pretok_ai,
        "tool_pos": pretok_tool_pos,
        "tool_neg": pretok_tool_neg,
    }


# =====================================================================
# 3. Unified V4 4-Pillar Trainer (Moonlight Muon + AuxFree MoE + MTP D=2)
# =====================================================================

def train_v4_model(
    model: PhilosopherV4Model,
    pools: dict[str, Any],
    *,
    token_budget: int,
    micro_batch_size: int,
    grad_accum: int,
    lr: float,
    device: str,
    seed: int,
    scale_mode: str = "moonlight",
    rolling_ckpt_path: Path | None = None,
    ckpt_dir: Path | None = None,
    log_tag: str = "v4",
    use_bounded_dft: bool = False,
) -> dict[str, Any]:
    """Trains PhilosopherV4Model on the 4-pillar v4.0 curriculum with Search-R1 `<obs>` masking,
    sequential MTP `D=2`, Aux-Loss-Free MoE bias updates, and randomized Huginn depth `R`."""
    set_all_seeds(seed)
    model.to(device)
    model.train()
    cfg = model.config

    formal_by_lv: dict[int, list[dict[str, Any]]] = pools["formal_by_lv"]
    p1_extra: list[dict[str, Any]] = pools["rpr"] + pools["abstention"]
    p2_curated: list[dict[str, Any]] = pools["curated"]
    p3_ai: list[dict[str, Any]] = pools["ai_knowledge"]
    p4_pos: list[dict[str, Any]] = pools["tool_pos"]
    p4_neg: list[dict[str, Any]] = pools["tool_neg"]

    # Target ACTUAL TOKEN SHARES matching blueprint `40/15/20/25%` (renormalized if P2 curated absent)
    raw_pw = {
        "P1": 0.40,
        "P2": 0.15 if p2_curated else 0.0,
        "P3": 0.20 if p3_ai else 0.0,
        "P4": 0.25 if (p4_pos or p4_neg) else 0.0,
    }
    w_tot = sum(raw_pw.values()) or 1.0
    p_names = [k for k, v in raw_pw.items() if v > 0.0]
    target_tok_shares = {k: raw_pw[k] / w_tot for k in p_names}

    # Estimate exact harmonic-mean tokens/item under target token shares so cosine schedule lands at 100%!
    pillar_avg_len: dict[str, float] = {}
    for pn in p_names:
        if pn == "P1":
            ref = formal_by_lv.get(2) or formal_by_lv.get(1) or p1_extra
        elif pn == "P2":
            ref = p2_curated
        elif pn == "P3":
            ref = p3_ai
        else:
            ref = p4_pos or p4_neg
        if ref:
            pillar_avg_len[pn] = max(16.0, sum(it["n_tokens"] for it in ref[:128]) / min(128, len(ref)))
        else:
            pillar_avg_len[pn] = 64.0
    inv_avg_toks = sum(target_tok_shares[pn] / pillar_avg_len[pn] for pn in p_names)
    avg_toks = max(16.0, 1.0 / max(1e-6, inv_avg_toks))
    eff_bs = micro_batch_size * grad_accum
    est_steps = max(4, int(math.ceil(token_budget / max(1.0, eff_bs * avg_toks))))

    opt = build_v4_optimizer(
        model,
        lr=lr,
        weight_decay=0.01,
        bf16_momentum=True,
        stochastic_rounding=True,
        scale_mode=scale_mode,  # type: ignore[arg-type]
    )
    sched = build_cosine_schedule(opt, total_steps=est_steps, warmup_frac=0.06, hold_frac=0.45)

    py_rng = random.Random(seed + 1201)
    consumed_tokens = 0
    pillar_tokens = {"P1": 0, "P2": 0, "P3": 0, "P4": 0}
    step = 0
    ema_loss = 4.0
    ema_formal_loss = 3.5
    ema_mtp_loss = 4.0
    last_moe_cv = 0.0
    last_moe_min_load = 0.0
    last_pad_theft = 0
    next_ckpt_frac = 0.50

    sync_device(device)
    t0 = time.perf_counter()

    while consumed_tokens < token_budget:
        progress = min(1.0, consumed_tokens / max(1, token_budget))
        if progress < 0.25:
            lv_probs = (0.65, 0.30, 0.05)
        elif progress < 0.55:
            lv_probs = (0.35, 0.45, 0.20)
        else:
            lv_probs = (0.20, 0.40, 0.40)

        step += 1
        opt.zero_grad(set_to_none=True)
        # Gate Wreath v1.2 locking strictly on formal P1 convergence so English prose entropy never blocks lock!
        ov = adaptive_wreath_overrides(progress, ema_formal_loss) if cfg.use_wreath else None
        reg_scale = 0.05 if progress >= 0.35 else 0.01

        # Randomized Huginn core recurrence depth (85% R=cfg.core_repeats, 15% R=1 Flash!)
        if cfg.use_huginn_core and cfg.core_repeats > 1:
            step_R = 1 if (py_rng.random() < 0.15) else int(cfg.core_repeats)
        else:
            step_R = int(cfg.core_repeats)

        step_task_loss = 0.0
        step_formal_loss_sum = 0.0
        step_formal_cnt = 0
        step_mtp_loss = 0.0

        for _acc in range(grad_accum):
            # Deficit-driven token-share scheduler: guarantees exact 40/15/20/25% token shares & smooth mixed steps!
            tot_ref = float(consumed_tokens) + avg_toks * float(micro_batch_size)
            pillar = max(
                p_names,
                key=lambda pn: (
                    (target_tok_shares[pn] * tot_ref - float(pillar_tokens[pn]))
                    / max(1.0, target_tok_shares[pn] * pillar_avg_len[pn])
                ),
            )
            if pillar == "P1":
                bucket_sz = 64
                max_len_b = min(cfg.max_seq_len, 256)
                batch_items: list[dict[str, Any]] = []
                for _ in range(micro_batch_size):
                    if p1_extra and py_rng.random() < 0.22:
                        batch_items.append(p1_extra[py_rng.randrange(len(p1_extra))])
                    else:
                        lv = py_rng.choices([1, 2, 3], weights=lv_probs, k=1)[0]
                        pool_lv = formal_by_lv.get(lv) or formal_by_lv.get(2) or formal_by_lv.get(1)
                        assert pool_lv
                        batch_items.append(pool_lv[py_rng.randrange(len(pool_lv))])
            elif pillar == "P2":
                bucket_sz = 128
                max_len_b = min(cfg.max_seq_len, 512)
                batch_items = [p2_curated[py_rng.randrange(len(p2_curated))] for _ in range(micro_batch_size)]
            elif pillar == "P3":
                bucket_sz = 128
                max_len_b = min(cfg.max_seq_len, 512)
                batch_items = [p3_ai[py_rng.randrange(len(p3_ai))] for _ in range(micro_batch_size)]
            else:  # P4
                bucket_sz = 128
                max_len_b = min(cfg.max_seq_len, 512)
                batch_items = []
                for _ in range(micro_batch_size):
                    if p4_neg and (not p4_pos or py_rng.random() < 0.18):
                        batch_items.append(p4_neg[py_rng.randrange(len(p4_neg))])
                    else:
                        batch_items.append(p4_pos[py_rng.randrange(len(p4_pos))])

            b = collate_v4_bucketed(
                batch_items,
                device,
                pad_id=cfg.pad_token_id,
                bucket=bucket_sz,
                max_seq_len=max_len_b,
            )
            need_enc = cfg.mtp_depth > 0
            out = model(
                b["input_ids"],
                attention_mask=b["attention_mask"],
                core_repeats=step_R,
                train_overrides=ov,
                return_probes=bool(cfg.enable_probes and pillar == "P1"),
                return_hidden=False,
                return_enc_hidden=need_enc,
            )
            task_loss = compute_v4_lm_loss(
                out.logits,
                b["target_ids"],
                b["loss_weights"],
                use_bounded_dft=use_bounded_dft,
            )
            loss = task_loss + reg_scale * out.reg_loss.float()

            if cfg.use_moe:
                loss = loss + out.reg_components["moe_aux"].float()
                last_moe_cv = float(out.aux_stats.get("moe_mean_load_cv", 0.0))
                last_moe_min_load = float(out.aux_stats.get("moe_min_expert_load", 0.0))
                last_pad_theft = max(last_pad_theft, int(out.aux_stats.get("moe_pad_theft_total", 0)))

            if cfg.mtp_depth > 0 and "h_enc" in out.aux_stats:
                mtp_l = model.compute_mtp_loss(
                    out.aux_stats["h_enc"],
                    b["target_ids"],
                    b["loss_weights"],
                    attention_mask=b["attention_mask"],
                    use_bounded_dft=use_bounded_dft,
                )
                loss = loss + float(cfg.mtp_loss_weight) * mtp_l
                step_mtp_loss += float(mtp_l.detach().item()) / float(grad_accum)

            if cfg.enable_probes and out.probes is not None:
                probes_f32 = {k: v.float() for k, v in out.probes.items()}
                loss = loss + 0.25 * model.state_probe_loss(
                    probes_f32, b["trace_positions"], b["trace_states"]
                )

            abs_logit = out.aux_stats.get("abstain_logit")
            if abs_logit is not None:
                abs_loss = F.binary_cross_entropy_with_logits(abs_logit.float(), b["is_abstain"].float())
                loss = loss + 0.08 * abs_loss

            (loss / float(grad_accum)).backward()
            tl_val = float(task_loss.detach().item())
            step_task_loss += tl_val / float(grad_accum)
            if pillar == "P1":
                step_formal_loss_sum += tl_val
                step_formal_cnt += 1
            b_toks = int(b["total_tokens"])
            consumed_tokens += b_toks
            pillar_tokens[pillar] += b_toks

        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
        if step <= est_steps:
            sched.step()

        # DeepSeek-V3 Aux-Loss-Free MoE bias update (step-budget scaled gamma for first 90%, 0.0 final 10% cooldown!)
        if cfg.use_moe and cfg.moe_aux_loss_free:
            gamma_base = max(
                float(cfg.moe_bias_gamma),
                min(0.015, 4.0 / max(100.0, float(est_steps))),
            )
            gamma_now = gamma_base if progress < 0.90 else 0.0
            model.update_moe_biases(gamma_now)

        ema_loss = 0.92 * ema_loss + 0.08 * step_task_loss
        if step_formal_cnt > 0:
            ema_formal_loss = 0.90 * ema_formal_loss + 0.10 * (step_formal_loss_sum / float(step_formal_cnt))
        if cfg.mtp_depth > 0:
            ema_mtp_loss = 0.92 * ema_mtp_loss + 0.08 * step_mtp_loss

        if step in (1, 5, 10) or (step % 25 == 0) or consumed_tokens >= token_budget:
            dt_now = max(1e-6, time.perf_counter() - t0)
            tps_now = consumed_tokens / dt_now
            m_now = measure_memory_telemetry(device)
            drv_s = f" mps_drv={m_now['mps_driver_allocated_gb']:.2f}GB" if "mps_driver_allocated_gb" in m_now else ""
            moe_s = f" moe_cv={last_moe_cv:.3f} min_e={last_moe_min_load:.4f}" if cfg.use_moe else ""
            mtp_s = f" mtp={ema_mtp_loss:.3f}" if cfg.mtp_depth > 0 else ""
            print(
                f"  [{log_tag}] step={step} tok={consumed_tokens:,}/{token_budget:,} ({100.0 * progress:5.1f}%) "
                f"ema={ema_loss:.4f} p1={ema_formal_loss:.4f}{mtp_s} tok/s={tps_now:.1f}{moe_s}{drv_s}",
                flush=True,
            )

        if rolling_ckpt_path is not None and progress >= next_ckpt_frac:
            next_ckpt_frac += 0.50
            if ckpt_dir is not None:
                assert_disk_budget_ok(ckpt_dir, next_write_gb=0.05)
            save_v4_checkpoint(
                rolling_ckpt_path,
                model,
                {
                    "tag": log_tag,
                    "progress": round(progress, 3),
                    "consumed_tokens": consumed_tokens,
                    "step": step,
                    "ema_loss": round(ema_loss, 4),
                },
            )
            clear_cache(device)

    sync_device(device)
    train_sec = time.perf_counter() - t0
    pcount = model.count_parameters()
    a1 = model.count_active_parameters(core_repeats=1)
    aeff = model.count_active_parameters(core_repeats=cfg.core_repeats)
    return {
        "steps": step,
        "consumed_tokens": consumed_tokens,
        "pillar_tokens": pillar_tokens,
        "pillar_shares": {
            k: round(v / max(1, consumed_tokens), 4) for k, v in pillar_tokens.items()
        },
        "tokens_per_total_param": round(consumed_tokens / max(1, pcount), 5),
        "tokens_per_active_1pass": round(consumed_tokens / max(1, a1), 5),
        "tokens_per_active_eff": round(consumed_tokens / max(1, aeff), 5),
        "micro_batch_size": micro_batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": eff_bs,
        "lr": lr,
        "scale_mode": scale_mode,
        "final_ema_task_loss": round(ema_loss, 4),
        "final_ema_formal_loss": round(ema_formal_loss, 4),
        "final_ema_mtp_loss": round(ema_mtp_loss, 4) if cfg.mtp_depth > 0 else None,
        "last_moe_load_cv": round(last_moe_cv, 4) if cfg.use_moe else None,
        "last_moe_min_expert_load": round(last_moe_min_load, 5) if cfg.use_moe else None,
        "moe_pad_theft_total": last_pad_theft,
        "train_sec": round(train_sec, 2),
        "tok_per_sec": round(consumed_tokens / max(1e-6, train_sec), 1),
        "memory_telemetry": measure_memory_telemetry(device),
    }


# =====================================================================
# 4. V4 Evaluators (Formal, Long-Horizon, AI QA, Tools, Research, Parity, FP8)
# =====================================================================

@torch.no_grad()
def _decode_v4_prompts(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV4Tokenizer,
    prompts: Sequence[str],
    device: str | torch.device,
    *,
    max_think_tokens: int = 32,
    max_ans_tokens: int = 16,
    core_repeats: int | None = None,
    tracker_enabled: bool = True,
    snap_mode_override: str = "config",
    snap_chunk: int | None = None,
    precision_override: str | None = None,
    think_corrupt: str = "none",
    use_cache: bool = True,
) -> list[tuple[str, str]]:
    if not prompts:
        return []
    can_cache = (
        use_cache
        and tracker_enabled
        and (precision_override is None)
        and (think_corrupt == "none")
        and (snap_mode_override in ("config", "snapped", "unsnapped"))
    )
    if can_cache:
        res = greedy_decode_v4_cached(
            model,
            tokenizer,
            prompts,
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            core_repeats=core_repeats,
            snap_mode_override=snap_mode_override,
            snap_chunk=snap_chunk,
            precision_override=precision_override,
        )
        assert isinstance(res, list)
        return res
    p_seqs = [tokenizer.encode(p, add_bos=True, add_eos=False) for p in prompts]
    g = model.generate(
        p_seqs,
        tokenizer=tokenizer,
        num_samples=1,
        temperature=0.0,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
        core_repeats=core_repeats,
        tracker_enabled=tracker_enabled,
        snap_mode_override=snap_mode_override,
        snap_chunk=snap_chunk,
        precision_override=precision_override,
        think_corrupt=think_corrupt,
        return_logprobs=False,
        return_confidence=False,
        bucket=64,
    )
    assert g.think_texts is not None and g.ans_texts is not None
    return [(g.think_texts[i][0], g.ans_texts[i][0]) for i in range(len(prompts))]


@torch.no_grad()
def evaluate_v4_exam_items(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV4Tokenizer,
    items: Sequence[dict[str, Any]],
    device: str,
    *,
    batch_size: int = 16,
    max_think_tokens: int = 32,
    max_ans_tokens: int = 16,
    core_repeats: int | None = None,
    tracker_enabled: bool = True,
    snap_mode_override: str = "config",
    snap_chunk: int | None = None,
    precision_override: str | None = None,
    think_corrupt: str = "none",
) -> dict[str, Any]:
    if not items:
        return {"exact_pct": 0.0, "proc_exact_pct": 0.0, "abstain_pct": 0.0, "n": 0}
    exact = 0
    proc_exact = 0
    abstained = 0
    dom_stats: dict[str, list[int]] = {}
    sync_device(device)
    t0 = time.perf_counter()
    for start in range(0, len(items), max(1, int(batch_size))):
        chunk = items[start : start + max(1, int(batch_size))]
        pairs = _decode_v4_prompts(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            core_repeats=core_repeats,
            tracker_enabled=tracker_enabled,
            snap_mode_override=snap_mode_override,
            snap_chunk=snap_chunk,
            precision_override=precision_override,
            think_corrupt=think_corrupt,
        )
        for it, (th, an) in zip(chunk, pairs):
            vr = verify_trace(
                it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict"
            )
            a_ok = int(vr.ans_ok)
            p_ok = int(vr.ans_ok and vr.proc_ok)
            exact += a_ok
            proc_exact += p_ok
            abstained += int(vr.abstained)
            dom = str(it.get("domain", "unknown"))
            ds = dom_stats.setdefault(dom, [0, 0, 0])
            ds[0] += a_ok
            ds[1] += p_ok
            ds[2] += 1
    sync_device(device)
    ms = (time.perf_counter() - t0) * 1000.0
    n = len(items)
    return {
        "exact_pct": round(100.0 * exact / n, 2),
        "proc_exact_pct": round(100.0 * proc_exact / n, 2),
        "abstain_pct": round(100.0 * abstained / n, 2),
        "n": n,
        "ms_per_prompt": round(ms / n, 3),
        "per_domain": {
            d: {
                "exact_pct": round(100.0 * v[0] / max(1, v[2]), 2),
                "proc_exact_pct": round(100.0 * v[1] / max(1, v[2]), 2),
                "n": v[2],
            }
            for d, v in sorted(dom_stats.items())
        },
    }


@torch.no_grad()
def evaluate_v4_ai_knowledge_qa(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV4Tokenizer,
    items: Sequence[dict[str, Any]],
    device: str,
    *,
    batch_size: int = 8,
    max_think_tokens: int = 96,
    max_ans_tokens: int = 64,
) -> dict[str, Any]:
    if not items:
        return {"pass_pct": 0.0, "keyword_recall_pct": 0.0, "ans_concept_f1_pct": 0.0, "n": 0}
    passed = 0
    kw_recs: list[float] = []
    f1s: list[float] = []
    for start in range(0, len(items), max(1, int(batch_size))):
        chunk = items[start : start + max(1, int(batch_size))]
        pairs = _decode_v4_prompts(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
        )
        for it, (th, an) in zip(chunk, pairs):
            sc = score_ai_knowledge_answer(it, th, an)
            passed += int(sc["passed"])
            kw_recs.append(float(sc["keyword_recall_pct"]))
            f1s.append(float(sc["ans_concept_f1_pct"]))
        clear_cache(device)
    n = len(items)
    return {
        "n": n,
        "pass_pct": round(100.0 * passed / n, 2),
        "keyword_recall_pct": round(sum(kw_recs) / n, 2),
        "ans_concept_f1_pct": round(sum(f1s) / n, 2),
    }


@torch.no_grad()
def evaluate_v4_tool_and_research(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV4Tokenizer,
    tool_items: Sequence[dict[str, Any]],
    research_items: Sequence[dict[str, Any]],
    device: str,
    *,
    max_new_per_turn: int = 96,
    max_turns: int = 3,
) -> dict[str, Any]:
    """Evaluates multi-turn `<tool>`/`<obs>` execution on `tool_math_json_test` & `internet_research_test`."""

    def _model_turn_fn(prompt_text: str) -> str:
        _, toks_list = greedy_decode_v4_cached(
            model,
            tokenizer,
            [prompt_text],
            device,
            max_new_tokens=max_new_per_turn,
            stop_on_tool_end=True,
            return_token_ids=True,
        )
        return tokenizer.decode(toks_list[0], skip_special_tokens=False)

    # 1. tool_math_json_test
    t_exact = 0
    t_calls = 0
    t_ok_calls = 0
    for it in tool_items:
        sb = ToolSandbox(repo_root=REPO_ROOT)
        traj = run_tool_augmented_generation(
            it["prompt"], _model_turn_fn, sandbox=sb, max_turns=max_turns
        )
        t_calls += traj.tool_calls_executed
        t_ok_calls += sum(1 for tr in traj.turns if tr.result.ok)
        if score_tool_math_json_answer(it, traj.ans):
            t_exact += 1

    # 2. internet_research_test (strictly offline deterministic replay!)
    r_passed = 0
    r_grounded = 0
    r_zero_halluc = 0
    r_pos = 0
    for it in research_items:
        sess = ResearchSession(mode="offline", repo_root=REPO_ROOT)
        sb = attach_research_tools(ToolSandbox(repo_root=REPO_ROOT), sess)
        traj = run_tool_augmented_generation(
            it["prompt"], _model_turn_fn, sandbox=sb, max_turns=max_turns
        )
        sc = score_research_trajectory(it, traj, sess)
        r_passed += int(sc["passed"])
        r_zero_halluc += int(sc.get("zero_hallucinated_citations", False))
        if not sc["expected_abstain"]:
            r_pos += 1
            r_grounded += int(sc.get("citations_grounded", False))

    n_t = max(1, len(tool_items))
    n_r = max(1, len(research_items))
    return {
        "tool_math_json_test": {
            "n": len(tool_items),
            "exact_pct": round(100.0 * t_exact / n_t, 2),
            "total_tool_calls": t_calls,
            "valid_tool_call_pct": round(100.0 * t_ok_calls / max(1, t_calls), 2),
        },
        "internet_research_test": {
            "n": len(research_items),
            "pass_pct": round(100.0 * r_passed / n_r, 2),
            "grounded_citation_pct": round(100.0 * r_grounded / max(1, r_pos), 2),
            "zero_hallucinated_citation_pct": round(100.0 * r_zero_halluc / n_r, 2),
        },
    }


@torch.no_grad()
def measure_v4_wreath_and_moe_health(
    model: PhilosopherV4Model,
    sample_items: Sequence[dict[str, Any]],
    device: str,
    *,
    n_samples: int = 16,
) -> dict[str, Any]:
    if not sample_items:
        return {}
    was_train = model.training
    model.eval()
    sub = list(sample_items[: min(n_samples, len(sample_items))])
    b = collate_v4_bucketed(
        sub,
        device,
        pad_id=model.config.pad_token_id,
        bucket=64,
        max_seq_len=model.config.max_seq_len,
    )
    out = model(
        b["input_ids"],
        attention_mask=b["attention_mask"],
        snap_mode_override="unsnapped",
        return_hidden=False,
    )
    if was_train:
        model.train()

    lm = out.aux_stats.get("layer_metrics", {})
    crt_val = [v["crt_valley"] for v in lm.values() if "crt_valley" in v]
    sw_neg = [v["swap_neg_mean"] for v in lm.values() if "swap_neg_mean" in v]
    sw_val = [v["swap_valley"] for v in lm.values() if "swap_valley" in v]
    crt_m = round(sum(crt_val) / len(crt_val), 5) if crt_val else None
    sw_neg_m = round(sum(sw_neg) / len(sw_neg), 5) if sw_neg else None
    sw_val_m = round(sum(sw_val) / len(sw_val), 5) if sw_val else None

    dead_experts = 0
    total_experts = 0
    if model.config.use_moe:
        for blk in model.enc_blocks:
            if isinstance(blk.mlp, AuxLossFreeSparseMoE):
                total_experts += blk.mlp.n_experts
                dead_experts += sum(1 for v in blk.mlp.last_expert_loads if v <= 0.0)

    res: dict[str, Any] = {
        "wreath": {
            "crt_valley_mean": crt_m,
            "swap_neg_mean": sw_neg_m,
            "swap_valley_mean": sw_val_m,
            "snap_clk_ready": bool(crt_m is not None and crt_m < 0.05),
            "snap_box_ready": bool(
                sw_neg_m is not None and sw_neg_m < 0.02 and (sw_val_m is None or sw_val_m < 0.05)
            ),
        }
    }
    if model.config.use_moe:
        res["moe"] = {
            "total_experts": total_experts,
            "dead_experts": dead_experts,
            "mean_load_cv": out.aux_stats.get("moe_mean_load_cv"),
            "mean_drop_rate": out.aux_stats.get("moe_mean_drop_rate"),
            "mean_routing_entropy_norm": out.aux_stats.get("moe_mean_routing_entropy_norm"),
            "min_expert_load": out.aux_stats.get("moe_min_expert_load"),
            "pad_theft_total": out.aux_stats.get("moe_pad_theft_total", 0),
        }
    return res


@contextlib.contextmanager
def _temporary_fp8_weights(model: PhilosopherV4Model):
    """Temporarily quantizes all 2D/3D backbone weight tensors to exact FP8 E4M3 on CPU."""
    backups: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.ndim >= 2 and ("emb" not in name) and ("head" not in name):
                    orig_cpu = p.detach().cpu().clone()
                    backups.append((p, orig_cpu))
                    q_cpu = quantize_fp8_e4m3(orig_cpu.float(), use_ste=False).to(p.dtype)
                    p.data.copy_(q_cpu.to(p.device))
        yield
    finally:
        with torch.no_grad():
            for p, orig_cpu in backups:
                p.data.copy_(orig_cpu.to(p.device))
        backups.clear()


def _paired_ttest(vals_a: Sequence[float], vals_b: Sequence[float]) -> dict[str, Any]:
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    mean_d = sum(diffs) / max(1, len(diffs))
    if len(diffs) < 2:
        return {"mean_delta": round(mean_d, 4), "t_stat": None, "p_value": None, "n": len(diffs)}
    try:
        from scipy import stats

        t_stat, p_val = stats.ttest_rel(vals_a, vals_b)
        t_f = None if not math.isfinite(float(t_stat)) else round(float(t_stat), 4)
        p_f = None if not math.isfinite(float(p_val)) else round(float(p_val), 6)
    except Exception:
        t_f, p_f = None, None
    return {
        "mean_delta": round(mean_d, 4),
        "std_delta": round(statistics.stdev(diffs), 4) if len(diffs) >= 2 else 0.0,
        "t_stat": t_f,
        "p_value": p_f,
        "n": len(diffs),
        "wins": sum(1 for d in diffs if d > 0.0),
    }


def evaluate_v4_flagship_suite(
    model: PhilosopherV4Model,
    tokenizer: PhilosopherV4Tokenizer,
    device: str,
    *,
    fixed_exam: dict[str, list[dict[str, Any]]],
    val_exam: dict[str, list[dict[str, Any]]],
    ood_suite: dict[str, list[dict[str, Any]]],
    lh_suite: dict[str, list[dict[str, Any]]],
    adv_suite: dict[str, list[dict[str, Any]]],
    v4_eval_suites: dict[str, list[dict[str, Any]]],
    curated: CuratedDatasetBundle | None,
    pretok_l2: Sequence[dict[str, Any]],
    smoke: bool,
) -> dict[str, Any]:
    """Comprehensive v4.0 flagship evaluation covering formal, long-horizon, R-depth, QA, tools,
    research, causal <think>, Wreath lock, FP8 drop, zero-drop bs=1/16/32 parity & MTP parity!"""
    eval_cap = 4 if smoke else None
    bs_short = 4 if smoke else 32
    bs_long = 2 if smoke else 16
    m_th = 8 if smoke else 32
    m_an = 6 if smoke else 16

    # 1. Formal L1-L3 & val_exam_v2
    ex_levels: dict[str, Any] = {}
    for lv in ("1", "2", "3"):
        items = fixed_exam[lv][:eval_cap] if eval_cap is not None else fixed_exam[lv]
        ex_levels[f"L{lv}"] = evaluate_v4_exam_items(
            model, tokenizer, items, device, batch_size=bs_short, max_think_tokens=m_th, max_ans_tokens=m_an
        )
    avg_l1_l3 = round(
        (ex_levels["L1"]["exact_pct"] + ex_levels["L2"]["exact_pct"] + ex_levels["L3"]["exact_pct"]) / 3.0,
        2,
    )
    val_l2 = evaluate_v4_exam_items(
        model, tokenizer, val_exam["2"][: (4 if smoke else 60)], device,
        batch_size=bs_short, max_think_tokens=m_th, max_ans_tokens=m_an,
    )
    print(f"  [eval] L1={ex_levels['L1']['exact_pct']}% L2={ex_levels['L2']['exact_pct']}% L3={ex_levels['L3']['exact_pct']}% (avg={avg_l1_l3}%)", flush=True)
    clear_cache(device)

    # 2. Variable Test-Time Huginn Depth R in {1, 2, 3} on L2 & L3
    r_depth_res: dict[str, Any] = {}
    r_items_l2 = fixed_exam["2"][: (4 if smoke else 60)]
    r_items_l3 = fixed_exam["3"][: (4 if smoke else 60)]
    for R_val in (1, 2, 3):
        r2 = evaluate_v4_exam_items(
            model, tokenizer, r_items_l2, device, batch_size=bs_short,
            max_think_tokens=m_th, max_ans_tokens=m_an, core_repeats=R_val,
        )
        r3 = evaluate_v4_exam_items(
            model, tokenizer, r_items_l3, device, batch_size=bs_short,
            max_think_tokens=m_th, max_ans_tokens=m_an, core_repeats=R_val,
        )
        r_depth_res[f"R{R_val}"] = {
            "L2_exact": r2["exact_pct"],
            "L3_exact": r3["exact_pct"],
            "ms_per_prompt_L2": r2["ms_per_prompt"],
        }
    print(f"  [eval] Huginn test-time depth: {r_depth_res}", flush=True)

    # 3. OOD Induce, Long Horizon (16/32/64-op with Dynamic YaRN!), Adversarial Stress
    ood_2 = evaluate_v4_exam_items(model, tokenizer, ood_suite["ood_2op"][:eval_cap], device, batch_size=bs_short, max_think_tokens=m_th, max_ans_tokens=m_an)
    ood_3 = evaluate_v4_exam_items(model, tokenizer, ood_suite["ood_3op"][:eval_cap], device, batch_size=bs_short, max_think_tokens=m_th, max_ans_tokens=m_an)
    ood_4 = evaluate_v4_exam_items(model, tokenizer, ood_suite["ood_4op"][:eval_cap], device, batch_size=bs_short, max_think_tokens=m_th, max_ans_tokens=m_an)

    lh_res: dict[str, float] = {}
    for hk, hitems in lh_suite.items():
        clear_cache(device)
        lh_res[hk] = evaluate_v4_exam_items(
            model, tokenizer, hitems[:eval_cap], device, batch_size=bs_long, max_think_tokens=m_th, max_ans_tokens=m_an
        )["exact_pct"]
    print(f"  [eval] long_horizon={lh_res}", flush=True)

    adv_res: dict[str, Any] = {}
    for ak, aitems in adv_suite.items():
        adv_th = (10 if smoke else 48) if ak == "contradictory_abstain" else m_th
        adv_an = (8 if smoke else 20) if ak == "contradictory_abstain" else m_an
        adv_res[ak] = evaluate_v4_exam_items(
            model, tokenizer, aitems[:eval_cap], device, batch_size=bs_short, max_think_tokens=adv_th, max_ans_tokens=adv_an
        )

    # 4. V4 Grounded AI Knowledge QA + Multi-Turn Tool & Internet Research Suites
    ai_qa_res = evaluate_v4_ai_knowledge_qa(
        model, tokenizer, v4_eval_suites["ai_knowledge_qa_test"][: (4 if smoke else None)], device,
        batch_size=2 if smoke else 8, max_think_tokens=16 if smoke else 96, max_ans_tokens=12 if smoke else 64,
    )
    tool_res = evaluate_v4_tool_and_research(
        model,
        tokenizer,
        v4_eval_suites["tool_math_json_test"][: (4 if smoke else 30)],
        v4_eval_suites["internet_research_test"][: (3 if smoke else None)],
        device,
        max_new_per_turn=16 if smoke else 96,
        max_turns=2 if smoke else 3,
    )
    print(f"  [eval] ai_qa={ai_qa_res['ans_concept_f1_pct']}% F1 ({ai_qa_res['pass_pct']}% pass), tools={tool_res['tool_math_json_test']['exact_pct']}%, research={tool_res['internet_research_test']['pass_pct']}%", flush=True)

    # 5. Optional runtime curated eval (chunked to stay strictly within MPS VRAM budget!)
    cur_ver_res = score_verifiable_predictions([], [])
    cur_ai_res = {"word_concept_recall_pct": 0.0, "word_concept_f1_pct": 0.0, "n": 0}
    if curated is not None:
        cur_bs = 2 if smoke else 16
        v_items = curated.verifiable_test[: (4 if smoke else None)]
        v_pairs: list[tuple[str, str]] = []
        for s_idx in range(0, len(v_items), cur_bs):
            chunk = v_items[s_idx : s_idx + cur_bs]
            v_pairs.extend(
                _decode_v4_prompts(
                    model, tokenizer, [it["prompt"] for it in chunk], device,
                    max_think_tokens=12 if smoke else 160, max_ans_tokens=8 if smoke else 64,
                )
            )
            clear_cache(device)
        cur_ver_res = score_verifiable_predictions(v_items, v_pairs)
        a_items = curated.ai_think_test[: (4 if smoke else None)]
        a_pairs: list[tuple[str, str]] = []
        for s_idx in range(0, len(a_items), cur_bs):
            chunk = a_items[s_idx : s_idx + cur_bs]
            a_pairs.extend(
                _decode_v4_prompts(
                    model, tokenizer, [it["prompt"] for it in chunk], device,
                    max_think_tokens=12 if smoke else 160, max_ans_tokens=8 if smoke else 32,
                )
            )
            clear_cache(device)
        recs = [tokenizer_agnostic_concept_overlap(th, str(it.get("think", "")))["recall_pct"] for it, (th, _) in zip(a_items, a_pairs)]
        f1s = [tokenizer_agnostic_concept_overlap(th, str(it.get("think", "")))["f1_pct"] for it, (th, _) in zip(a_items, a_pairs)]
        if a_items:
            cur_ai_res = {
                "word_concept_recall_pct": round(sum(recs) / len(a_items), 2),
                "word_concept_f1_pct": round(sum(f1s) / len(a_items), 2),
                "n": len(a_items),
            }
        print(f"  [eval] curated verifiable={cur_ver_res.get('exact_pct')}% ai_think_f1={cur_ai_res['word_concept_f1_pct']}%", flush=True)

    # 6. Same-Checkpoint Causal Ablations on L2 (Wreath, <think> mask/shuffle, FP8 E4M3, zero-drop bs=1/16/32)
    clear_cache(device)
    abl_items = fixed_exam["2"][: (4 if smoke else 48)]
    abl_kw = dict(batch_size=bs_long, max_think_tokens=10 if smoke else 32, max_ans_tokens=6 if smoke else 16)
    abl_kw_u = dict(batch_size=2 if smoke else 8, max_think_tokens=10 if smoke else 32, max_ans_tokens=6 if smoke else 16)
    abl_base = evaluate_v4_exam_items(model, tokenizer, abl_items, device, tracker_enabled=True, snap_mode_override="snapped", snap_chunk=8, **abl_kw)
    abl_unsnap = evaluate_v4_exam_items(model, tokenizer, abl_items, device, tracker_enabled=True, snap_mode_override="unsnapped", **abl_kw)
    abl_dis = evaluate_v4_exam_items(model, tokenizer, abl_items, device, tracker_enabled=False, snap_mode_override="unsnapped", **abl_kw_u)
    abl_mask = evaluate_v4_exam_items(model, tokenizer, abl_items, device, tracker_enabled=True, snap_mode_override="snapped", snap_chunk=8, think_corrupt="mask", **abl_kw_u)
    abl_shuf = evaluate_v4_exam_items(model, tokenizer, abl_items, device, tracker_enabled=True, snap_mode_override="snapped", snap_chunk=8, think_corrupt="shuffle", **abl_kw_u)
    with _temporary_fp8_weights(model):
        abl_fp8 = evaluate_v4_exam_items(model, tokenizer, abl_items, device, tracker_enabled=True, snap_mode_override="snapped", snap_chunk=4, **abl_kw)

    # Zero-drop bs=1 vs bs=16 vs bs=32 exact parity check!
    zd_items = fixed_exam["2"][: (4 if smoke else 32)]
    zd_bs1 = evaluate_v4_exam_items(model, tokenizer, zd_items, device, batch_size=1, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
    zd_bs16 = evaluate_v4_exam_items(model, tokenizer, zd_items, device, batch_size=min(16, len(zd_items)), max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
    zd_bs32 = evaluate_v4_exam_items(model, tokenizer, zd_items, device, batch_size=min(32, len(zd_items)), max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]

    # 7. MTP (D=2) Lossless Self-Speculative Parity, Rollback Leakage == 0.0 & B=1 Speedup
    spec_prompts = [it["prompt"] for it in fixed_exam["2"][: (3 if smoke else 16)]]
    mtp_audit = audit_v4_speculative_parity_and_rollback(
        model, tokenizer, spec_prompts, device, max_think_tokens=m_th, max_ans_tokens=m_an, use_prompt_lookup=False
    )
    mtp_pl_audit = audit_v4_speculative_parity_and_rollback(
        model, tokenizer, spec_prompts, device, max_think_tokens=m_th, max_ans_tokens=m_an, use_prompt_lookup=True
    )
    print(f"  [eval] MTP parity={mtp_audit['exact_token_seq_match_pct']}% rollback={mtp_audit['rollback_leakage_max_diff']} speedup={mtp_audit['wall_clock_speedup_x']}x (acc={mtp_audit['acceptance_rate']})", flush=True)

    health = measure_v4_wreath_and_moe_health(model, pretok_l2, device, n_samples=4 if smoke else 16)
    contra_halluc = round(100.0 - adv_res.get("contradictory_abstain", {}).get("abstain_pct", 0.0), 2)

    return {
        "L1_exact": ex_levels["L1"]["exact_pct"],
        "L2_exact": ex_levels["L2"]["exact_pct"],
        "L3_exact": ex_levels["L3"]["exact_pct"],
        "L1_proc_exact": ex_levels["L1"]["proc_exact_pct"],
        "L2_proc_exact": ex_levels["L2"]["proc_exact_pct"],
        "L3_proc_exact": ex_levels["L3"]["proc_exact_pct"],
        "avg_L1_L3_exact": avg_l1_l3,
        "val_L2_exact": val_l2["exact_pct"],
        "huginn_test_time_depth": r_depth_res,
        "ood_2op_exact": ood_2["exact_pct"],
        "ood_3op_exact": ood_3["exact_pct"],
        "ood_4op_exact": ood_4["exact_pct"],
        "long_horizon": lh_res,
        "adversarial_stress_v2": adv_res,
        "contradiction_hallucination_pct": contra_halluc,
        "ai_knowledge_qa_test": ai_qa_res,
        "tool_and_research": tool_res,
        "curated_verifiable_test": cur_ver_res,
        "curated_ai_think_test": cur_ai_res,
        "ablations_L2": {
            "snapped": abl_base["exact_pct"],
            "unsnapped": abl_unsnap["exact_pct"],
            "disabled": abl_dis["exact_pct"],
            "tracker_causal_gap_pp": round(abl_base["exact_pct"] - abl_dis["exact_pct"], 2),
            "think_corrupt_mask": abl_mask["exact_pct"],
            "think_corrupt_shuffle": abl_shuf["exact_pct"],
            "think_causal_drop_mask_pp": round(abl_base["exact_pct"] - abl_mask["exact_pct"], 2),
            "fp8_e4m3_weights": abl_fp8["exact_pct"],
            "fp8_drop_pp": round(abl_base["exact_pct"] - abl_fp8["exact_pct"], 2),
        },
        "zero_drop_batch_parity": {
            "bs1_exact": zd_bs1,
            "bs16_exact": zd_bs16,
            "bs32_exact": zd_bs32,
            "max_delta_pp": round(max(abs(zd_bs1 - zd_bs16), abs(zd_bs1 - zd_bs32)), 4),
        },
        "mtp_speculative_audit": mtp_audit,
        "mtp_prompt_lookup_audit": mtp_pl_audit,
        "health": health,
        "memory_telemetry": measure_memory_telemetry(device),
    }


# =====================================================================
# 5. Main Experiment Orchestrator (`diag`, `ablation12m`, `flagship500m`)
# =====================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 12: Philosopher v4.0 500M Pretrain & 12M Ablations")
    p.add_argument("--part", choices=("all", "diag", "ablation12m", "flagship500m"), default="all")
    p.add_argument("--smoke", action="store_true", help="Fast CPU end-to-end smoke mode")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--curated-dir", default=None, help="Optional runtime-only curated corpus path")
    p.add_argument("--resume", action="store_true", help="Resume cleanly from existing results JSON")
    p.add_argument("--seeds", default="42,137,2026", help="Comma-separated seeds for Part 12A")
    p.add_argument("--seed-500m", type=int, default=42)
    p.add_argument("--tokens-12m", type=int, default=1_000_000)
    p.add_argument("--tokens-500m", type=int, default=8_000_000)
    p.add_argument("--micro-bs-12m", type=int, default=8)
    p.add_argument("--grad-accum-12m", type=int, default=2)
    p.add_argument("--micro-bs-500m", type=int, default=4)
    p.add_argument("--grad-accum-500m", type=int, default=8)
    p.add_argument("--lr-12m", type=float, default=2.0e-3)
    p.add_argument("--lr-500m", type=float, default=1.0e-3)
    p.add_argument("--out", default="results/exp12_v4_architecture_and_pretrain.json")
    p.add_argument("--ckpt-dir", default="checkpoints_v2/exp12")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    out_path = REPO_ROOT / args.out
    ckpt_dir = REPO_ROOT / args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    if args.resume and out_path.is_file():
        try:
            results = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    results.setdefault("experiment", "exp12_v4_architecture_and_pretrain")
    results["device"] = device
    results["smoke"] = bool(args.smoke)
    results["disk_telemetry_start"] = measure_disk_telemetry(ckpt_dir)

    seeds_12m = [42] if args.smoke else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    tok_budget_12m = 1600 if args.smoke else int(args.tokens_12m)
    tok_budget_500m = 2000 if args.smoke else int(args.tokens_500m)
    vocab_target = 512 if args.smoke else 8192

    # 1. Build strictly zero-leakage 4-pillar v4 corpus & all held-out benchmarks
    curated_path = resolve_curated_dir(args.curated_dir)
    curated_bundle = (
        load_curated_splits(curated_dir=curated_path, repo_root=str(REPO_ROOT), required=False)
        if curated_path is not None
        else None
    )
    print(f"[exp12] Building v4.0 4-pillar corpus (smoke={args.smoke}, curated={curated_bundle is not None})...", flush=True)
    corpus_bundle = build_v4_training_corpus(
        seed=202612,
        n_formal_per_level=12 if args.smoke else 8000,
        n_rpr_belief_rev=6 if args.smoke else 300,
        n_contradictory_per_domain=4 if args.smoke else 150,
        n_hard_consistent_per_domain=4 if args.smoke else 120,
        n_tool_calc=10 if args.smoke else 600,
        n_tool_json=8 if args.smoke else 300,
        n_tool_research=8 if args.smoke else 160,
        n_tool_abstain=6 if args.smoke else 120,
        max_doc_knowledge=12 if args.smoke else 240,
        curated_dir=curated_path,
        repo_root=REPO_ROOT,
    )
    fixed_exam = load_fixed_exam_v1(str(REPO_ROOT))
    val_exam = build_val_exam_v2(repo_root=str(REPO_ROOT))
    ood_suite = build_ood_induce_v2()
    lh_suite = build_long_horizon_v2(n_per_horizon=4 if args.smoke else 30)
    adv_suite = build_adversarial_stress_v2()

    # 5-axis zero-leakage audit BEFORE any training (covering ALL formal, OOD, LH, adv, true-assert & curated evals!)
    all_eval_for_audit: dict[str, Any] = {
        **{f"fixed_L{k}": v for k, v in fixed_exam.items()},
        **{f"val_L{k}": v for k, v in val_exam.items()},
        **ood_suite,
        **lh_suite,
        **adv_suite,
        "true_assert_specificity_probe": build_true_assert_specificity_probe(),
        **corpus_bundle.eval_suites,
    }
    if curated_bundle is not None:
        all_eval_for_audit["curated_verifiable_test"] = curated_bundle.verifiable_test
        all_eval_for_audit["curated_ai_think_test"] = curated_bundle.ai_think_test

    # Strictly filter any external curated_train records that overlap held-out NL eval prompts
    # (word Jaccard >= 0.65 or 3-gram Jaccard >= 0.60) BEFORE tokenizer & zero-leakage audit!
    if corpus_bundle.curated_train:
        def _is_formal_p(p_txt: str) -> bool:
            return p_txt.strip().lower().startswith(("py:", "story:", "induce:", "revise:"))

        def _shingles_3(p_txt: str) -> set[tuple[str, str, str]]:
            toks = [t for t in p_txt.lower().split() if t]
            return {(toks[i], toks[i + 1], toks[i + 2]) for i in range(max(0, len(toks) - 2))}

        eval_nl_ws: list[set[str]] = []
        eval_nl_3g: list[set[tuple[str, str, str]]] = []
        for lst in all_eval_for_audit.values():
            for it in lst:
                ep = str(it.get("prompt", ""))
                if ep and not _is_formal_p(ep):
                    eval_nl_ws.append(word_token_set(ep))
                    eval_nl_3g.append(_shingles_3(ep))

        clean_curated: list[dict[str, Any]] = []
        filtered_n = 0
        for rec in corpus_bundle.curated_train:
            rp = str(rec.get("prompt", ""))
            if not _is_formal_p(rp):
                ws = word_token_set(rp)
                sg = _shingles_3(rp)
                is_dup = any(jaccard_similarity(ws, ew) >= 0.65 for ew in eval_nl_ws)
                if not is_dup and sg:
                    is_dup = any(
                        (len(sg & eg) / len(sg | eg) >= 0.60) if (sg | eg) else False
                        for eg in eval_nl_3g
                    )
                if is_dup:
                    filtered_n += 1
                    continue
            clean_curated.append(rec)
        if filtered_n > 0:
            corpus_bundle.curated_train = clean_curated
            corpus_bundle.stats["curated_near_dup_filtered"] = filtered_n
            corpus_bundle.stats["train_counts"]["curated"] = len(clean_curated)
            corpus_bundle.stats["train_counts"]["total"] = len(corpus_bundle.all_train)
            print(f"[exp12] Filtered {filtered_n} near-dup external curated_train records (remaining={len(clean_curated)}).", flush=True)

    leak_report = audit_v4_zero_leakage(corpus_bundle.all_train, all_eval_for_audit)
    if not leak_report["clean"]:
        raise RuntimeError(f"v4.0 zero-leakage audit FAILED: {leak_report}")

    # 2. Build or reload `superbpe_op_atomic_v4` tokenizer (V=8192 full / V=512 smoke)
    tok_path = ckpt_dir / ("tokenizer_v4_smoke.json" if args.smoke else "tokenizer_v4.json")
    if tok_path.is_file() and args.resume:
        tokenizer = PhilosopherV4Tokenizer.load(tok_path)
    else:
        extra_tok_texts = [
            f"{r['prompt']}{format_v4_response_text(r)}"
            for r in (
                corpus_bundle.ai_knowledge_train[:200]
                + corpus_bundle.tool_calc_json_train[:150]
                + corpus_bundle.tool_research_train[:100]
            )
        ]
        # Feed only strictly leak-filtered external curated_train records into tokenizer training
        for _ in range(1 if args.smoke else 3):
            for r in corpus_bundle.curated_train:
                extra_tok_texts.append(
                    f"{r['prompt']} <think> {r['think']} </think> <ans> {r['ans']} </ans>"
                )
        tokenizer = build_superbpe_op_atomic_v4(
            curated=None,
            extra_texts=extra_tok_texts,
            repo_root=REPO_ROOT,
            vocab_size=vocab_target,
            n_proc_per_level=6 if args.smoke else 250,
            include_repo_docs=not args.smoke,
            seed=202612,
        )
        tokenizer.save(tok_path)
    tok_audit = verify_v4_tokenizer_atomics(tokenizer)
    if not (tok_audit["specials_0_to_7_exact"] and tok_audit["core_ops_100pct_atomic"] and tok_audit["v4_atomics_100pct_atomic"]):
        raise RuntimeError(f"v4 tokenizer atomicity FAILED: {tok_audit}")

    # 3. Part `diag`: Architecture params, VRAM estimate, tokenizer & leakage audit
    if args.part in ("all", "diag"):
        print("[exp12] Running Part diag...", flush=True)
        cfg_500m_spec = preset_v4_500m_moe_wreath(vocab_size=8192)
        cfg_12m_spec = preset_v4_12m_moe_wreath_proxy(vocab_size=8192)
        cfg_sm_audit = preset_v4_smoke(tokenizer=tokenizer)
        results["part_diag"] = {
            "tokenizer_audit": tok_audit,
            "zero_leakage_audit": leak_report,
            "corpus_stats": corpus_bundle.stats,
            "v4_500m_param_counts": measure_v4_param_counts(cfg_500m_spec),
            "v4_500m_memory_est": estimate_v4_memory_gb(cfg_500m_spec, micro_batch_size=4, seq_len=256),
            "v4_12m_param_counts": measure_v4_param_counts(cfg_12m_spec),
            "smoke_zero_dead_audit": verify_zero_dead_parameters_v4(cfg_sm_audit),
        }
        flush_results_atomic(out_path, results)

    # Pretokenize training pools once
    pools = pretokenize_v4_corpus_pools(
        corpus_bundle,
        tokenizer,
        max_seq_len_formal=128 if args.smoke else 256,
        max_seq_len_long=192 if args.smoke else 512,
    )
    pretok_l2 = pools["formal_by_lv"].get(2) or pools["formal_by_lv"].get(1) or []

    # 4. Part 12A (`ablation12m`): 12M 3-Seed Micro-Ablations
    if args.part in ("all", "ablation12m"):
        print(f"[exp12] Running Part 12A (12M micro-ablations, seeds={seeds_12m}, tok={tok_budget_12m:,})...", flush=True)
        p12a = results.setdefault("part_12a_ablation12m", {"arms": {}, "paired_tests": {}})
        for arm in PART12A_ARMS:
            arm_rec = p12a["arms"].setdefault(arm, {"seeds": {}})
            for sd in seeds_12m:
                sd_key = str(sd)
                if args.resume and sd_key in arm_rec["seeds"]:
                    continue
                set_all_seeds(sd)
                if args.smoke:
                    sm_kw: dict[str, Any] = dict(
                        tokenizer=tokenizer,
                        preset_name=f"smoke_{arm}",
                        use_huginn_core=arm in ("A3_full_v4_huginn_mtp_yarn", "A3_bad_loop_wreath"),
                        core_repeats=2 if arm in ("A3_full_v4_huginn_mtp_yarn", "A3_bad_loop_wreath") else 1,
                        use_qk_norm=arm != "A0_v3_baseline",
                        use_dynamic_yarn=arm in ("A3_full_v4_huginn_mtp_yarn", "A3_bad_loop_wreath"),
                        delta_n_h=2 if arm in ("A2_plus_deltaproduct_nh2", "A3_full_v4_huginn_mtp_yarn", "A3_bad_loop_wreath") else 1,
                        delta_beta_max=1.98 if arm in ("A2_plus_deltaproduct_nh2", "A3_full_v4_huginn_mtp_yarn", "A3_bad_loop_wreath") else 1.0,
                        moe_aux_loss_free=arm != "A0_v3_baseline",
                        moe_aux_lb_weight=0.02 if arm == "A0_v3_baseline" else 0.0,
                        moe_z_loss_weight=0.001 if arm == "A0_v3_baseline" else 0.0,
                        use_attn_res=arm in ("A3_full_v4_huginn_mtp_yarn", "A3_bad_loop_wreath"),
                        mtp_depth=2 if arm in ("A3_full_v4_huginn_mtp_yarn", "A3_bad_loop_wreath") else 0,
                    )
                    if arm == "A3_bad_loop_wreath":
                        sm_kw.update(
                            n_prelude=1,
                            n_core=4,
                            n_coda=1,
                            attn_layers=(0, 3, 5),
                            wreath_clk_layers=(1,),
                            wreath_swap_layers=(2,),
                            prelude_tap_layer=0,
                            allow_unsafe_wreath_loop=True,
                        )
                    cfg_arm = preset_v4_smoke(**sm_kw)
                else:
                    cfg_arm = preset_v4_12m_moe_wreath_proxy(
                        tokenizer=tokenizer,
                        ablation_arm=arm,
                        use_bf16_weights=(device != "cpu"),
                        precision="bf16" if device != "cpu" else "fp32",
                    )

                model_a = PhilosopherV4Model(cfg_arm)
                scale_m = "v3" if arm == "A0_v3_baseline" else "moonlight"
                tr_info = train_v4_model(
                    model_a,
                    pools,
                    token_budget=tok_budget_12m,
                    micro_batch_size=2 if args.smoke else args.micro_bs_12m,
                    grad_accum=1 if args.smoke else args.grad_accum_12m,
                    lr=args.lr_12m,
                    device=device,
                    seed=sd,
                    scale_mode=scale_m,
                    log_tag=f"12A:{arm}:s{sd}",
                )

                # Evaluate arm
                cap = 4 if args.smoke else None
                bs_e = 4 if args.smoke else 32
                m_th = 8 if args.smoke else 32
                m_an = 6 if args.smoke else 16
                l1 = evaluate_v4_exam_items(model_a, tokenizer, fixed_exam["1"][:cap], device, batch_size=bs_e, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
                l2 = evaluate_v4_exam_items(model_a, tokenizer, fixed_exam["2"][:cap], device, batch_size=bs_e, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
                l3 = evaluate_v4_exam_items(model_a, tokenizer, fixed_exam["3"][:cap], device, batch_size=bs_e, max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
                avg_l = round((l1 + l2 + l3) / 3.0, 2)
                lh_a = {
                    hk: evaluate_v4_exam_items(model_a, tokenizer, hitems[:cap], device, batch_size=min(16, bs_e), max_think_tokens=m_th, max_ans_tokens=m_an)["exact_pct"]
                    for hk, hitems in lh_suite.items()
                }
                ai_a = evaluate_v4_ai_knowledge_qa(
                    model_a, tokenizer, corpus_bundle.eval_suites["ai_knowledge_qa_test"][: (4 if args.smoke else 24)],
                    device, batch_size=2 if args.smoke else 8, max_think_tokens=12 if args.smoke else 64, max_ans_tokens=8 if args.smoke else 48,
                )
                hlth_a = measure_v4_wreath_and_moe_health(model_a, pretok_l2, device, n_samples=4 if args.smoke else 16)

                extra_a: dict[str, Any] = {}
                if arm == "A3_full_v4_huginn_mtp_yarn":
                    spec_p = [it["prompt"] for it in fixed_exam["2"][: (2 if args.smoke else 10)]]
                    extra_a["mtp_speculative_audit"] = audit_v4_speculative_parity_and_rollback(
                        model_a, tokenizer, spec_p, device, max_think_tokens=m_th, max_ans_tokens=m_an
                    )
                    extra_a["huginn_R_sweep"] = {
                        f"R{rv}": evaluate_v4_exam_items(
                            model_a, tokenizer, fixed_exam["2"][: (4 if args.smoke else 40)], device,
                            batch_size=bs_e, max_think_tokens=m_th, max_ans_tokens=m_an, core_repeats=rv,
                        )["exact_pct"]
                        for rv in (1, 2, 3)
                    }

                arm_rec["seeds"][sd_key] = {
                    "param_counts": measure_v4_param_counts(model_a),
                    "train": tr_info,
                    "L1_exact": l1,
                    "L2_exact": l2,
                    "L3_exact": l3,
                    "avg_L1_L3_exact": avg_l,
                    "long_horizon": lh_a,
                    "ai_knowledge_qa": ai_a,
                    "health": hlth_a,
                    **extra_a,
                }
                # Save best 12M seed-0 checkpoint for A3 only (stays ~25 MB, well under 2.2 GiB!)
                if arm == "A3_full_v4_huginn_mtp_yarn" and sd == seeds_12m[0]:
                    assert_disk_budget_ok(ckpt_dir, next_write_gb=0.05)
                    save_v4_checkpoint(
                        ckpt_dir / ("v4_12m_smoke.pt" if args.smoke else "v4_12m_A3_best.pt"),
                        model_a,
                        {"arm": arm, "seed": sd, "avg_L1_L3_exact": avg_l},
                    )
                del model_a
                clear_cache(device)
                flush_results_atomic(out_path, results)

            # Aggregate across seeds for this arm
            sd_vals = [arm_rec["seeds"][str(s)] for s in seeds_12m if str(s) in arm_rec["seeds"]]
            if sd_vals:
                avgs = [v["avg_L1_L3_exact"] for v in sd_vals]
                lh32 = [v["long_horizon"].get("py_32op", 0.0) for v in sd_vals]
                lh64 = [v["long_horizon"].get("py_64op", 0.0) for v in sd_vals]
                arm_rec["summary"] = {
                    "n_seeds": len(sd_vals),
                    "avg_L1_L3_mean": round(sum(avgs) / len(avgs), 2),
                    "avg_L1_L3_std": round(statistics.stdev(avgs), 2) if len(avgs) >= 2 else 0.0,
                    "py_32op_mean": round(sum(lh32) / len(lh32), 2),
                    "py_64op_mean": round(sum(lh64) / len(lh64), 2),
                }

        # Paired two-sided t-tests across seeds
        def _series(arm_name: str, field: str) -> list[float]:
            return [
                float(p12a["arms"][arm_name]["seeds"][str(s)][field])
                for s in seeds_12m
                if arm_name in p12a["arms"] and str(s) in p12a["arms"][arm_name]["seeds"]
            ]

        for label, a_name, b_name in (
            ("A3_vs_A0_avg_L1_L3", "A3_full_v4_huginn_mtp_yarn", "A0_v3_baseline"),
            ("A3_vs_A3_bad_loop_wreath", "A3_full_v4_huginn_mtp_yarn", "A3_bad_loop_wreath"),
            ("A1_vs_A0_avg_L1_L3", "A1_auxfree_qk_moonlight", "A0_v3_baseline"),
            ("A2_vs_A1_avg_L1_L3", "A2_plus_deltaproduct_nh2", "A1_auxfree_qk_moonlight"),
        ):
            va = _series(a_name, "avg_L1_L3_exact")
            vb = _series(b_name, "avg_L1_L3_exact")
            if len(va) == len(vb) and va:
                p12a["paired_tests"][label] = _paired_ttest(va, vb)

        flush_results_atomic(out_path, results)

    # 5. Part 12B (`flagship500m`): `v4_500m_moe_wreath` Full MPS Pretrain
    if args.part in ("all", "flagship500m"):
        if not (args.resume and "part_12b_flagship500m" in results and results["part_12b_flagship500m"].get("completed")):
            print(f"[exp12] Running Part 12B (v4_500m_moe_wreath, smoke={args.smoke}, tok={tok_budget_500m:,})...", flush=True)
            set_all_seeds(args.seed_500m)
            if args.smoke:
                cfg_500 = preset_v4_smoke(tokenizer=tokenizer, preset_name="v4_500m_moe_wreath_smoke")
            else:
                cfg_500 = preset_v4_500m_moe_wreath(
                    tokenizer=tokenizer,
                    use_bf16_weights=(device != "cpu"),
                    precision="bf16" if device != "cpu" else "fp32",
                    gradient_checkpointing=True,
                )

            model_500 = PhilosopherV4Model(cfg_500)
            p_counts = measure_v4_param_counts(model_500)
            mem_est = estimate_v4_memory_gb(
                model_500, micro_batch_size=args.micro_bs_500m, seq_len=256
            )
            rolling_path = ckpt_dir / ("v4_500m_smoke_latest.pt" if args.smoke else "v4_500m_moe_wreath_latest.pt")
            best_path = ckpt_dir / ("v4_500m_smoke_best.pt" if args.smoke else "v4_500m_moe_wreath_best.pt")

            assert_disk_budget_ok(ckpt_dir, next_write_gb=0.05 if args.smoke else 1.0)
            tr_500 = train_v4_model(
                model_500,
                pools,
                token_budget=tok_budget_500m,
                micro_batch_size=2 if args.smoke else args.micro_bs_500m,
                grad_accum=1 if args.smoke else args.grad_accum_500m,
                lr=args.lr_500m,
                device=device,
                seed=args.seed_500m,
                scale_mode="moonlight",
                rolling_ckpt_path=rolling_path,
                ckpt_dir=ckpt_dir,
                log_tag="12B:v4_500m",
            )

            # Save final best checkpoint (guarded BEFORE writing while rolling_path is still on disk!)
            assert_disk_budget_ok(ckpt_dir, next_write_gb=0.05 if args.smoke else 1.0)
            save_v4_checkpoint(
                best_path,
                model_500,
                {
                    "tag": "v4_500m_moe_wreath_best",
                    "seed": args.seed_500m,
                    "consumed_tokens": tr_500["consumed_tokens"],
                    "final_ema_task_loss": tr_500["final_ema_task_loss"],
                },
            )
            if rolling_path.exists():
                rolling_path.unlink(missing_ok=True)
                rolling_path.with_suffix(".json").unlink(missing_ok=True)

            eval_500 = evaluate_v4_flagship_suite(
                model_500,
                tokenizer,
                device,
                fixed_exam=fixed_exam,
                val_exam=val_exam,
                ood_suite=ood_suite,
                lh_suite=lh_suite,
                adv_suite=adv_suite,
                v4_eval_suites=corpus_bundle.eval_suites,
                curated=curated_bundle,
                pretok_l2=pretok_l2,
                smoke=args.smoke,
            )

            # Exact `weights_only=True` disk reload parity audit!
            reload_items = fixed_exam["2"][: (4 if args.smoke else 32)]
            pre_reload_exact = evaluate_v4_exam_items(
                model_500, tokenizer, reload_items, device, batch_size=4 if args.smoke else 16,
                max_think_tokens=8 if args.smoke else 32, max_ans_tokens=6 if args.smoke else 16,
            )["exact_pct"]
            del model_500
            clear_cache(device)

            reloaded_m, _, _ = load_v4_checkpoint(best_path, map_location=device)
            reloaded_m.eval()
            post_reload_exact = evaluate_v4_exam_items(
                reloaded_m, tokenizer, reload_items, device, batch_size=4 if args.smoke else 16,
                max_think_tokens=8 if args.smoke else 32, max_ans_tokens=6 if args.smoke else 16,
            )["exact_pct"]
            del reloaded_m
            clear_cache(device)

            try:
                rel_ckpt = str(best_path.relative_to(REPO_ROOT))
            except ValueError:
                rel_ckpt = best_path.name
            results["part_12b_flagship500m"] = {
                "completed": True,
                "checkpoint_path": rel_ckpt,
                "checkpoint_size_mb": round(best_path.stat().st_size / (1024.0 * 1024.0), 2),
                "param_counts": p_counts,
                "memory_est": mem_est,
                "train": tr_500,
                "eval": eval_500,
                "reload_parity": {
                    "weights_only_true": True,
                    "n_items": len(reload_items),
                    "pre_reload_exact_pct": pre_reload_exact,
                    "post_reload_exact_pct": post_reload_exact,
                    "delta_pp": round(abs(post_reload_exact - pre_reload_exact), 4),
                },
            }
            flush_results_atomic(out_path, results)

    results["disk_telemetry_end"] = measure_disk_telemetry(ckpt_dir)
    flush_results_atomic(out_path, results)
    print(f"[exp12] Done! Saved results to {out_path} (disk={results['disk_telemetry_end']})", flush=True)


if __name__ == "__main__":
    main()
