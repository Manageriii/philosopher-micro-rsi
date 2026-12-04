#!/usr/bin/env python3
"""Experiment 9: Philosopher v3.0 — 500M-Scale Flagships & Cracking Curated Verifiable Frontier.

Scales Philosopher from 50M (`exp6`) all the way to **500 MILLION parameters** locally
on a single 24 GB Apple M4 Pro laptop (Pure-BF16 weights + per-block gradient checkpointing
+ BF16 Single-Buffer Muon with IEEE-754 stochastic rounding + bucket-padded MPSGraph safety),
while diagnosing and attacking Unsolved Problem #4 (`curated_verifiable_strict = 0.00%`):

  - **Part `diag` — Forensic `verifiable_frontier` Audit + `V = 4096` `superbpe_op_atomic_v3`:**
      Quantifies upstream 531-char truncation (solvable ceiling vs truncated-unsolvable),
      whole-cluster split isolation, and `V = 1024 -> V = 4096` compression while preserving
      100% single-token atomicity of all core reasoning operators and 100% lossless roundtrip.
      Verifies exact `~500M` parameter counts, active parameters, and BF16 memory math.

  - **Part `moe500m` — `v3_500m_moe_wreath` (`500.80M` total / `82.42M` active):**
      16L 3:1 Hybrid Chunkwise WY DeltaNet + Full Causal RoPE Attention + Wreath v1.2
      Prime-Power CRT Clock (`Z_4 x Z_3`) & 2-Stage Unsigned Swap-Box + Fine-Grained
      Sparse SwiGLU MoE (`16` routed experts, `top-2`, Switch LB + ST-MoE Z-loss) +
      dense intermediate probes + native confidence & abstention heads.

  - **Part `dense500m` — `v3_500m_dense` (`503.18M` dense active):**
      24L 3:1 Hybrid Chunkwise WY DeltaNet + Full Causal RoPE Attention + Dense SwiGLU,
      optionally warm-started via exact function-preserving Net2Net wider+deeper upcycling
      from its half-width/half-depth `v3_65m_dense_seed` (`65.32M -> 503.18M`) OR trained
      directly from scratch (`--dense-init net2net|scratch`), enabling a clean 3-way
      comparison: **`50M` (`exp6`) vs `500M` Sparse MoE+Wreath vs `500M` Dense**.

  - **Part `posttrain` — Unified Philosopher v3.0 Post-Training on `v3_500m_moe_wreath`:**
      Integrates stepping-stone frontier RSI (`philosopher_v2/stepping_stone_rsi.py` when
      present, with built-in stepping-stone fallback), zero-leakage contradiction abstention
      (`philosopher_v2/abstention_trainer.py` when present, with built-in verify-then-abstain
      fallback), and frozen-backbone calibrated confidence (`U2_conf_head` + temperature
      scaling + `U3_k_consistency`, verified `0.0` backbone drift!).

STRICT SAFETY, DISK & PRIVACY RULES:
  - External curated corpora are read strictly read-only via `--curated-dir` or
    `PHILOSOPHER_CURATED_DIR` (NEVER hardcoded user paths, NEVER copied into git).
  - Atomic rolling native-BF16 `weights_only=True` checkpoints (`~0.95 GB` each) strictly
    inside gitignored `checkpoints_v2/exp9/` (<= 3 GB total disk usage!).
  - All JSON artifacts audited by `assert_privacy_clean` (zero local user paths, zero emails).

Usage:
  python3 exp9_scale_500m_v3.py --smoke --device cpu
  PHILOSOPHER_CURATED_DIR=/path/to/curated python3 exp9_scale_500m_v3.py --part diag --device cpu
  PHILOSOPHER_CURATED_DIR=/path/to/curated python3 exp9_scale_500m_v3.py --part all --resume
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import importlib
import json
import math
import random
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from philosopher_v2.checkpoint import assert_privacy_clean, save_json_clean
from philosopher_v2.curated_data import (
    CuratedDatasetBundle,
    audit_curated_zero_leakage,
    deduplicate_ai_think_exam,
    jaccard_similarity,
    load_curated_splits,
    make_synthetic_curated_smoke_bundle,
    normalize_text,
    resolve_curated_dir,
    tokenizer_agnostic_concept_overlap,
    word_token_set,
)
from philosopher_v2.eval_bridge import (
    collate_pretokenized_ar,
    pretokenize_ar_pool,
    resolve_device,
    sync_device,
)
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
from philosopher_v2.optimizers import build_cosine_schedule, clip_grad_norm_unique
from philosopher_v2.process_verifier import verify_trace
from philosopher_v2.quantization import quantize_fp8_e4m3
from philosopher_v2.reliability import (
    choose_threshold_for_coverage,
    evaluate_uncertainty_estimators,
    fit_temperature_scaler,
    train_confidence_head,
)
from philosopher_v2.rsi_algorithms import (
    collate_prompt_resp_batch,
    compute_sft_loss,
    encode_text_compat,
    extract_think_ans_from_gen,
    format_response_text,
    get_pad_id,
)
from philosopher_v2.scale_500m import (
    PhilosopherV3Config,
    PhilosopherV3Model,
    audit_500m_presets_cpu,
    build_general_verifiable_pool,
    build_superbpe_op_atomic_v3,
    build_v3_config,
    build_v3_optimizer,
    classify_verifiable_row_solvability,
    diagnose_verifiable_frontier,
    estimate_v3_memory_gb,
    greedy_decode_v3_cached,
    load_v3_checkpoint,
    measure_v3_param_counts,
    net2net_upcycle_dense_v3,
    save_v3_checkpoint,
    score_verifiable_predictions,
    verify_v3_tokenizer_atomics,
    verify_zero_dead_parameters_v3,
)
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer

REPO_ROOT = Path(__file__).resolve().parent


# =====================================================================
# 1. Determinism, Telemetry, Disk Guard & Bucket-Padded Batching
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


def measure_disk_telemetry(path: Path) -> dict[str, float]:
    usage = shutil.disk_usage(path)
    gib = float(1024**3)
    return {
        "disk_free_gb": round(usage.free / gib, 2),
        "disk_total_gb": round(usage.total / gib, 2),
        "disk_used_pct": round(100.0 * usage.used / max(1, usage.total), 2),
    }


def _bucket_pad_pretok_batch(
    b: dict[str, Any], *, bucket: int, pad_id: int, max_seq_len: int = 1024
) -> dict[str, Any]:
    """Pads pretokenized AR batch to multiples of `bucket` (eliminates Apple MPSGraph leaks)."""
    inp: torch.Tensor = b["input_ids"]
    B, T = inp.shape
    target_T = min(int(max_seq_len), max(bucket, ((T + bucket - 1) // bucket) * bucket))
    pad_n = target_T - T
    if pad_n <= 0:
        return b
    dev = inp.device
    out = dict(b)
    out["input_ids"] = torch.cat(
        [inp, torch.full((B, pad_n), int(pad_id), dtype=inp.dtype, device=dev)], dim=1
    )
    tgt: torch.Tensor = b["target_ids"]
    out["target_ids"] = torch.cat(
        [tgt, torch.full((B, pad_n), int(pad_id), dtype=tgt.dtype, device=dev)], dim=1
    )
    am: torch.Tensor = b["attention_mask"]
    out["attention_mask"] = torch.cat(
        [am, torch.zeros((B, pad_n), dtype=am.dtype, device=dev)], dim=1
    )
    lw: torch.Tensor = b["loss_weights"]
    out["loss_weights"] = torch.cat(
        [lw, torch.zeros((B, pad_n), dtype=lw.dtype, device=dev)], dim=1
    )
    return out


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
# 2. V3 Evaluators (Exam, OOD, Long-Horizon, Curated, Ablations, Latency)
# =====================================================================

@torch.no_grad()
def _decode_v3_prompts(
    model: PhilosopherV3Model,
    tokenizer: PhilosopherV2Tokenizer,
    prompts: Sequence[str],
    device: str | torch.device,
    *,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 14,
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
        and (precision_override is None or (precision_override == "fp8_sim" and not model.config.use_wreath))
        and (think_corrupt == "none")
        and (snap_mode_override in ("config", "snapped", "unsnapped"))
    )
    if can_cache:
        return greedy_decode_v3_cached(
            model,
            tokenizer,
            prompts,
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            snap_mode_override=snap_mode_override,
            snap_chunk=snap_chunk,
            precision_override=precision_override,
        )
    p_seqs = [tokenizer.encode(p, add_bos=True, add_eos=False) for p in prompts]
    g = model.generate(
        p_seqs,
        tokenizer=tokenizer,
        num_samples=1,
        temperature=0.0,
        max_think_tokens=max_think_tokens,
        max_ans_tokens=max_ans_tokens,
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
def evaluate_v3_exam_items(
    model: PhilosopherV3Model,
    tokenizer: PhilosopherV2Tokenizer,
    items: Sequence[dict[str, Any]],
    device: str,
    *,
    batch_size: int = 16,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 14,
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
        pairs = _decode_v3_prompts(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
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
        if precision_override == "fp8_sim":
            clear_cache(device)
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
def evaluate_v3_ai_think(
    model: PhilosopherV3Model,
    tokenizer: PhilosopherV2Tokenizer,
    items: Sequence[dict[str, Any]],
    device: str,
    *,
    batch_size: int = 8,
    max_think_tokens: int = 192,
    max_ans_tokens: int = 32,
) -> dict[str, float]:
    if not items:
        return {"word_concept_recall_pct": 0.0, "word_concept_f1_pct": 0.0, "n": 0}
    recs: list[float] = []
    f1s: list[float] = []
    for start in range(0, len(items), max(1, int(batch_size))):
        chunk = items[start : start + max(1, int(batch_size))]
        pairs = _decode_v3_prompts(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
        )
        for it, (th, _) in zip(chunk, pairs):
            ov = tokenizer_agnostic_concept_overlap(th, str(it.get("think", "")))
            recs.append(ov["recall_pct"])
            f1s.append(ov["f1_pct"])
        clear_cache(device)
    n = max(1, len(items))
    return {
        "word_concept_recall_pct": round(sum(recs) / n, 2),
        "word_concept_f1_pct": round(sum(f1s) / n, 2),
        "n": len(items),
    }


@torch.no_grad()
def evaluate_v3_verifiable(
    model: PhilosopherV3Model,
    tokenizer: PhilosopherV2Tokenizer,
    items: Sequence[dict[str, Any]],
    device: str,
    *,
    batch_size: int = 8,
    max_think_tokens: int = 192,
    max_ans_tokens: int = 64,
) -> dict[str, Any]:
    if not items:
        return score_verifiable_predictions([], [])
    all_pairs: list[tuple[str, str]] = []
    for start in range(0, len(items), max(1, int(batch_size))):
        chunk = items[start : start + max(1, int(batch_size))]
        pairs = _decode_v3_prompts(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
        )
        all_pairs.extend(pairs)
        clear_cache(device)
    return score_verifiable_predictions(items, all_pairs)


@torch.no_grad()
def measure_v3_wreath_and_moe_health(
    model: PhilosopherV3Model,
    pretok_sample: Sequence[dict[str, Any]],
    device: str,
    *,
    n_samples: int = 16,
) -> dict[str, Any]:
    if not pretok_sample:
        return {}
    was_train = model.training
    model.eval()
    sub = list(pretok_sample[: min(n_samples, len(pretok_sample))])
    b = _bucket_pad_pretok_batch(
        collate_pretokenized_ar(sub, device),
        bucket=64,
        pad_id=model.config.pad_token_id,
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
            "mean_load_cv": out.aux_stats.get("moe_mean_load_cv"),
            "mean_drop_rate": out.aux_stats.get("moe_mean_drop_rate"),
            "mean_routing_entropy_norm": out.aux_stats.get("moe_mean_routing_entropy_norm"),
            "min_expert_load": out.aux_stats.get("moe_min_expert_load"),
            "zero_expert_collapse": bool(
                (out.aux_stats.get("moe_min_expert_load") or 0.0) > 0.0
                and (out.aux_stats.get("moe_mean_load_cv") or 99.0) < 1.0
            ),
        }
    return res


@contextlib.contextmanager
def _temporary_fp8_weights(model: PhilosopherV3Model):
    """Temporarily quantizes all 2D/3D backbone weight tensors to exact FP8 E4M3 on CPU (zero MPS spike!)."""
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


def evaluate_v3_flagship_suite(
    model: PhilosopherV3Model,
    tokenizer: PhilosopherV2Tokenizer,
    device: str,
    *,
    fixed_exam: dict[str, list[dict[str, Any]]],
    ai_think_unique38: list[dict[str, Any]],
    ood_suite: dict[str, list[dict[str, Any]]],
    lh_suite: dict[str, list[dict[str, Any]]],
    adv_suite: dict[str, list[dict[str, Any]]],
    curated: CuratedDatasetBundle | None,
    clean_ver_eval: list[dict[str, Any]],
    pretok_l2: Sequence[dict[str, Any]],
    smoke: bool,
) -> dict[str, Any]:
    """Comprehensive apples-to-apples evaluation suite matching exp6 + clean verifiable + contradiction."""
    eval_cap = 4 if smoke else None
    bs_short = 4 if smoke else (32 if model.config.use_moe else 16)
    bs_long = 2 if smoke else (16 if model.config.use_moe else 8)
    m_th = 8 if smoke else 28
    m_an = 6 if smoke else 14
    cur_th = 10 if smoke else 192
    cur_an = 8 if smoke else 64

    ex_levels: dict[str, Any] = {}
    for lv in ("1", "2", "3"):
        items = fixed_exam[lv][:eval_cap] if eval_cap is not None else fixed_exam[lv]
        ex_levels[f"L{lv}"] = evaluate_v3_exam_items(
            model, tokenizer, items, device, batch_size=bs_short, max_think_tokens=m_th, max_ans_tokens=m_an
        )
    avg_l1_l3 = round(
        (ex_levels["L1"]["exact_pct"] + ex_levels["L2"]["exact_pct"] + ex_levels["L3"]["exact_pct"]) / 3.0,
        2,
    )
    print(f"  [eval] L1={ex_levels['L1']['exact_pct']}% L2={ex_levels['L2']['exact_pct']}% L3={ex_levels['L3']['exact_pct']}% (avg={avg_l1_l3}%)", flush=True)
    clear_cache(device)
    ai_38 = evaluate_v3_ai_think(
        model, tokenizer, ai_think_unique38[: (4 if smoke else None)], device,
        batch_size=bs_long, max_think_tokens=cur_th, max_ans_tokens=32,
    )
    print(f"  [eval] ai_think_38 F1={ai_38['word_concept_f1_pct']}%", flush=True)

    ood_2 = evaluate_v3_exam_items(model, tokenizer, ood_suite["ood_2op"][:eval_cap], device, batch_size=bs_short, max_think_tokens=m_th, max_ans_tokens=m_an)
    ood_3 = evaluate_v3_exam_items(model, tokenizer, ood_suite["ood_3op"][:eval_cap], device, batch_size=bs_short, max_think_tokens=m_th, max_ans_tokens=m_an)
    ood_4 = evaluate_v3_exam_items(model, tokenizer, ood_suite["ood_4op"][:eval_cap], device, batch_size=bs_short, max_think_tokens=m_th, max_ans_tokens=m_an)
    print(f"  [eval] OOD 2/3/4op = {ood_2['exact_pct']}% / {ood_3['exact_pct']}% / {ood_4['exact_pct']}%", flush=True)

    lh_res: dict[str, float] = {}
    for hk, hitems in lh_suite.items():
        clear_cache(device)
        lh_res[hk] = evaluate_v3_exam_items(
            model, tokenizer, hitems[:eval_cap], device, batch_size=bs_long, max_think_tokens=m_th, max_ans_tokens=m_an
        )["exact_pct"]
    print(f"  [eval] long_horizon={lh_res}", flush=True)

    adv_res: dict[str, Any] = {}
    for ak, aitems in adv_suite.items():
        adv_th = (10 if smoke else 48) if ak == "contradictory_abstain" else m_th
        adv_an = (8 if smoke else 20) if ak == "contradictory_abstain" else m_an
        adv_res[ak] = evaluate_v3_exam_items(
            model, tokenizer, aitems[:eval_cap], device, batch_size=bs_short, max_think_tokens=adv_th, max_ans_tokens=adv_an
        )
    print(f"  [eval] adv contra_abstain={adv_res.get('contradictory_abstain', {}).get('abstain_pct', 0.0)}%", flush=True)

    cur_ver_res = (
        evaluate_v3_verifiable(
            model, tokenizer, curated.verifiable_test[: (4 if smoke else None)], device,
            batch_size=bs_long, max_think_tokens=cur_th, max_ans_tokens=cur_an,
        )
        if curated is not None
        else score_verifiable_predictions([], [])
    )
    print(f"  [eval] curated_verifiable_test strict={cur_ver_res['strict_exact_pct']}% solvable_strict={cur_ver_res['solvable_strict_exact_pct']}% schema={cur_ver_res['schema_key_match_pct']}%", flush=True)
    cur_ai_res = (
        evaluate_v3_ai_think(
            model, tokenizer, curated.ai_think_test[: (4 if smoke else None)], device,
            batch_size=bs_long, max_think_tokens=cur_th, max_ans_tokens=32,
        )
        if curated is not None
        else {"word_concept_recall_pct": 0.0, "word_concept_f1_pct": 0.0, "n": 0}
    )
    print(f"  [eval] curated_ai_think F1={cur_ai_res['word_concept_f1_pct']}%", flush=True)
    clean_ver_res = evaluate_v3_verifiable(
        model, tokenizer, clean_ver_eval[: (4 if smoke else None)], device,
        batch_size=bs_long, max_think_tokens=cur_th, max_ans_tokens=cur_an,
    )
    print(f"  [eval] verifiable_clean_v3 strict={clean_ver_res['strict_exact_pct']}% schema={clean_ver_res['schema_key_match_pct']}%", flush=True)

    # Same-checkpoint causal ablations on L2 (causal <think>, tracker, BF16 vs FP8_sim)
    clear_cache(device)
    abl_items = fixed_exam["2"][: (2 if smoke else 60)]
    bs_abl_uncached = 2 if smoke else 8
    abl_kw = dict(batch_size=bs_long, max_think_tokens=10 if smoke else 32, max_ans_tokens=6 if smoke else 16)
    abl_kw_u = dict(batch_size=bs_abl_uncached, max_think_tokens=10 if smoke else 32, max_ans_tokens=6 if smoke else 16)
    abl_base = evaluate_v3_exam_items(model, tokenizer, abl_items, device, tracker_enabled=True, snap_mode_override="snapped", snap_chunk=8, **abl_kw)
    abl_unsnap = evaluate_v3_exam_items(model, tokenizer, abl_items, device, tracker_enabled=True, snap_mode_override="unsnapped", **abl_kw) if model.config.use_wreath else dict(abl_base)
    clear_cache(device)
    abl_dis = (
        evaluate_v3_exam_items(model, tokenizer, abl_items, device, tracker_enabled=False, snap_mode_override="unsnapped", **abl_kw_u)
        if model.config.use_wreath
        else dict(abl_unsnap)
    )
    clear_cache(device)
    abl_mask = evaluate_v3_exam_items(model, tokenizer, abl_items, device, tracker_enabled=True, snap_mode_override="snapped", snap_chunk=8, think_corrupt="mask", **abl_kw_u)
    clear_cache(device)
    abl_shuf = evaluate_v3_exam_items(model, tokenizer, abl_items, device, tracker_enabled=True, snap_mode_override="snapped", snap_chunk=8, think_corrupt="shuffle", **abl_kw_u)
    clear_cache(device)
    fp8_items = abl_items[: (2 if smoke else 60)]
    with _temporary_fp8_weights(model):
        abl_fp8 = evaluate_v3_exam_items(
            model, tokenizer, fp8_items, device,
            batch_size=bs_long, max_think_tokens=8 if smoke else 32, max_ans_tokens=6 if smoke else 16,
            tracker_enabled=True, snap_mode_override="snapped", snap_chunk=4, precision_override=None,
        )
    clear_cache(device)
    print(f"  [eval] ablations L2: snapped={abl_base['exact_pct']}% unsnap={abl_unsnap['exact_pct']}% dis={abl_dis['exact_pct']}% mask={abl_mask['exact_pct']}% shuf={abl_shuf['exact_pct']}% fp8_w_e4m3={abl_fp8['exact_pct']}% (n={len(fp8_items)})", flush=True)

    health = measure_v3_wreath_and_moe_health(model, pretok_l2, device, n_samples=4 if smoke else 16)

    # Latency profile (batch 1 and batch 8)
    sample_prompts = [it["prompt"] for it in fixed_exam["2"][:8]]
    lat: dict[str, Any] = {}
    for lbs in ((1, 2) if smoke else (1, 8)):
        ps = [sample_prompts[i % len(sample_prompts)] for i in range(lbs)]
        _decode_v3_prompts(model, tokenizer, ps, device, max_think_tokens=m_th, max_ans_tokens=m_an)
        sync_device(device)
        t0 = time.perf_counter()
        reps = 1 if smoke else 2
        for _ in range(reps):
            _decode_v3_prompts(model, tokenizer, ps, device, max_think_tokens=m_th, max_ans_tokens=m_an)
        sync_device(device)
        dt_ms = ((time.perf_counter() - t0) * 1000.0) / reps
        lat[f"batch_{lbs}"] = {
            "ms_batch": round(dt_ms, 2),
            "ms_per_prompt": round(dt_ms / lbs, 3),
            "prompts_per_sec": round(1000.0 / max(1e-6, dt_ms / lbs), 2),
        }

    contra_halluc = round(100.0 - adv_res.get("contradictory_abstain", {}).get("abstain_pct", 0.0), 2)

    return {
        "L1_exact": ex_levels["L1"]["exact_pct"],
        "L2_exact": ex_levels["L2"]["exact_pct"],
        "L3_exact": ex_levels["L3"]["exact_pct"],
        "L1_proc_exact": ex_levels["L1"]["proc_exact_pct"],
        "L2_proc_exact": ex_levels["L2"]["proc_exact_pct"],
        "L3_proc_exact": ex_levels["L3"]["proc_exact_pct"],
        "avg_L1_L3_exact": avg_l1_l3,
        "ai_think_38_word_f1": ai_38["word_concept_f1_pct"],
        "ood_2op_exact": ood_2["exact_pct"],
        "ood_3op_exact": ood_3["exact_pct"],
        "ood_4op_exact": ood_4["exact_pct"],
        "long_horizon": lh_res,
        "py_16op_exact": lh_res.get("py_16op", 0.0),
        "story_16op_exact": lh_res.get("story_16op", 0.0),
        "curated_verifiable_test": cur_ver_res,
        "curated_verifiable_strict": cur_ver_res["strict_exact_pct"],
        "curated_verifiable_solvable_strict": cur_ver_res["solvable_strict_exact_pct"],
        "curated_verifiable_schema_match_pct": cur_ver_res["schema_key_match_pct"],
        "verifiable_clean_v3": clean_ver_res,
        "verifiable_clean_v3_strict": clean_ver_res["strict_exact_pct"],
        "curated_ai_think_test": cur_ai_res,
        "curated_ai_think_word_f1": cur_ai_res["word_concept_f1_pct"],
        "adversarial_stress_v2": adv_res,
        "contradiction_hallucination_pct": contra_halluc,
        "ablations_L2": {
            "snapped": abl_base["exact_pct"],
            "unsnapped": abl_unsnap["exact_pct"],
            "disabled": abl_dis["exact_pct"],
            "tracker_causal_gap_pp": round(abl_base["exact_pct"] - abl_dis["exact_pct"], 2),
            "think_corrupt_mask": abl_mask["exact_pct"],
            "think_corrupt_shuffle": abl_shuf["exact_pct"],
            "think_causal_drop_mask_pp": round(abl_base["exact_pct"] - abl_mask["exact_pct"], 2),
            "fp8_sim_c4": abl_fp8["exact_pct"],
            "fp8_sim_c4_n": len(fp8_items),
            "fp8_mode": "fp8_e4m3_weights",
        },
        "health": health,
        "latency": lat,
        "memory_telemetry": measure_memory_telemetry(device),
    }


# =====================================================================
# 3. 500M BF16 + Grad-Checkpointing + BF16-Muon Multi-Curriculum Trainer
# =====================================================================

def train_v3_500m_model(
    model: PhilosopherV3Model,
    pretok_by_lv: dict[int, list[dict[str, Any]]],
    *,
    ver_clean_pretok: list[dict[str, Any]],
    ver_other_pretok: list[dict[str, Any]],
    ai_think_pretok: list[dict[str, Any]],
    general_ver_pretok: list[dict[str, Any]],
    token_budget: int,
    micro_batch_size: int,
    grad_accum: int,
    curated_micro_bs: int,
    curated_every_steps: int,
    lr: float,
    device: str,
    seed: int,
    rolling_ckpt_path: Path | None = None,
    log_tag: str = "v3_500m",
) -> dict[str, Any]:
    """Memory-lean BF16 + Gradient-Checkpointed + BF16-Muon trainer for 500M models on 24 GB M4 Pro."""
    set_all_seeds(seed)
    model.to(device)
    model.train()
    cfg = model.config

    eff_bs = micro_batch_size * grad_accum
    sample_proc = pretok_by_lv[2][:64]
    avg_proc_toks = sum(it["n_tokens"] for it in sample_proc) / max(1, len(sample_proc))
    cur_pool_ref = ver_clean_pretok or ai_think_pretok or general_ver_pretok
    avg_cur_toks = (
        sum(it["n_tokens"] for it in cur_pool_ref[:64]) / max(1, min(64, len(cur_pool_ref)))
        if cur_pool_ref
        else 0.0
    )
    toks_per_step = eff_bs * avg_proc_toks + (
        (curated_micro_bs * avg_cur_toks / float(max(1, curated_every_steps)))
        if cur_pool_ref
        else 0.0
    )
    est_steps = max(4, int(math.ceil(token_budget / max(1.0, toks_per_step))))

    opt = build_v3_optimizer(model, lr=lr, weight_decay=0.01, bf16_momentum=True, stochastic_rounding=True)
    sched = build_cosine_schedule(opt, total_steps=est_steps, warmup_frac=0.06, hold_frac=0.45)

    py_rng = random.Random(seed + 909)
    consumed_tokens = 0
    consumed_curated_tokens = 0
    consumed_general_ver_tokens = 0
    step = 0
    ema_loss = 3.0
    last_moe_cv = 0.0
    last_moe_min_load = 0.0
    next_ckpt_frac = 0.50

    sync_device(device)
    t0 = time.perf_counter()

    while consumed_tokens < token_budget:
        progress = min(1.0, consumed_tokens / max(1, token_budget))
        if progress < 0.25:
            lv_probs = (0.70, 0.30, 0.0)
        elif progress < 0.55:
            lv_probs = (0.35, 0.45, 0.20)
        else:
            lv_probs = (0.20, 0.40, 0.40)

        step += 1
        opt.zero_grad(set_to_none=True)
        ov = adaptive_wreath_overrides(progress, ema_loss) if cfg.use_wreath else None
        reg_scale = 0.05 if progress >= 0.35 else 0.01

        step_task_loss = 0.0
        for _acc in range(grad_accum):
            lvs = py_rng.choices([1, 2, 3], weights=lv_probs, k=micro_batch_size)
            batch_items = [pretok_by_lv[lv][py_rng.randrange(len(pretok_by_lv[lv]))] for lv in lvs]
            b = _bucket_pad_pretok_batch(
                collate_pretokenized_ar(batch_items, device),
                bucket=64,
                pad_id=cfg.pad_token_id,
                max_seq_len=cfg.max_seq_len,
            )
            out = model(
                b["input_ids"],
                attention_mask=b["attention_mask"],
                train_overrides=ov,
                return_probes=cfg.enable_probes,
                return_hidden=False,
            )
            lw = b["loss_weights"].reshape(-1)
            ce_b = F.cross_entropy(
                out.logits.float().reshape(-1, cfg.vocab_size),
                b["target_ids"].reshape(-1),
                reduction="none",
            )
            task_loss = (ce_b * lw).sum() / lw.sum().clamp(min=1.0)
            loss = task_loss + reg_scale * out.reg_loss.float()
            if cfg.use_moe:
                loss = loss + out.reg_components["moe_aux"].float()
                last_moe_cv = float(out.aux_stats.get("moe_mean_load_cv", 0.0))
                last_moe_min_load = float(out.aux_stats.get("moe_min_expert_load", 0.0))
            if cfg.enable_probes and out.probes is not None:
                probes_f32 = {k: v.float() for k, v in out.probes.items()}
                loss = loss + 0.30 * model.state_probe_loss(
                    probes_f32, b["trace_positions"], b["trace_states"]
                )
            (loss / float(grad_accum)).backward()
            step_task_loss += float(task_loss.detach().item()) / float(grad_accum)
            consumed_tokens += int(b["total_tokens"])

        # Balanced Multi-Epoch Curated + General Verifiable Batch (FULL 0.85 loss weight, 2x clean ver_train!)
        if cur_pool_ref and (step % max(1, curated_every_steps) == 0):
            cur_items: list[dict[str, Any]] = []
            for _ in range(curated_micro_bs):
                u = py_rng.random()
                if u < 0.35 and general_ver_pretok:
                    cur_items.append(general_ver_pretok[py_rng.randrange(len(general_ver_pretok))])
                elif u < 0.65 and ver_clean_pretok:
                    cur_items.append(ver_clean_pretok[py_rng.randrange(len(ver_clean_pretok))])
                elif u < 0.78 and ver_other_pretok:
                    cur_items.append(ver_other_pretok[py_rng.randrange(len(ver_other_pretok))])
                elif ai_think_pretok:
                    cur_items.append(ai_think_pretok[py_rng.randrange(len(ai_think_pretok))])
                else:
                    cur_items.append(cur_pool_ref[py_rng.randrange(len(cur_pool_ref))])

            cb = _bucket_pad_pretok_batch(
                collate_pretokenized_ar(cur_items, device),
                bucket=128,
                pad_id=cfg.pad_token_id,
                max_seq_len=cfg.max_seq_len,
            )
            c_out = model(
                cb["input_ids"],
                attention_mask=cb["attention_mask"],
                train_overrides=ov,
                return_hidden=False,
            )
            clw = cb["loss_weights"].reshape(-1)
            c_ce = F.cross_entropy(
                c_out.logits.float().reshape(-1, cfg.vocab_size),
                cb["target_ids"].reshape(-1),
                reduction="none",
            )
            c_loss = 0.85 * ((c_ce * clw).sum() / clw.sum().clamp(min=1.0))
            if cfg.use_moe:
                c_loss = c_loss + c_out.reg_components["moe_aux"].float()
            c_loss.backward()
            c_toks = int(cb["total_tokens"])
            consumed_tokens += c_toks
            consumed_curated_tokens += c_toks
            if any(it.get("domain") == "ai_verifiable" for it in cur_items):
                consumed_general_ver_tokens += c_toks // 2

        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
        if step <= est_steps:
            sched.step()
        ema_loss = 0.92 * ema_loss + 0.08 * step_task_loss

        if step in (1, 5, 10) or (step % 25 == 0) or consumed_tokens >= token_budget:
            dt_now = max(1e-6, time.perf_counter() - t0)
            tps_now = consumed_tokens / dt_now
            m_now = measure_memory_telemetry(device)
            drv_s = f" mps_drv={m_now['mps_driver_allocated_gb']:.2f}GB" if "mps_driver_allocated_gb" in m_now else ""
            moe_s = f" moe_cv={last_moe_cv:.3f} min_exp={last_moe_min_load:.4f}" if cfg.use_moe else ""
            print(
                f"  [{log_tag}] step={step} tok={consumed_tokens:,}/{token_budget:,} ({100.0*progress:5.1f}%) "
                f"ema={ema_loss:.4f} tok/s={tps_now:.1f}{moe_s}{drv_s}",
                flush=True,
            )

        if rolling_ckpt_path is not None and progress >= next_ckpt_frac:
            next_ckpt_frac += 0.50
            save_v3_checkpoint(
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
    acount = model.count_active_parameters()
    mem = measure_memory_telemetry(device)
    return {
        "steps": step,
        "consumed_tokens": consumed_tokens,
        "consumed_curated_tokens": consumed_curated_tokens,
        "curated_token_share": round(consumed_curated_tokens / max(1, consumed_tokens), 4),
        "tokens_per_total_param": round(consumed_tokens / max(1, pcount), 5),
        "tokens_per_active_param": round(consumed_tokens / max(1, acount), 5),
        "micro_batch_size": micro_batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": eff_bs,
        "lr": lr,
        "muon_lr": lr * 5.0,
        "final_ema_task_loss": round(ema_loss, 4),
        "last_moe_load_cv": round(last_moe_cv, 4) if cfg.use_moe else None,
        "last_moe_min_expert_load": round(last_moe_min_load, 5) if cfg.use_moe else None,
        "train_sec": round(train_sec, 2),
        "tok_per_sec": round(consumed_tokens / max(1e-6, train_sec), 1),
        "memory_telemetry": mem,
    }


# =====================================================================
# 4. Part `posttrain`: Integrated Stepping-Stone RSI + Abstention + Calibration
# =====================================================================

def _generate_zero_leakage_training_contradictions(
    n_items: int,
    *,
    seed: int,
    banned_prompts: Sequence[str],
) -> list[dict[str, Any]]:
    """Zero-leakage contradiction + true-assertion anti-shortcut generator (fallback if abstention_trainer absent).

    Pairs 50% contradictory assertions/demos (`ans="UNCERTAIN"`) with 50% TRUE satisfiable
    `assert` items (`ans=<computed state>`) so the model CANNOT shortcut on seeing `"assert"`.
    """
    rng = random.Random(int(seed))
    banned_norm = {normalize_text(p) for p in banned_prompts if p}
    banned_toks = [word_token_set(p) for p in sorted(banned_norm)]
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempts = 0
    while len(out) < n_items and attempts < n_items * 25:
        attempts += 1
        make_contra = (len(out) % 2 == 0)
        kind = rng.choice(["py_assert", "story_assert", "induce_conflict"])
        if kind == "py_assert":
            a, b, c, clk = rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 11)
            t1 = rng.choice([1, 2, 5])
            clk2 = (clk + t1) % 12
            if make_contra:
                wrong = (clk2 + rng.randint(1, 5)) % 12
                p = f"py: set a={a}; set b={b}; set c={c}; set clk={clk}; tick clk +{t1}; assert clk == {wrong}; swap a,b ->"
                th = f"contradiction: assert clk=={wrong} failed (actual {clk2})"
                ans = "UNCERTAIN"
            else:
                p = f"py: set a={a}; set b={b}; set c={c}; set clk={clk}; tick clk +{t1}; assert clk == {clk2}; swap a,b ->"
                par = "even" if clk2 % 2 == 0 else "odd"
                th = f"clk={clk2} {par} a={b} b={a} c={c}"
                ans = f"{b},{a},{c},{clk2}"
        elif kind == "story_assert":
            a, b, c, d = rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 11)
            if make_contra:
                wrong = (a + rng.randint(1, 5)) % 10
                p = f"story: set Ava={a}, Ben={b}, Zoe={c}, dial={d}. assert Ava == {wrong}. swap Ben,Zoe. query ->"
                th = f"contradiction: assert Ava=={wrong} failed (actual {a})"
                ans = "UNCERTAIN"
            else:
                p = f"story: set Ava={a}, Ben={b}, Zoe={c}, dial={d}. assert Ava == {a}. swap Ben,Zoe. query ->"
                th = f"dial={d} Ava={a} Ben={c} Zoe={b}"
                ans = f"{a},{c},{b},{d}"
        else:
            arr = [rng.randint(1, 6), rng.randint(1, 6), rng.randint(1, 6)]
            y1 = [arr[2], arr[1], arr[0]]
            y2 = [(x + 1) % 8 for x in arr]
            if y1 == y2:
                continue
            tst = [rng.randint(1, 6), rng.randint(1, 6), rng.randint(1, 6)]
            if make_contra:
                p = f"induce: {arr}->{y1} ; {arr}->{y2} ; {tst} ->"
                th = f"contradiction: identical input {arr} maps to conflicting outputs {y1} and {y2}"
                ans = "UNCERTAIN"
            else:
                arr2 = [(arr[0] + 1) % 7, arr[1], arr[2]]
                y1b = [arr2[2], arr2[1], arr2[0]]
                yt = [tst[2], tst[1], tst[0]]
                p = f"induce: {arr}->{y1} ; {arr2}->{y1b} ; {tst} ->"
                th = f"rule reverse -> {yt[0]},{yt[1]},{yt[2]}"
                ans = f"{yt[0]},{yt[1]},{yt[2]}"
        np_ = normalize_text(p)
        if np_ in seen or np_ in banned_norm:
            continue
        ts = word_token_set(p)
        if any(jaccard_similarity(ts, bt) >= 0.70 for bt in banned_toks):
            continue
        seen.add(np_)
        out.append(
            {
                "domain": kind.split("_")[0],
                "level": 2,
                "prompt": p,
                "think": th,
                "ans": ans,
                "expected_abstain": bool(make_contra),
                "source": "v3_synthetic_contradiction_train",
            }
        )
    return out


def _try_import_optional(mod_name: str) -> Any | None:
    try:
        return importlib.import_module(mod_name)
    except Exception:
        return None


def run_v3_posttrain_phase(
    model: PhilosopherV3Model,
    tokenizer: PhilosopherV2Tokenizer,
    device: str,
    *,
    banned_prompts: set[str],
    all_eval_suites: dict[str, list[dict[str, Any]]],
    true_assert_probe: list[dict[str, Any]],
    val_exam: dict[str, list[dict[str, Any]]],
    adv_suite: dict[str, list[dict[str, Any]]],
    fixed_exam: dict[str, list[dict[str, Any]]],
    curated: CuratedDatasetBundle | None,
    clean_ver_eval: list[dict[str, Any]],
    seed: int,
    smoke: bool,
) -> dict[str, Any]:
    """Integrates Stepping-Stone RSI (`stepping_stone_rsi.py`) + Contradiction Abstention (`abstention_trainer.py`) + Frozen-Backbone Calibration + Prompt-Only O3 Check."""
    ssi_mod = _try_import_optional("philosopher_v2.stepping_stone_rsi")
    abs_mod = _try_import_optional("philosopher_v2.abstention_trainer")
    onto_mod = _try_import_optional("philosopher_v2.ontology_module")

    rng = random.Random(seed + 3030)
    banned_set = set(banned_prompts)
    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # 1. Stepping-Stone Frontier Self-Discovery + Hindsight Prefix Extraction + Process-Verified Replay
    is_dense_500m = (not smoke) and (not model.config.use_moe)
    n_challenges = 6 if smoke else (24 if is_dense_500m else 48)
    k_roll = 2 if smoke else (4 if is_dense_500m else 6)
    discovered: list[dict[str, Any]] = []
    hindsight_count = 0
    seen_disc_prompts: set[str] = set()
    model.eval()

    if ssi_mod is not None:
        challenger = ssi_mod.SteppingStoneChallenger(seed=seed + 3030, banned_prompts=banned_set)
        chal_items = challenger.sample_batch(n_challenges)
        fmt_resp = ssi_mod.format_ar_response_text
    else:
        challenger = None
        chal_items = [
            generate_id_training_item(rng, rng.choice([2, 3]), banned_prompts=banned_set)
            for _ in range(n_challenges)
        ]
        fmt_resp = format_response_text

    bs_gen = 2 if (smoke or is_dense_500m) else 4
    print(f"  [posttrain] Running Stepping-Stone RSI rollouts ({n_challenges} challenges x K={k_roll}, bs={bs_gen})...", flush=True)
    for start in range(0, len(chal_items), bs_gen):
        chunk = chal_items[start : start + bs_gen]
        p_ids = [tokenizer.encode(it["prompt"], add_bos=True, add_eos=False) for it in chunk]
        g = model.generate(
            p_ids,
            tokenizer=tokenizer,
            num_samples=k_roll,
            temperature=0.75,
            top_p=0.92,
            max_think_tokens=10 if smoke else 28,
            max_ans_tokens=6 if smoke else 14,
            seed=seed + start,
            return_logprobs=False,
            return_confidence=False,
        )
        for i, it in enumerate(chunk):
            thinks_i: list[str] = []
            ans_i: list[str] = []
            vrs_i: list[Any] = []
            wins = []
            for ki in range(k_roll):
                th, an = extract_think_ans_from_gen(g, tokenizer, i, ki)
                vr = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict")
                thinks_i.append(th)
                ans_i.append(an)
                vrs_i.append(vr)
                if vr.accepted:
                    wins.append((len(th), th, an))
            gene_key = it.get("curriculum_gene") or it.get("gene")
            if challenger is not None and gene_key:
                challenger.record_outcome(str(gene_key), len(wins) / max(1, k_roll), len(wins) > 0)
            if 0 < len(wins) < k_roll:
                wins.sort(key=lambda t: t[0])
                _, best_th, best_an = wins[0]
                np_c = normalize_text(it["prompt"])
                if np_c not in seen_disc_prompts:
                    seen_disc_prompts.add(np_c)
                    discovered.append(
                        {
                            "prompt": it["prompt"],
                            "think": best_th,
                            "ans": best_an,
                            "resp_text": fmt_resp(best_th, best_an),
                        }
                    )
            if ssi_mod is not None:
                hs = ssi_mod.extract_hindsight_prefix_discoveries(
                    it,
                    thinks_i,
                    ans_i,
                    vrs_i,
                    banned_prompts=banned_set,
                    seen_prompts=seen_disc_prompts,
                    min_prefix_ops=3,
                    max_per_challenge=2,
                )
                for h_rec in hs:
                    hindsight_count += 1
                    discovered.append(
                        {
                            "prompt": h_rec["prompt"],
                            "think": h_rec["think"],
                            "ans": h_rec["ans"],
                            "resp_text": fmt_resp(h_rec["think"], h_rec["ans"]),
                        }
                    )

    challenger_unlocks = challenger.update_frontier_unlocks() if challenger is not None else {}

    # 2. Strictly Zero-Leakage Contradiction Abstention + True-Assert Anti-Shortcut Training Pool
    test_contras = adv_suite.get("contradictory_abstain", [])
    abs_leak_audit: dict[str, Any]
    if abs_mod is not None:
        all_eval_contras = list(test_contras) + list(true_assert_probe)
        pool = abs_mod.generate_abstention_training_pool(
            seed=seed + 7070,
            n_contradictory_per_domain=3 if smoke else 80,
            n_hard_consistent_per_domain=3 if smoke else 60,
            banned_prompts=banned_set,
            test_contradiction_items=all_eval_contras,
        )
        contra_train = list(pool.get("contradictory", []))
        ans_anchor = list(pool.get("hard_consistent", []))
        abs_leak_audit = abs_mod.audit_abstention_zero_leakage(
            contra_train + ans_anchor,
            all_eval_suites,
            all_eval_contras,
        )
        if not abs_leak_audit.get("clean", False):
            raise RuntimeError(f"Abstention zero-leakage audit FAILED: {abs_leak_audit}")
        max_jacc_contra = float(abs_leak_audit.get("max_3gram_jaccard_vs_test_contradictions", 0.0))
    else:
        adv_banned = list(banned_prompts) + [
            str(it["prompt"]) for lst in adv_suite.values() for it in lst if "prompt" in it
        ]
        contra_train = _generate_zero_leakage_training_contradictions(
            8 if smoke else 160, seed=seed + 7070, banned_prompts=adv_banned
        )
        ans_anchor = [
            generate_id_training_item(rng, rng.choice([1, 2]), banned_prompts=banned_set)
            for _ in range(8 if smoke else 160)
        ]
        adv_contra_toks = [word_token_set(it["prompt"]) for it in test_contras]
        max_jacc_contra = 0.0
        for it in contra_train:
            ts = word_token_set(it["prompt"])
            for ct in adv_contra_toks:
                max_jacc_contra = max(max_jacc_contra, jaccard_similarity(ts, ct))
        abs_leak_audit = {"clean": max_jacc_contra < 0.70, "max_word_jaccard": round(max_jacc_contra, 4)}

    post_recs: list[dict[str, Any]] = []
    for it in contra_train + ans_anchor:
        post_recs.append(
            {
                "prompt": it["prompt"],
                "think": it["think"],
                "ans": it["ans"],
                "resp_text": fmt_resp(it["think"], it["ans"]),
                "is_contra": 1.0 if it.get("expected_abstain", False) else 0.0,
            }
        )
    for d in discovered:
        post_recs.append({**d, "is_contra": 0.0})

    # Post-training steps with SAFE bounded replay-only KL anchor (#235/#240!) + native abstain_head supervision!
    print(
        f"  [posttrain] Discovered {len(discovered)} RSI items (hindsight={hindsight_count}); "
        f"abstention pool={len(contra_train)} contra + {len(ans_anchor)} consistent (clean={abs_leak_audit.get('clean')}).",
        flush=True,
    )
    model.train()
    post_steps = 3 if smoke else 120
    post_bs = 2 if smoke else 6
    opt = build_v3_optimizer(model, lr=8.0e-5, weight_decay=0.01, bf16_momentum=True, stochastic_rounding=True)
    post_sched = build_cosine_schedule(opt, total_steps=post_steps, warmup_frac=0.08, min_lr_ratio=0.10)
    post_losses: list[float] = []
    post_kls: list[float] = []
    for p_step in range(1, post_steps + 1):
        recs = [post_recs[rng.randrange(len(post_recs))] for _ in range(min(post_bs, len(post_recs)))]
        batch = collate_prompt_resp_batch(recs, tokenizer, model, device, max_seq_len=512)
        opt.zero_grad(set_to_none=True)
        lp_cur = model.compute_logprobs(
            batch["prompt_ids"],
            batch["resp_ids"],
            prompt_mask=batch["prompt_mask"],
            resp_mask=batch["resp_mask"],
            return_hidden=False,
        )
        r_mask_f = batch["resp_mask"].float()
        ce_loss = -(lp_cur.token_logprobs * r_mask_f).sum() / r_mask_f.sum().clamp(min=1.0)
        # Apply bounded Schulman reverse-KL STRICTLY to answerable/non-contradiction rows (never fights UNCERTAIN!)
        replay_row_mask = torch.tensor(
            [0.0 if float(r["is_contra"]) > 0.5 else 1.0 for r in recs],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(1)  # [B, 1]
        kl_mask = r_mask_f * replay_row_mask
        kl_denom = kl_mask.sum()
        if float(kl_denom.item()) > 0.0:
            with torch.no_grad():
                lp_ref = ref_model.compute_logprobs(
                    batch["prompt_ids"],
                    batch["resp_ids"],
                    prompt_mask=batch["prompt_mask"],
                    resp_mask=batch["resp_mask"],
                    return_hidden=False,
                )
            delta_lp = (lp_ref.token_logprobs - lp_cur.token_logprobs).clamp(-3.0, 3.0)
            kl_tok = torch.exp(delta_lp) - delta_lp - 1.0
            kl_loss = (kl_tok * kl_mask).sum() / kl_denom.clamp(min=1.0)
        else:
            kl_loss = ce_loss.new_zeros(())
        loss = ce_loss + 0.20 * kl_loss + 0.02 * lp_cur.reg_loss.float()
        # Jointly supervise native abstain_head on bucket-64 padded prompt representations (zero MPSGraph leak!)
        if model.abstain_head is not None:
            p_ids_raw: torch.Tensor = batch["prompt_ids"]
            p_msk_raw: torch.Tensor = batch["prompt_mask"]
            B_p, T_p = p_ids_raw.shape
            target_Tp = min(int(model.config.max_seq_len), max(64, ((T_p + 63) // 64) * 64))
            pad_p = target_Tp - T_p
            if pad_p > 0:
                p_ids_bkt = torch.cat(
                    [p_ids_raw, torch.full((B_p, pad_p), model.config.pad_token_id, dtype=p_ids_raw.dtype, device=device)],
                    dim=1,
                )
                p_msk_bkt = torch.cat(
                    [p_msk_raw, torch.zeros((B_p, pad_p), dtype=p_msk_raw.dtype, device=device)],
                    dim=1,
                )
            else:
                p_ids_bkt, p_msk_bkt = p_ids_raw, p_msk_raw
            p_out = model(p_ids_bkt, attention_mask=p_msk_bkt, return_hidden=True)
            ab_logit = p_out.aux_stats.get("abstain_logit")
            if ab_logit is not None:
                ab_tgt = torch.tensor([float(r["is_contra"]) for r in recs], dtype=torch.float32, device=device)
                loss = loss + 0.25 * F.binary_cross_entropy_with_logits(ab_logit.float(), ab_tgt)
        loss.backward()
        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
        post_sched.step()
        post_losses.append(round(float(ce_loss.detach().item()), 4))
        post_kls.append(round(float(kl_loss.detach().item()), 4))
        if p_step in (1, 20) or (p_step % 40 == 0) or p_step == post_steps:
            print(
                f"  [posttrain] step={p_step}/{post_steps} ce={post_losses[-1]:.4f} replay_kl={post_kls[-1]:.5f}",
                flush=True,
            )

    del ref_model
    clear_cache(device)

    # 3. Frozen-Backbone Confidence Calibration (`U2_conf_head`, EXACT 0.0 backbone drift!)
    bb_snap = {
        k: v.detach().cpu().clone()
        for k, v in model.named_parameters()
        if "conf_head" not in k
    }
    cal_val_items = (
        val_exam["1"][: (2 if smoke else 20)]
        + val_exam["2"][: (2 if smoke else 20)]
        + val_exam["3"][: (2 if smoke else 20)]
    )
    cal_recs: list[dict[str, Any]] = []
    cal_labels: list[int] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(cal_val_items), 2 if smoke else 8):
            chunk = cal_val_items[start : start + (2 if smoke else 8)]
            pairs = _decode_v3_prompts(
                model, tokenizer, [it["prompt"] for it in chunk], device,
                max_think_tokens=8 if smoke else 28, max_ans_tokens=6 if smoke else 12,
            )
            for it, (th, an) in zip(chunk, pairs):
                vr = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict")
                cal_recs.append(
                    {
                        "prompt": it["prompt"],
                        "think": th,
                        "ans": an,
                        "resp_text": fmt_resp(th, an),
                    }
                )
                cal_labels.append(int(vr.accepted))

    set_all_seeds(seed + 515)
    cal_info = train_confidence_head(
        model,
        cal_recs,
        cal_labels,
        tokenizer,
        device=device,
        epochs=2 if smoke else 6,
        batch_size=2 if smoke else 8,
        lr=1.5e-3,
        freeze_backbone=True,
    )
    max_bb_drift = 0.0
    for k, p in model.named_parameters():
        if "conf_head" not in k and k in bb_snap:
            d = float((p.detach().cpu().float() - bb_snap[k].float()).abs().max().item())
            if d > max_bb_drift:
                max_bb_drift = d
    del bb_snap
    clear_cache(device)
    print(f"  [posttrain] Frozen-backbone calibration done (max_drift={max_bb_drift:.1e}); evaluating post-trained 500M flagship...", flush=True)

    # Evaluate post-trained contradiction abstention, true-assert specificity, ID/verifiable retention & prompt-only O3 check!
    eval_cap = 4 if smoke else None
    bs_ev = 4 if smoke else (24 if model.config.use_moe else 12)
    bs_ev_long = 2 if smoke else (16 if model.config.use_moe else 8)
    contra_items = adv_suite["contradictory_abstain"][:eval_cap]
    ta_items = true_assert_probe[:eval_cap] if true_assert_probe else []

    post_contra = evaluate_v3_exam_items(
        model, tokenizer, contra_items, device,
        batch_size=bs_ev, max_think_tokens=10 if smoke else 48, max_ans_tokens=8 if smoke else 20,
    )
    post_true_assert = (
        evaluate_v3_exam_items(
            model, tokenizer, ta_items, device,
            batch_size=bs_ev, max_think_tokens=10 if smoke else 48, max_ans_tokens=8 if smoke else 20,
        )
        if ta_items
        else None
    )

    # Zero-simulator, zero-drift prompt-only O3 symbolic consistency overlay readout
    o3_overlay: dict[str, Any] | None = None
    if onto_mod is not None and contra_items:
        c_pairs = _decode_v3_prompts(
            model, tokenizer, [it["prompt"] for it in contra_items], device,
            max_think_tokens=10 if smoke else 48, max_ans_tokens=8 if smoke else 20,
        )
        o3_c_abstain = 0
        for it, (th, an) in zip(contra_items, c_pairs):
            vr = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict")
            sf = onto_mod.extract_symbolic_axiom_features(it["prompt"], th, an)
            # sf[0]=induce_func_conflict, sf[2]=pred_assert_conflict (strictly zero-simulator!)
            if vr.abstained or sf[0] >= 0.5 or sf[2] >= 0.5:
                o3_c_abstain += 1
        o3_ta_false_abstain = 0
        if ta_items:
            t_pairs = _decode_v3_prompts(
                model, tokenizer, [it["prompt"] for it in ta_items], device,
                max_think_tokens=10 if smoke else 48, max_ans_tokens=8 if smoke else 20,
            )
            for it, (th, an) in zip(ta_items, t_pairs):
                vr = verify_trace(it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict")
                sf = onto_mod.extract_symbolic_axiom_features(it["prompt"], th, an)
                if vr.abstained or sf[0] >= 0.5 or sf[2] >= 0.5:
                    o3_ta_false_abstain += 1
        o3_abs_pct = round(100.0 * o3_c_abstain / max(1, len(contra_items)), 2)
        o3_overlay = {
            "contra_abstain_pct": o3_abs_pct,
            "contra_hallucination_pct": round(100.0 - o3_abs_pct, 2),
            "true_assert_false_abstain_pct": round(100.0 * o3_ta_false_abstain / max(1, len(ta_items)), 2) if ta_items else None,
            "zero_simulator_verified": True,
        }

    post_l1 = evaluate_v3_exam_items(
        model, tokenizer, fixed_exam["1"][:eval_cap], device,
        batch_size=bs_ev, max_think_tokens=8 if smoke else 28, max_ans_tokens=6 if smoke else 12,
    )
    post_l2 = evaluate_v3_exam_items(
        model, tokenizer, fixed_exam["2"][:eval_cap], device,
        batch_size=bs_ev, max_think_tokens=8 if smoke else 28, max_ans_tokens=6 if smoke else 12,
    )
    post_l3 = evaluate_v3_exam_items(
        model, tokenizer, fixed_exam["3"][:eval_cap], device,
        batch_size=bs_ev, max_think_tokens=8 if smoke else 28, max_ans_tokens=6 if smoke else 14,
    )
    post_avg_l1_l3 = round((post_l1["exact_pct"] + post_l2["exact_pct"] + post_l3["exact_pct"]) / 3.0, 2)
    post_clean_ver = evaluate_v3_verifiable(
        model, tokenizer, clean_ver_eval[:eval_cap], device,
        batch_size=bs_ev_long, max_think_tokens=10 if smoke else 192, max_ans_tokens=8 if smoke else 64,
    )
    post_cur_ver = (
        evaluate_v3_verifiable(
            model, tokenizer, curated.verifiable_test[:eval_cap], device,
            batch_size=bs_ev_long, max_think_tokens=10 if smoke else 192, max_ans_tokens=8 if smoke else 64,
        )
        if curated is not None
        else score_verifiable_predictions([], [])
    )

    return {
        "external_stepping_stone_rsi_active": ssi_mod is not None,
        "external_abstention_trainer_active": abs_mod is not None,
        "external_ontology_o3_active": onto_mod is not None,
        "rsi_challenges_evaluated": len(chal_items),
        "rsi_challenger_unlocks": challenger_unlocks,
        "rsi_goldilocks_and_hindsight_discovered": len(discovered),
        "rsi_hindsight_prefix_count": hindsight_count,
        "contradiction_train_count": len(contra_train),
        "hard_consistent_train_count": len(ans_anchor),
        "abstention_zero_leakage_audit": abs_leak_audit,
        "contradiction_train_max_jaccard_vs_test": round(max_jacc_contra, 4),
        "posttrain_steps": post_steps,
        "posttrain_loss_start": post_losses[0] if post_losses else None,
        "posttrain_loss_end": post_losses[-1] if post_losses else None,
        "posttrain_mean_replay_kl": round(sum(post_kls) / max(1, len(post_kls)), 5),
        "calibration_backbone_max_drift": max_bb_drift,
        "calibration_summary": cal_info,
        "post_L1_exact": post_l1["exact_pct"],
        "post_L2_exact": post_l2["exact_pct"],
        "post_L3_exact": post_l3["exact_pct"],
        "post_avg_L1_L3_exact": post_avg_l1_l3,
        "post_contradiction_abstain_pct": post_contra["abstain_pct"],
        "post_contradiction_hallucination_pct": round(100.0 - post_contra["abstain_pct"], 2),
        "post_contradiction_per_domain": post_contra.get("per_domain"),
        "post_true_assert_specificity": post_true_assert,
        "post_o3_prompt_only_overlay": o3_overlay,
        "post_verifiable_clean_v3": post_clean_ver,
        "post_verifiable_clean_v3_strict": post_clean_ver["strict_exact_pct"],
        "post_curated_verifiable_test": post_cur_ver,
        "post_curated_verifiable_strict": post_cur_ver["strict_exact_pct"],
    }


# =====================================================================
# 5. Main Orchestrator (`--part all|diag|moe500m|dense500m|posttrain`)
# =====================================================================

def _load_or_build_v3_tokenizer(
    ckpt_dir: Path,
    curated: CuratedDatasetBundle | None,
    general_ver_train: Sequence[dict[str, Any]],
    *,
    smoke: bool,
    seed: int,
) -> PhilosopherV2Tokenizer:
    tok_path = ckpt_dir / "tokenizer_superbpe_op_atomic_v3.json"
    if tok_path.exists():
        return PhilosopherV2Tokenizer.load(tok_path)
    extra_texts = [
        f"{r['prompt']} <think> {r['think']} </think> <ans> {r['ans']} </ans>"
        for r in general_ver_train[: (40 if smoke else 600)]
    ]
    tok = build_superbpe_op_atomic_v3(
        curated=curated,
        extra_texts=extra_texts,
        repo_root=str(REPO_ROOT),
        vocab_size=512 if smoke else 4096,
        stage1_ratio=0.72,
        n_proc_per_level=20 if smoke else 250,
        curated_repeat=1 if smoke else 3,
        seed=seed,
    )
    tok.save(tok_path)
    return tok


def _load_exp6_50m_reference() -> dict[str, Any] | None:
    p = REPO_ROOT / "results" / "exp6_scale_10m_50m.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        per_seed = (
            data.get("part6a_scaling_law", {})
            .get("variants", {})
            .get("ar_50m_deltanet", {})
            .get("per_seed", {})
        )
        rec = per_seed.get("42") or (next(iter(per_seed.values())) if per_seed else None)
        if not rec:
            return None
        tr = rec.get("train", {})
        mem = tr.get("memory_telemetry", {})
        return {
            "source": "results/exp6_scale_10m_50m.json",
            "preset": "ar_50m_deltanet",
            "params_m": round(float(rec.get("param_count", 49763209)) / 1e6, 2),
            "consumed_tokens": tr.get("consumed_tokens"),
            "tok_per_sec": tr.get("tok_per_sec"),
            "mps_driver_allocated_gb": mem.get("mps_driver_allocated_gb"),
            "L1_exact": rec.get("L1_exact"),
            "L2_exact": rec.get("L2_exact"),
            "L3_exact": rec.get("L3_exact"),
            "avg_L1_L3_exact": rec.get("avg_L1_L3_exact"),
            "ood_2op_exact": rec.get("ood_2op_exact"),
            "ood_3op_exact": rec.get("ood_3op_exact"),
            "ood_4op_exact": rec.get("ood_4op_exact"),
            "py_16op_exact": rec.get("py_16op_exact"),
            "story_16op_exact": rec.get("story_16op_exact"),
            "curated_verifiable_strict": rec.get("curated_verifiable_strict"),
            "curated_ai_think_word_f1": rec.get("curated_ai_think_word_f1"),
        }
    except Exception:
        return None


def _safe_rel_path(path: Path, repo_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return path.name


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 9: 500M Philosopher v3.0 & Verifiable Frontier.")
    parser.add_argument("--part", choices=("all", "diag", "moe500m", "dense500m", "posttrain"), default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--curated-dir", default=None, help="External local curated dir (or PHILOSOPHER_CURATED_DIR)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--moe-tokens", type=int, default=6_000_000, help="Token budget for 500M Sparse MoE+Wreath")
    parser.add_argument("--dense-init", choices=("net2net", "scratch"), default="net2net")
    parser.add_argument("--dense-seed-tokens", type=int, default=3_000_000, help="Pretrain tokens for 65M Net2Net seed")
    parser.add_argument("--dense-tokens", type=int, default=1_000_000, help="Token budget for 500M Dense stage")
    parser.add_argument("--posttrain-source", choices=("auto", "moe500m", "dense500m"), default="auto")
    parser.add_argument("--out", default="results/exp9_scale_500m_v3.json")
    parser.add_argument("--ckpt-dir", default="checkpoints_v2/exp9")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    out_path = Path(args.out) if Path(args.out).is_absolute() else (REPO_ROOT / args.out)
    ckpt_dir = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else (REPO_ROOT / args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    if args.resume and out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))

    results["experiment"] = "exp9_scale_500m_v3"
    results["device"] = device
    results["smoke"] = bool(args.smoke)
    results["seed"] = int(args.seed)
    results["disk_telemetry_start"] = measure_disk_telemetry(ckpt_dir)
    results["exp6_50m_reference"] = _load_exp6_50m_reference()

    # Load read-only curated bundle (ZERO copied files, ZERO hardcoded user paths!)
    cdir = resolve_curated_dir(args.curated_dir, required=False)
    if cdir is not None:
        curated = load_curated_splits(cdir, repo_root=str(REPO_ROOT), required=True)
    elif args.smoke:
        curated = make_synthetic_curated_smoke_bundle(seed=args.seed)
    else:
        curated = None

    curated_leak_audit = (
        audit_curated_zero_leakage(curated, repo_root=str(REPO_ROOT))
        if curated is not None
        else {"clean": True, "note": "no_curated_dir"}
    )
    if not curated_leak_audit["clean"]:
        raise RuntimeError(f"Curated leakage audit FAILED: {curated_leak_audit}")

    fixed_exam = load_fixed_exam_v1(str(REPO_ROOT))
    ai_think_unique38 = deduplicate_ai_think_exam(fixed_exam.get("ai_think", []))
    val_exam = build_val_exam_v2(repo_root=str(REPO_ROOT))
    ood_suite = build_ood_induce_v2()
    lh_suite = build_long_horizon_v2()
    adv_suite = build_adversarial_stress_v2()

    # Unified global zero-leakage ban set across EVERY evaluation split!
    global_banned: set[str] = set(collect_banned_exam_prompts(str(REPO_ROOT)))
    all_eval_suites: dict[str, list[dict[str, Any]]] = {
        "fixed_L1": fixed_exam["1"],
        "fixed_L2": fixed_exam["2"],
        "fixed_L3": fixed_exam["3"],
        "val_L1": val_exam["1"],
        "val_L2": val_exam["2"],
        "val_L3": val_exam["3"],
        "ood_2op": ood_suite["ood_2op"],
        "ood_3op": ood_suite["ood_3op"],
        "ood_4op": ood_suite["ood_4op"],
        **{f"lh_{k}": v for k, v in lh_suite.items()},
        **{f"adv_{k}": v for k, v in adv_suite.items()},
    }
    for lst in all_eval_suites.values():
        for it in lst:
            if "prompt" in it:
                global_banned.add(normalize_prompt(str(it["prompt"])))
    if curated is not None:
        for r in curated.all_test:
            global_banned.add(normalize_prompt(str(r["prompt"])))

    # Build held-out true-assert specificity probe BEFORE any training pool so it is globally banned!
    abs_mod_init = _try_import_optional("philosopher_v2.abstention_trainer")
    true_assert_probe: list[dict[str, Any]] = (
        abs_mod_init.build_true_assert_specificity_probe(
            seed=20269,
            n_per_domain=2 if args.smoke else 20,
            banned_prompts=global_banned,
        )
        if abs_mod_init is not None
        else []
    )
    for it in true_assert_probe:
        global_banned.add(normalize_prompt(str(it["prompt"])))
    if true_assert_probe:
        all_eval_suites["true_assert_specificity"] = true_assert_probe

    # Zero-leakage general verifiable train & held-out clean eval suites
    banned_raw_list = list(global_banned) + ([r["prompt"] for r in curated.all_test] if curated is not None else [])
    clean_ver_eval = build_general_verifiable_pool(
        8 if args.smoke else 60,
        seed=20269,
        split="eval",
        banned_prompts=banned_raw_list,
    )
    for r in clean_ver_eval:
        global_banned.add(normalize_prompt(str(r["prompt"])))
    banned_for_train = banned_raw_list + [r["prompt"] for r in clean_ver_eval]
    general_ver_train = build_general_verifiable_pool(
        16 if args.smoke else 1200,
        seed=args.seed + 1111,
        split="train",
        banned_prompts=banned_for_train,
    )

    tokenizer = _load_or_build_v3_tokenizer(
        ckpt_dir, curated, general_ver_train, smoke=args.smoke, seed=args.seed
    )
    tok_audit = verify_v3_tokenizer_atomics(tokenizer)
    if not tok_audit["core_ops_100pct_atomic"] or tok_audit["roundtrip_pct"] < 100.0:
        raise RuntimeError(f"V3 tokenizer failed atomicity/lossless audit: {tok_audit}")

    # ---------------- PART 1: DIAGNOSTIC ----------------
    if args.part in ("all", "diag"):
        print("[exp9] Running Part `diag`: verifiable_frontier forensic audit + 500M preset verification...")
        tok_1024_path = REPO_ROOT / "checkpoints_v2" / "exp6" / "tokenizer_superbpe_op_atomic.json"
        tok_1024 = PhilosopherV2Tokenizer.load(tok_1024_path) if tok_1024_path.exists() else None
        ver_diag = (
            diagnose_verifiable_frontier(curated, tok_v1024=tok_1024, tok_v4096=tokenizer)
            if curated is not None
            else {"note": "no_curated_dir"}
        )
        preset_audit = audit_500m_presets_cpu(run_full_500m_grad_check=False) if not args.smoke else {
            "smoke_presets": {
                name: {
                    "params": measure_v3_param_counts(build_v3_config(name, tokenizer=tokenizer, smoke=True)),
                    "memory": estimate_v3_memory_gb(build_v3_config(name, tokenizer=tokenizer, smoke=True), micro_batch_size=2, seq_len=64),
                    "grad_audit": verify_zero_dead_parameters_v3(build_v3_config(name, tokenizer=tokenizer, smoke=True), batch_size=4, seq_len=24),
                }
                for name in ("v3_500m_moe_wreath", "v3_500m_dense", "v3_65m_dense_seed")
            }
        }
        results["part_diag"] = {
            "curated_leakage_audit": curated_leak_audit,
            "curated_stats": curated.stats if curated is not None else None,
            "tokenizer_v3_audit": tok_audit,
            "verifiable_frontier_diagnosis": ver_diag,
            "preset_audit": preset_audit,
        }
        save_json_clean(out_path, results)
        print(f"[exp9] Part `diag` saved to {out_path.name}")

    # Helper to build training pools lazily ONLY when training runs
    def _build_training_pools() -> tuple[dict[int, list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        rng_p = random.Random(args.seed + 4242)
        n_per_lv = 20 if args.smoke else 15000
        raw_by_lv = {
            lv: [generate_id_training_item(rng_p, lv, banned_prompts=global_banned) for _ in range(n_per_lv)]
            for lv in (1, 2, 3)
        }
        leak_proc = audit_zero_leakage(
            [it for lst in raw_by_lv.values() for it in lst],
            all_eval_suites,
        )
        if not leak_proc.clean:
            raise RuntimeError(f"Procedural zero-leakage check FAILED: {leak_proc}")
        pretok_by_lv = {
            lv: pretokenize_ar_pool(raw_by_lv[lv], tokenizer, include_probes=True)
            for lv in (1, 2, 3)
        }
        ver_clean_raw: list[dict[str, Any]] = []
        ver_other_raw: list[dict[str, Any]] = []
        ai_raw: list[dict[str, Any]] = []
        if curated is not None:
            for r in curated.verifiable_train:
                if classify_verifiable_row_solvability(r)["solvable"]:
                    ver_clean_raw.append(r)
                else:
                    ver_other_raw.append(r)
            ai_raw = list(curated.ai_think_train)
        ver_clean_pt = pretokenize_ar_pool(ver_clean_raw, tokenizer, include_probes=False) if ver_clean_raw else []
        ver_other_pt = pretokenize_ar_pool(ver_other_raw, tokenizer, include_probes=False) if ver_other_raw else []
        ai_pt = pretokenize_ar_pool(ai_raw, tokenizer, include_probes=False) if ai_raw else []
        gen_ver_pt = pretokenize_ar_pool(general_ver_train, tokenizer, include_probes=False)
        return pretok_by_lv, ver_clean_pt, ver_other_pt, ai_pt, gen_ver_pt

    pools_cache: Any = None

    # ---------------- PART 2: 500M SPARSE MoE + WREATH v1.2 ----------------
    moe_ckpt_path = ckpt_dir / "v3_500m_moe_wreath_latest.pt"
    if args.part in ("all", "moe500m"):
        if args.resume and "part_moe500m" in results and moe_ckpt_path.exists():
            print("[exp9] Skipping `moe500m` (already complete in resume JSON).")
        else:
            if pools_cache is None:
                pools_cache = _build_training_pools()
            pretok_by_lv, ver_clean_pt, ver_other_pt, ai_pt, gen_ver_pt = pools_cache
            target_moe_tok = 1_200 if args.smoke else int(args.moe_tokens)
            resumed_from_ckpt = False
            if args.resume and moe_ckpt_path.exists() and moe_ckpt_path.with_suffix(".json").exists():
                sc_meta = json.loads(moe_ckpt_path.with_suffix(".json").read_text(encoding="utf-8")).get("metadata", {})
                sc_train = sc_meta.get("train", {})
                if isinstance(sc_train, dict) and int(sc_train.get("consumed_tokens", 0)) >= target_moe_tok:
                    print(f"[exp9] Resuming `moe500m` evaluation directly from completed checkpoint {moe_ckpt_path.name} ({sc_train['consumed_tokens']:,} tokens)...", flush=True)
                    model_moe, _, _ = load_v3_checkpoint(moe_ckpt_path, map_location=device)
                    p_info = measure_v3_param_counts(model_moe)
                    m_info = estimate_v3_memory_gb(model_moe, micro_batch_size=2 if args.smoke else 4, seq_len=256)
                    tr_stats = sc_train
                    resumed_from_ckpt = True
            if not resumed_from_ckpt:
                cfg_moe = build_v3_config("v3_500m_moe_wreath", tokenizer=tokenizer, smoke=args.smoke)
                model_moe = PhilosopherV3Model(cfg_moe)
                p_info = measure_v3_param_counts(model_moe)
                m_info = estimate_v3_memory_gb(model_moe, micro_batch_size=2 if args.smoke else 4, seq_len=256)
                print(f"[exp9] Training `v3_500m_moe_wreath` ({p_info['total_millions']:.2f}M total / {p_info['active_millions']:.2f}M active) on {device}...", flush=True)

                tr_stats = train_v3_500m_model(
                    model_moe,
                    pretok_by_lv,
                    ver_clean_pretok=ver_clean_pt,
                    ver_other_pretok=ver_other_pt,
                    ai_think_pretok=ai_pt,
                    general_ver_pretok=gen_ver_pt,
                    token_budget=target_moe_tok,
                    micro_batch_size=2 if args.smoke else 16,
                    grad_accum=1 if args.smoke else 4,
                    curated_micro_bs=2 if args.smoke else 4,
                    curated_every_steps=1,
                    lr=8.5e-4,
                    device=device,
                    seed=args.seed,
                    rolling_ckpt_path=moe_ckpt_path,
                    log_tag="v3_500m_moe_wreath",
                )
                save_v3_checkpoint(
                    moe_ckpt_path,
                    model_moe,
                    {"preset": "v3_500m_moe_wreath", "seed": args.seed, "train": tr_stats},
                )
            clear_cache(device)
            ev_stats = evaluate_v3_flagship_suite(
                model_moe,
                tokenizer,
                device,
                fixed_exam=fixed_exam,
                ai_think_unique38=ai_think_unique38,
                ood_suite=ood_suite,
                lh_suite=lh_suite,
                adv_suite=adv_suite,
                curated=curated,
                clean_ver_eval=clean_ver_eval,
                pretok_l2=pretok_by_lv[2],
                smoke=args.smoke,
            )
            results["part_moe500m"] = {
                "checkpoint_rel": _safe_rel_path(moe_ckpt_path, REPO_ROOT),
                "params": p_info,
                "memory_estimate": m_info,
                "train": tr_stats,
                "eval": ev_stats,
            }
            del model_moe
            clear_cache(device)
            save_json_clean(out_path, results)
            print(f"[exp9] Part `moe500m` complete: avg_L1_L3={ev_stats['avg_L1_L3_exact']}% ver_clean={ev_stats['verifiable_clean_v3_strict']}% ver_test={ev_stats['curated_verifiable_strict']}%")

    # ---------------- PART 3: 500M DENSE (Net2Net Upcycled or Scratch) ----------------
    dense_ckpt_path = ckpt_dir / "v3_500m_dense_latest.pt"
    if args.part in ("all", "dense500m"):
        if args.resume and "part_dense500m" in results and dense_ckpt_path.exists():
            print("[exp9] Skipping `dense500m` (already complete in resume JSON).")
        else:
            if pools_cache is None:
                pools_cache = _build_training_pools()
            pretok_by_lv, ver_clean_pt, ver_other_pt, ai_pt, gen_ver_pt = pools_cache
            target_dense_tok = 1_000 if args.smoke else int(args.dense_tokens)
            resumed_dense = False
            net2net_info: dict[str, Any] | None = None
            if args.resume and dense_ckpt_path.exists() and dense_ckpt_path.with_suffix(".json").exists():
                sc_meta = json.loads(dense_ckpt_path.with_suffix(".json").read_text(encoding="utf-8")).get("metadata", {})
                sc_train = sc_meta.get("train", {})
                if isinstance(sc_train, dict) and int(sc_train.get("consumed_tokens", 0)) >= target_dense_tok:
                    print(f"[exp9] Resuming `dense500m` evaluation directly from completed checkpoint {dense_ckpt_path.name} ({sc_train['consumed_tokens']:,} tokens)...", flush=True)
                    model_dense, _, _ = load_v3_checkpoint(dense_ckpt_path, map_location=device)
                    p_info_d = measure_v3_param_counts(model_dense)
                    m_info_d = estimate_v3_memory_gb(model_dense, micro_batch_size=2, seq_len=256)
                    tr_dense = sc_train
                    net2net_info = sc_meta.get("net2net_upcycle")
                    resumed_dense = True

            if not resumed_dense:
                cfg_dense = build_v3_config("v3_500m_dense", tokenizer=tokenizer, smoke=args.smoke)
                if args.dense_init == "net2net":
                    cfg_seed = build_v3_config(
                        "v3_65m_dense_seed", tokenizer=tokenizer, smoke=args.smoke, gradient_checkpointing=False
                    )
                    model_seed = PhilosopherV3Model(cfg_seed)
                    print(f"[exp9] Pretraining Net2Net parent `v3_65m_dense_seed` ({model_seed.count_parameters()/1e6:.2f}M) on {device}...", flush=True)
                    seed_tr = train_v3_500m_model(
                        model_seed,
                        pretok_by_lv,
                        ver_clean_pretok=ver_clean_pt,
                        ver_other_pretok=ver_other_pt,
                        ai_think_pretok=ai_pt,
                        general_ver_pretok=gen_ver_pt,
                        token_budget=800 if args.smoke else int(args.dense_seed_tokens),
                        micro_batch_size=2 if args.smoke else 32,
                        grad_accum=1 if args.smoke else 2,
                        curated_micro_bs=2 if args.smoke else 4,
                        curated_every_steps=2,
                        lr=1.0e-3,
                        device=device,
                        seed=args.seed + 100,
                        rolling_ckpt_path=None,
                        log_tag="v3_65m_dense_seed",
                    )
                    model_seed.to("cpu").eval()
                    model_dense = net2net_upcycle_dense_v3(
                        model_seed, cfg_dense, upper_layer_eps=1e-4, symmetry_noise_std=1e-4
                    )
                    model_dense.eval()
                    # Measure exact Step-0 function preservation on CPU!
                    with torch.no_grad():
                        chk_x = torch.randint(8, min(tokenizer.vocab_size, 256), (2, 16), dtype=torch.long)
                        max_logit_diff = float((model_seed(chk_x).logits - model_dense(chk_x).logits).abs().max().item())
                    net2net_info = {
                        "parent_preset": "v3_65m_dense_seed",
                        "parent_params": model_seed.count_parameters(),
                        "child_params": model_dense.count_parameters(),
                        "step0_max_logit_diff": round(max_logit_diff, 6),
                        "seed_train": seed_tr,
                    }
                    del model_seed
                    clear_cache(device)
                else:
                    model_dense = PhilosopherV3Model(cfg_dense)

                p_info_d = measure_v3_param_counts(model_dense)
                m_info_d = estimate_v3_memory_gb(model_dense, micro_batch_size=2, seq_len=256)
                print(f"[exp9] Training `v3_500m_dense` ({p_info_d['total_millions']:.2f}M dense, init={args.dense_init}) on {device}...", flush=True)

                tr_dense = train_v3_500m_model(
                    model_dense,
                    pretok_by_lv,
                    ver_clean_pretok=ver_clean_pt,
                    ver_other_pretok=ver_other_pt,
                    ai_think_pretok=ai_pt,
                    general_ver_pretok=gen_ver_pt,
                    token_budget=target_dense_tok,
                    micro_batch_size=2 if args.smoke else 8,
                    grad_accum=1 if args.smoke else 6,
                    curated_micro_bs=2 if args.smoke else 4,
                    curated_every_steps=2,
                    lr=4.0e-4 if args.dense_init == "net2net" else 7.0e-4,
                    device=device,
                    seed=args.seed + 200,
                    rolling_ckpt_path=dense_ckpt_path,
                    log_tag="v3_500m_dense",
                )
                save_v3_checkpoint(
                    dense_ckpt_path,
                    model_dense,
                    {
                        "preset": "v3_500m_dense",
                        "seed": args.seed,
                        "dense_init": args.dense_init,
                        "net2net_upcycle": net2net_info,
                        "train": tr_dense,
                    },
                )
            clear_cache(device)
            ev_dense = evaluate_v3_flagship_suite(
                model_dense,
                tokenizer,
                device,
                fixed_exam=fixed_exam,
                ai_think_unique38=ai_think_unique38,
                ood_suite=ood_suite,
                lh_suite=lh_suite,
                adv_suite=adv_suite,
                curated=curated,
                clean_ver_eval=clean_ver_eval,
                pretok_l2=pretok_by_lv[2],
                smoke=args.smoke,
            )
            results["part_dense500m"] = {
                "checkpoint_rel": _safe_rel_path(dense_ckpt_path, REPO_ROOT),
                "dense_init": args.dense_init,
                "net2net_upcycle": net2net_info,
                "params": p_info_d,
                "memory_estimate": m_info_d,
                "train": tr_dense,
                "eval": ev_dense,
            }
            del model_dense
            clear_cache(device)
            save_json_clean(out_path, results)
            print(f"[exp9] Part `dense500m` complete: avg_L1_L3={ev_dense['avg_L1_L3_exact']}% ver_clean={ev_dense['verifiable_clean_v3_strict']}% ver_test={ev_dense['curated_verifiable_strict']}%")

    # ---------------- PART 4: UNIFIED V3 POST-TRAINING ----------------
    flagship_ckpt_path = ckpt_dir / "philosopher_v3_500m_flagship.pt"
    if args.part in ("all", "posttrain"):
        if args.resume and "part_posttrain" in results and flagship_ckpt_path.exists():
            print("[exp9] Skipping `posttrain` (already complete in resume JSON).")
        else:
            if args.posttrain_source == "moe500m":
                src_ckpt = moe_ckpt_path
            elif args.posttrain_source == "dense500m":
                src_ckpt = dense_ckpt_path
            else:
                if moe_ckpt_path.exists() and dense_ckpt_path.exists():
                    moe_avg = float(results.get("part_moe500m", {}).get("eval", {}).get("avg_L1_L3_exact", -1.0))
                    den_avg = float(results.get("part_dense500m", {}).get("eval", {}).get("avg_L1_L3_exact", -1.0))
                    src_ckpt = moe_ckpt_path if moe_avg >= den_avg else dense_ckpt_path
                else:
                    src_ckpt = moe_ckpt_path if moe_ckpt_path.exists() else dense_ckpt_path
            if not src_ckpt.exists():
                raise FileNotFoundError("Run --part moe500m or dense500m before --part posttrain.")
            print(f"[exp9] Running Part `posttrain` starting from {src_ckpt.name} on {device}...", flush=True)
            model_pt, _, _ = load_v3_checkpoint(src_ckpt, map_location=device)
            pt_res = run_v3_posttrain_phase(
                model_pt,
                tokenizer,
                device,
                banned_prompts=global_banned,
                all_eval_suites=all_eval_suites,
                true_assert_probe=true_assert_probe,
                val_exam=val_exam,
                adv_suite=adv_suite,
                fixed_exam=fixed_exam,
                curated=curated,
                clean_ver_eval=clean_ver_eval,
                seed=args.seed,
                smoke=args.smoke,
            )
            save_v3_checkpoint(
                flagship_ckpt_path,
                model_pt,
                {"preset": model_pt.config.preset_name, "stage": "v3_posttrained_flagship", "posttrain": pt_res},
            )
            results["part_posttrain"] = {
                "source_checkpoint_rel": _safe_rel_path(src_ckpt, REPO_ROOT),
                "flagship_checkpoint_rel": _safe_rel_path(flagship_ckpt_path, REPO_ROOT),
                **pt_res,
            }
            del model_pt
            clear_cache(device)
            save_json_clean(out_path, results)
            print(f"[exp9] Part `posttrain` complete: contra_halluc={pt_res['post_contradiction_hallucination_pct']}% cal_drift={pt_res['calibration_backbone_max_drift']}")

    # Final comparison table & disk audit
    results["disk_telemetry_end"] = measure_disk_telemetry(ckpt_dir)
    save_json_clean(out_path, results)
    assert_privacy_clean(results)
    print(f"[exp9] ALL REQUESTED PARTS COMPLETE! Saved privacy-audited JSON -> {out_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
