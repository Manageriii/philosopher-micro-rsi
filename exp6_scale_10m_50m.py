#!/usr/bin/env python3
"""Experiment 6: 10M-50M Scaling Law, Curated Ablation & Saturated-Bootstrap 12M RSI + Reliability.

Extends Philosopher v2.0 into the 10M-50M parameter regime on a single 24 GB Apple M4 Pro,
complementing the 0.5M/1.5M/3.0M Phase 1 & Phase 2 baselines:

  - **Part 6A (`--part scale`) — 10M-50M Scaling Law (Procedural + Curated Reasoning):**
      Compares `ar_1_5m_deltanet` (1.49M ref) -> `ar_12m_deltanet` (12.01M),
      `ar_12m_looped` (11.98M, 2x4 recursive depth), `ar_12m_wreath_crt` (12.00M,
      Prime-Power CRT Clock + 2-Stage Unsigned Swap-Box), `ar_25m_deltanet` (24.99M,
      BF16-safe), and `ar_50m_deltanet` (49.76M, BF16-safe capacity/throughput point)
      at scaled token budgets (`1.5M` milestone vs `4.5M` final tokens so 12M-25M are
      NOT token-starved like 3.0M was at 1.0M tokens in Exp1). Trained with Muon +
      intermediate-state probes + leakage-filtered local curated traces, evaluated on
      `fixed_exam_v1` (L1/L2/L3 + deduplicated unique-38 `ai_think`), `ood_induce_v2`,
      `long_horizon_v2` (16/32/64-op), held-out `curated_verifiable_test` &
      `curated_ai_think_test`, same-checkpoint causal `<think>`/`tracker`/BF16/FP8_sim
      ablations, and MPS/CPU latency + peak RSS/VRAM telemetry.

  - **Part 6C (`--part curated`) — Curated Trace Scaling Ablation at 12M:**
      Paired 3-seed comparison of `ar_12m_deltanet` trained procedural-only vs
      procedural+curated at exact matched token budget (reusing Part 6A runs when present).

  - **Part 6B (`--part rsi`) — Saturated-Bootstrap 12M Genuine RSI & Reliability (5 seeds):**
      Tests the Exp4 hypothesis at 12M scale across 5 seeds `[42, 123, 2026, 777, 999]`:
      starts from a SATURATED L1+curated bootstrap (`B0_sat`, where `C0_fixed_data`
      plateaus on L1), then runs strictly step-matched & curated-exposure-matched
      `C0_fixed_data` vs process-verified Goldilocks `A2_goldilocks_sft`,
      `A3_grpo_rloo`, and `A4_simpo_dpo` with Schulman KL anchor. Evaluates L1/L2/L3,
      `ood_induce_v2`, `16-op`, held-out curated reasoning, AND Pillar-A calibrated
      confidence/abstention (`AUROC`, `ECE`, selective accuracy @ 80% coverage,
      contradiction abstention, and compact `K=1..8` TTC scaling).

STRICT SAFETY & PRIVACY RULES:
  - Curated corpora are loaded strictly read-only via `--curated-dir` or
    `PHILOSOPHER_CURATED_DIR` (NEVER hardcoded user paths, NEVER copied into git).
  - All checkpoints save safely (`weights_only=True` + `.json` sidecars) strictly inside
    gitignored `checkpoints_v2/exp6/` with relative paths only.
  - All JSON results pass `assert_privacy_clean` and strict zero-leakage audits.

Usage:
  python3 exp6_scale_10m_50m.py --smoke --device cpu
  PHILOSOPHER_CURATED_DIR=/path/to/curated python3 exp6_scale_10m_50m.py --part all --resume
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import math
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from philosopher_v2.blocks import CausalAttentionBlock, apply_rope
from philosopher_v2.checkpoint import (
    load_model_from_checkpoint,
    save_checkpoint,
    save_json_clean,
)
from philosopher_v2.config import PhilosopherV2Config
from philosopher_v2.quantization import cast_precision
from philosopher_v2.wreath_gears import (
    WreathV2Layer,
    _cast_scan_tensor,
    apply_alpha_gate,
)
from philosopher_v2.curated_data import (
    CuratedDatasetBundle,
    audit_curated_zero_leakage,
    deduplicate_ai_think_exam,
    load_curated_splits,
    make_synthetic_curated_smoke_bundle,
    resolve_curated_dir,
    tokenizer_agnostic_concept_overlap,
)
from philosopher_v2.eval_bridge import (
    STDLIB_TRAIN_MODULES,
    aggregate_seed_metrics,
    collate_pretokenized_ar,
    evaluate_exam_items,
    evaluate_fixed_exam_v1,
    load_python_stdlib_texts,
    pretokenize_ar_pool,
    profile_latency,
    resolve_device,
    run_same_checkpoint_ablations,
    sync_device,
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
    normalize_prompt,
)
from philosopher_v2.optimizers import (
    build_cosine_schedule,
    build_optimizer,
    clip_grad_norm_unique,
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
    RSISessionRunner,
    collate_prompt_resp_batch,
    compute_sft_loss,
    encode_text_compat,
    evaluate_exam_levels,
    evaluate_split_strict,
    extract_think_ans_from_gen,
    format_response_text,
    get_pad_id,
    make_preset_rsi_config,
    paired_rsi_vs_control_stats,
)
from philosopher_v2.scale_presets import (
    FLAGSHIP_SCALE_PRESETS,
    audit_all_flagship_presets,
    build_scale_config,
    estimate_memory_gb,
    measure_param_counts,
    recommended_lr_for_preset,
)
from philosopher_v2.tokenizers import PhilosopherV2Tokenizer

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_SCALE_VARIANTS: tuple[str, ...] = (
    "ar_1_5m_deltanet",
    "ar_12m_deltanet",
    "ar_12m_looped",
    "ar_12m_wreath_crt",
    "ar_25m_deltanet",
    "ar_50m_deltanet",
)
DEFAULT_SCALE_SEEDS: tuple[int, ...] = (42, 123, 2026)
DEFAULT_LARGE_SEEDS: tuple[int, ...] = (42, 123)
DEFAULT_CAPACITY_SEEDS: tuple[int, ...] = (42,)
DEFAULT_RSI_SEEDS: tuple[int, ...] = (42, 123, 2026, 777, 999)
DEFAULT_RSI_ARMS: tuple[str, ...] = (
    "C0_fixed_data",
    "A2_goldilocks_sft",
    "A3_grpo_rloo",
    "A4_simpo_dpo",
)


# =====================================================================
# 1. Determinism, Device, Memory Telemetry & Autocast Utilities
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
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def measure_memory_telemetry(device: str) -> dict[str, float]:
    """Captures process peak RSS (GB) and MPS/CUDA allocator telemetry (GB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes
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


def _should_use_bf16_autocast(cfg: PhilosopherV2Config, amp_mode: str, device: str) -> bool:
    if amp_mode == "on":
        return True
    if amp_mode == "off":
        return False
    # "auto": enable hardware mixed-BF16 autocast on MPS/CUDA for BF16-configured presets (25M/50M).
    # On CPU, cfg.precision=="bf16" still exercises BF16 scan/linear casting without slow CPU autocast emulation.
    return (cfg.precision == "bf16") and (not str(device).startswith("cpu"))


def _autocast_ctx(device: str, enabled: bool) -> contextlib.AbstractContextManager[Any]:
    if not enabled:
        return contextlib.nullcontext()
    dev_type = "cuda" if device.startswith("cuda") else ("mps" if device.startswith("mps") else "cpu")
    try:
        return torch.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=True)
    except Exception:
        return contextlib.nullcontext()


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


def _batch_geometry_for_preset(
    preset_name: str, base_batch_size: int, smoke: bool
) -> tuple[int, int, int, int]:
    """Returns `(micro_bs, grad_accum, curated_bs, ablation_bs)` safe for 24 GB M4 Pro."""
    if smoke:
        return 4, 1, 4, 4
    if "50m" in preset_name:
        micro = max(8, min(16, base_batch_size))
        accum = max(1, int(round(base_batch_size / float(micro))))
        return micro, accum, 4, 8
    if "25m" in preset_name:
        micro = max(8, min(24, base_batch_size))
        accum = 1
        return micro, accum, 6, 8
    if "12m" in preset_name:
        return base_batch_size, 1, 8, 16
    return base_batch_size, 1, 12, 32


# =====================================================================
# 2. Apple-MPSGraph-Safe Bucketed Collation, AR Decode & Evaluators
# =====================================================================

def _bucket_pad_pretok_ar_batch(
    b: dict[str, Any],
    *,
    bucket: int,
    pad_id: int,
    max_seq_len: int = 1024,
) -> dict[str, Any]:
    """Right-pads pretokenized AR batch tensors to multiples of `bucket` (prevents MPSGraph leaks).

    Because `attention_mask` is False and `loss_weights` is 0.0 on trailing pads, forward outputs,
    `reg_loss` (pad-masked), `state_probe_loss`, and gradients are mathematically identical.
    """
    if bucket <= 1:
        return b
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
    if b.get("mod_ids") is not None:
        m: torch.Tensor = b["mod_ids"]
        out["mod_ids"] = torch.cat([m, torch.zeros((B, pad_n), dtype=m.dtype, device=dev)], dim=1)
    if b.get("target_mod_ids") is not None:
        tm: torch.Tensor = b["target_mod_ids"]
        out["target_mod_ids"] = torch.cat(
            [tm, torch.zeros((B, pad_n), dtype=tm.dtype, device=dev)], dim=1
        )
    return out


def _collate_prompt_resp_bucketed(
    records: Sequence[dict[str, Any]],
    tokenizer: PhilosopherV2Tokenizer,
    model: PhilosopherV2Model,
    device: str | torch.device,
    *,
    max_seq_len: int = 1024,
    bucket: int = 128,
) -> dict[str, torch.Tensor | None]:
    """Collates `(prompt, resp)` and buckets packed `compute_logprobs` length to multiples of `bucket`."""
    batch = collate_prompt_resp_batch(
        records, tokenizer, model, device, max_seq_len=max_seq_len
    )
    if bucket <= 1:
        return batch
    p_mask = batch["prompt_mask"]
    r_ids = batch["resp_ids"]
    r_mask = batch["resp_mask"]
    assert p_mask is not None and r_ids is not None and r_mask is not None
    B, Lr = r_ids.shape
    max_p_real = int(p_mask.sum(dim=1).max().clamp(min=1).item())
    # compute_logprobs passes `in_ids = packed_ids[:, :-1]` of length `max_p_real + Lr - 1`
    cur_in_len = max_p_real + Lr - 1
    cap_in = int(model.config.max_seq_len)
    tot_bkt = min(cap_in, max(bucket, ((cur_in_len + bucket - 1) // bucket) * bucket))
    r_bkt = max(Lr, tot_bkt + 1 - max_p_real)
    pad_n = r_bkt - Lr
    if pad_n > 0:
        pad_id = get_pad_id(tokenizer, model)
        batch["resp_ids"] = torch.cat(
            [r_ids, torch.full((B, pad_n), pad_id, dtype=r_ids.dtype, device=device)], dim=1
        )
        batch["resp_mask"] = torch.cat(
            [r_mask, torch.zeros((B, pad_n), dtype=r_mask.dtype, device=device)], dim=1
        )
        if batch.get("resp_mod_ids") is not None:
            rm = batch["resp_mod_ids"]
            assert rm is not None
            batch["resp_mod_ids"] = torch.cat(
                [rm, torch.zeros((B, pad_n), dtype=rm.dtype, device=device)], dim=1
            )
    return batch


def _can_use_cached_deltanet_ar(
    model: PhilosopherV2Model,
    *,
    tracker_enabled: bool = True,
    snap_mode_override: str = "config",
    precision_override: str | None = None,
    think_corrupt: str = "none",
) -> bool:
    """True when exact O(T) DeltaNet+SWA recurrent/KV cached decode is mathematically identical to `model.forward`."""
    cfg = model.config
    if cfg.arch_type != "ar":
        return False
    if cfg.use_wreath or cfg.use_engram or cfg.is_dual_stream:
        return False
    if cfg.enc_mixing_mode == "pointwise_v1":
        return False
    if model.engram is not None or model.mod_emb is not None or model.mod_head is not None:
        return False
    if model.specialist_bank is not None:
        return False
    if not tracker_enabled or precision_override is not None or think_corrupt != "none":
        return False
    if snap_mode_override not in ("config", "snapped", "unsnapped"):
        return False
    for blk, btype in zip(model.enc_blocks, model.enc_block_types):
        if btype == "attn":
            if not isinstance(blk, CausalAttentionBlock):
                return False
            if blk.pos_encoding not in ("rope", "rope_sliding", "nope"):
                return False
        elif btype == "deltanet":
            if not isinstance(blk, WreathV2Layer) or blk.role != "deltanet":
                return False
        else:
            return False
    return True


@torch.no_grad()
def _greedy_decode_cached_deltanet_ar(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    prompts: Sequence[str],
    device: str | torch.device,
    *,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 14,
) -> list[tuple[str, str]]:
    """Bit-exact O(T) recurrent+SWA cached greedy decoder for pure DeltaNet+SWA AR models.

    Uses exact Chunkwise WY prefill over the shared prompt prefix (rounded down to a multiple of 16
    so MPSGraph prefill shapes stay minimal and zero-padded) followed by fixed-shape `(B, 1)`
    single-token steps matching `PhilosopherV2Model.forward` to machine precision (0/294 string diffs).
    """
    if not prompts:
        return []
    was_train = model.training
    model.eval()
    cfg = model.config
    pad_id = cfg.pad_token_id
    eff_prec = cfg.precision
    max_seq = int(cfg.max_seq_len)

    p_seqs: list[list[int]] = []
    for p in prompts:
        pb, _ = encode_text_compat(tokenizer, p, add_bos=True, add_eos=False)
        end = len(pb)
        while end > 1 and pb[end - 1] == pad_id:
            end -= 1
        pb = pb[:end]
        if len(pb) > max_seq - 1:
            pb = pb[-(max_seq - 1) :]
        p_seqs.append(pb)

    B = len(p_seqs)
    max_new = int(max_think_tokens + max_ans_tokens + 6)
    p_lens = [len(s) for s in p_seqs]
    min_p = min(p_lens)
    max_p = max(p_lens)
    # Round shared prefill length down to multiple of 16 -> pad_c == 0 & minimal MPSGraph shapes
    pre_len = ((max(0, min_p - 1)) // 16) * 16
    n_layers = cfg.n_layers
    states: list[Any] = [None] * n_layers

    # 1. Exact parallel prefill over shared prefix [0 : pre_len]
    if pre_len > 0:
        pre_ids = torch.tensor([s[:pre_len] for s in p_seqs], dtype=torch.long, device=device)
        x = model.base_emb(pre_ids)
        for li in range(n_layers):
            u_idx = li % cfg.n_unique_blocks
            blk = model.enc_blocks[u_idx]
            btype = model.enc_block_types[u_idx]
            d_vec = model.enc_depth_emb[li] if model.enc_depth_emb is not None else None
            x_prev = x
            if btype == "attn":
                assert isinstance(blk, CausalAttentionBlock)
                h = blk.norm1(x + d_vec if d_vec is not None else x)
                q, k, v = blk.qkv(h).chunk(3, dim=-1)
                q = q.view(B, pre_len, blk.n_heads, blk.d_head).transpose(1, 2)
                k = k.view(B, pre_len, blk.n_heads, blk.d_head).transpose(1, 2)
                v = v.view(B, pre_len, blk.n_heads, blk.d_head).transpose(1, 2)
                if blk.pos_encoding in ("rope", "rope_sliding"):
                    q = apply_rope(q, base=blk.rope_base)
                    k = apply_rope(k, base=blk.rope_base)
                if eff_prec and eff_prec != "fp32":
                    q = cast_precision(q, eff_prec, use_ste=False)
                    k = cast_precision(k, eff_prec, use_ste=False)
                    v = cast_precision(v, eff_prec, use_ste=False)
                w = blk.attn_window if blk.attn_window is not None else (24 if blk.pos_encoding == "rope_sliding" else None)
                idx = torch.arange(pre_len, device=device)
                diff = idx.unsqueeze(1) - idx.unsqueeze(0)
                allowed = diff >= 0
                if w is not None:
                    allowed = allowed & (diff < int(w))
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=allowed.view(1, 1, pre_len, pre_len), is_causal=False
                )
                y = y.to(x.dtype).transpose(1, 2).reshape(B, pre_len, blk.d_model)
                x = x + blk.out_proj(y, precision_override=eff_prec)
                x = x + blk.mlp(blk.norm2(x), precision_override=eff_prec)
                keep = w if w is not None else pre_len
                states[li] = (k[:, :, -keep:].contiguous(), v[:, :, -keep:].contiguous())
            else:
                assert isinstance(blk, WreathV2Layer)
                h = blk.norm1(x + d_vec if d_vec is not None else x)
                ks = blk.conv.kernel_size[0]
                ht = h.transpose(1, 2)
                h_c = F.silu(blk.conv(ht)[:, :, :pre_len].transpose(1, 2))
                cbuf = ht[:, :, -(ks - 1) :].contiguous() if pre_len >= ks - 1 else F.pad(ht, (ks - 1 - pre_len, 0))
                h_g = h_c if cfg.use_conv_in_gates else h
                q, k, v = blk.qkv(h_c).chunk(3, dim=-1)
                q = F.normalize(q.view(B, pre_len, blk.n_heads, blk.d_head), dim=-1)
                k = F.normalize(k.view(B, pre_len, blk.n_heads, blk.d_head), dim=-1)
                v = v.view(B, pre_len, blk.n_heads, blk.d_head)
                alpha = apply_alpha_gate(blk.alpha_proj(h_g), zone=cfg.alpha_deadzone, mode=cfg.alpha_deadzone_mode)
                if cfg.std_alpha_max is not None:
                    alpha = alpha.clamp(max=float(cfg.std_alpha_max))
                beta = torch.sigmoid(blk.beta_proj(h_g))
                C = 16
                nc = pre_len // C
                H_n, dh = blk.n_heads, blk.d_head
                K = _cast_scan_tensor(k.permute(0, 2, 1, 3), eff_prec, False).reshape(B, H_n, nc, C, dh)
                V = _cast_scan_tensor(v.permute(0, 2, 1, 3), eff_prec, False).reshape(B, H_n, nc, C, dh)
                Q = _cast_scan_tensor(q.permute(0, 2, 1, 3), eff_prec, False).reshape(B, H_n, nc, C, dh)
                A = _cast_scan_tensor(alpha.permute(0, 2, 1), eff_prec, False).reshape(B, H_n, nc, C)
                Be = _cast_scan_tensor(beta.permute(0, 2, 1), eff_prec, False).reshape(B, H_n, nc, C)
                A32 = A.float()
                idx_c = torch.arange(C, device=device)
                tril_m = idx_c.unsqueeze(1) >= idx_c.unsqueeze(0)
                stril_m = idx_c.unsqueeze(1) > idx_c.unsqueeze(0)
                pos_m = A32 > 1e-12
                zc = torch.cumsum((~pos_m).to(torch.int32), dim=-1)
                no_z = (zc.unsqueeze(-1) - zc.unsqueeze(-2)) == 0
                slog = torch.where(pos_m, torch.log(A32.clamp(min=1e-12)), torch.zeros_like(A32))
                cs = torch.cumsum(slog, dim=-1)
                cs_diff = (cs.unsqueeze(-1) - cs.unsqueeze(-2)).clamp(max=0.0)
                D_m = torch.where(tril_m & no_z, torch.exp(cs_diff), torch.zeros_like(cs_diff)).to(K.dtype)
                gam = torch.cumprod(A32, dim=-1).to(K.dtype)
                KK = torch.matmul(K, K.transpose(-1, -2))
                L = (Be.unsqueeze(-1) * D_m * KK) * stril_m.to(K.dtype)
                I_c = torch.eye(C, device=device, dtype=K.dtype)
                M = I_c - L
                P = torch.matmul(L, L)
                M = torch.matmul(I_c + P, M)
                P = torch.matmul(P, P)
                M = torch.matmul(I_c + P, M)
                P = torch.matmul(P, P)
                M = torch.matmul(I_c + P, M)
                U0 = torch.matmul(M, V * Be.unsqueeze(-1))
                W = torch.matmul(M, K * (Be * gam).unsqueeze(-1))
                QK_d = torch.matmul(Q, K.transpose(-1, -2)) * D_m
                Q_g = Q * gam.unsqueeze(-1)
                K_end = K * D_m[..., -1, :].unsqueeze(-1)
                g_end = gam[..., -1:].unsqueeze(-1)
                S = torch.zeros((B, H_n, dh, dh), device=device, dtype=K.dtype)
                outs = []
                for c_i in range(nc):
                    St = S.transpose(-1, -2)
                    Uc = U0[:, :, c_i] - torch.matmul(W[:, :, c_i], St)
                    outs.append(torch.matmul(Q_g[:, :, c_i], St) + torch.matmul(QK_d[:, :, c_i], Uc))
                    S = g_end[:, :, c_i] * S + torch.matmul(Uc.transpose(-1, -2), K_end[:, :, c_i])
                y = torch.cat(outs, dim=2).permute(0, 2, 1, 3).to(v.dtype).reshape(B, pre_len, blk.d_model)
                states[li] = (cbuf, S)
                x = x + blk.out_proj(y, precision_override=eff_prec)
                x = x + blk.mlp(blk.norm2(x), precision_override=eff_prec)
            if model.enc_mhc_scales is not None:
                m_s = torch.sigmoid(model.enc_mhc_scales[li])
                x = x_prev + m_s * (x - x_prev)

    # 2. Fixed-shape (B, 1) single-token recurrent/KV decode steps from t = pre_len
    def _step_one(tok_ids_b: torch.Tensor, t: int) -> torch.Tensor:
        x_t = model.base_emb(tok_ids_b).unsqueeze(1)
        for li in range(n_layers):
            u_idx = li % cfg.n_unique_blocks
            blk = model.enc_blocks[u_idx]
            btype = model.enc_block_types[u_idx]
            d_vec = model.enc_depth_emb[li] if model.enc_depth_emb is not None else None
            x_prev = x_t
            if btype == "attn":
                assert isinstance(blk, CausalAttentionBlock)
                h = blk.norm1(x_t + d_vec if d_vec is not None else x_t)
                q, k, v = blk.qkv(h).chunk(3, dim=-1)
                q = q.view(B, 1, blk.n_heads, blk.d_head).transpose(1, 2)
                k = k.view(B, 1, blk.n_heads, blk.d_head).transpose(1, 2)
                v = v.view(B, 1, blk.n_heads, blk.d_head).transpose(1, 2)
                if blk.pos_encoding in ("rope", "rope_sliding"):
                    q = apply_rope(q, base=blk.rope_base, offset=t)
                    k = apply_rope(k, base=blk.rope_base, offset=t)
                if eff_prec and eff_prec != "fp32":
                    q = cast_precision(q, eff_prec, use_ste=False)
                    k = cast_precision(k, eff_prec, use_ste=False)
                    v = cast_precision(v, eff_prec, use_ste=False)
                w = blk.attn_window if blk.attn_window is not None else (24 if blk.pos_encoding == "rope_sliding" else None)
                if states[li] is None:
                    k_buf, v_buf = k, v
                else:
                    k_buf = torch.cat([states[li][0], k], dim=2)
                    v_buf = torch.cat([states[li][1], v], dim=2)
                    if w is not None and k_buf.shape[2] > w:
                        k_buf = k_buf[:, :, -w:]
                        v_buf = v_buf[:, :, -w:]
                states[li] = (k_buf, v_buf)
                y = F.scaled_dot_product_attention(q, k_buf, v_buf, is_causal=False)
                y = y.to(x_t.dtype).transpose(1, 2).reshape(B, 1, blk.d_model)
                x_t = x_t + blk.out_proj(y, precision_override=eff_prec)
                x_t = x_t + blk.mlp(blk.norm2(x_t), precision_override=eff_prec)
            else:
                assert isinstance(blk, WreathV2Layer)
                h = blk.norm1(x_t + d_vec if d_vec is not None else x_t)
                ks = blk.conv.kernel_size[0]
                ht = h.transpose(1, 2)
                if states[li] is None:
                    cbuf = torch.zeros((B, blk.d_model, ks - 1), device=device, dtype=h.dtype)
                    s_dtype = _cast_scan_tensor(h, eff_prec, False).dtype
                    S = torch.zeros((B, blk.n_heads, blk.d_head, blk.d_head), device=device, dtype=s_dtype)
                else:
                    cbuf, S = states[li]
                cin = torch.cat([cbuf, ht], dim=2)
                w_c = blk.conv.weight.squeeze(1)
                hc_raw = (cin * w_c.unsqueeze(0)).sum(dim=2)
                if blk.conv.bias is not None:
                    hc_raw = hc_raw + blk.conv.bias.unsqueeze(0)
                h_c = F.silu(hc_raw).unsqueeze(1)
                cbuf_new = cin[:, :, 1:] if ks > 1 else cbuf
                h_g = h_c if cfg.use_conv_in_gates else h
                q, k, v = blk.qkv(h_c).chunk(3, dim=-1)
                q = F.normalize(q.view(B, blk.n_heads, blk.d_head), dim=-1)
                k = F.normalize(k.view(B, blk.n_heads, blk.d_head), dim=-1)
                v = v.view(B, blk.n_heads, blk.d_head)
                alpha = apply_alpha_gate(
                    blk.alpha_proj(h_g).squeeze(1), zone=cfg.alpha_deadzone, mode=cfg.alpha_deadzone_mode
                )
                if cfg.std_alpha_max is not None:
                    alpha = alpha.clamp(max=float(cfg.std_alpha_max))
                beta = torch.sigmoid(blk.beta_proj(h_g).squeeze(1))
                kc = _cast_scan_tensor(k, eff_prec, False)
                vc = _cast_scan_tensor(v, eff_prec, False)
                qc = _cast_scan_tensor(q, eff_prec, False)
                ac = _cast_scan_tensor(alpha, eff_prec, False).view(B, blk.n_heads, 1, 1)
                bc = _cast_scan_tensor(beta, eff_prec, False).view(B, blk.n_heads, 1)
                S = ac * S
                pred_v = torch.matmul(S, kc.unsqueeze(-1)).squeeze(-1)
                delta = (vc - pred_v) * bc
                S = S + delta.unsqueeze(-1) * kc.unsqueeze(-2)
                y = torch.matmul(S, qc.unsqueeze(-1)).squeeze(-1).to(v.dtype).reshape(B, 1, blk.d_model)
                states[li] = (cbuf_new, S)
                x_t = x_t + blk.out_proj(y, precision_override=eff_prec)
                x_t = x_t + blk.mlp(blk.norm2(x_t), precision_override=eff_prec)
            if model.enc_mhc_scales is not None:
                m_s = torch.sigmoid(model.enc_mhc_scales[li])
                x_t = x_prev + m_s * (x_t - x_prev)
        h_f = model.out_norm(model.enc_norm_f(x_t))
        return model.base_head(h_f)[:, 0, :]

    out_toks: list[list[int]] = [[pad_id] * max_new for _ in range(B)]
    gen_idx = [0] * B
    done = [False] * B
    seen_ans = [False] * B
    cur_tok = [p_seqs[b][pre_len] for b in range(B)]
    max_total_steps = (max_p - pre_len) + max_new
    for offset in range(max_total_steps):
        if all(done):
            break
        t = pre_len + offset
        logits = _step_one(torch.tensor(cur_tok, dtype=torch.long, device=device), t)
        nxt = logits.argmax(dim=-1).tolist()
        for b in range(B):
            if done[b]:
                cur_tok[b] = pad_id
            elif t + 1 < p_lens[b]:
                cur_tok[b] = p_seqs[b][t + 1]
            else:
                tv = int(nxt[b])
                gi = gen_idx[b]
                if gi < max_new:
                    out_toks[b][gi] = tv
                    gen_idx[b] = gi + 1
                if tv == cfg.ans_start_id:
                    seen_ans[b] = True
                if (
                    tv == cfg.eos_token_id
                    or (seen_ans[b] and tv == cfg.ans_end_id)
                    or gen_idx[b] >= max_new
                    or (t + 1) >= max_seq
                ):
                    done[b] = True
                    cur_tok[b] = pad_id
                else:
                    cur_tok[b] = tv

    pairs = [tokenizer.decode_think_and_ans(row, None, zone_split=None) for row in out_toks]
    if was_train:
        model.train()
    return pairs


@torch.no_grad()
def _greedy_decode_bucketed_ar(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    prompts: Sequence[str],
    device: str | torch.device,
    *,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 14,
    bucket: int = 64,
    tracker_enabled: bool = True,
    snap_mode_override: str = "config",
    snap_chunk: int | None = None,
    precision_override: str | None = None,
    think_corrupt: str = "none",
    use_cache: bool = True,
) -> list[tuple[str, str]]:
    """Bit-exact causal AR greedy decode (uses O(T) recurrent+SWA cache when eligible, else bucketed `step_T`)."""
    if not prompts:
        return []
    if use_cache and _can_use_cached_deltanet_ar(
        model,
        tracker_enabled=tracker_enabled,
        snap_mode_override=snap_mode_override,
        precision_override=precision_override,
        think_corrupt=think_corrupt,
    ):
        return _greedy_decode_cached_deltanet_ar(
            model,
            tokenizer,
            prompts,
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
        )
    was_train = model.training
    model.eval()
    cfg = model.config
    pad_id = cfg.pad_token_id
    B = len(prompts)

    p_seqs: list[list[int]] = []
    m_seqs: list[list[int] | None] = []
    for p in prompts:
        pb, pm = encode_text_compat(tokenizer, p, add_bos=True, add_eos=False)
        end = len(pb)
        while end > 1 and pb[end - 1] == pad_id:
            end -= 1
        pb = pb[:end]
        pm = pm[:end] if pm is not None else None
        p_seqs.append(pb)
        m_seqs.append(pm)

    max_new = int(max_think_tokens + max_ans_tokens + 6)
    max_p = max(len(s) for s in p_seqs)
    max_total = min(int(cfg.max_seq_len), max_p + max_new)
    buf_cap = min(int(cfg.max_seq_len), max(bucket, ((max_total + bucket - 1) // bucket) * bucket))

    buf = torch.full((B, buf_cap), pad_id, dtype=torch.long, device=device)
    buf_mask = torch.zeros((B, buf_cap), dtype=torch.bool, device=device)
    has_mod = (m_seqs[0] is not None) and cfg.is_dual_stream
    buf_mod = torch.zeros((B, buf_cap), dtype=torch.long, device=device) if has_mod else None

    cur_lens: list[int] = []
    prompt_lens: list[int] = []
    for b_i, (pb, pm) in enumerate(zip(p_seqs, m_seqs)):
        if len(pb) > buf_cap - 1:
            pb = pb[-(buf_cap - 1) :]
            if pm is not None:
                pm = pm[-(buf_cap - 1) :]
        lp = len(pb)
        buf[b_i, :lp] = torch.tensor(pb, dtype=torch.long, device=device)
        buf_mask[b_i, :lp] = True
        if buf_mod is not None and pm is not None:
            buf_mod[b_i, :lp] = torch.tensor(pm, dtype=torch.long, device=device)
        cur_lens.append(lp)
        prompt_lens.append(lp)

    out_toks = torch.full((B, max_new), pad_id, dtype=torch.long, device=device)
    out_mods = torch.zeros((B, max_new), dtype=torch.long, device=device) if has_mod else None
    done = [False] * B
    seen_ans = [False] * B
    corrupted_done = [False] * B
    ar_rows = torch.arange(B, device=device)

    for step in range(max_new):
        if all(done):
            break
        cur_max = max(cur_lens)
        step_T = min(buf_cap, max(bucket, ((cur_max + bucket - 1) // bucket) * bucket))
        out = model(
            buf[:, :step_T],
            mod_ids=buf_mod[:, :step_T] if buf_mod is not None else None,
            attention_mask=buf_mask[:, :step_T],
            tracker_enabled=tracker_enabled,
            snap_mode_override=snap_mode_override,
            snap_chunk=snap_chunk,
            precision_override=precision_override,
            return_hidden=False,
        )
        pos_idx = torch.tensor([cl - 1 for cl in cur_lens], dtype=torch.long, device=device)
        nxt_tok = out.logits[ar_rows, pos_idx].argmax(dim=-1)
        nxt_mod = (
            out.mod_logits[ar_rows, pos_idx].argmax(dim=-1)
            if out.mod_logits is not None
            else None
        )
        nxt_list = nxt_tok.tolist()
        for row in range(B):
            if done[row]:
                continue
            t_val = int(nxt_list[row])
            out_toks[row, step] = t_val
            if out_mods is not None and nxt_mod is not None:
                out_mods[row, step] = nxt_mod[row]
            if t_val == cfg.ans_start_id:
                seen_ans[row] = True
            if (
                t_val == cfg.eos_token_id
                or (think_corrupt == "none" and seen_ans[row] and t_val == cfg.ans_end_id)
                or cur_lens[row] >= buf_cap
            ):
                done[row] = True
            else:
                buf[row, cur_lens[row]] = t_val
                buf_mask[row, cur_lens[row]] = True
                if buf_mod is not None and nxt_mod is not None:
                    buf_mod[row, cur_lens[row]] = nxt_mod[row]
                cur_lens[row] += 1

                # Exact causal <think> corruption hook matching PhilosopherV2Model.generate
                if (
                    think_corrupt != "none"
                    and not corrupted_done[row]
                    and t_val == cfg.think_end_id
                ):
                    corrupted_done[row] = True
                    p0 = prompt_lens[row]
                    p1 = cur_lens[row] - 1
                    if p1 > p0:
                        prefix_slice = buf[row, p0:p1]
                        hits = torch.nonzero(prefix_slice == cfg.think_start_id, as_tuple=False).squeeze(-1)
                        c_start = p0 + int(hits[0].item()) + 1 if hits.numel() > 0 else p0
                        if p1 > c_start:
                            span = buf[row, c_start:p1]
                            if think_corrupt in ("mask", "zero"):
                                buf[row, c_start:p1] = cfg.mask_token_id
                            elif think_corrupt == "shuffle":
                                buf[row, c_start:p1] = torch.flip(span, dims=[0])

    pairs: list[tuple[str, str]] = []
    for row in range(B):
        t_row = out_toks[row].cpu().tolist()
        m_row = out_mods[row].cpu().tolist() if out_mods is not None else None
        th_s, an_s = tokenizer.decode_think_and_ans(t_row, m_row, zone_split=None)
        pairs.append((th_s, an_s))

    if was_train:
        model.train()
    return pairs


@torch.no_grad()
def _evaluate_exam_items_bucketed(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    items: Sequence[dict[str, Any]],
    *,
    tracker_enabled: bool = True,
    snap_mode_override: str = "config",
    snap_chunk: int | None = None,
    precision_override: str | None = None,
    think_corrupt: str = "none",
    batch_size: int = 32,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 14,
    bucket: int = 64,
) -> dict[str, Any]:
    """Drop-in bucketed-AR replacement for `evaluate_exam_items` (0 MPSGraph leak, bit-exact)."""
    if not items:
        return {"exact_pct": 0.0, "proc_exact_pct": 0.0, "slot_pct": 0.0, "n": 0}
    device = model.base_emb.weight.device
    exact = 0
    proc_exact = 0
    slot_ok = 0
    slot_tot = 0
    dom_stats: dict[str, list[int]] = {}

    sync_device(device)
    t0 = time.perf_counter()
    for start in range(0, len(items), max(1, int(batch_size))):
        chunk = items[start : start + max(1, int(batch_size))]
        pairs = _greedy_decode_bucketed_ar(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            bucket=bucket,
            tracker_enabled=tracker_enabled,
            snap_mode_override=snap_mode_override,
            snap_chunk=snap_chunk,
            precision_override=precision_override,
            think_corrupt=think_corrupt,
        )
        for it, (th_s, an_s) in zip(chunk, pairs):
            vr = verify_trace(
                it["prompt"], th_s, an_s, known_gold=it.get("ans"), mode="process_strict"
            )
            a_ok = int(vr.ans_ok)
            p_ok = int(vr.ans_ok and vr.proc_ok)
            exact += a_ok
            proc_exact += p_ok
            dom = str(it.get("domain", "unknown"))
            st_d = dom_stats.setdefault(dom, [0, 0, 0])
            st_d[0] += a_ok
            st_d[1] += p_ok
            st_d[2] += 1
            gold_s = vr.gold_ans or str(it.get("ans", ""))
            gp = gold_s.strip().replace(" ", "").split(",")
            pp = an_s.strip().replace(" ", "").split(",")
            for k_i, gv in enumerate(gp):
                slot_tot += 1
                if k_i < len(pp) and pp[k_i] == gv:
                    slot_ok += 1

    sync_device(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n = len(items)
    per_domain = {
        d: {
            "exact_pct": round(100.0 * vals[0] / max(1, vals[2]), 2),
            "proc_exact_pct": round(100.0 * vals[1] / max(1, vals[2]), 2),
            "n": vals[2],
        }
        for d, vals in sorted(dom_stats.items())
    }
    return {
        "exact_pct": round(100.0 * exact / n, 2),
        "proc_exact_pct": round(100.0 * proc_exact / n, 2),
        "slot_pct": round(100.0 * slot_ok / max(1, slot_tot), 2),
        "exact_count": f"{exact}/{n}",
        "proc_count": f"{proc_exact}/{n}",
        "n": n,
        "ms_total": round(elapsed_ms, 2),
        "ms_per_prompt": round(elapsed_ms / n, 3),
        "per_domain": per_domain,
    }


def _evaluate_fixed_exam_v1_bucketed(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    repo_root: str = ".",
    *,
    max_items_per_level: int | None = None,
    **eval_kwargs: Any,
) -> dict[str, Any]:
    exam = load_fixed_exam_v1(repo_root)
    out: dict[str, Any] = {}
    for lv in ("1", "2", "3"):
        items = exam[lv][:max_items_per_level] if max_items_per_level is not None else exam[lv]
        res = _evaluate_exam_items_bucketed(model, tokenizer, items, **eval_kwargs)
        out[f"L{lv}"] = res
        out[f"L{lv}_exact"] = res["exact_pct"]
        out[f"L{lv}_proc_exact"] = res["proc_exact_pct"]
        out[f"L{lv}_slot"] = res["slot_pct"]
    out["avg_L1_L3_exact"] = round((out["L1_exact"] + out["L2_exact"] + out["L3_exact"]) / 3.0, 2)
    return out


@torch.no_grad()
def _evaluate_split_strict_bucketed(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    batch_size: int = 32,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    trace_tier: str = "auto",
    bucket: int = 64,
) -> dict[str, float]:
    """Drop-in bucketed-AR replacement for `evaluate_split_strict` (0 MPSGraph leak, bit-exact)."""
    if not items:
        return {"ans_exact_pct": 0.0, "proc_valid_pct": 0.0, "strict_exact_pct": 0.0, "mean_process_score": 0.0, "n": 0}
    ans_ok = 0
    proc_ok = 0
    full_ok = 0
    proc_scores: list[float] = []
    for start in range(0, len(items), max(1, int(batch_size))):
        chunk = items[start : start + max(1, int(batch_size))]
        pairs = _greedy_decode_bucketed_ar(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            bucket=bucket,
        )
        for it, (th, an) in zip(chunk, pairs):
            res = verify_trace(
                it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict", trace_tier=trace_tier
            )
            ans_ok += int(res.ans_ok)
            proc_ok += int(res.proc_ok)
            full_ok += int(res.accepted)
            proc_scores.append(res.process_score)
    n = max(1, len(items))
    return {
        "ans_exact_pct": round(100.0 * ans_ok / n, 2),
        "proc_valid_pct": round(100.0 * proc_ok / n, 2),
        "strict_exact_pct": round(100.0 * full_ok / n, 2),
        "mean_process_score": round(sum(proc_scores) / n, 4),
        "n": len(items),
    }


def _evaluate_exam_levels_bucketed(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    exam_by_level: dict[str, list[dict[str, Any]]],
    device: str | torch.device,
    *,
    batch_size: int = 32,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
    trace_tier: str = "auto",
) -> dict[str, float]:
    out: dict[str, float] = {}
    tot_ans = 0.0
    tot_strict = 0.0
    n_lv = 0
    for lv_key in ("1", "2", "3"):
        if lv_key not in exam_by_level or not exam_by_level[lv_key]:
            continue
        sc = _evaluate_split_strict_bucketed(
            model,
            tokenizer,
            exam_by_level[lv_key],
            device,
            batch_size=batch_size,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            trace_tier=trace_tier,
        )
        out[f"L{lv_key}_ans_exact"] = sc["ans_exact_pct"]
        out[f"L{lv_key}_strict_exact"] = sc["strict_exact_pct"]
        out[f"L{lv_key}_proc_valid"] = sc["proc_valid_pct"]
        tot_ans += sc["ans_exact_pct"]
        tot_strict += sc["strict_exact_pct"]
        n_lv += 1
    out["mean_ans_exact"] = round(tot_ans / max(1, n_lv), 2)
    out["mean_strict_exact"] = round(tot_strict / max(1, n_lv), 2)
    return out


def _run_same_checkpoint_ablations_bucketed(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    items: Sequence[dict[str, Any]],
    *,
    snap_chunk: int | None = 8,
    batch_size: int = 32,
    max_think_tokens: int = 36,
    max_ans_tokens: int = 16,
) -> dict[str, Any]:
    """Bucketed-AR same-checkpoint causal ablation battery (0 MPSGraph leak, bit-exact)."""
    kw = dict(batch_size=batch_size, max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens)
    base = _evaluate_exam_items_bucketed(
        model, tokenizer, items, tracker_enabled=True, snap_mode_override="snapped", snap_chunk=snap_chunk, think_corrupt="none", **kw
    )
    unsnapped = _evaluate_exam_items_bucketed(
        model, tokenizer, items, tracker_enabled=True, snap_mode_override="unsnapped", think_corrupt="none", **kw
    )
    disabled = _evaluate_exam_items_bucketed(
        model, tokenizer, items, tracker_enabled=False, snap_mode_override="unsnapped", think_corrupt="none", **kw
    )
    th_zero = _evaluate_exam_items_bucketed(
        model, tokenizer, items, tracker_enabled=True, snap_mode_override="snapped", snap_chunk=snap_chunk, think_corrupt="zero", **kw
    )
    th_mask = _evaluate_exam_items_bucketed(
        model, tokenizer, items, tracker_enabled=True, snap_mode_override="snapped", snap_chunk=snap_chunk, think_corrupt="mask", **kw
    )
    th_shuf = _evaluate_exam_items_bucketed(
        model, tokenizer, items, tracker_enabled=True, snap_mode_override="snapped", snap_chunk=snap_chunk, think_corrupt="shuffle", **kw
    )
    bf16_res = _evaluate_exam_items_bucketed(
        model, tokenizer, items, tracker_enabled=True, snap_mode_override="snapped", snap_chunk=snap_chunk, precision_override="bf16", **kw
    )
    fp8_res = _evaluate_exam_items_bucketed(
        model, tokenizer, items, tracker_enabled=True, snap_mode_override="snapped", snap_chunk=4, precision_override="fp8_sim", **kw
    )
    return {
        "tracker_enabled_snapped": base,
        "tracker_enabled_unsnapped": unsnapped,
        "tracker_disabled": disabled,
        "tracker_causal_gap_pp": round(base["exact_pct"] - disabled["exact_pct"], 2),
        "think_corrupt_zero": th_zero,
        "think_corrupt_mask": th_mask,
        "think_corrupt_shuffle": th_shuf,
        "think_causal_drop_mask_pp": round(base["exact_pct"] - th_mask["exact_pct"], 2),
        "think_causal_drop_shuffle_pp": round(base["exact_pct"] - th_shuf["exact_pct"], 2),
        "precision_bf16_snapped": bf16_res,
        "precision_fp8_sim_c4_snapped": fp8_res,
    }


@torch.no_grad()
def _profile_latency_bucketed(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    sample_prompts: Sequence[str],
    *,
    batch_sizes: tuple[int, ...] = (1, 32),
    repeats: int = 3,
    max_think_tokens: int = 28,
    max_ans_tokens: int = 12,
) -> dict[str, Any]:
    """Warmed-up MPS/CPU inference latency profiler using bucketed AR decode (0 MPSGraph leak)."""
    model.eval()
    device = model.base_emb.weight.device
    results: dict[str, Any] = {}
    for bs in batch_sizes:
        prompts_b = [sample_prompts[i % len(sample_prompts)] for i in range(bs)]
        # Warmup (uncached full forward for apples-to-apples exp1-exp5 latency parity)
        _greedy_decode_bucketed_ar(
            model, tokenizer, prompts_b, device,
            max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, bucket=64, use_cache=False,
        )
        sync_device(device)
        t0 = time.perf_counter()
        for _ in range(max(1, repeats)):
            _greedy_decode_bucketed_ar(
                model, tokenizer, prompts_b, device,
                max_think_tokens=max_think_tokens, max_ans_tokens=max_ans_tokens, bucket=64, use_cache=False,
            )
        sync_device(device)
        dt_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, repeats)
        ms_per = dt_ms / max(1, bs)
        results[f"batch_{bs}"] = {
            "ms_batch": round(dt_ms, 2),
            "ms_per_prompt": round(ms_per, 3),
            "prompts_per_sec": round(1000.0 / max(1e-6, ms_per), 1),
        }
    return results


@torch.no_grad()
def evaluate_ai_think_items(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    batch_size: int = 16,
    max_think_tokens: int = 256,
    max_ans_tokens: int = 32,
) -> dict[str, float]:
    """Tokenizer-agnostic `<think>` content-word recall & F1 on `ai_think` items (bucketed AR)."""
    if not items:
        return {"word_concept_recall_pct": 0.0, "word_concept_f1_pct": 0.0, "n": 0}
    recalls: list[float] = []
    f1s: list[float] = []

    for start in range(0, len(items), max(1, batch_size)):
        chunk = items[start : start + max(1, batch_size)]
        pairs = _greedy_decode_bucketed_ar(
            model,
            tokenizer,
            [it["prompt"] for it in chunk],
            device,
            max_think_tokens=max_think_tokens,
            max_ans_tokens=max_ans_tokens,
            bucket=64,
        )
        for it, (th_pred, _) in zip(chunk, pairs):
            ov = tokenizer_agnostic_concept_overlap(th_pred, str(it.get("think", "")))
            recalls.append(ov["recall_pct"])
            f1s.append(ov["f1_pct"])

    n = max(1, len(items))
    return {
        "word_concept_recall_pct": round(sum(recalls) / n, 2),
        "word_concept_f1_pct": round(sum(f1s) / n, 2),
        "n": len(items),
    }


@torch.no_grad()
def measure_wreath_lock_metrics(
    model: PhilosopherV2Model,
    pretok_l2: Sequence[dict[str, Any]],
    device: str,
    *,
    n_samples: int = 32,
) -> dict[str, Any]:
    """Measures Wreath v1.2 lock readiness for BOTH Torus (`clk_o12`) and CRT (`crt_valley`) clocks."""
    cfg = model.config
    if not cfg.use_wreath or not pretok_l2:
        return {
            "clk_o12_mean": None,
            "crt_valley_mean": None,
            "swap_neg_mean": None,
            "swap_valley_mean": None,
            "snap_clk_ready": False,
            "snap_box_ready": False,
            "layers": {},
        }
    was_train = model.training
    model.eval()
    sub = list(pretok_l2[: min(n_samples, len(pretok_l2))])
    b = _bucket_pad_pretok_ar_batch(
        collate_pretokenized_ar(sub, device),
        bucket=64,
        pad_id=cfg.pad_token_id,
        max_seq_len=cfg.max_seq_len,
    )
    out = model(
        b["input_ids"],
        mod_ids=b["mod_ids"],
        attention_mask=b["attention_mask"],
        snap_mode_override="unsnapped",
        return_hidden=False,
    )
    if was_train:
        model.train()

    lm = out.aux_stats.get("layer_metrics", {})
    clk_o12 = [v["clk_o12_mean"] for v in lm.values() if "clk_o12_mean" in v]
    crt_val = [v["crt_valley"] for v in lm.values() if "crt_valley" in v]
    sw_neg = [v["swap_neg_mean"] for v in lm.values() if "swap_neg_mean" in v]
    sw_val = [v["swap_valley"] for v in lm.values() if "swap_valley" in v]

    clk_o12_m = round(sum(clk_o12) / len(clk_o12), 5) if clk_o12 else None
    crt_val_m = round(sum(crt_val) / len(crt_val), 5) if crt_val else None
    sw_neg_m = round(sum(sw_neg) / len(sw_neg), 5) if sw_neg else None
    sw_val_m = round(sum(sw_val) / len(sw_val), 5) if sw_val else None

    if cfg.wreath_clk_mode == "crt_dials":
        clk_ready = bool(crt_val_m is not None and crt_val_m < 0.05)
    else:
        clk_ready = bool(clk_o12_m is not None and clk_o12_m < 0.05)

    box_ready = bool(
        sw_neg_m is not None
        and sw_neg_m < 0.02
        and (sw_val_m is None or sw_val_m < 0.05)
    )
    return {
        "clk_o12_mean": clk_o12_m,
        "crt_valley_mean": crt_val_m,
        "swap_neg_mean": sw_neg_m,
        "swap_valley_mean": sw_val_m,
        "snap_clk_ready": clk_ready,
        "snap_box_ready": box_ready,
        "layers": lm,
    }


def evaluate_scale_checkpoint(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    device: str,
    *,
    fixed_exam: dict[str, list[dict[str, Any]]],
    ai_think_unique38: list[dict[str, Any]],
    ood_suite: dict[str, list[dict[str, Any]]],
    lh_suite: dict[str, list[dict[str, Any]]],
    curated: CuratedDatasetBundle | None,
    pretok_l2: Sequence[dict[str, Any]],
    ablation_bs: int,
    smoke: bool,
    full_eval: bool = True,
    measure_cpu_lat: bool = False,
) -> dict[str, Any]:
    """Comprehensive zero-leakage evaluation for Part 6A & 6C checkpoints."""
    eval_cap = 4 if smoke else None
    eval_bs = 4 if smoke else min(64, max(16, ablation_bs * 2))
    eval_bs_lh = 4 if smoke else min(24, max(8, ablation_bs))
    m_th = 10 if smoke else 28
    m_an = 6 if smoke else 14
    cur_ai_th = 12 if smoke else 256
    cur_ver_th = 12 if smoke else 288
    cur_ver_an = 8 if smoke else 84

    ex_eval = _evaluate_fixed_exam_v1_bucketed(
        model,
        tokenizer,
        str(REPO_ROOT),
        max_items_per_level=eval_cap,
        batch_size=eval_bs,
        max_think_tokens=m_th,
        max_ans_tokens=m_an,
    )
    ai_38 = evaluate_ai_think_items(
        model,
        tokenizer,
        ai_think_unique38[: (4 if smoke else None)],
        device,
        batch_size=max(4, eval_bs // 2),
        max_think_tokens=cur_ai_th,
        max_ans_tokens=max(m_an, 32),
    )

    cur_ver_res: dict[str, Any] = {"ans_exact_pct": 0.0, "strict_exact_pct": 0.0, "n": 0}
    cur_ai_res: dict[str, Any] = {"word_concept_recall_pct": 0.0, "word_concept_f1_pct": 0.0, "n": 0}
    if curated is not None:
        can_cache = _can_use_cached_deltanet_ar(model)
        if smoke:
            cur_ver_bs = 4
            cur_ai_bs = 4
        elif can_cache:
            cur_ver_bs = 64 if ablation_bs >= 16 else 32
            cur_ai_bs = 64 if ablation_bs >= 16 else 32
        else:
            cur_ver_bs = max(8, min(16, eval_bs_lh))
            cur_ai_bs = max(8, min(16, eval_bs // 2))
        ver_slice = curated.verifiable_test[: (4 if smoke else (None if full_eval else 40))]
        cur_ver_res = _evaluate_split_strict_bucketed(
            model,
            tokenizer,
            ver_slice,
            device,
            batch_size=cur_ver_bs,
            max_think_tokens=cur_ver_th,
            max_ans_tokens=cur_ver_an,
        )
        if full_eval:
            cur_ai_res = evaluate_ai_think_items(
                model,
                tokenizer,
                curated.ai_think_test[: (4 if smoke else None)],
                device,
                batch_size=cur_ai_bs,
                max_think_tokens=cur_ai_th,
                max_ans_tokens=max(m_an, 32),
            )

    if not full_eval:
        return {
            "L1_exact": ex_eval["L1_exact"],
            "L2_exact": ex_eval["L2_exact"],
            "L3_exact": ex_eval["L3_exact"],
            "L1_proc_exact": ex_eval["L1_proc_exact"],
            "L2_proc_exact": ex_eval["L2_proc_exact"],
            "L3_proc_exact": ex_eval["L3_proc_exact"],
            "avg_L1_L3_exact": ex_eval["avg_L1_L3_exact"],
            "ai_think_38_word_f1": ai_38["word_concept_f1_pct"],
            "curated_verifiable_strict": cur_ver_res["strict_exact_pct"],
        }

    ood_2 = _evaluate_exam_items_bucketed(
        model, tokenizer, ood_suite["ood_2op"][:eval_cap],
        batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an,
    )
    ood_3 = _evaluate_exam_items_bucketed(
        model, tokenizer, ood_suite["ood_3op"][:eval_cap],
        batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an,
    )
    ood_4 = _evaluate_exam_items_bucketed(
        model, tokenizer, ood_suite["ood_4op"][:eval_cap],
        batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an,
    )

    lh_res: dict[str, float] = {}
    for hk, hitems in lh_suite.items():
        clear_cache(device)
        lh_res[hk] = _evaluate_exam_items_bucketed(
            model,
            tokenizer,
            hitems[:eval_cap],
            batch_size=eval_bs_lh,
            max_think_tokens=m_th,
            max_ans_tokens=m_an,
        )["exact_pct"]

    lock_metrics = measure_wreath_lock_metrics(
        model, pretok_l2, device, n_samples=4 if smoke else 32
    )

    # Same-checkpoint causal ablations on L2 (bucketed AR, memory-safe batch size for FP8_sim!)
    clear_cache(device)
    abl_items = fixed_exam["2"][: (2 if smoke else 90)]
    abl = _run_same_checkpoint_ablations_bucketed(
        model,
        tokenizer,
        abl_items,
        snap_chunk=8,
        batch_size=ablation_bs,
        max_think_tokens=10 if smoke else 36,
        max_ans_tokens=6 if smoke else 16,
    )
    # Explicit FP32 check when baseline precision is BF16 (25M/50M)
    fp32_l2 = (
        _evaluate_exam_items_bucketed(
            model,
            tokenizer,
            abl_items,
            tracker_enabled=True,
            snap_mode_override="snapped",
            snap_chunk=8,
            precision_override="fp32",
            batch_size=ablation_bs,
            max_think_tokens=10 if smoke else 36,
            max_ans_tokens=6 if smoke else 16,
        )["exact_pct"]
        if model.config.precision != "fp32"
        else abl["tracker_enabled_snapped"]["exact_pct"]
    )
    # Long-horizon 16-op tracker causal check for Wreath models
    abl_py16: dict[str, float] | None = None
    if model.config.use_wreath and "py_16op" in lh_suite:
        lh_abl_items = lh_suite["py_16op"][: (2 if smoke else 40)]
        lh_sn = _evaluate_exam_items_bucketed(
            model, tokenizer, lh_abl_items,
            tracker_enabled=True, snap_mode_override="snapped", snap_chunk=8,
            batch_size=eval_bs_lh, max_think_tokens=m_th, max_ans_tokens=m_an,
        )["exact_pct"]
        lh_un = _evaluate_exam_items_bucketed(
            model, tokenizer, lh_abl_items,
            tracker_enabled=True, snap_mode_override="unsnapped",
            batch_size=eval_bs_lh, max_think_tokens=m_th, max_ans_tokens=m_an,
        )["exact_pct"]
        lh_di = _evaluate_exam_items_bucketed(
            model, tokenizer, lh_abl_items,
            tracker_enabled=False, snap_mode_override="unsnapped",
            batch_size=eval_bs_lh, max_think_tokens=m_th, max_ans_tokens=m_an,
        )["exact_pct"]
        abl_py16 = {
            "snapped": lh_sn,
            "unsnapped": lh_un,
            "disabled": lh_di,
            "tracker_causal_gap_pp": round(lh_sn - lh_di, 2),
        }
    clear_cache(device)

    sample_prompts = [it["prompt"] for it in fixed_exam["2"][: (8 if smoke else 32)]]
    lat_bs = (1, 4) if smoke else ((1, 16) if ablation_bs <= 8 else (1, 32))
    lat_dev = _profile_latency_bucketed(
        model,
        tokenizer,
        sample_prompts,
        batch_sizes=lat_bs,
        repeats=1 if smoke else 3,
        max_think_tokens=10 if smoke else 28,
        max_ans_tokens=6 if smoke else 12,
    )
    lat_cpu: dict[str, Any] | None = None
    if measure_cpu_lat and device != "cpu":
        model.to("cpu")
        lat_cpu = _profile_latency_bucketed(
            model,
            tokenizer,
            sample_prompts,
            batch_sizes=lat_bs,
            repeats=1 if smoke else 2,
            max_think_tokens=10 if smoke else 28,
            max_ans_tokens=6 if smoke else 12,
        )
        model.to(device)

    pcount = model.count_parameters()
    cap_per_1m = round(ex_eval["avg_L1_L3_exact"] / max(1e-6, pcount / 1e6), 4)

    return {
        "L1_exact": ex_eval["L1_exact"],
        "L2_exact": ex_eval["L2_exact"],
        "L3_exact": ex_eval["L3_exact"],
        "L1_proc_exact": ex_eval["L1_proc_exact"],
        "L2_proc_exact": ex_eval["L2_proc_exact"],
        "L3_proc_exact": ex_eval["L3_proc_exact"],
        "avg_L1_L3_exact": ex_eval["avg_L1_L3_exact"],
        "capability_per_1m_params": cap_per_1m,
        "L1_per_domain": ex_eval["L1"]["per_domain"],
        "L2_per_domain": ex_eval["L2"]["per_domain"],
        "L3_per_domain": ex_eval["L3"]["per_domain"],
        "ai_think_38_unique": ai_38,
        "ai_think_38_word_f1": ai_38["word_concept_f1_pct"],
        "ood_2op_exact": ood_2["exact_pct"],
        "ood_3op_exact": ood_3["exact_pct"],
        "ood_4op_exact": ood_4["exact_pct"],
        "long_horizon": lh_res,
        "py_16op_exact": lh_res.get("py_16op", 0.0),
        "story_16op_exact": lh_res.get("story_16op", 0.0),
        "curated_verifiable_test": cur_ver_res,
        "curated_ai_think_test": cur_ai_res,
        "curated_verifiable_strict": cur_ver_res["strict_exact_pct"],
        "curated_verifiable_ans": cur_ver_res["ans_exact_pct"],
        "curated_ai_think_word_f1": cur_ai_res["word_concept_f1_pct"],
        "ablations_L2": {
            "snapped": abl["tracker_enabled_snapped"]["exact_pct"],
            "unsnapped": abl["tracker_enabled_unsnapped"]["exact_pct"],
            "disabled": abl["tracker_disabled"]["exact_pct"],
            "tracker_causal_gap_pp": abl["tracker_causal_gap_pp"],
            "think_corrupt_zero": abl["think_corrupt_zero"]["exact_pct"],
            "think_corrupt_mask": abl["think_corrupt_mask"]["exact_pct"],
            "think_corrupt_shuffle": abl["think_corrupt_shuffle"]["exact_pct"],
            "think_causal_drop_mask_pp": abl["think_causal_drop_mask_pp"],
            "fp32": fp32_l2,
            "bf16": abl["precision_bf16_snapped"]["exact_pct"],
            "fp8_sim_c4": abl["precision_fp8_sim_c4_snapped"]["exact_pct"],
        },
        "ablations_py16op": abl_py16,
        "wreath_lock_metrics": lock_metrics,
        "latency": lat_dev,
        "latency_cpu": lat_cpu,
    }


# =====================================================================
# 3. Part 6A & 6C Trainer (Muon + Probes + Curated + WSD + Milestone)
# =====================================================================

def train_scale_model(
    model: PhilosopherV2Model,
    pretok_by_lv: dict[int, list[dict[str, Any]]],
    *,
    curated_pretok: list[dict[str, Any]] | None,
    token_budget: int,
    milestone_tokens: int,
    micro_batch_size: int,
    grad_accum: int,
    curated_batch_size: int,
    curated_every_steps: int,
    lr: float,
    device: str,
    seed: int,
    use_bf16_autocast: bool,
    milestone_callback: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Trains a 1.5M-50M AR model with Muon + intermediate probes + optional curated traces."""
    set_all_seeds(seed)
    model.to(device)
    model.train()
    cfg = model.config

    eff_bs = micro_batch_size * grad_accum
    sample_pool = pretok_by_lv[2][:128]
    avg_proc_toks = sum(it["n_tokens"] for it in sample_pool) / max(1, len(sample_pool))
    avg_cur_toks = (
        (sum(it["n_tokens"] for it in curated_pretok[:128]) / max(1, min(128, len(curated_pretok))))
        if curated_pretok
        else 0.0
    )
    toks_per_step = eff_bs * avg_proc_toks + (
        (curated_batch_size * avg_cur_toks / float(max(1, curated_every_steps)))
        if curated_pretok
        else 0.0
    )
    est_steps = max(4, int(math.ceil(token_budget / max(1.0, toks_per_step))))

    opt = build_optimizer(model, name="muon", lr=lr, weight_decay=0.01)
    sched = build_cosine_schedule(opt, total_steps=est_steps, warmup_frac=0.06, hold_frac=0.45)

    py_rng = random.Random(seed + 77)
    consumed_tokens = 0
    consumed_curated_tokens = 0
    step = 0
    ema_loss = 2.5
    milestone_eval: dict[str, Any] | None = None
    milestone_done = (milestone_tokens <= 0) or (milestone_tokens >= token_budget)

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

        step += 1
        opt.zero_grad(set_to_none=True)
        ov = adaptive_wreath_overrides(progress, ema_loss) if cfg.use_wreath else None
        reg_scale = 0.05 if progress >= 0.35 else 0.01

        step_task_loss = 0.0
        for _acc in range(grad_accum):
            lvs = py_rng.choices([1, 2, 3], weights=lv_probs, k=micro_batch_size)
            batch_items = [pretok_by_lv[lv][py_rng.randrange(len(pretok_by_lv[lv]))] for lv in lvs]
            b = _bucket_pad_pretok_ar_batch(
                collate_pretokenized_ar(batch_items, device),
                bucket=64,
                pad_id=cfg.pad_token_id,
                max_seq_len=cfg.max_seq_len,
            )

            with _autocast_ctx(device, use_bf16_autocast):
                out = model(
                    b["input_ids"],
                    mod_ids=b["mod_ids"],
                    attention_mask=b["attention_mask"],
                    train_overrides=ov,
                    return_probes=cfg.enable_probes,
                    return_hidden=False,
                )
            lw = b["loss_weights"].reshape(-1)
            denom = lw.sum().clamp(min=1.0)
            ce_b = F.cross_entropy(
                out.logits.float().reshape(-1, cfg.vocab_size),
                b["target_ids"].reshape(-1),
                reduction="none",
            )
            task_loss = (ce_b * lw).sum() / denom
            loss = task_loss + reg_scale * out.reg_loss.float()
            if cfg.enable_probes and out.probes is not None:
                probes_f32 = {k: v.float() for k, v in out.probes.items()}
                loss = loss + 0.30 * model.state_probe_loss(
                    probes_f32, b["trace_positions"], b["trace_states"]
                )
            (loss / float(grad_accum)).backward()
            step_task_loss += float(task_loss.detach().item()) / float(grad_accum)
            consumed_tokens += int(b["total_tokens"])

        # Dedicated leakage-filtered curated batch (zero pad waste on procedural batches!)
        if curated_pretok and (step % max(1, curated_every_steps) == 0):
            ci = [
                curated_pretok[py_rng.randrange(len(curated_pretok))]
                for _ in range(min(curated_batch_size, len(curated_pretok)))
            ]
            cb = _bucket_pad_pretok_ar_batch(
                collate_pretokenized_ar(ci, device),
                bucket=128,
                pad_id=cfg.pad_token_id,
                max_seq_len=cfg.max_seq_len,
            )
            with _autocast_ctx(device, use_bf16_autocast):
                c_out = model(
                    cb["input_ids"],
                    mod_ids=cb["mod_ids"],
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
            c_loss = 0.35 * ((c_ce * clw).sum() / clw.sum().clamp(min=1.0))
            c_loss.backward()
            c_toks = int(cb["total_tokens"])
            consumed_tokens += c_toks
            consumed_curated_tokens += c_toks

        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
        if step <= est_steps:
            sched.step()

        ema_loss = 0.92 * ema_loss + 0.08 * step_task_loss

        if (not milestone_done) and consumed_tokens >= milestone_tokens:
            milestone_done = True
            if milestone_callback is not None:
                sync_device(device)
                t_ms = time.perf_counter() - t0
                ms_res = milestone_callback(model, consumed_tokens)
                milestone_eval = {
                    "consumed_tokens": consumed_tokens,
                    "step": step,
                    "elapsed_sec": round(t_ms, 2),
                    **ms_res,
                }
                model.train()

    sync_device(device)
    train_sec = time.perf_counter() - t0
    pcount = model.count_parameters()
    mem = measure_memory_telemetry(device)
    train_stats = {
        "steps": step,
        "consumed_tokens": consumed_tokens,
        "consumed_curated_tokens": consumed_curated_tokens,
        "curated_token_share": round(consumed_curated_tokens / max(1, consumed_tokens), 4),
        "tokens_per_param": round(consumed_tokens / max(1, pcount), 4),
        "micro_batch_size": micro_batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": eff_bs,
        "lr": lr,
        "muon_lr": lr * 5.0,
        "bf16_autocast": bool(use_bf16_autocast),
        "final_ema_task_loss": round(ema_loss, 4),
        "train_sec": round(train_sec, 2),
        "tok_per_sec": round(consumed_tokens / max(1e-6, train_sec), 1),
        "memory_telemetry": mem,
    }
    return train_stats, milestone_eval


# =====================================================================
# 4. Part 6B Helpers: Saturated Bootstrap, Matched Curated RSI & Reliability
# =====================================================================

def train_saturated_l1_curated_bootstrap(
    cfg: PhilosopherV2Config,
    tokenizer: PhilosopherV2Tokenizer,
    l1_boot_pool: list[dict[str, Any]],
    curated_pretok: list[dict[str, Any]] | None,
    val_l1_items: list[dict[str, Any]],
    seed: int,
    device: str,
    *,
    bootstrap_steps: int,
    batch_size: int,
    curated_batch_size: int,
    lr: float,
    use_bf16_autocast: bool,
    smoke: bool,
) -> tuple[PhilosopherV2Model, dict[str, Any]]:
    """Trains a SATURATED L1 + Curated bootstrap (`B0_sat`) where fixed-data L1 plateaus."""
    set_all_seeds(seed)
    model = PhilosopherV2Model(cfg).to(device)
    opt = build_optimizer(model, name="muon", lr=lr, weight_decay=0.01)
    sched = build_cosine_schedule(
        opt, total_steps=max(1, bootstrap_steps), warmup_frac=0.06, min_lr_ratio=0.05, hold_frac=0.40
    )
    rng = random.Random(seed + 77)
    pretok_l1 = pretokenize_ar_pool(l1_boot_pool, tokenizer, include_probes=True)

    check_75_step = max(1, int(round(0.75 * bootstrap_steps)))
    val_l1_75: float | None = None
    consumed_tokens = 0
    consumed_cur_tokens = 0
    ema_loss = 2.5

    model.train()
    sync_device(device)
    t0 = time.perf_counter()

    for step in range(1, bootstrap_steps + 1):
        progress = step / max(1, bootstrap_steps)
        ov = adaptive_wreath_overrides(progress, ema_loss) if cfg.use_wreath else None
        opt.zero_grad(set_to_none=True)

        items = rng.choices(pretok_l1, k=min(batch_size, len(pretok_l1)))
        b = _bucket_pad_pretok_ar_batch(
            collate_pretokenized_ar(items, device),
            bucket=64,
            pad_id=cfg.pad_token_id,
            max_seq_len=cfg.max_seq_len,
        )
        with _autocast_ctx(device, use_bf16_autocast):
            out = model(
                b["input_ids"],
                mod_ids=b["mod_ids"],
                attention_mask=b["attention_mask"],
                train_overrides=ov,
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
        reg_w = 0.05 if progress >= 0.35 else 0.01
        loss = task_loss + reg_w * out.reg_loss.float()
        if cfg.enable_probes and out.probes is not None:
            probes_f32 = {k: v.float() for k, v in out.probes.items()}
            loss = loss + 0.30 * model.state_probe_loss(
                probes_f32, b["trace_positions"], b["trace_states"]
            )
        loss.backward()
        consumed_tokens += int(b["total_tokens"])

        # Dedicated curated batch every 4th step (matching Part 6A curated mix!)
        if curated_pretok and (step % 4 == 0):
            ci = rng.choices(curated_pretok, k=min(curated_batch_size, len(curated_pretok)))
            cb = _bucket_pad_pretok_ar_batch(
                collate_pretokenized_ar(ci, device),
                bucket=128,
                pad_id=cfg.pad_token_id,
                max_seq_len=cfg.max_seq_len,
            )
            with _autocast_ctx(device, use_bf16_autocast):
                c_out = model(
                    cb["input_ids"],
                    mod_ids=cb["mod_ids"],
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
            c_loss = 0.35 * ((c_ce * clw).sum() / clw.sum().clamp(min=1.0))
            c_loss.backward()
            ct = int(cb["total_tokens"])
            consumed_tokens += ct
            consumed_cur_tokens += ct

        clip_grad_norm_unique(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema_loss = 0.92 * ema_loss + 0.08 * float(task_loss.detach().item())

        if step == check_75_step:
            val_l1_75 = _evaluate_split_strict_bucketed(
                model,
                tokenizer,
                val_l1_items,
                device,
                batch_size=4 if smoke else 64,
                max_think_tokens=8 if smoke else 28,
                max_ans_tokens=6 if smoke else 12,
            )["strict_exact_pct"]
            model.train()

    sync_device(device)
    elapsed = time.perf_counter() - t0
    val_l1_100 = _evaluate_split_strict_bucketed(
        model,
        tokenizer,
        val_l1_items,
        device,
        batch_size=4 if smoke else 64,
        max_think_tokens=8 if smoke else 28,
        max_ans_tokens=6 if smoke else 12,
    )["strict_exact_pct"]
    model.eval()

    sat_delta = round(val_l1_100 - (val_l1_75 if val_l1_75 is not None else val_l1_100), 2)
    return model, {
        "bootstrap_steps": bootstrap_steps,
        "consumed_tokens": consumed_tokens,
        "consumed_curated_tokens": consumed_cur_tokens,
        "tokens_per_param": round(consumed_tokens / max(1, model.count_parameters()), 4),
        "final_ema_task_loss": round(ema_loss, 4),
        "val_L1_strict_at_75pct": val_l1_75,
        "val_L1_strict_at_100pct": val_l1_100,
        "bootstrap_saturation_delta_val_L1_pp": sat_delta,
        "bootstrap_seconds": round(elapsed, 2),
        "param_count": model.count_parameters(),
        "memory_telemetry": measure_memory_telemetry(device),
    }


def _run_matched_curated_replay_steps(
    runner: RSISessionRunner,
    curated_train: Sequence[dict[str, Any]],
    *,
    n_steps: int,
    batch_size: int,
    kl_beta: float,
    rng: random.Random,
) -> dict[str, float]:
    """Executes strictly matched curated replay steps using the runner's exact optimizer & ref_model."""
    if not curated_train or n_steps <= 0:
        return {"curated_steps": 0, "mean_curated_loss": 0.0}
    runner.model.train()
    losses: list[float] = []
    ref_eff = runner.ref_model if kl_beta > 0.0 else None
    for _ in range(n_steps):
        recs = rng.choices(curated_train, k=min(batch_size, len(curated_train)))
        batch = _collate_prompt_resp_bucketed(
            recs, runner.tokenizer, runner.model, runner.device, max_seq_len=1024, bucket=128
        )
        runner.opt.zero_grad(set_to_none=True)
        loss, m = compute_sft_loss(
            runner.model,
            batch,
            ref_model=ref_eff,
            kl_beta=kl_beta,
            reg_loss_weight=runner.cfg.reg_loss_weight,
        )
        loss.backward()
        clip_grad_norm_unique(runner.model.parameters(), runner.cfg.grad_clip)
        runner.opt.step()
        losses.append(m["loss"])
    # Invalidate cached post-val so next session re-measures cleanly after curated steps
    runner._last_post_val = None
    return {
        "curated_steps": n_steps,
        "mean_curated_loss": round(sum(losses) / max(1, len(losses)), 4),
    }


def evaluate_rsi_benchmark_suite(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    device: str,
    *,
    fixed_exam: dict[str, list[dict[str, Any]]],
    ai_think_unique38: list[dict[str, Any]],
    ood_induce: dict[str, list[dict[str, Any]]],
    long_horizon_16: dict[str, list[dict[str, Any]]],
    adv_stress: dict[str, list[dict[str, Any]]],
    curated: CuratedDatasetBundle | None,
    batch_size: int,
    smoke: bool,
) -> dict[str, Any]:
    """Frozen post-hoc benchmark evaluation for Part 6B (NEVER called inside RSI loop)."""
    eval_bs = 4 if smoke else max(batch_size, 64)
    m_th = 8 if smoke else 28
    m_an = 6 if smoke else 12
    cur_ai_th = 10 if smoke else 256
    cur_ver_th = 10 if smoke else 288
    cur_ver_an = 8 if smoke else 84

    fx = _evaluate_exam_levels_bucketed(
        model, tokenizer, fixed_exam, device,
        batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an, trace_tier="auto",
    )
    ai_38 = evaluate_ai_think_items(
        model, tokenizer, ai_think_unique38[: (4 if smoke else None)], device,
        batch_size=max(4, eval_bs // 2), max_think_tokens=cur_ai_th, max_ans_tokens=max(m_an, 32),
    )
    ood = {
        k: _evaluate_split_strict_bucketed(
            model, tokenizer, v, device,
            batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an, trace_tier="auto",
        )
        for k, v in ood_induce.items()
    }
    lh = {
        k: _evaluate_split_strict_bucketed(
            model, tokenizer, v, device,
            batch_size=4 if smoke else 24, max_think_tokens=m_th, max_ans_tokens=m_an, trace_tier="auto",
        )
        for k, v in long_horizon_16.items()
    }
    adv = {
        k: _evaluate_split_strict_bucketed(
            model, tokenizer, v, device,
            batch_size=eval_bs, max_think_tokens=m_th, max_ans_tokens=m_an, trace_tier="auto",
        )
        for k, v in adv_stress.items()
        if k != "contradictory_abstain"
    }
    cur_eval_bs = 4 if smoke else (64 if _can_use_cached_deltanet_ar(model) else 16)
    cur_ver = (
        _evaluate_split_strict_bucketed(
            model, tokenizer, curated.verifiable_test[: (4 if smoke else None)], device,
            batch_size=cur_eval_bs, max_think_tokens=cur_ver_th, max_ans_tokens=cur_ver_an,
        )
        if curated is not None
        else {"ans_exact_pct": 0.0, "strict_exact_pct": 0.0, "n": 0}
    )
    cur_ai = (
        evaluate_ai_think_items(
            model, tokenizer, curated.ai_think_test[: (4 if smoke else None)], device,
            batch_size=cur_eval_bs, max_think_tokens=cur_ai_th, max_ans_tokens=max(m_an, 32),
        )
        if curated is not None
        else {"word_concept_recall_pct": 0.0, "word_concept_f1_pct": 0.0, "n": 0}
    )

    mean_l2_l3 = round(0.5 * (fx.get("L2_strict_exact", 0.0) + fx.get("L3_strict_exact", 0.0)), 2)
    mean_16op = round(
        0.5 * (lh["py_16op"]["strict_exact_pct"] + lh["story_16op"]["strict_exact_pct"]), 2
    )
    return {
        "fixed_exam_v1": {**fx, "ai_think_38_unique": ai_38},
        "ood_induce_v2": ood,
        "long_horizon_v2": lh,
        "adversarial_stress_v2": adv,
        "curated_heldout": {"verifiable_test": cur_ver, "ai_think_test": cur_ai},
        "headline": {
            "L1_ans_exact": fx.get("L1_ans_exact", 0.0),
            "L2_ans_exact": fx.get("L2_ans_exact", 0.0),
            "L3_ans_exact": fx.get("L3_ans_exact", 0.0),
            "L1_strict_exact": fx.get("L1_strict_exact", 0.0),
            "L2_strict_exact": fx.get("L2_strict_exact", 0.0),
            "L3_strict_exact": fx.get("L3_strict_exact", 0.0),
            "mean_L1_L3_strict": fx.get("mean_strict_exact", 0.0),
            "mean_L2_L3_strict": mean_l2_l3,
            "ai_think_38_word_f1": ai_38["word_concept_f1_pct"],
            "ood_2op_strict": ood["ood_2op"]["strict_exact_pct"],
            "ood_3op_strict": ood["ood_3op"]["strict_exact_pct"],
            "ood_4op_strict": ood["ood_4op"]["strict_exact_pct"],
            "py_16op_strict": lh["py_16op"]["strict_exact_pct"],
            "story_16op_strict": lh["story_16op"]["strict_exact_pct"],
            "mean_16op_strict": mean_16op,
            "curated_verifiable_strict": cur_ver["strict_exact_pct"],
            "curated_verifiable_ans": cur_ver["ans_exact_pct"],
            "curated_ai_think_word_f1": cur_ai["word_concept_f1_pct"],
            "unseen_fillers_strict": adv["unseen_fillers"]["strict_exact_pct"],
            "paraphrases_strict": adv["paraphrases"]["strict_exact_pct"],
            "out_of_range_strict": adv["out_of_range"]["strict_exact_pct"],
        },
    }


def _generate_val_calibration_dataset(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    val_items: Sequence[dict[str, Any]],
    device: str,
    *,
    k_samples: int,
    temperature: float,
    batch_size: int,
    max_think_tokens: int,
    max_ans_tokens: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Generates labeled `(prompt, attempt, strict_ok)` records strictly on disjoint val items."""
    model.eval()
    pad_id = get_pad_id(tokenizer, model)
    cal_recs: list[dict[str, Any]] = []
    cal_labels: list[int] = []
    with torch.no_grad():
        for start in range(0, len(val_items), max(1, batch_size)):
            chunk = val_items[start : start + max(1, batch_size)]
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
                pairs = [extract_think_ans_from_gen(g0, tokenizer, i, 0)]
                if gs is not None:
                    for ki in range(k_samples - 1):
                        pairs.append(extract_think_ans_from_gen(gs, tokenizer, i, ki))
                for th, an in pairs:
                    if it.get("expected_abstain", False):
                        ok = 0
                    else:
                        res = verify_trace(
                            it["prompt"], th, an, known_gold=it.get("ans"), mode="process_strict"
                        )
                        ok = int(res.accepted)
                    cal_recs.append(
                        {
                            "prompt": it["prompt"],
                            "think": th,
                            "ans": an,
                            "resp_text": format_response_text(th, an),
                        }
                    )
                    cal_labels.append(ok)
    return cal_recs, cal_labels


def evaluate_12m_reliability_and_abstention(
    model: PhilosopherV2Model,
    tokenizer: PhilosopherV2Tokenizer,
    device: str,
    *,
    val_exam: dict[str, list[dict[str, Any]]],
    val_adv_cal: list[dict[str, Any]],
    id_test_items: list[dict[str, Any]],
    combined_rel_items: list[dict[str, Any]],
    ttc_items: list[dict[str, Any]],
    ttc_k_values: Sequence[int],
    seed: int,
    batch_size: int,
    smoke: bool,
) -> tuple[PhilosopherV2Model, dict[str, Any]]:
    """Trains frozen-backbone U2 conf_head on disjoint val + evaluates Pillar-A reliability & TTC."""
    cal_model = copy.deepcopy(model).to(device)
    bb_snap = {
        k: v.detach().cpu().clone()
        for k, v in cal_model.named_parameters()
        if "conf_head" not in k
    }
    max_th = 8 if smoke else 28
    max_an = 6 if smoke else 12
    # Match cal_bs=16 with ttc_bs=16 so K=8 rollouts reuse identical BK=128 MPSGraph shapes
    cal_bs = 4 if smoke else min(16, batch_size)
    k_cons = 2 if smoke else 8

    # Deterministic stratified 75/25 split across L1/L2/L3 + disjoint adversarial cal slice (matches exp5!)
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

    cal_recs, cal_labels = _generate_val_calibration_dataset(
        cal_model,
        tokenizer,
        cal_train_items,
        device,
        k_samples=2,
        temperature=0.75,
        batch_size=cal_bs,
        max_think_tokens=max_th,
        max_ans_tokens=max_an,
        seed=seed,
    )
    cal_info = train_confidence_head(
        cal_model,
        cal_recs,
        cal_labels,
        tokenizer,
        device,
        epochs=2 if smoke else 8,
        batch_size=cal_bs,
        freeze_backbone=True,
    )

    max_bb_drift = max(
        float((v.detach().cpu() - bb_snap[k]).abs().max().item())
        for k, v in cal_model.named_parameters()
        if k in bb_snap
    )
    assert max_bb_drift == 0.0, f"Backbone drifted ({max_bb_drift}) during frozen conf_head calibration!"

    val_u_raw = evaluate_uncertainty_estimators(
        cal_model,
        tokenizer,
        cal_temp_items,
        device,
        k_consistency=k_cons,
        consistency_temp=0.75,
        cal_temperature=1.0,
        batch_size=cal_bs,
        max_think_tokens=max_th,
        max_ans_tokens=max_an,
        seed=seed + 11,
    )
    cal_temp = fit_temperature_scaler(val_u_raw["raw_u2_logits"], val_u_raw["labels_strict"])
    val_probs = [
        1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x / max(1e-4, cal_temp)))))
        for x in val_u_raw["raw_u2_logits"]
    ]
    raw_val_scores = val_u_raw["raw_scores"]
    thr_80_by_est = {
        "U1_mean_tok_prob": choose_threshold_for_coverage(raw_val_scores["U1_mean_tok_prob"], target_coverage=0.80),
        "U1_min_ans_prob": choose_threshold_for_coverage(raw_val_scores["U1_min_ans_prob"], target_coverage=0.80),
        "U2_conf_head": choose_threshold_for_coverage(val_probs, target_coverage=0.80),
        "U3_k_consistency": choose_threshold_for_coverage(raw_val_scores["U3_k_consistency"], target_coverage=0.80),
    }
    thr_80 = thr_80_by_est["U2_conf_head"]

    def _strip(u: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in u.items() if k not in ("raw_u2_logits", "labels_strict", "raw_scores")}

    rel_id = _strip(
        evaluate_uncertainty_estimators(
            cal_model,
            tokenizer,
            id_test_items,
            device,
            k_consistency=k_cons,
            consistency_temp=0.75,
            cal_temperature=cal_temp,
            val_threshold_80=thr_80_by_est,
            batch_size=cal_bs,
            max_think_tokens=max_th,
            max_ans_tokens=max_an,
            seed=seed + 21,
        )
    )
    clear_cache(device)
    rel_comb = _strip(
        evaluate_uncertainty_estimators(
            cal_model,
            tokenizer,
            combined_rel_items,
            device,
            k_consistency=k_cons,
            consistency_temp=0.75,
            cal_temperature=cal_temp,
            val_threshold_80=thr_80_by_est,
            batch_size=cal_bs,
            max_think_tokens=max_th,
            max_ans_tokens=max_an,
            seed=seed + 31,
        )
    )
    clear_cache(device)
    ttc_res = evaluate_ttc_scaling(
        cal_model,
        tokenizer,
        ttc_items,
        device,
        k_values=ttc_k_values,
        temperature=0.75,
        cal_temperature=cal_temp,
        batch_size=4 if smoke else 16,
        max_think_tokens=max_th,
        max_ans_tokens=max_an,
        seed=seed + 41,
    )
    clear_cache(device)

    u2_comb = rel_comb["U2_conf_head"]
    u2_abs = u2_comb.get("abstention", {})
    u3_comb = rel_comb["U3_k_consistency"]
    u3_abs = u3_comb.get("abstention", {})
    summary = {
        "u2_id_auroc": rel_id["U2_conf_head"]["auroc"],
        "u2_id_ece_width": rel_id["U2_conf_head"]["ece_width"],
        "u2_id_sel_acc_at_80": rel_id["U2_conf_head"]["sel_acc_at_80"],
        "u2_comb_auroc": u2_comb["auroc"],
        "u2_comb_ece_width": u2_comb["ece_width"],
        "u2_comb_ece_mass": u2_comb["ece_mass"],
        "u2_comb_brier": u2_comb["brier"],
        "u2_comb_sel_acc_at_80": u2_comb["sel_acc_at_80"],
        "u2_comb_sel_acc_at_60": u2_comb["sel_acc_at_60"],
        "u2_comb_aurc": u2_comb["aurc"],
        "u2_abstain_precision": u2_abs.get("abstain_precision", 0.0),
        "u2_abstain_recall": u2_abs.get("abstain_recall", 0.0),
        "u2_abstain_f1": u2_abs.get("abstain_f1", 0.0),
        "u2_contradiction_hallucination_rate": u2_abs.get("contradiction_hallucination_rate", 0.0),
        "u3_comb_auroc": u3_comb["auroc"],
        "u3_comb_sel_acc_at_80": u3_comb["sel_acc_at_80"],
        "u3_abstain_f1": u3_abs.get("abstain_f1", 0.0),
        "u3_contradiction_hallucination_rate": u3_abs.get("contradiction_hallucination_rate", 0.0),
        "u1_comb_auroc": rel_comb["U1_mean_tok_prob"]["auroc"],
    }
    return cal_model, {
        "calibration_fit": {
            **cal_info,
            "cal_temperature": cal_temp,
            "abstention_threshold_80": round(thr_80, 4),
            "abstention_thresholds_80_by_estimator": {k: round(v, 4) for k, v in thr_80_by_est.items()},
            "backbone_max_drift": max_bb_drift,
        },
        "summary": summary,
        "reliability_id": rel_id,
        "reliability_combined_with_adv": rel_comb,
        "ttc_scaling": ttc_res,
    }


# =====================================================================
# 5. Paired Cross-Variant Statistical Helpers
# =====================================================================

def _paired_variant_comparison(
    variants_dict: dict[str, Any],
    cand_name: str,
    ctrl_name: str,
    metrics: Sequence[str],
) -> dict[str, Any]:
    """Computes paired t-tests across shared seeds between two Part 6A/6C variants."""
    if cand_name not in variants_dict or ctrl_name not in variants_dict:
        return {}
    cand_ps = variants_dict[cand_name].get("per_seed", {})
    ctrl_ps = variants_dict[ctrl_name].get("per_seed", {})
    shared = sorted(set(cand_ps.keys()) & set(ctrl_ps.keys()), key=lambda s: int(s))
    if not shared:
        return {}
    out: dict[str, Any] = {"shared_seeds": [int(s) for s in shared], "metrics": {}}
    for mk in metrics:
        c_vals = [float(cand_ps[s][mk]) for s in shared if mk in cand_ps[s] and mk in ctrl_ps[s]]
        b_vals = [float(ctrl_ps[s][mk]) for s in shared if mk in cand_ps[s] and mk in ctrl_ps[s]]
        if c_vals and len(c_vals) == len(b_vals):
            out["metrics"][mk] = paired_rsi_vs_control_stats(c_vals, b_vals)
    return out


# =====================================================================
# 6. Main Experiment Orchestrator (Parts 6A, 6C, 6B)
# =====================================================================

def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_list(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def run_exp6(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    eff_ckpt_dir = f"{args.ckpt_dir}/smoke" if args.smoke else args.ckpt_dir
    ckpt_root = REPO_ROOT / eff_ckpt_dir
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_path = (
        ckpt_root / "smoke_exp6_results.json"
        if (args.smoke and args.out == "results/exp6_scale_10m_50m.json")
        else (REPO_ROOT / args.out)
    )

    payload: dict[str, Any] = {}
    if args.resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

    # Audit real 10M-50M preset specs & theoretical memory (zero dead params verified on CPU!)
    preset_audit = audit_all_flagship_presets(
        vocab_size=1024,
        include_reference=True,
        run_grad_check=bool(args.smoke),
        batch_size=args.batch_size,
        seq_len=192,
    )
    if args.smoke and not preset_audit["all_passed"]:
        raise RuntimeError(f"Flagship 10M-50M preset zero-dead-param audit failed: {preset_audit}")

    # Load frozen evaluation suites ONCE (strictly disjoint)
    banned = collect_banned_exam_prompts(str(REPO_ROOT))
    fixed_exam = load_fixed_exam_v1(str(REPO_ROOT))
    ai_think_unique38 = deduplicate_ai_think_exam(fixed_exam.get("ai_think", []))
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
        horizons=(16, 32) if args.smoke else (16, 32, 64),
    )
    lh_suite_16 = {
        "py_16op": lh_suite["py_16op"],
        "story_16op": lh_suite["story_16op"],
    }
    adv_suite = build_adversarial_stress_v2(
        seed=20263, n_per_probe=4 if args.smoke else 60, trace_tier="tier1"
    )
    fixed_exam_rsi = (
        {k: v[:4] for k, v in fixed_exam.items() if k in ("1", "2", "3")}
        if args.smoke
        else {k: v for k, v in fixed_exam.items() if k in ("1", "2", "3")}
    )

    # Load external local curated corpora strictly via --curated-dir / PHILOSOPHER_CURATED_DIR
    curated_bundle: CuratedDatasetBundle | None = None
    curated_meta: dict[str, Any] = {"enabled": False}
    cdir = resolve_curated_dir(args.curated_dir or None, required=False)
    if cdir is not None:
        curated_bundle = load_curated_splits(cdir, repo_root=str(REPO_ROOT), required=True)
        assert curated_bundle is not None
        ca = audit_curated_zero_leakage(curated_bundle, repo_root=str(REPO_ROOT))
        if not ca["clean"]:
            raise RuntimeError(f"Curated leakage detected in exp6: {ca}")
        curated_meta = {
            "enabled": True,
            "stats": curated_bundle.stats,
            "leakage_audit": ca,
        }
    elif args.smoke:
        curated_bundle = make_synthetic_curated_smoke_bundle(seed=42)
        ca = audit_curated_zero_leakage(curated_bundle, repo_root=str(REPO_ROOT))
        if not ca["clean"]:
            raise RuntimeError(f"Synthetic smoke curated leakage detected: {ca}")
        curated_meta = {
            "enabled": True,
            "stats": curated_bundle.stats,
            "leakage_audit": ca,
        }
    else:
        raise FileNotFoundError(
            "External curated corpora required for full exp6 runs. "
            "Pass --curated-dir or set PHILOSOPHER_CURATED_DIR."
        )

    # Also ban all val_exam_v2 prompts from procedural training pools
    train_banned = set(banned)
    for v_items in val_exam.values():
        for it in v_items:
            if "prompt" in it:
                train_banned.add(normalize_prompt(it["prompt"]))

    # Build leakage-free L1/L2/L3 procedural training pool
    rng_pool = random.Random(96001)
    n_per_lv = 48 if args.smoke else 4500
    pool_by_lv = {
        lv: [
            generate_id_training_item(rng_pool, level=lv, trace_tier="tier1", banned_prompts=train_banned)
            for _ in range(n_per_lv)
        ]
        for lv in (1, 2, 3)
    }
    eval_suite_flat = {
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
    }
    leak = audit_zero_leakage([r for v in pool_by_lv.values() for r in v], eval_suite_flat)
    if not leak.clean:
        raise RuntimeError(f"Procedural leakage detected in exp6 pool: {leak.details}")

    # Shared superbpe_op_atomic tokenizer (V=1024; isolated smoke tokenizer in --smoke)
    tok_rel = f"{eff_ckpt_dir}/tokenizer_superbpe_op_atomic.json"
    tok_path = REPO_ROOT / tok_rel
    if tok_path.exists() and (not args.smoke or args.resume):
        tok = PhilosopherV2Tokenizer.load(tok_path)
        if not args.smoke and tok.vocab_size != 1024:
            raise ValueError(
                f"Expected V=1024 tokenizer at {tok_rel}, found V={tok.vocab_size}."
            )
    else:
        stdlib_train = load_python_stdlib_texts(STDLIB_TRAIN_MODULES)
        t_corpus = [
            f"{r['prompt']} {format_response_text(r['think'], r['ans'])}"
            for lv in (1, 2, 3)
            for r in pool_by_lv[lv][: (20 if args.smoke else 400)]
        ] + [
            f"{r['prompt']} {format_response_text(r['think'], r['ans'])}"
            for r in (curated_bundle.all_train[: (12 if args.smoke else 300)] if curated_bundle else [])
        ] + [t[: (1500 if args.smoke else 20000)] for t in stdlib_train.values()]
        tok = PhilosopherV2Tokenizer.from_corpus(
            t_corpus, mode="superbpe_op_atomic", vocab_size=512 if args.smoke else 1024
        )
        assert tok.verify_roundtrip(t_corpus[:20]) == 100.0
        tok.save(tok_path)

    pretok_ar_by_lv = {
        lv: pretokenize_ar_pool(pool_by_lv[lv], tok, include_probes=True) for lv in (1, 2, 3)
    }
    curated_pretok = (
        pretokenize_ar_pool(curated_bundle.all_train, tok, max_seq_len=1024, include_probes=False)
        if curated_bundle is not None
        else None
    )

    payload.setdefault("experiment", "exp6_scale_10m_50m")
    payload["config"] = {
        "device": device,
        "part": args.part,
        "tokenizer_mode": tok.mode,
        "vocab_size": tok.vocab_size,
        "tokenizer_rel": tok_rel,
        "scale_token_budget": 2000 if args.smoke else int(args.scale_token_budget),
        "milestone_tokens": 1000 if args.smoke else int(args.milestone_tokens),
        "batch_size": 4 if args.smoke else int(args.batch_size),
        "amp_bf16": args.amp_bf16,
        "lr_scale_policy": args.lr_scale_policy,
        "rsi_preset": args.rsi_preset,
        "rsi_arms": _parse_str_list(args.rsi_arms),
        "rsi_seeds": [42] if args.smoke else _parse_int_list(args.rsi_seeds),
        "bootstrap_steps": 6 if args.smoke else int(args.bootstrap_steps),
        "rsi_sessions": 1 if args.smoke else int(args.rsi_sessions),
        "rsi_steps_per_session": 4 if args.smoke else int(args.rsi_steps_per_session),
        "rsi_curated_steps_per_session": 2 if args.smoke else int(args.rsi_curated_steps_per_session),
        "rsi_challenges": 8 if args.smoke else int(args.rsi_challenges),
        "rsi_k_rollouts": 2 if args.smoke else int(args.rsi_k_rollouts),
        "rsi_optimizer": args.rsi_optimizer,
        "rsi_lr": float(args.rsi_lr),
        "zero_leakage_verified": True,
        "smoke": bool(args.smoke),
    }
    payload["curated_bridge"] = curated_meta
    payload["preset_audit_full_scale"] = preset_audit
    payload.setdefault("part6a_scaling_law", {"variants": {}, "paired_comparisons": {}})
    payload.setdefault("part6c_curated_ablation", {"variants": {}, "paired_comparisons": {}})
    payload.setdefault("part6b_saturated_12m_rsi", {"per_seed": {}, "aggregated": {}, "paired_vs_control": {}})

    t_global = time.perf_counter()

    # =================================================================
    # PART 6A: 10M-50M Scaling Law (Procedural + Curated Reasoning)
    # =================================================================
    if args.part in ("scale", "all"):
        variants = (
            _parse_str_list(args.scale_variants)
            if args.scale_variants
            else list(DEFAULT_SCALE_VARIANTS)
        )
        scale_seeds = [42] if args.smoke else _parse_int_list(args.scale_seeds)
        large_seeds = [42] if args.smoke else _parse_int_list(args.large_seeds)
        cap_seeds = [42] if args.smoke else _parse_int_list(args.capacity_seeds)
        token_budget = 2000 if args.smoke else int(args.scale_token_budget)
        milestone_toks = 1000 if args.smoke else int(args.milestone_tokens)

        p6a = payload["part6a_scaling_law"]
        for vname in variants:
            v_seeds = (
                cap_seeds
                if "50m" in vname
                else (large_seeds if "25m" in vname else scale_seeds)
            )
            v_entry = p6a["variants"].setdefault(vname, {"per_seed": {}})
            micro_bs, grad_accum, cur_bs, abl_bs = _batch_geometry_for_preset(
                vname, args.batch_size, args.smoke
            )
            lr_val = (
                recommended_lr_for_preset(vname)
                if args.lr_scale_policy == "auto"
                else float(args.base_lr)
            )

            for seed in v_seeds:
                skey = str(seed)
                if args.resume and skey in v_entry["per_seed"]:
                    print(f"[exp6/6A] SKIP cached {vname} s={seed}", flush=True)
                    continue

                cfg = build_scale_config(vname, tokenizer=tok, smoke=args.smoke)
                set_all_seeds(seed)
                model = PhilosopherV2Model(cfg)
                use_amp = _should_use_bf16_autocast(cfg, args.amp_bf16, device)
                mem_est = estimate_memory_gb(
                    model, batch_size=micro_bs, seq_len=192, optimizer="muon"
                )

                def _ms_cb(m_cur: PhilosopherV2Model, _toks: int) -> dict[str, Any]:
                    return evaluate_scale_checkpoint(
                        m_cur,
                        tok,
                        device,
                        fixed_exam=fixed_exam,
                        ai_think_unique38=ai_think_unique38,
                        ood_suite=ood_suite,
                        lh_suite=lh_suite,
                        curated=curated_bundle,
                        pretok_l2=pretok_ar_by_lv[2],
                        ablation_bs=abl_bs,
                        smoke=args.smoke,
                        full_eval=False,
                        measure_cpu_lat=False,
                    )

                tr, ms_eval = train_scale_model(
                    model,
                    pretok_ar_by_lv,
                    curated_pretok=curated_pretok,
                    token_budget=token_budget,
                    milestone_tokens=milestone_toks,
                    micro_batch_size=micro_bs,
                    grad_accum=grad_accum,
                    curated_batch_size=cur_bs,
                    curated_every_steps=4,
                    lr=lr_val,
                    device=device,
                    seed=seed,
                    use_bf16_autocast=use_amp,
                    milestone_callback=_ms_cb,
                )

                ev = evaluate_scale_checkpoint(
                    model,
                    tok,
                    device,
                    fixed_exam=fixed_exam,
                    ai_think_unique38=ai_think_unique38,
                    ood_suite=ood_suite,
                    lh_suite=lh_suite,
                    curated=curated_bundle,
                    pretok_l2=pretok_ar_by_lv[2],
                    ablation_bs=abl_bs,
                    smoke=args.smoke,
                    full_eval=True,
                    measure_cpu_lat=(seed == v_seeds[0]),
                )

                pinfo = measure_param_counts(model)
                ckpt_rel = f"{eff_ckpt_dir}/scale_{vname}_s{seed}.pt"
                save_checkpoint(
                    REPO_ROOT / ckpt_rel,
                    model,
                    cfg,
                    metadata={
                        "experiment": "exp6_part6a_scaling_law",
                        "variant": vname,
                        "seed": seed,
                        "tokenizer_path": tok_rel,
                        "consumed_tokens": tr["consumed_tokens"],
                        "avg_L1_L3_exact": ev["avg_L1_L3_exact"],
                        "curated_verifiable_strict": ev["curated_verifiable_strict"],
                    },
                )

                rec = {
                    "seed": seed,
                    "variant": vname,
                    "param_count": pinfo["total_unique_params"],
                    "param_breakdown": pinfo,
                    "theoretical_memory_gb": mem_est,
                    "milestone_1_5m": ms_eval,
                    "delta_final_minus_milestone_avg_L1_L3_pp": (
                        round(ev["avg_L1_L3_exact"] - ms_eval["avg_L1_L3_exact"], 2)
                        if ms_eval is not None
                        else None
                    ),
                    "train": tr,
                    "checkpoint": ckpt_rel,
                    **{k: v for k, v in ev.items() if k != "latency_cpu"},
                }
                v_entry["per_seed"][skey] = rec
                if ev.get("latency_cpu") is not None:
                    v_entry["latency_cpu"] = ev["latency_cpu"]
                v_entry["aggregate"] = aggregate_seed_metrics(list(v_entry["per_seed"].values()))
                save_json_clean(out_path, payload)

                ms_str = f"ms1.5M={ms_eval['avg_L1_L3_exact']:5.1f}%->" if ms_eval else ""
                print(
                    f"[exp6/6A] {vname:18s} s={seed} params={pinfo['total_unique_params']:10,d} | "
                    f"{ms_str}L1={ev['L1_exact']:5.1f}% L2={ev['L2_exact']:5.1f}% L3={ev['L3_exact']:5.1f}% "
                    f"| OOD2={ev['ood_2op_exact']:4.1f}% py16={ev['py_16op_exact']:4.1f}% "
                    f"| curVer={ev['curated_verifiable_strict']:4.1f}% ai38={ev['ai_think_38_word_f1']:4.1f}% "
                    f"| think_drop={ev['ablations_L2']['think_causal_drop_mask_pp']:+5.1f}pp "
                    f"({tr['train_sec']:.1f}s, {tr['tok_per_sec']:.0f} tok/s)",
                    flush=True,
                )
                del model
                clear_cache(device)

        # Cross-scale paired statistical comparisons
        cmp_metrics = (
            "L1_exact",
            "L2_exact",
            "L3_exact",
            "avg_L1_L3_exact",
            "ood_2op_exact",
            "py_16op_exact",
            "story_16op_exact",
            "ai_think_38_word_f1",
            "curated_verifiable_strict",
            "curated_ai_think_word_f1",
        )
        p6a["paired_comparisons"] = {
            "12m_deltanet_vs_1_5m_deltanet": _paired_variant_comparison(
                p6a["variants"], "ar_12m_deltanet", "ar_1_5m_deltanet", cmp_metrics
            ),
            "12m_looped_vs_12m_deltanet": _paired_variant_comparison(
                p6a["variants"], "ar_12m_looped", "ar_12m_deltanet", cmp_metrics
            ),
            "12m_wreath_crt_vs_12m_deltanet": _paired_variant_comparison(
                p6a["variants"], "ar_12m_wreath_crt", "ar_12m_deltanet", cmp_metrics
            ),
            "25m_deltanet_vs_12m_deltanet": _paired_variant_comparison(
                p6a["variants"], "ar_25m_deltanet", "ar_12m_deltanet", cmp_metrics
            ),
        }
        save_json_clean(out_path, payload)

    # =================================================================
    # PART 6C: Curated Trace Scaling Ablation at 12M (Proc-Only vs +Curated)
    # =================================================================
    if args.part in ("curated", "all"):
        cur_seeds = [42] if args.smoke else _parse_int_list(args.scale_seeds)
        token_budget = 2000 if args.smoke else int(args.scale_token_budget)
        milestone_toks = 1000 if args.smoke else int(args.milestone_tokens)
        p6c = payload["part6c_curated_ablation"]
        p6a_12m = payload["part6a_scaling_law"]["variants"].get("ar_12m_deltanet", {}).get("per_seed", {})

        for arm_tag, use_cur in (
            ("ar_12m_deltanet_proc_plus_curated", True),
            ("ar_12m_deltanet_proc_only", False),
        ):
            v_entry = p6c["variants"].setdefault(arm_tag, {"per_seed": {}})
            micro_bs, grad_accum, cur_bs, abl_bs = _batch_geometry_for_preset(
                "ar_12m_deltanet", args.batch_size, args.smoke
            )
            lr_val = (
                recommended_lr_for_preset("ar_12m_deltanet")
                if args.lr_scale_policy == "auto"
                else float(args.base_lr)
            )
            for seed in cur_seeds:
                skey = str(seed)
                if args.resume and skey in v_entry["per_seed"]:
                    print(f"[exp6/6C] SKIP cached {arm_tag} s={seed}", flush=True)
                    continue
                if use_cur and skey in p6a_12m:
                    v_entry["per_seed"][skey] = copy.deepcopy(p6a_12m[skey])
                    v_entry["per_seed"][skey]["reused_from_part6a"] = True
                    v_entry["aggregate"] = aggregate_seed_metrics(list(v_entry["per_seed"].values()))
                    save_json_clean(out_path, payload)
                    print(f"[exp6/6C] REUSED Part 6A {arm_tag} s={seed}", flush=True)
                    continue

                cfg = build_scale_config("ar_12m_deltanet", tokenizer=tok, smoke=args.smoke)
                set_all_seeds(seed)
                model = PhilosopherV2Model(cfg)
                use_amp = _should_use_bf16_autocast(cfg, args.amp_bf16, device)

                def _ms_cb_6c(m_cur: PhilosopherV2Model, _toks: int) -> dict[str, Any]:
                    return evaluate_scale_checkpoint(
                        m_cur,
                        tok,
                        device,
                        fixed_exam=fixed_exam,
                        ai_think_unique38=ai_think_unique38,
                        ood_suite=ood_suite,
                        lh_suite=lh_suite,
                        curated=curated_bundle,
                        pretok_l2=pretok_ar_by_lv[2],
                        ablation_bs=abl_bs,
                        smoke=args.smoke,
                        full_eval=False,
                        measure_cpu_lat=False,
                    )

                tr, ms_eval = train_scale_model(
                    model,
                    pretok_ar_by_lv,
                    curated_pretok=curated_pretok if use_cur else None,
                    token_budget=token_budget,
                    milestone_tokens=milestone_toks,
                    micro_batch_size=micro_bs,
                    grad_accum=grad_accum,
                    curated_batch_size=cur_bs,
                    curated_every_steps=4,
                    lr=lr_val,
                    device=device,
                    seed=seed,
                    use_bf16_autocast=use_amp,
                    milestone_callback=_ms_cb_6c,
                )
                ev = evaluate_scale_checkpoint(
                    model,
                    tok,
                    device,
                    fixed_exam=fixed_exam,
                    ai_think_unique38=ai_think_unique38,
                    ood_suite=ood_suite,
                    lh_suite=lh_suite,
                    curated=curated_bundle,
                    pretok_l2=pretok_ar_by_lv[2],
                    ablation_bs=abl_bs,
                    smoke=args.smoke,
                    full_eval=True,
                    measure_cpu_lat=False,
                )
                ckpt_rel = f"{eff_ckpt_dir}/curated_{arm_tag}_s{seed}.pt"
                save_checkpoint(
                    REPO_ROOT / ckpt_rel,
                    model,
                    cfg,
                    metadata={
                        "experiment": "exp6_part6c_curated_ablation",
                        "variant": arm_tag,
                        "use_curated": use_cur,
                        "seed": seed,
                        "tokenizer_path": tok_rel,
                        "avg_L1_L3_exact": ev["avg_L1_L3_exact"],
                    },
                )
                v_entry["per_seed"][skey] = {
                    "seed": seed,
                    "variant": arm_tag,
                    "use_curated": use_cur,
                    "param_count": model.count_parameters(),
                    "milestone_1_5m": ms_eval,
                    "train": tr,
                    "checkpoint": ckpt_rel,
                    **{k: v for k, v in ev.items() if k != "latency_cpu"},
                }
                v_entry["aggregate"] = aggregate_seed_metrics(list(v_entry["per_seed"].values()))
                save_json_clean(out_path, payload)
                print(
                    f"[exp6/6C] {arm_tag:32s} s={seed} | "
                    f"avg={ev['avg_L1_L3_exact']:5.1f}% ai38={ev['ai_think_38_word_f1']:4.1f}% "
                    f"curVer={ev['curated_verifiable_strict']:4.1f}% curAI={ev['curated_ai_think_word_f1']:4.1f}%",
                    flush=True,
                )
                del model
                clear_cache(device)

        p6c["paired_comparisons"] = {
            "proc_plus_curated_vs_proc_only": _paired_variant_comparison(
                p6c["variants"],
                "ar_12m_deltanet_proc_plus_curated",
                "ar_12m_deltanet_proc_only",
                (
                    "L1_exact",
                    "L2_exact",
                    "L3_exact",
                    "avg_L1_L3_exact",
                    "ood_2op_exact",
                    "ai_think_38_word_f1",
                    "curated_verifiable_strict",
                    "curated_ai_think_word_f1",
                ),
            )
        }
        save_json_clean(out_path, payload)

    # =================================================================
    # PART 6B: Saturated-Bootstrap 12M Genuine RSI & Reliability (5 Seeds)
    # =================================================================
    if args.part in ("rsi", "all"):
        rsi_seeds = [42] if args.smoke else _parse_int_list(args.rsi_seeds)
        rsi_arms = _parse_str_list(args.rsi_arms)
        if "C0_fixed_data" not in rsi_arms:
            rsi_arms = ["C0_fixed_data", *rsi_arms]

        boot_steps = 6 if args.smoke else int(args.bootstrap_steps)
        n_sess = 1 if args.smoke else int(args.rsi_sessions)
        proc_steps_per_sess = 4 if args.smoke else int(args.rsi_steps_per_session)
        cur_steps_per_sess = 2 if args.smoke else int(args.rsi_curated_steps_per_session)
        n_chal = 8 if args.smoke else int(args.rsi_challenges)
        k_roll = 2 if args.smoke else int(args.rsi_k_rollouts)
        rsi_bs = 4 if args.smoke else int(args.batch_size)
        cur_bs = 4 if args.smoke else 8
        ttc_ks = [1, 2] if args.smoke else _parse_int_list(args.ttc_k_values)

        def _rsi_opt_factory(m: torch.nn.Module, lr_v: float, wd: float) -> torch.optim.Optimizer:
            return build_optimizer(m, name=args.rsi_optimizer, lr=lr_v, weight_decay=wd)

        id_rel_items = (
            fixed_exam_rsi["1"] + fixed_exam_rsi["2"] + fixed_exam_rsi["3"]
        )
        ood_rel_items = ood_suite["ood_2op"] + ood_suite["ood_3op"]
        combined_rel_items = (
            id_rel_items
            + ood_rel_items
            + adv_suite["unseen_fillers"]
            + adv_suite["paraphrases"]
            + adv_suite["out_of_range"]
            + adv_suite["contradictory_abstain"]
        )
        ttc_eval_items = (
            fixed_exam_rsi["2"][:4] + ood_suite["ood_2op"][:4]
            if args.smoke
            else (fixed_exam["2"] + fixed_exam["3"] + ood_suite["ood_2op"][:60])
        )

        p6b = payload["part6b_saturated_12m_rsi"]
        p6b["preset"] = args.rsi_preset
        p6b["arms"] = rsi_arms

        for seed in rsi_seeds:
            skey = str(seed)
            s_rec = p6b["per_seed"].setdefault(skey, {"arms": {}, "reliability": {}})

            # Strictly L1-only ID procedural bootstrap pool (zero L2/L3/OOD/exam/val overlap)
            rng_l1 = random.Random(seed * 31 + 2026)
            l1_boot_pool = [
                generate_id_training_item(
                    rng_l1, level=1, trace_tier="tier1", banned_prompts=train_banned
                )
                for _ in range(40 if args.smoke else 4000)
            ]
            leak_b = audit_zero_leakage(l1_boot_pool, eval_suite_flat)
            if not leak_b.clean:
                raise RuntimeError(f"Part 6B L1 bootstrap leakage on seed={seed}: {leak_b.details}")

            b0_ckpt = ckpt_root / f"rsi_B0_sat_seed{seed}.pt"
            b0_rel = f"{eff_ckpt_dir}/rsi_B0_sat_seed{seed}.pt"
            model_cfg = build_scale_config(args.rsi_preset, tokenizer=tok, smoke=args.smoke)
            use_amp = _should_use_bf16_autocast(model_cfg, args.amp_bf16, device)

            if args.resume and b0_ckpt.exists() and "B0_sat_eval" in s_rec:
                b0_model, model_cfg, _ = load_model_from_checkpoint(b0_ckpt, map_location=device)
                print(f"[exp6/6B seed={seed}] REUSED cached B0_sat", flush=True)
            else:
                b0_lr = (
                    recommended_lr_for_preset(args.rsi_preset)
                    if args.lr_scale_policy == "auto"
                    else float(args.base_lr)
                )
                b0_model, b0_info = train_saturated_l1_curated_bootstrap(
                    model_cfg,
                    tok,
                    l1_boot_pool,
                    curated_pretok,
                    val_exam["1"],
                    seed,
                    device,
                    bootstrap_steps=boot_steps,
                    batch_size=rsi_bs,
                    curated_batch_size=cur_bs,
                    lr=b0_lr,
                    use_bf16_autocast=use_amp,
                    smoke=args.smoke,
                )
                b0_eval = evaluate_rsi_benchmark_suite(
                    b0_model,
                    tok,
                    device,
                    fixed_exam=fixed_exam_rsi,
                    ai_think_unique38=ai_think_unique38,
                    ood_induce=ood_suite,
                    long_horizon_16=lh_suite_16,
                    adv_stress=adv_suite,
                    curated=curated_bundle,
                    batch_size=rsi_bs,
                    smoke=args.smoke,
                )
                save_checkpoint(
                    b0_ckpt,
                    b0_model,
                    model_cfg,
                    metadata={
                        "experiment": "exp6_part6b_B0_sat",
                        "preset": args.rsi_preset,
                        "seed": seed,
                        "tokenizer_path": tok_rel,
                        **b0_info,
                        "headline": b0_eval["headline"],
                    },
                )
                s_rec["B0_sat_checkpoint"] = b0_rel
                s_rec["B0_sat_info"] = b0_info
                s_rec["B0_sat_eval"] = b0_eval
                save_json_clean(out_path, payload)
                bh = b0_eval["headline"]
                print(
                    f"[exp6/6B seed={seed}] B0_sat ({b0_info['param_count']:,d}p, "
                    f"valL1_75->100={b0_info['val_L1_strict_at_75pct']}->{b0_info['val_L1_strict_at_100pct']}%) | "
                    f"L1={bh['L1_strict_exact']:5.1f}% L2={bh['L2_strict_exact']:5.1f}% L3={bh['L3_strict_exact']:5.1f}% "
                    f"curVer={bh['curated_verifiable_strict']:4.1f}% ai38={bh['ai_think_38_word_f1']:4.1f}%",
                    flush=True,
                )

            # Run strictly step-matched & curated-matched arms from exact same B0_sat weights
            arm_models_for_rel: dict[str, tuple[PhilosopherV2Model, float]] = {}
            for arm_idx, arm in enumerate(rsi_arms):
                arm_ckpt = ckpt_root / f"rsi_{arm}_seed{seed}.pt"
                arm_rel = f"{eff_ckpt_dir}/rsi_{arm}_seed{seed}.pt"
                if args.resume and arm in s_rec["arms"] and arm_ckpt.exists():
                    print(f"[exp6/6B seed={seed}] SKIP cached {arm}", flush=True)
                    loaded_m, _, _ = load_model_from_checkpoint(arm_ckpt, map_location=device)
                    arm_val = float(s_rec["arms"][arm].get("final_val_mean_strict", 0.0))
                    arm_models_for_rel[arm] = (loaded_m, arm_val)
                    continue

                set_all_seeds(seed * 101 + arm_idx)
                arm_model = copy.deepcopy(b0_model).to(device)
                rsi_cfg = make_preset_rsi_config(
                    arm,
                    seed=seed,
                    n_sessions=n_sess,
                    steps_per_session=proc_steps_per_sess,
                    batch_size=rsi_bs,
                    n_challenges=n_chal,
                    k_rollouts=k_roll,
                    rollout_batch_size=min(24, n_chal),
                    lr=float(args.rsi_lr),
                    trace_tier="tier1",
                    max_think_tokens=8 if args.smoke else 28,
                    max_ans_tokens=6 if args.smoke else 12,
                )
                runner = RSISessionRunner(
                    arm_model,
                    tok,
                    l1_boot_pool,
                    val_exam,
                    rsi_cfg,
                    device,
                    banned_prompts=train_banned,
                    optimizer_factory=_rsi_opt_factory,
                )
                cur_rng = random.Random(seed * 211)
                cur_kl = 0.0 if arm == "C0_fixed_data" else 0.02
                total_cur_steps = 0
                history: list[dict[str, Any]] = []
                t0_arm = time.perf_counter()

                for s_i in range(1, n_sess + 1):
                    sess_entry = runner.run_session(s_i)
                    c_info = _run_matched_curated_replay_steps(
                        runner,
                        curated_bundle.all_train if curated_bundle else (),
                        n_steps=cur_steps_per_sess,
                        batch_size=cur_bs,
                        kl_beta=cur_kl,
                        rng=cur_rng,
                    )
                    total_cur_steps += int(c_info["curated_steps"])
                    sess_entry["curated_replay_steps"] = int(c_info["curated_steps"])
                    sess_entry["mean_curated_loss"] = float(c_info["mean_curated_loss"])
                    sess_entry["total_combined_grad_steps"] = runner.total_grad_steps + total_cur_steps
                    history.append(sess_entry)

                elapsed_arm = round(time.perf_counter() - t0_arm, 2)
                leak_disc = audit_zero_leakage(runner.discovered_buffer, eval_suite_flat)
                if not leak_disc.clean:
                    raise RuntimeError(f"Part 6B discovered buffer leakage in {arm} s={seed}: {leak_disc.details}")

                # Evaluate disjoint val_exam_v2 strictly for unbiased best-RSI-arm selection!
                final_val = _evaluate_exam_levels_bucketed(
                    arm_model,
                    tok,
                    val_exam,
                    device,
                    batch_size=4 if args.smoke else 64,
                    max_think_tokens=8 if args.smoke else 28,
                    max_ans_tokens=6 if args.smoke else 12,
                )
                final_eval = evaluate_rsi_benchmark_suite(
                    arm_model,
                    tok,
                    device,
                    fixed_exam=fixed_exam_rsi,
                    ai_think_unique38=ai_think_unique38,
                    ood_induce=ood_suite,
                    long_horizon_16=lh_suite_16,
                    adv_stress=adv_suite,
                    curated=curated_bundle,
                    batch_size=rsi_bs,
                    smoke=args.smoke,
                )
                save_checkpoint(
                    arm_ckpt,
                    arm_model,
                    model_cfg,
                    metadata={
                        "experiment": "exp6_part6b_saturated_12m_rsi",
                        "preset": args.rsi_preset,
                        "arm": arm,
                        "seed": seed,
                        "tokenizer_path": tok_rel,
                        "proc_grad_steps": runner.total_grad_steps,
                        "curated_grad_steps": total_cur_steps,
                        "total_grad_steps": runner.total_grad_steps + total_cur_steps,
                        "total_rollouts": runner.total_rollouts,
                        "final_val_mean_strict": final_val["mean_strict_exact"],
                        "headline": final_eval["headline"],
                    },
                )
                s_rec["arms"][arm] = {
                    "checkpoint_rel": arm_rel,
                    "proc_grad_steps": runner.total_grad_steps,
                    "curated_grad_steps": total_cur_steps,
                    "total_grad_steps": runner.total_grad_steps + total_cur_steps,
                    "total_rollouts": runner.total_rollouts,
                    "discovered_buffer_size": len(runner.discovered_buffer),
                    "leakage_clean": leak_disc.clean,
                    "elapsed_seconds": elapsed_arm,
                    "final_val_mean_strict": final_val["mean_strict_exact"],
                    "final_val": final_val,
                    "history": history,
                    "final_eval": final_eval,
                    "memory_telemetry": measure_memory_telemetry(device),
                }
                save_json_clean(out_path, payload)
                arm_models_for_rel[arm] = (arm_model, float(final_val["mean_strict_exact"]))

                fh = final_eval["headline"]
                print(
                    f"[exp6/6B seed={seed}] {arm:18s} ({elapsed_arm:5.1f}s, steps={runner.total_grad_steps}+{total_cur_steps}, "
                    f"buf={len(runner.discovered_buffer):4d}) L1={fh['L1_strict_exact']:5.1f}% "
                    f"L2={fh['L2_strict_exact']:5.1f}% L3={fh['L3_strict_exact']:5.1f}% "
                    f"OOD2={fh['ood_2op_strict']:4.1f}% 16op={fh['mean_16op_strict']:4.1f}% "
                    f"curVer={fh['curated_verifiable_strict']:4.1f}%",
                    flush=True,
                )

            # Pillar A Reliability & Abstention on C0_fixed_data AND val-selected best RSI arm!
            rsi_only_arms = [a for a in rsi_arms if a != "C0_fixed_data" and a in arm_models_for_rel]
            best_rsi_arm = (
                max(rsi_only_arms, key=lambda a: arm_models_for_rel[a][1])
                if rsi_only_arms
                else None
            )
            rel_targets: list[tuple[str, str]] = [("control_C0", "C0_fixed_data")]
            if best_rsi_arm is not None:
                rel_targets.append(("best_val_rsi", best_rsi_arm))

            for role_key, arm_name in rel_targets:
                if args.resume and role_key in s_rec["reliability"]:
                    print(f"[exp6/6B seed={seed}] SKIP cached reliability/{role_key}", flush=True)
                    continue
                if arm_name not in arm_models_for_rel:
                    continue
                cal_m, rel_res = evaluate_12m_reliability_and_abstention(
                    arm_models_for_rel[arm_name][0],
                    tok,
                    device,
                    val_exam=val_exam,
                    val_adv_cal=val_adv_cal,
                    id_test_items=id_rel_items,
                    combined_rel_items=combined_rel_items,
                    ttc_items=ttc_eval_items,
                    ttc_k_values=ttc_ks,
                    seed=seed,
                    batch_size=rsi_bs,
                    smoke=args.smoke,
                )
                cal_rel = f"{eff_ckpt_dir}/rsi_calibrated_{role_key}_seed{seed}.pt"
                save_checkpoint(
                    REPO_ROOT / cal_rel,
                    cal_m,
                    model_cfg,
                    metadata={
                        "experiment": "exp6_part6b_reliability",
                        "role": role_key,
                        "source_arm": arm_name,
                        "seed": seed,
                        "tokenizer_path": tok_rel,
                        **rel_res["calibration_fit"],
                    },
                )
                s_rec["reliability"][role_key] = {
                    "source_arm": arm_name,
                    "selected_by": "disjoint_val_exam_v2_only" if role_key == "best_val_rsi" else "control",
                    "checkpoint_rel": cal_rel,
                    **rel_res,
                }
                save_json_clean(out_path, payload)
                rs = rel_res["summary"]
                print(
                    f"[exp6/6B seed={seed}] REL({role_key}={arm_name}) | "
                    f"U2 AUROC={rs['u2_comb_auroc']:.3f} ECE={rs['u2_comb_ece_width']:.3f} "
                    f"SelAcc@80={rs['u2_comb_sel_acc_at_80']:.1f}% "
                    f"AbsF1={rs['u2_abstain_f1']:.1f}% (halluc={rs['u2_contradiction_hallucination_rate']:.1f}%)",
                    flush=True,
                )
                del cal_m

            # Release per-seed models from RAM/MPS cleanly
            del b0_model
            arm_models_for_rel.clear()
            clear_cache(device)

        # Aggregate Part 6B across all completed seeds + paired t-tests vs C0_fixed_data!
        done_seeds = [str(s) for s in rsi_seeds if str(s) in p6b["per_seed"]]
        if done_seeds:
            b0_hls = [
                p6b["per_seed"][s]["B0_sat_eval"]["headline"]
                for s in done_seeds
                if "B0_sat_eval" in p6b["per_seed"][s]
            ]
            b0_infos = [
                p6b["per_seed"][s]["B0_sat_info"]
                for s in done_seeds
                if "B0_sat_info" in p6b["per_seed"][s]
            ]
            agg_arms: dict[str, Any] = {}
            for arm in rsi_arms:
                hls = [
                    p6b["per_seed"][s]["arms"][arm]["final_eval"]["headline"]
                    for s in done_seeds
                    if arm in p6b["per_seed"][s].get("arms", {})
                ]
                if hls:
                    agg_arms[arm] = aggregate_seed_metrics(hls)

            agg_rel: dict[str, Any] = {}
            for role_key in ("control_C0", "best_val_rsi"):
                r_sums = [
                    p6b["per_seed"][s]["reliability"][role_key]["summary"]
                    for s in done_seeds
                    if role_key in p6b["per_seed"][s].get("reliability", {})
                ]
                r_ttcs = [
                    p6b["per_seed"][s]["reliability"][role_key]["ttc_scaling"]["curve"]
                    for s in done_seeds
                    if role_key in p6b["per_seed"][s].get("reliability", {})
                ]
                if r_sums:
                    agg_rel[role_key] = {
                        "summary": aggregate_seed_metrics(r_sums),
                        "ttc_scaling": aggregate_seed_metrics(r_ttcs) if r_ttcs else {},
                    }

            p6b["aggregated"] = {
                "B0_sat_info": aggregate_seed_metrics(b0_infos) if b0_infos else {},
                "B0_sat_headline": aggregate_seed_metrics(b0_hls) if b0_hls else {},
                "arms_headline": agg_arms,
                "reliability": agg_rel,
            }

            # Paired 5-seed t-tests: every RSI arm vs C0_fixed_data, AND C0_fixed_data vs B0_sat!
            rsi_metrics = (
                "L1_strict_exact",
                "L2_strict_exact",
                "L3_strict_exact",
                "mean_L1_L3_strict",
                "mean_L2_L3_strict",
                "ood_2op_strict",
                "ood_3op_strict",
                "py_16op_strict",
                "story_16op_strict",
                "mean_16op_strict",
                "curated_verifiable_strict",
                "curated_ai_think_word_f1",
                "ai_think_38_word_f1",
            )
            paired_out: dict[str, Any] = {}
            # Check whether C0_fixed_data actually plateaued on saturated B0_sat!
            c0_b0_seeds = [
                s for s in done_seeds
                if "C0_fixed_data" in p6b["per_seed"][s].get("arms", {})
                and "B0_sat_eval" in p6b["per_seed"][s]
            ]
            if c0_b0_seeds:
                paired_out["C0_fixed_data_vs_B0_sat"] = {
                    mk: paired_rsi_vs_control_stats(
                        [p6b["per_seed"][s]["arms"]["C0_fixed_data"]["final_eval"]["headline"][mk] for s in c0_b0_seeds],
                        [p6b["per_seed"][s]["B0_sat_eval"]["headline"][mk] for s in c0_b0_seeds],
                    )
                    for mk in rsi_metrics
                }

            for arm in rsi_arms:
                if arm == "C0_fixed_data":
                    continue
                sh = [
                    s for s in done_seeds
                    if arm in p6b["per_seed"][s].get("arms", {})
                    and "C0_fixed_data" in p6b["per_seed"][s].get("arms", {})
                ]
                if sh:
                    paired_out[f"{arm}_vs_C0_fixed_data"] = {
                        mk: paired_rsi_vs_control_stats(
                            [p6b["per_seed"][s]["arms"][arm]["final_eval"]["headline"][mk] for s in sh],
                            [p6b["per_seed"][s]["arms"]["C0_fixed_data"]["final_eval"]["headline"][mk] for s in sh],
                        )
                        for mk in rsi_metrics
                    }
            p6b["paired_vs_control"] = paired_out
            save_json_clean(out_path, payload)

    payload["total_runtime_sec"] = round(time.perf_counter() - t_global, 2)
    payload["final_memory_telemetry"] = measure_memory_telemetry(device)
    save_json_clean(out_path, payload)
    print(
        f"[exp6_scale_10m_50m] {'SMOKE PASSED' if args.smoke else 'COMPLETED'} "
        f"-> {out_path.name} ({payload['total_runtime_sec']}s)",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Philosopher v2 Exp6: 10M-50M Scaling Law, Curated Ablation & Saturated 12M RSI + Reliability"
    )
    parser.add_argument(
        "--part", type=str, default="all", choices=("scale", "rsi", "curated", "all")
    )
    parser.add_argument("--curated-dir", type=str, default="", help="Optional path to external local curated dir (or set PHILOSOPHER_CURATED_DIR).")
    parser.add_argument("--scale-variants", type=str, default=",".join(DEFAULT_SCALE_VARIANTS))
    parser.add_argument("--scale-seeds", type=str, default=",".join(str(s) for s in DEFAULT_SCALE_SEEDS))
    parser.add_argument("--large-seeds", type=str, default=",".join(str(s) for s in DEFAULT_LARGE_SEEDS))
    parser.add_argument("--capacity-seeds", type=str, default=",".join(str(s) for s in DEFAULT_CAPACITY_SEEDS))
    parser.add_argument("--scale-token-budget", type=int, default=4_500_000)
    parser.add_argument("--milestone-tokens", type=int, default=1_500_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--amp-bf16", type=str, default="auto", choices=("auto", "on", "off"))
    parser.add_argument("--lr-scale-policy", type=str, default="auto", choices=("auto", "fixed"))
    parser.add_argument("--base-lr", type=float, default=1.8e-3)
    # Part 6B Saturated 12M RSI & Reliability options
    parser.add_argument("--rsi-preset", type=str, default="ar_12m_deltanet")
    parser.add_argument("--rsi-seeds", type=str, default=",".join(str(s) for s in DEFAULT_RSI_SEEDS))
    parser.add_argument("--rsi-arms", type=str, default=",".join(DEFAULT_RSI_ARMS))
    parser.add_argument("--bootstrap-steps", type=int, default=1200)
    parser.add_argument("--rsi-sessions", type=int, default=6)
    parser.add_argument("--rsi-steps-per-session", type=int, default=64)
    parser.add_argument("--rsi-curated-steps-per-session", type=int, default=16)
    parser.add_argument("--rsi-challenges", type=int, default=120)
    parser.add_argument("--rsi-k-rollouts", type=int, default=6)
    parser.add_argument("--rsi-optimizer", type=str, default="adamw", choices=("adamw", "muon"))
    parser.add_argument("--rsi-lr", type=float, default=1.5e-4)
    parser.add_argument("--ttc-k-values", type=str, default="1,2,4,8")
    # Paths & execution flags
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints_v2/exp6")
    parser.add_argument("--out", type=str, default="results/exp6_scale_10m_50m.json")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_exp6(args)


if __name__ == "__main__":
    main()
